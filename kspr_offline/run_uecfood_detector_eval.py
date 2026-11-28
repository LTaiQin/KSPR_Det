#!/usr/bin/env python3
"""
Official 5,742-image UECFOOD256 Detector Evaluation (N_CLIFF_UEC stage1 model_0024999.pth, zero retraining!)
Evaluates 6 prototype heads in ONE single forward pass:
  0. Orig_Ckpt_Baseline (exact trained zs_weight)
  1. R7_Shuffled_Atlas (mismatched culinary edges)
  2. R7_1_Simple_Base_Retrieval (no explicit cue->attribute edges)
  3. Direct_LLM_Pure (no Base images, no Atlas)
  4. KSPR_Explicit_Atlas_Only (Lift > 0)
  5. KSPR_Stage5_Final (Atlas + LLM, Lift > 0)

AND simultaneously computes R3-6:
  Exact RPN class-agnostic Proposal Recall (AR@100, AR@300, AR@1000 at IoU=0.5)
  separately for 204 Base classes and 52 Novel classes!
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from tqdm import tqdm

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, DatasetMapper, MetadataCatalog, build_detection_test_loader
from detectron2.data import detection_utils as d2_utils
from detectron2.data import transforms as T
from detectron2.data.datasets import load_coco_json


class SafeTestMapper:
    """Test-time mapper tolerant to stale width/height fields in UECFOOD256 JSON."""

    def __init__(self, cfg):
        self.aug = T.ResizeShortestEdge(
            [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST],
            cfg.INPUT.MAX_SIZE_TEST,
        )
        self.img_format = cfg.INPUT.FORMAT

    def __call__(self, dataset_dict):
        dd = dict(dataset_dict)
        image = d2_utils.read_image(dd["file_name"], format=self.img_format)
        dd["height"], dd["width"] = image.shape[0], image.shape[1]
        aug_input = T.AugInput(image)
        self.aug(aug_input)
        dd["image"] = torch.as_tensor(np.ascontiguousarray(aug_input.image.transpose(2, 0, 1)))
        dd.pop("annotations", None)
        return dd
from detectron2.modeling import build_model
from detectron2.structures import Boxes, pairwise_iou
from ovd.config import add_ovd_config
from kspr_offline.eval_ovcoco_detector import OVCOCOEvaluator, to_zs_weight_tensor


def register_uecfood_val(uec_root: Path) -> str:
    ds_name = "uecfood256_real_val_256"
    va_json = str(uec_root / "annotations" / "instances_val2017.json")
    img_root = str(uec_root / "val2017")
    if ds_name not in DatasetCatalog.list():
        DatasetCatalog.register(ds_name, lambda: load_coco_json(va_json, img_root, ds_name))
        va = json.loads(Path(va_json).read_text())
        cats = sorted(va["categories"], key=lambda x: x["id"])
        MetadataCatalog.get(ds_name).set(
            json_file=va_json,
            image_root=img_root,
            evaluator_type="coco",
            thing_classes=[c["name"] for c in cats],
            thing_dataset_id_to_contiguous_id={c["id"]: i for i, c in enumerate(cats)},
        )
    return ds_name


def main():
    uec_root = Path("/22liushoulong/datasets/uecfood256")
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/uecfood_kspr_probe")
    atlas_dir = probe_dir / "atlas_results"
    out_dir = probe_dir / "det_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = "/22liushoulong/projects3-food-baselines2/N_CLIFF_UEC/output/cliff/stage1/model_0024999.pth"

    meta = json.loads((probe_dir / "meta.json").read_text())
    cats = meta["categories"]
    names_256 = [c["name"] for c in cats]
    b_idx, n_idx = set(meta["base_indices"]), set(meta["novel_indices"])
    seen_names = {names_256[i] for i in b_idx}
    unseen_names = {names_256[i] for i in n_idx}
    novel_mask = np.array([i in n_idx for i in range(256)], dtype=bool)
    id_to_contig = {c["id"]: i for i, c in enumerate(cats)}

    # Load GT boxes per image_id for R3-6 RPN Recall analysis
    va_json = json.loads((uec_root / "annotations" / "instances_val2017.json").read_text())
    gt_by_img = {}
    for ann in va_json["annotations"]:
        im_id = ann["image_id"]
        x, y, w, h = ann["bbox"]
        c_idx = id_to_contig[ann["category_id"]]
        gt_by_img.setdefault(im_id, []).append(([x, y, x + w, y + h], c_idx in n_idx))

    ds_name = register_uecfood_val(uec_root)
    cfg = get_cfg()
    add_ovd_config(cfg)
    cfg.merge_from_file("/22liushoulong/first_paper/KSPR_Det/configs/coco/Base-OVD-RCNN-C4.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 256
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.02
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = str(atlas_dir / "uec256_photo_baseline.npy")
    cfg.MODEL.ROI_BOX_HEAD.IGNORE_ZERO_CATS = False
    cfg.MODEL.ROI_BOX_HEAD.USE_FED_LOSS = False
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = ""
    cfg.DATASETS.TEST = (ds_name,)
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.DEVICE = "cuda"

    device = "cuda"
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")["model"]
    model.load_state_dict(ckpt, strict=False)
    model.eval().to(device)

    w_orig = ckpt["roi_heads.box_predictor.cls_score.zs_weight"][:, :256].t().numpy().astype(np.float32)
    w_orig /= np.linalg.norm(w_orig, axis=1, keepdims=True)

    def novel_swap(p_path: Path) -> np.ndarray:
        w = w_orig.copy()
        nw = np.load(p_path).astype(np.float32)
        w[novel_mask] = nw[novel_mask]
        return w

    heads = {
        "0_Orig_Ckpt_Baseline": to_zs_weight_tensor(w_orig, device),
        "1_R7_Shuffled_Atlas": to_zs_weight_tensor(novel_swap(atlas_dir / "uec256_r7_shuffled_atlas.npy"), device),
        "2_R7_1_Simple_Base_Retrieval": to_zs_weight_tensor(novel_swap(atlas_dir / "uec256_r7_1_simple_retrieval.npy"), device),
        "3_Direct_LLM_Pure": to_zs_weight_tensor(novel_swap(atlas_dir / "uec256_direct_llm.npy"), device),
        "4_KSPR_Explicit_Atlas_Only": to_zs_weight_tensor(novel_swap(atlas_dir / "uec256_kspr_explicit_atlas.npy"), device),
        "5_KSPR_Stage5_Final": to_zs_weight_tensor(novel_swap(atlas_dir / "uec256_kspr_stage5_final.npy"), device),
    }

    evaluators = {}
    for k in heads:
        ev = OVCOCOEvaluator(ds_name, str(out_dir / k), seen_names, unseen_names)
        ev.reset()
        evaluators[k] = ev

    # R3-6 RPN Recall counters (IoU >= 0.50 and IoU >= 0.75)
    rpn_stats = {
        "base": {"total": 0, "rec50_100": 0, "rec50_300": 0, "rec50_all": 0, "rec75_300": 0},
        "novel": {"total": 0, "rec50_100": 0, "rec50_300": 0, "rec50_all": 0, "rec75_300": 0},
    }

    loader = build_detection_test_loader(cfg, ds_name, mapper=SafeTestMapper(cfg))
    norm_temp = float(model.roi_heads.box_predictor.cls_score.norm_temperature)
    t0 = time.time()

    with torch.no_grad():
        for batch in tqdm(loader, desc="UECFOOD256 Detector Eval (5742 imgs)"):
            images = model.preprocess_image(batch)
            with autocast():
                features = model.backbone(images.tensor)
            features_f = {k: v.float() for k, v in features.items()}
            proposals, _ = model.proposal_generator(images, features_f, None)

            # R3-6: Compute RPN Proposal Recall on original image scale!
            im_id = batch[0]["image_id"]
            if im_id in gt_by_img:
                oh, ow = batch[0]["height"], batch[0]["width"]
                nh, nw = images.image_sizes[0]
                sx, sy = ow / float(nw), oh / float(nh)
                p_boxes = proposals[0].proposal_boxes.tensor.clone()
                p_boxes[:, 0::2] *= sx
                p_boxes[:, 1::2] *= sy
                gt_list = gt_by_img[im_id]
                gt_t = torch.tensor([g[0] for g in gt_list], device=device, dtype=torch.float32)
                ious = pairwise_iou(Boxes(gt_t), Boxes(p_boxes))  # (G, P)
                max_100 = ious[:, :100].max(dim=1).values if ious.shape[1] > 0 else torch.zeros(len(gt_list), device=device)
                max_300 = ious[:, :300].max(dim=1).values if ious.shape[1] > 0 else torch.zeros(len(gt_list), device=device)
                max_all = ious.max(dim=1).values if ious.shape[1] > 0 else torch.zeros(len(gt_list), device=device)
                for gi, (_, is_nov) in enumerate(gt_list):
                    grp = "novel" if is_nov else "base"
                    rpn_stats[grp]["total"] += 1
                    if max_100[gi] >= 0.5: rpn_stats[grp]["rec50_100"] += 1
                    if max_300[gi] >= 0.5: rpn_stats[grp]["rec50_300"] += 1
                    if max_all[gi] >= 0.5: rpn_stats[grp]["rec50_all"] += 1
                    if max_300[gi] >= 0.75: rpn_stats[grp]["rec75_300"] += 1

            # Low-VRAM chunked Res5 pooling
            in_feats = [features_f[f] for f in model.roi_heads.in_features]
            pb = proposals[0].proposal_boxes.tensor
            pooled_chunks = []
            for s in range(0, len(pb), 256):
                sub_box = [Boxes(pb[s : s + 256])]
                with autocast():
                    bf = model.roi_heads._shared_roi_transform(in_feats, sub_box)
                    pooled_chunks.append(bf.mean(dim=[2, 3]).float())
            pooled = torch.cat(pooled_chunks, dim=0)

            deltas = model.roi_heads.box_predictor.bbox_pred(pooled)
            x_scaled = norm_temp * F.normalize(model.roi_heads.box_predictor.cls_score.linear(pooled), p=2, dim=1)
            for k, zw in heads.items():
                scores = torch.mm(x_scaled, zw)
                pred_inst, _ = model.roi_heads.box_predictor.inference((scores, deltas), proposals)
                evaluators[k].process(batch, model._postprocess(pred_inst, batch, images.image_sizes))

    print(f"\nInference finished in {time.time()-t0:.1f}s. Running official pycocotools COCOeval...")
    res_all = {}
    for k in heads:
        evaluators[k].evaluate()
        res_all[k] = evaluators[k].ovcoco_summary

    # Summarize R3-6 RPN Recall
    rpn_summary = {}
    for grp in ["base", "novel"]:
        st = rpn_stats[grp]
        tot = max(1, st["total"])
        rpn_summary[grp] = {
            "total_gt": st["total"],
            "AR50_at_100": 100.0 * st["rec50_100"] / tot,
            "AR50_at_300": 100.0 * st["rec50_300"] / tot,
            "AR50_at_1000": 100.0 * st["rec50_all"] / tot,
            "AR75_at_300": 100.0 * st["rec75_300"] / tot,
        }

    print("\n" + "=" * 96)
    print("OFFICIAL 5,742-IMAGE UECFOOD256 DETECTOR EVAL: KSPR vs R7-1 vs DIRECT-LLM vs SHUFFLED")
    print("=" * 96)
    print(f"{'Method':34s} | {'AP50_Novel':>10s} | {'AP50_Base':>9s} | {'AP50_All':>8s} | {'AP_Novel':>8s} | {'d(Novel)':>8s}")
    print("-" * 96)
    b0 = res_all["0_Orig_Ckpt_Baseline"]["AP50_novel"]
    for k in heads:
        s = res_all[k]
        print(f"{k:34s} | {s['AP50_novel']:10.2f} | {s['AP50_base']:9.2f} | {s['AP50_all65']:8.2f} | {s['AP_novel']:8.2f} | {s['AP50_novel']-b0:+8.2f}")

    print("\n" + "=" * 96)
    print("R3-6: CLASS-AGNOSTIC RPN PROPOSAL RECALL ON UECFOOD256 (Localization vs Classification Failure)")
    print("=" * 96)
    for grp, s in rpn_summary.items():
        print(f"  {grp:6s} (GT={s['total_gt']:4d}) | AR50@100={s['AR50_at_100']:5.2f}% | AR50@300={s['AR50_at_300']:5.2f}% | AR50@1000={s['AR50_at_1000']:5.2f}% | AR75@300={s['AR75_at_300']:5.2f}%")

    final_out = {"detector_results": res_all, "r3_6_rpn_recall": rpn_summary}
    (out_dir / "uecfood_det_and_r3_6_results.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_dir / 'uecfood_det_and_r3_6_results.json'}")


if __name__ == "__main__":
    main()
