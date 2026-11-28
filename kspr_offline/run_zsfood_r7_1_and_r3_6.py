#!/usr/bin/env python3
"""
Canonical Paper-Grade ZSFooD Evaluation on Final Converged Detector:
  Checkpoint: /22liushoulong/projects3-food-baselines2/ovfooD/output/coco_ovd_RKD_PIS_WT/model_final.pth
  (Exact paper detector: Seen AP50 = 92.14, Unseen AP50 = 21.25, 228 classes: 177 Base / 51 Novel)

Evaluates in ONE single forward pass across all 10,084 val2017 images (46,988 GT boxes):
  0. Orig_Photo_Baseline       : bare class-name prototype (coco_clip_a+photo+cname_o.npy)
  1. R7_Shuffled_Base_Transfer : counterfactual mismatched Base->Novel retrieval
  2. R7_1_Simple_Base_Retrieval: Reviewer 7 #1 simpler baseline — uses novel dish's structured
                                 culinary record to retrieve Top-3 similar Base categories and
                                 directly reuses their crop-grounded descriptions/embeddings
                                 WITHOUT constructing explicit cue->attribute associations!
  3. Paper_KSPR_Explicit_Atlas : exact paper-reconstructed KSPR prototypes from model_final.pth!

AND simultaneously computes R3-6:
  Exact class-agnostic RPN Proposal Recall (AR50@100, AR50@300, AR50@1000, AR75@300)
  separately for 177 Base classes and 51 Novel classes on ZSFooD!
"""

import json
import random
import sys
import time
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from tqdm import tqdm

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2.data import detection_utils as d2_utils
from detectron2.data import transforms as T
from detectron2.data.datasets import load_coco_json
from detectron2.modeling import build_model
from detectron2.structures import Boxes, pairwise_iou
from ovd.config import add_ovd_config
from kspr_offline.eval_ovcoco_detector import OVCOCOEvaluator, to_zs_weight_tensor
from kspr_offline.uecfood_kspr_experiment import infer_food_factors, FOOD_FACTOR_PATTERNS


class SafeTestMapper:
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


def register_zsfood_val(zs_root: Path) -> str:
    ds_name = "zsfood228_real_val_all"
    va_json = str(zs_root / "annotations" / "instances_val2017_all.json")
    img_root = str(zs_root / "val2017")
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
    zs_root = Path("/22liushoulong/datasets/ZSFooD2")
    out_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/zsfood_r7_1_r3_6_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = "/22liushoulong/projects3-food-baselines2/ovfooD/output/coco_ovd_RKD_PIS_WT/model_final.pth"
    orig_o_path = "/22liushoulong/projects3-food-baselines2/ovfoodD_simple/datasets/zeroshot_weights/coco_clip_a+photo+cname_o.npy"

    tr_data = json.loads((zs_root / "annotations" / "instances_train2017_base.json").read_text())
    va_data = json.loads((zs_root / "annotations" / "instances_val2017_all.json").read_text())
    cats = sorted(va_data["categories"], key=lambda x: x["id"])
    names_228 = [c["name"] for c in cats]
    id_to_contig = {c["id"]: i for i, c in enumerate(cats)}
    seen_ids = {a["category_id"] for a in tr_data["annotations"]}

    b_idx = [i for i, c in enumerate(cats) if c["id"] in seen_ids]
    n_idx = [i for i, c in enumerate(cats) if c["id"] not in seen_ids]
    seen_names = {names_228[i] for i in b_idx}
    unseen_names = {names_228[i] for i in n_idx}
    novel_mask = np.array([i in set(n_idx) for i in range(228)], dtype=bool)
    print(f"[ZSFooD2] 228 classes (Base={len(b_idx)}, Novel={len(n_idx)}) | Val imgs={len(va_data['images'])}, anns={len(va_data['annotations'])}")

    # GT boxes for R3-6 RPN Recall
    gt_by_img = {}
    n_idx_set = set(n_idx)
    for ann in va_data["annotations"]:
        im_id = ann["image_id"]
        x, y, w, h = ann["bbox"]
        c_idx = id_to_contig[ann["category_id"]]
        gt_by_img.setdefault(im_id, []).append(([x, y, x + w, y + h], c_idx in n_idx_set))

    # Load exact paper KSPR zs_weight from model_final.pth
    ckpt = torch.load(ckpt_path, map_location="cpu")["model"]
    w_kspr = ckpt["roi_heads.box_predictor.cls_score.zs_weight"][:, :228].t().numpy().astype(np.float32)
    w_kspr /= np.linalg.norm(w_kspr, axis=1, keepdims=True)

    # Load exact bare photo baseline (_o)
    w_photo = np.load(orig_o_path).astype(np.float32)
    if w_photo.shape[0] == 512:
        w_photo = w_photo.T
    w_photo = w_photo[:228]
    w_photo /= np.linalg.norm(w_photo, axis=1, keepdims=True)

    # Build R7-1 Simple Base-Category Retrieval (NO explicit cue->attribute edges!)
    # Uses each novel category's structured culinary record (Jaccard overlap over Stage-1
    # culinary factors + semantic name similarity) to retrieve the Top-3 related Base categories
    # and directly reuses their crop-grounded descriptions/embeddings (without cue->attr Atlas)!
    device = "cuda"
    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    factors = {n: set(infer_food_factors(n)) for n in names_228}

    # Build 2 variants of R7-1 Simple Base Retrieval:
    # (A) Text-level Simple Base Retrieval: retrieve Top-3 Base classes' factor descriptions directly
    # (B) Embedding-level Simple Base Retrieval: fuse novel bare anchor (0.5) + Top-3 Base crop-grounded prototypes (0.5)
    w_r7_1_text = w_kspr.copy()
    w_r7_1_emb = w_kspr.copy()
    w_r7_shuf = w_kspr.copy()
    rng = random.Random(42)

    # Collect per-base generic culinary descriptions (without explicit cue->attr Atlas)
    base_descs = {}
    for bi in b_idx:
        bn = names_228[bi]
        pats = []
        for f in sorted(factors[bn]):
            pats.extend(FOOD_FACTOR_PATTERNS.get(f, [])[:1])
        base_descs[bi] = pats[:2] if pats else ["which is a freshly prepared food dish served on a plate"]

    with torch.no_grad():
        for ni in n_idx:
            n = names_228[ni]
            nf = factors[n]
            scored = []
            for bi in b_idx:
                bf = factors[names_228[bi]]
                jac = len(nf & bf) / max(1, len(nf | bf))
                # Tie-break by bare CLIP name similarity
                sim = float(w_photo[ni] @ w_photo[bi])
                scored.append((jac + 0.1 * sim, bi))
            scored.sort(key=lambda x: x[0], reverse=True)
            top3_b = [bi for _, bi in scored[:3]]

            # (A) Text-level simple base retrieval
            ret_pats = []
            for bi in top3_b:
                for p in base_descs[bi]:
                    if p not in ret_pats:
                        ret_pats.append(p)
            toks = clip.tokenize([f"a photo of {n}, {p}" for p in ret_pats[:4]], truncate=True).to(device)
            v_txt = clip_model.encode_text(toks).float().mean(dim=0).cpu().numpy()
            v_txt /= np.linalg.norm(v_txt)
            w_r7_1_text[ni] = v_txt

            # (B) Direct Base-prototype retrieval (anchor + Top-3 related Base crop-grounded prototypes)
            v_base_mean = w_kspr[top3_b].mean(axis=0)
            v_base_mean /= np.linalg.norm(v_base_mean)
            v_emb = 0.5 * w_photo[ni] + 0.5 * v_base_mean
            w_r7_1_emb[ni] = v_emb / np.linalg.norm(v_emb)

            # Counterfactual shuffled base retrieval
            rand_b = rng.sample(b_idx, 3)
            v_rand = w_kspr[rand_b].mean(axis=0)
            v_rand /= np.linalg.norm(v_rand)
            v_s = 0.5 * w_photo[ni] + 0.5 * v_rand
            w_r7_shuf[ni] = v_s / np.linalg.norm(v_s)

    # Free CLIP model before loading detector
    del clip_model
    torch.cuda.empty_cache()

    w_base_only_swap = w_kspr.copy()
    w_base_only_swap[novel_mask] = w_photo[novel_mask]

    ds_name = register_zsfood_val(zs_root)
    cfg = get_cfg()
    add_ovd_config(cfg)
    cfg.merge_from_file("/22liushoulong/first_paper/KSPR_Det/configs/coco/Base-OVD-RCNN-C4.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 228
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 300
    cfg.MODEL.ROI_BOX_HEAD.WEIGHT_TRANSFER = True
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = orig_o_path
    cfg.MODEL.ROI_BOX_HEAD.IGNORE_ZERO_CATS = False
    cfg.MODEL.ROI_BOX_HEAD.USE_FED_LOSS = False
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = ""
    cfg.DATASETS.TEST = (ds_name,)
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.MODEL.DEVICE = "cuda"

    model = build_model(cfg)
    model.load_state_dict(ckpt, strict=False)
    model.eval().to(device)

    heads = {
        "0_Orig_Photo_Baseline (Bare Name)": to_zs_weight_tensor(w_base_only_swap, device),
        "1_R7_Shuffled_Base_Retrieval": to_zs_weight_tensor(w_r7_shuf, device),
        "2_R7_1_Simple_Base_Retrieval (Text)": to_zs_weight_tensor(w_r7_1_text, device),
        "3_Paper_KSPR_Explicit_Atlas (Final)": to_zs_weight_tensor(w_kspr, device),
    }

    evaluators = {}
    for k in heads:
        ev = OVCOCOEvaluator(ds_name, str(out_dir / k.split()[0]), seen_names, unseen_names)
        ev.reset()
        evaluators[k] = ev

    rpn_stats = {
        "base": {"total": 0, "rec50_100": 0, "rec50_300": 0, "rec50_all": 0, "rec75_300": 0},
        "novel": {"total": 0, "rec50_100": 0, "rec50_300": 0, "rec50_all": 0, "rec75_300": 0},
    }

    loader = build_detection_test_loader(cfg, ds_name, mapper=SafeTestMapper(cfg))
    cls_mod = model.roi_heads.box_predictor.cls_score
    norm_temp = float(cls_mod.norm_temperature)
    with torch.no_grad():
        transfer_weights = cls_mod.fc2(cls_mod.relu(cls_mod.fc1(cls_mod.linear.weight)))
    t0 = time.time()

    with torch.no_grad():
        for batch in tqdm(loader, desc="ZSFooD Final Detector Eval (10084 imgs)"):
            images = model.preprocess_image(batch)
            with autocast():
                features = model.backbone(images.tensor)
            features_f = {k: v.float() for k, v in features.items()}
            proposals, _ = model.proposal_generator(images, features_f, None)

            # R3-6 RPN Proposal Recall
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
                ious = pairwise_iou(Boxes(gt_t), Boxes(p_boxes))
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

            in_feats = [features_f[f] for f in model.roi_heads.in_features]
            with autocast():
                bf = model.roi_heads._shared_roi_transform(in_feats, [x.proposal_boxes for x in proposals])
                pooled = bf.mean(dim=[2, 3]).float()

            deltas = model.roi_heads.box_predictor.bbox_pred(pooled)
            res_x = cls_mod.fc4(cls_mod.relu(cls_mod.fc3(pooled)))
            x_proj = res_x + F.linear(pooled, weight=transfer_weights)
            x_scaled = norm_temp * F.normalize(x_proj, p=2, dim=1)
            for k, zw in heads.items():
                scores = torch.mm(x_scaled, zw)
                if cls_mod.use_bias:
                    scores = scores + cls_mod.cls_bias
                pred_inst, _ = model.roi_heads.box_predictor.inference((scores, deltas), proposals)
                evaluators[k].process(batch, model._postprocess(pred_inst, batch, images.image_sizes))

    print(f"\nInference finished in {time.time()-t0:.1f}s. Running official pycocotools COCOeval...")
    res_all = {}
    for k in heads:
        evaluators[k].evaluate()
        res_all[k] = evaluators[k].ovcoco_summary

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

    print("\n" + "=" * 98)
    print("OFFICIAL 10,084-IMAGE ZSFooD FINAL DETECTOR: PAPER KSPR vs R7-1 SIMPLE RETRIEVAL vs BASELINE")
    print("=" * 98)
    print(f"{'Method':38s} | {'AP50_Novel':>10s} | {'AP50_Base':>9s} | {'AP50_All':>8s} | {'AP_Novel':>8s} | {'d(Novel)':>8s}")
    print("-" * 98)
    b0 = res_all["0_Orig_Photo_Baseline (Bare Name)"]["AP50_novel"]
    for k in heads:
        s = res_all[k]
        print(f"{k:38s} | {s['AP50_novel']:10.2f} | {s['AP50_base']:9.2f} | {s['AP50_all65']:8.2f} | {s['AP_novel']:8.2f} | {s['AP50_novel']-b0:+8.2f}")

    print("\n" + "=" * 98)
    print("R3-6: CLASS-AGNOSTIC RPN PROPOSAL RECALL ON ZSFooD (46,988 GT boxes)")
    print("=" * 98)
    for grp, s in rpn_summary.items():
        print(f"  {grp:6s} (GT={s['total_gt']:5d}) | AR50@100={s['AR50_at_100']:5.2f}% | AR50@300={s['AR50_at_300']:5.2f}% | AR50@1000={s['AR50_at_1000']:5.2f}% | AR75@300={s['AR75_at_300']:5.2f}%")

    final_out = {"detector_results": res_all, "r3_6_rpn_recall": rpn_summary}
    (out_dir / "zsfood_r7_1_and_r3_6_results.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_dir / 'zsfood_r7_1_and_r3_6_results.json'}")


if __name__ == "__main__":
    main()
