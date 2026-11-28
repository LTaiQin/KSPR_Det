#!/usr/bin/env python3
"""
Detailed R3-6 Evaluation:
  1. Full class-agnostic RPN Proposal Recall spectrum on BOTH ZSFooD (10,084 val imgs)
     and UECFOOD256 (5,742 val imgs):
       - AR50 @ {10, 20, 50, 100, 300}
       - AR75 @ {10, 20, 100, 300}
       - COCO AR@[0.50:0.95] @ {10, 20, 100, 300} (mean over 10 IoU thresholds 0.50..0.95)
     Reported separately for Base (Seen), Novel (Unseen), and All GT boxes.
  2. Stage-1 (RPN localization) vs. Stage-2 (Open-Vocabulary classification) failure
     decomposition on ZSFooD unseen GT boxes using the canonical Class-Name vs. KSPR
     prediction JSONs.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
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


IOU_THRESHOLDS_COCO = [0.50 + 0.05 * i for i in range(10)]  # 0.50 .. 0.95
BUDGETS = [10, 20, 50, 100, 300]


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


def register_dataset(ds_name: str, va_json: str, img_root: str):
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


def init_stats():
    d = {}
    for grp in ["base", "novel", "all"]:
        d[grp] = {
            "total": 0,
            "ar50": {k: 0 for k in BUDGETS},
            "ar75": {k: 0 for k in BUDGETS},
            "ar_coco": {k: 0.0 for k in BUDGETS},
        }
    return d


def finalize_stats(st):
    out = {}
    for grp in ["base", "novel", "all"]:
        tot = max(1, st[grp]["total"])
        out[grp] = {
            "total_gt": st[grp]["total"],
            "AR50": {f"@{k}": round(100.0 * st[grp]["ar50"][k] / tot, 2) for k in BUDGETS},
            "AR75": {f"@{k}": round(100.0 * st[grp]["ar75"][k] / tot, 2) for k in BUDGETS},
            "AR_50_95": {f"@{k}": round(100.0 * st[grp]["ar_coco"][k] / tot, 2) for k in BUDGETS},
        }
    return out


def eval_rpn_for_dataset(
    name: str,
    ds_name: str,
    va_json_path: str,
    img_root: str,
    ckpt_path: str,
    num_classes: int,
    zs_weight_path: str,
    weight_transfer: bool,
    gt_by_img: dict,
    device: str = "cuda",
):
    register_dataset(ds_name, va_json_path, img_root)
    cfg = get_cfg()
    add_ovd_config(cfg)
    cfg.merge_from_file("/22liushoulong/first_paper/KSPR_Det/configs/coco/Base-OVD-RCNN-C4.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 300
    cfg.MODEL.ROI_BOX_HEAD.WEIGHT_TRANSFER = weight_transfer
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = zs_weight_path
    cfg.MODEL.ROI_BOX_HEAD.IGNORE_ZERO_CATS = False
    cfg.MODEL.ROI_BOX_HEAD.USE_FED_LOSS = False
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = ""
    cfg.DATASETS.TEST = (ds_name,)
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.MODEL.DEVICE = device

    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")["model"]
    model.load_state_dict(ckpt, strict=False)
    model.eval().to(device)

    loader = build_detection_test_loader(cfg, ds_name, mapper=SafeTestMapper(cfg))
    stats = init_stats()
    iou_ts = torch.tensor(IOU_THRESHOLDS_COCO, device=device, dtype=torch.float32)  # [10]

    # Also store per-GT max IoU@300 for ZSFooD stage-1 vs stage-2 decomposition
    max_iou300_by_img = {}
    t0 = time.time()

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{name} RPN Eval"):
            images = model.preprocess_image(batch)
            with autocast():
                features = model.backbone(images.tensor)
            features_f = {k: v.float() for k, v in features.items()}
            proposals, _ = model.proposal_generator(images, features_f, None)

            im_id = batch[0]["image_id"]
            if im_id not in gt_by_img:
                continue
            oh, ow = batch[0]["height"], batch[0]["width"]
            nh, nw = images.image_sizes[0]
            sx, sy = ow / float(nw), oh / float(nh)
            p_boxes = proposals[0].proposal_boxes.tensor.clone()
            p_boxes[:, 0::2] *= sx
            p_boxes[:, 1::2] *= sy

            gt_list = gt_by_img[im_id]
            gt_t = torch.tensor([g[0] for g in gt_list], device=device, dtype=torch.float32)
            ious = pairwise_iou(Boxes(gt_t), Boxes(p_boxes))  # [N_gt, N_prop]
            n_prop = ious.shape[1]

            max_per_k = {}
            for k in BUDGETS:
                if n_prop > 0:
                    max_per_k[k] = ious[:, :k].max(dim=1).values
                else:
                    max_per_k[k] = torch.zeros(len(gt_list), device=device)

            max_iou300_by_img[im_id] = max_per_k[300].cpu().numpy().tolist()

            for gi, (_, is_nov, _) in enumerate(gt_list):
                groups = ["all", "novel" if is_nov else "base"]
                for grp in groups:
                    stats[grp]["total"] += 1
                for k in BUDGETS:
                    v = float(max_per_k[k][gi].item())
                    rec_coco = float((max_per_k[k][gi] >= iou_ts).float().mean().item())
                    for grp in groups:
                        if v >= 0.50:
                            stats[grp]["ar50"][k] += 1
                        if v >= 0.75:
                            stats[grp]["ar75"][k] += 1
                        stats[grp]["ar_coco"][k] += rec_coco

    print(f"[{name}] Done in {time.time() - t0:.1f}s")
    return finalize_stats(stats), max_iou300_by_img


def eval_zsfood_failure_decomposition(gt_by_img, max_iou300_by_img, det_json_path, label_name):
    """
    Decompose Novel GT detection outcomes into:
      1. Stage-1 RPN Miss (max RPN IoU@300 < 0.50)
      2. Stage-1 Localized (RPN IoU@300 >= 0.50) -> Stage-2 Detection & Classification:
         - Top-1 overlapping prediction (IoU >= 0.50, score >= 0.05) matches GT class (Correct)
         - Top-1 overlapping prediction predicts a Base class (Confused w/ Base)
         - Top-1 overlapping prediction predicts another Novel class (Confused w/ Novel)
         - No prediction above score threshold >= 0.05 overlaps GT (Suppressed/Low-Score in Stage-2)
    """
    print(f"Loading canonical detections for {label_name}: {det_json_path}")
    dets = json.loads(Path(det_json_path).read_text())
    det_by_img = defaultdict(list)
    for d in dets:
        if d["score"] >= 0.05:
            x, y, w, h = d["bbox"]
            det_by_img[d["image_id"]].append(([x, y, x + w, y + h], d["category_id"], d["score"]))

    # Determine novel category ids from gt_by_img
    novel_cat_ids = set()
    for glist in gt_by_img.values():
        for _, is_nov, cid in glist:
            if is_nov:
                novel_cat_ids.add(cid)

    counts = {
        "total_novel_gt": 0,
        "rpn_miss_iou50": 0,
        "stage2_correct_top1": 0,
        "stage2_confused_base": 0,
        "stage2_confused_other_novel": 0,
        "stage2_suppressed_low_score": 0,
    }

    for im_id, glist in gt_by_img.items():
        rpn_ious = max_iou300_by_img.get(im_id, [])
        preds = det_by_img.get(im_id, [])
        if preds:
            p_boxes = np.array([p[0] for p in preds], dtype=np.float32)
            p_cids = np.array([p[1] for p in preds], dtype=np.int64)
            p_scores = np.array([p[2] for p in preds], dtype=np.float32)
        else:
            p_boxes = None

        for gi, (gbox, is_nov, gcid) in enumerate(glist):
            if not is_nov:
                continue
            counts["total_novel_gt"] += 1
            if gi >= len(rpn_ious) or rpn_ious[gi] < 0.50:
                counts["rpn_miss_iou50"] += 1
                continue

            if p_boxes is None:
                counts["stage2_suppressed_low_score"] += 1
                continue

            # Compute IoU with all predictions >= 0.05
            x1 = np.maximum(gbox[0], p_boxes[:, 0])
            y1 = np.maximum(gbox[1], p_boxes[:, 1])
            x2 = np.minimum(gbox[2], p_boxes[:, 2])
            y2 = np.minimum(gbox[3], p_boxes[:, 3])
            inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
            ga = (gbox[2] - gbox[0]) * (gbox[3] - gbox[1])
            pa = (p_boxes[:, 2] - p_boxes[:, 0]) * (p_boxes[:, 3] - p_boxes[:, 1])
            iou = inter / np.maximum(1e-6, ga + pa - inter)

            ov = np.where(iou >= 0.50)[0]
            if len(ov) == 0:
                counts["stage2_suppressed_low_score"] += 1
                continue

            best_idx = ov[np.argmax(p_scores[ov])]
            pred_cid = int(p_cids[best_idx])
            if pred_cid == gcid:
                counts["stage2_correct_top1"] += 1
            elif pred_cid in novel_cat_ids:
                counts["stage2_confused_other_novel"] += 1
            else:
                counts["stage2_confused_base"] += 1

    tot = max(1, counts["total_novel_gt"])
    pct = {k: round(100.0 * v / tot, 2) for k, v in counts.items() if k != "total_novel_gt"}
    return {"counts": counts, "percent": pct}


def main():
    out_path = Path("/22liushoulong/first_paper/docs/revision/r3_6_rpn_detailed_results.json")

    # 1. ZSFooD
    zs_root = Path("/22liushoulong/datasets/ZSFooD2")
    tr_zs = json.loads((zs_root / "annotations" / "instances_train2017_base.json").read_text())
    va_zs = json.loads((zs_root / "annotations" / "instances_val2017_all.json").read_text())
    seen_zs = {a["category_id"] for a in tr_zs["annotations"]}
    gt_zs = {}
    for ann in va_zs["annotations"]:
        x, y, w, h = ann["bbox"]
        cid = ann["category_id"]
        gt_zs.setdefault(ann["image_id"], []).append(([x, y, x + w, y + h], cid not in seen_zs, cid))

    zs_rpn, zs_max_iou300 = eval_rpn_for_dataset(
        name="ZSFooD",
        ds_name="zsfood_r3_6_detailed",
        va_json_path=str(zs_root / "annotations" / "instances_val2017_all.json"),
        img_root=str(zs_root / "val2017"),
        ckpt_path="/22liushoulong/projects3-food-baselines2/ovfooD/output/coco_ovd_RKD_PIS_WT/model_final.pth",
        num_classes=228,
        zs_weight_path="/22liushoulong/projects3-food-baselines2/ovfoodD_simple/datasets/zeroshot_weights/coco_clip_a+photo+cname_o.npy",
        weight_transfer=True,
        gt_by_img=gt_zs,
    )

    # 2. UECFOOD256
    uec_root = Path("/22liushoulong/datasets/uecfood256")
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/uecfood_kspr_probe")
    meta_uec = json.loads((probe_dir / "meta.json").read_text())
    cats_uec = meta_uec["categories"]
    n_idx_uec = set(meta_uec["novel_indices"])
    id_to_contig = {c["id"]: i for i, c in enumerate(cats_uec)}
    va_uec = json.loads((uec_root / "annotations" / "instances_val2017.json").read_text())
    gt_uec = {}
    for ann in va_uec["annotations"]:
        x, y, w, h = ann["bbox"]
        cid = ann["category_id"]
        gt_uec.setdefault(ann["image_id"], []).append(([x, y, x + w, y + h], id_to_contig[cid] in n_idx_uec, cid))

    uec_rpn, _ = eval_rpn_for_dataset(
        name="UECFOOD256",
        ds_name="uecfood256_r3_6_detailed",
        va_json_path=str(uec_root / "annotations" / "instances_val2017.json"),
        img_root=str(uec_root / "val2017"),
        ckpt_path="/22liushoulong/projects3-food-baselines2/N_CLIFF_UEC/output/cliff/stage1/model_0024999.pth",
        num_classes=256,
        zs_weight_path=str(probe_dir / "atlas_results" / "uec256_photo_baseline.npy"),
        weight_transfer=False,
        gt_by_img=gt_uec,
    )

    # 3. Canonical ZSFooD Stage-1 vs Stage-2 Failure Decomposition (Class-Name vs KSPR)
    # Note: canonical detection JSONs use instances_val2017.json (same image_ids & 44/51 unseen categories)
    va_zs_std = json.loads((zs_root / "annotations" / "instances_val2017.json").read_text())
    gt_zs_std = {}
    for ann in va_zs_std["annotations"]:
        x, y, w, h = ann["bbox"]
        cid = ann["category_id"]
        gt_zs_std.setdefault(ann["image_id"], []).append(([x, y, x + w, y + h], cid not in seen_zs, cid))

    # Build matching max_iou300 aligned with gt_zs_std (instances_val2017_all.json & instances_val2017.json have identical annotations or check)
    decomp_origin = eval_zsfood_failure_decomposition(
        gt_zs,
        zs_max_iou300,
        "/22liushoulong/first-paper-codes/ovfoodD_simple_origin_prompt_cfcr/output/coco_ovd_PIS_origin_cfcr/inference_coco_generalized_zeroshot_val/coco_instances_results.json",
        "Class-Name (origin_prompt_cfcr)",
    )
    decomp_kspr = eval_zsfood_failure_decomposition(
        gt_zs,
        zs_max_iou300,
        "/22liushoulong/first-paper-codes/ovfoodD_simple_VLM_nameprompt_cfcr/output/coco_ovd_PIS_vlm_name_prompt_cfcr/inference_coco_generalized_zeroshot_val/coco_instances_results.json",
        "KSPR (vlm_name_prompt_cfcr)",
    )

    res = {
        "ZSFooD_RPN": zs_rpn,
        "UECFOOD256_RPN": uec_rpn,
        "ZSFooD_Failure_Decomposition_Novel": {
            "Class_Name": decomp_origin,
            "KSPR_Ours": decomp_kspr,
        },
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("R3-6 DETAILED CLASS-AGNOSTIC RPN PROPOSAL RECALL")
    print("=" * 96)
    for ds_label, rpn in [("ZSFooD", zs_rpn), ("UECFOOD256", uec_rpn)]:
        print(f"\n--- {ds_label} ---")
        for grp in ["base", "novel", "all"]:
            g = rpn[grp]
            print(
                f"  {grp:5s} (GT={g['total_gt']:5d}) | "
                f"AR50@10={g['AR50']['@10']:5.2f}  @20={g['AR50']['@20']:5.2f}  @50={g['AR50']['@50']:5.2f}  "
                f"@100={g['AR50']['@100']:5.2f}  @300={g['AR50']['@300']:5.2f} | "
                f"AR75@10={g['AR75']['@10']:5.2f}  @100={g['AR75']['@100']:5.2f}  @300={g['AR75']['@300']:5.2f} | "
                f"AR[.5:.95]@10={g['AR_50_95']['@10']:5.2f}  @100={g['AR_50_95']['@100']:5.2f}  @300={g['AR_50_95']['@300']:5.2f}"
            )

    print("\n" + "=" * 96)
    print("ZSFooD NOVEL GT STAGE-1 (RPN) vs. STAGE-2 (CLASSIFICATION) FAILURE DECOMPOSITION")
    print("=" * 96)
    for k, d in res["ZSFooD_Failure_Decomposition_Novel"].items():
        print(f"  {k:12s} (Total Novel GT={d['counts']['total_novel_gt']}): {d['percent']}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
