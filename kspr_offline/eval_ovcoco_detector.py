#!/usr/bin/env python3
"""Exact 5,000-image OV-COCO (val2017) Object Detection Benchmark in KSPR_Det / Detectron2.

Runs the frozen ResNet-50 C4 RPN + RoI backbone ONCE per image on all 5,000 COCO val2017
images (instances_val2017_all_2_oriorder.json: 48 Base + 17 Novel), and evaluates multiple
zero-shot text classifiers simultaneously with bit-for-bit identical Detectron2
fast_rcnn_inference (sigmoid + NMS + top-100) and official pycocotools COCOEvaluator!

Reports exact OV-COCO:
  - AP50_novel (17 unseen classes)
  - AP50_base  (48 seen classes)
  - AP50_all   (65 generalized classes)
  - Per-category AP50 across all 17 Novel classes
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2.data.datasets.register_coco import register_coco_instances
from detectron2.data.datasets.builtin_meta import _get_builtin_metadata
from detectron2.evaluation import COCOEvaluator
from detectron2.modeling import build_model
from ovd.config import add_ovd_config


def register_real_ovcoco_val(coco_root: Path) -> str:
    ds_name = "ovcoco_real_generalized_val"
    if ds_name in DatasetCatalog.list():
        return ds_name
    ann_json = str(coco_root / "zero-shot" / "instances_val2017_all_2_oriorder.json")
    img_dir = str(coco_root / "val2017")
    meta = _get_builtin_metadata("coco")
    register_coco_instances(ds_name, meta, ann_json, img_dir)
    return ds_name


def extract_ovcoco_metrics(
    coco_eval_res: dict,
    seen_names: set,
    unseen_names: set,
    evaluator: COCOEvaluator,
) -> dict:
    """Compute exact OV-COCO AP50_base (48), AP50_novel (17), AP50_all (65), and per-novel AP50."""
    # Extract AP50 per category directly from evaluator._coco_api / pycocotools eval results
    # Note: COCOEvaluator stores per-category AP (0.5:0.95) in results["bbox"]["AP-<name>"],
    # so we hook _derive_coco_results or compute AP50 from precision tensor!
    bbox_res = coco_eval_res.get("bbox", {})
    return bbox_res


class OVCOCOEvaluator(COCOEvaluator):
    """Official COCOEvaluator extended to compute exact 48-Base / 17-Novel / 65-All AP50."""

    def __init__(self, dataset_name, output_dir, seen_names, unseen_names):
        super().__init__(dataset_name, tasks=("bbox",), distributed=False, output_dir=output_dir)
        self.seen_names = set(seen_names)
        self.unseen_names = set(unseen_names)
        self.ovcoco_summary = {}

    def _derive_coco_results(self, coco_eval, iou_type, class_names=None):
        res = super()._derive_coco_results(coco_eval, iou_type, class_names=class_names)
        if coco_eval is None or class_names is None or iou_type != "bbox":
            return res
        precisions = coco_eval.eval["precision"]  # (T, R, K, A, M)
        ap50_seen, ap50_unseen = [], []
        ap_seen, ap_unseen = [], []
        per_novel_ap50 = {}
        per_base_ap50 = {}
        for idx, name in enumerate(class_names):
            p50 = precisions[0, :, idx, 0, -1]
            p50 = p50[p50 > -1]
            v50 = float(np.mean(p50) * 100.0) if p50.size else float("nan")

            pall = precisions[:, :, idx, 0, -1]
            pall = pall[pall > -1]
            vall = float(np.mean(pall) * 100.0) if pall.size else float("nan")

            if name in self.seen_names:
                ap50_seen.append(v50)
                ap_seen.append(vall)
                per_base_ap50[name] = v50
            elif name in self.unseen_names:
                ap50_unseen.append(v50)
                ap_unseen.append(vall)
                per_novel_ap50[name] = v50

        ap50_all65 = ap50_seen + ap50_unseen
        self.ovcoco_summary = {
            "AP50_novel": float(np.nanmean(ap50_unseen)),
            "AP50_base": float(np.nanmean(ap50_seen)),
            "AP50_all65": float(np.nanmean(ap50_all65)),
            "AP_novel": float(np.nanmean(ap_unseen)),
            "AP_base": float(np.nanmean(ap_seen)),
            "AP_all65": float(np.nanmean(ap_seen + ap_unseen)),
            "coco_AP": float(res.get("AP", float("nan"))),
            "coco_AP50": float(res.get("AP50", float("nan"))),
            "n_seen_eval": len(ap50_seen),
            "n_unseen_eval": len(ap50_unseen),
            "per_novel_ap50": per_novel_ap50,
        }
        return res


def to_zs_weight_tensor(npy_80x512: np.ndarray, device: str) -> torch.Tensor:
    w = torch.tensor(npy_80x512, dtype=torch.float32, device=device).t().contiguous()  # (512, 80)
    w = F.normalize(w, p=2, dim=0)
    bg = torch.zeros((512, 1), dtype=torch.float32, device=device)
    return torch.cat([w, bg], dim=1)  # (512, 81)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt-path",
        default="/22liushoulong/projects-zsfood-baselines/Detic-zsfood/Detic/models/Detic_OVCOCO_CLIP_R50_1x_max-size_caption.pth",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/22liushoulong/first_paper/KSPR_Det/output/ovcoco_det_eval"),
    )
    args = ap.parse_args()

    coco_root = Path("/22liushoulong/datasets/coco_real")
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.ckpt_path

    seen_names = set(json.loads((coco_root / "zero-shot" / "mscoco_seen_classes.json").read_text())) - {"background"}
    unseen_names = set(json.loads((coco_root / "zero-shot" / "mscoco_unseen_classes.json").read_text()))
    assert len(seen_names) == 48 and len(unseen_names) == 17

    ori_cats = sorted(
        json.loads((coco_root / "zero-shot" / "instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    names_80 = [c["name"] for c in ori_cats]
    novel_mask_80 = np.array([n in unseen_names for n in names_80], dtype=bool)
    assert novel_mask_80.sum() == 17

    ds_name = register_real_ovcoco_val(coco_root)

    cfg = get_cfg()
    add_ovd_config(cfg)
    cfg.merge_from_file("/22liushoulong/first_paper/KSPR_Det/configs/coco/Base-OVD-RCNN-C4.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 80
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.02
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = str(probe_dir / "coco80_photo_baseline.npy")
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = str(coco_root / "zero-shot" / "instances_train2017_seen_2_oriorder_cat_info.json")
    cfg.DATASETS.TEST = (ds_name,)
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.MODEL.DEVICE = "cuda"

    device = "cuda"
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")["model"]
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    print(f"[Model] Loaded {Path(ckpt_path).name} (missing={len(missing)}, unexpected={len(unexpected)})")
    model.eval()
    model.to(device)

    # Extract original checkpoint zs_weight (512, 81) -> (80, 512) numpy
    w_orig_80 = ckpt["roi_heads.box_predictor.cls_score.zs_weight"][:, :80].t().numpy().astype(np.float32)
    w_orig_80 /= np.linalg.norm(w_orig_80, axis=1, keepdims=True).clip(min=1e-12)
    w_photo_80 = np.load(probe_dir / "coco80_photo_baseline.npy").astype(np.float32)
    w_v3_80 = np.load(probe_dir / "coco80_v3_equal_3ch.npy").astype(np.float32)
    w_v6_80 = np.load(probe_dir / "coco80_v6_static.npy").astype(np.float32)

    # Novel-only swap variants (keep trained Base prototypes exact, swap ONLY 17 unseen rows!)
    w_nov_photo = w_orig_80.copy(); w_nov_photo[novel_mask_80] = w_photo_80[novel_mask_80]
    w_nov_v3 = w_orig_80.copy(); w_nov_v3[novel_mask_80] = w_v3_80[novel_mask_80]
    w_nov_v6 = w_orig_80.copy(); w_nov_v6[novel_mask_80] = w_v6_80[novel_mask_80]

    # Blend variants (preserves exact trained checkpoint alignment while injecting V6 visual descriptions!)
    w_blend_v6_all = w_orig_80 + w_v6_80
    w_blend_v6_all /= np.linalg.norm(w_blend_v6_all, axis=1, keepdims=True)
    w_blend_v6_nov = w_orig_80.copy()
    w_blend_v6_nov[novel_mask_80] = w_blend_v6_all[novel_mask_80]

    # Load CFCR V3 multi-aspect tensor (80, 13, 512) for dynamic region-to-aspect attention inside detector!
    with open(probe_dir / "coco80_v3_cfcr_aspects.pkl", "rb") as f:
        v3_cfcr_tensor = torch.tensor(pickle.load(f)["aspect_tensor_oriorder"], dtype=torch.float32, device=device)  # (80, 13, 512)
        v3_cfcr_tensor = F.normalize(v3_cfcr_tensor, p=2, dim=-1)

    static_heads: Dict[str, torch.Tensor] = {
        "1_orig_detic (a {c})": to_zs_weight_tensor(w_orig_80, device),
        "2_photo_all80 (a photo of a {c})": to_zs_weight_tensor(w_photo_80, device),
        "3_v3_all80": to_zs_weight_tensor(w_v3_80, device),
        "4_v6b_all80": to_zs_weight_tensor(w_v6_80, device),
        "5_photo_novel17_swap": to_zs_weight_tensor(w_nov_photo, device),
        "6_v3_novel17_swap": to_zs_weight_tensor(w_nov_v3, device),
        "7_v6b_novel17_swap": to_zs_weight_tensor(w_nov_v6, device),
        "8_v6b_blend50_novel17": to_zs_weight_tensor(w_blend_v6_nov, device),
        "9_v6b_blend50_all80": to_zs_weight_tensor(w_blend_v6_all, device),
    }
    dynamic_names = ["10_v3_cfcr_dynamic_all80", "11_v3_cfcr_dynamic_novel17"]
    all_method_names = list(static_heads.keys()) + dynamic_names

    evaluators: Dict[str, OVCOCOEvaluator] = {}
    for mname in all_method_names:
        safe = mname.split()[0].replace("/", "_")
        ev = OVCOCOEvaluator(ds_name, str(out_dir / safe), seen_names, unseen_names)
        ev.reset()
        evaluators[mname] = ev

    loader = build_detection_test_loader(cfg, ds_name)
    norm_temp = float(model.roi_heads.box_predictor.cls_score.norm_temperature)
    print(f"[Eval] Running single-pass exact Detectron2 inference on {len(loader)} val2017 images (norm_temp={norm_temp})...")

    t0 = time.time()
    novel_mask_t = torch.tensor(novel_mask_80, dtype=torch.bool, device=device)

    with torch.no_grad():
        for batched_inputs in tqdm(loader, desc="OV-COCO val2017 (5000 imgs)"):
            images = model.preprocess_image(batched_inputs)
            features = model.backbone(images.tensor)
            proposals, _ = model.proposal_generator(images, features, None)

            proposal_boxes = [x.proposal_boxes for x in proposals]
            box_features = model.roi_heads._shared_roi_transform(
                [features[f] for f in model.roi_heads.in_features], proposal_boxes
            )
            pooled = box_features.mean(dim=[2, 3])
            proposal_deltas = model.roi_heads.box_predictor.bbox_pred(pooled)
            x_lin = model.roi_heads.box_predictor.cls_score.linear(pooled)
            x_norm = F.normalize(x_lin, p=2, dim=1)  # (N_prop, 512)
            x_scaled = norm_temp * x_norm

            # 1. Static heads
            orig_scores = None
            for mname, zs_w in static_heads.items():
                scores = torch.mm(x_scaled, zs_w)
                if mname == "1_orig_detic (a {c})":
                    orig_scores = scores
                pred_instances, _ = model.roi_heads.box_predictor.inference((scores, proposal_deltas), proposals)
                outputs = model._postprocess(pred_instances, batched_inputs, images.image_sizes)
                evaluators[mname].process(batched_inputs, outputs)

            # 2. Dynamic CFCR multi-aspect softmax attention head (tau=10.0)
            sim = torch.einsum("nd,cmd->ncm", x_norm, v3_cfcr_tensor)  # (N_prop, 80, 13)
            attn_w = F.softmax(10.0 * sim, dim=2)
            dyn_cos = (attn_w * sim).sum(dim=2)  # (N_prop, 80)
            bg_col = torch.zeros((dyn_cos.shape[0], 1), dtype=dyn_cos.dtype, device=device)
            dyn_scores_all = norm_temp * torch.cat([dyn_cos, bg_col], dim=1)

            pred_dyn_all, _ = model.roi_heads.box_predictor.inference((dyn_scores_all, proposal_deltas), proposals)
            evaluators["10_v3_cfcr_dynamic_all80"].process(
                batched_inputs, model._postprocess(pred_dyn_all, batched_inputs, images.image_sizes)
            )

            dyn_scores_nov = orig_scores.clone()
            dyn_scores_nov[:, :80][:, novel_mask_t] = dyn_scores_all[:, :80][:, novel_mask_t]
            pred_dyn_nov, _ = model.roi_heads.box_predictor.inference((dyn_scores_nov, proposal_deltas), proposals)
            evaluators["11_v3_cfcr_dynamic_novel17"].process(
                batched_inputs, model._postprocess(pred_dyn_nov, batched_inputs, images.image_sizes)
            )

    elapsed = time.time() - t0
    print(f"\n[Done] Inference finished in {elapsed:.1f}s. Running official pycocotools COCOeval...")

    all_summaries = {}
    for mname in all_method_names:
        evaluators[mname].evaluate()
        all_summaries[mname] = evaluators[mname].ovcoco_summary

    print("\n" + "=" * 98)
    print("OFFICIAL 5,000-IMAGE OV-COCO val2017 DETECTION RESULTS (Detic R50-C4 Backbone, Zero Retraining)")
    print("=" * 98)
    print(f"{'Method':36s} | {'AP50_Novel':>10s} | {'AP50_Base':>9s} | {'AP50_All65':>10s} | {'AP_Novel':>8s} | {'d(Novel)':>8s}")
    print("-" * 98)
    base_nov = all_summaries["1_orig_detic (a {c})"]["AP50_novel"]
    for mname in all_method_names:
        s = all_summaries[mname]
        print(
            f"{mname:36s} | {s['AP50_novel']:10.2f} | {s['AP50_base']:9.2f} | "
            f"{s['AP50_all65']:10.2f} | {s['AP_novel']:8.2f} | {s['AP50_novel'] - base_nov:+8.2f}"
        )

    # Per-class 17 Novel AP50 table (Orig vs V6b_blend vs V6b_all80)
    best_m = max(all_method_names, key=lambda k: all_summaries[k]["AP50_novel"])
    print(f"\n=== PER-CLASS 17 NOVEL AP50: Orig Detic vs Best ({best_m}) ===")
    p_orig = all_summaries["1_orig_detic (a {c})"]["per_novel_ap50"]
    p_best = all_summaries[best_m]["per_novel_ap50"]
    print(f"{'Novel Category':16s} | {'Orig AP50':>9s} | {'Best AP50':>9s} | {'Delta':>8s}")
    print("-" * 50)
    for cname in sorted(p_orig.keys()):
        print(f"{cname:16s} | {p_orig[cname]:9.2f} | {p_best[cname]:9.2f} | {p_best[cname] - p_orig[cname]:+8.2f}")

    (out_dir / "ovcoco_zero_retrain_results.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    print(f"\nSaved full JSON results to {out_dir / 'ovcoco_zero_retrain_results.json'}")


if __name__ == "__main__":
    main()
