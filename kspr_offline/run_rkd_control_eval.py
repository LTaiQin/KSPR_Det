#!/usr/bin/env python3
"""
Official 4,836-image OV-COCO RKD Detector evaluation comparing:
  0. Photo Baseline (a photo of a {c})
  1. Direct_LLM_Standard_Pure (CuPL-style direct per-class LLM descriptions, no Base imgs, no Atlas)
  2. Direct_LLM_Standard+Tmpl (CuPL-style + 12 templates)
  3. Direct_LLM_Controlled_Pure (same concise format & zero-collision, direct per-class LLM, no Atlas)
  4. Direct_LLM_Controlled+Tmpl (same format + 12 templates, no Atlas)
  5. Atlas_Transfer_Pure (Base-image-grounded Physical Atlas Transfer ONLY, pos-lift, no template)
  6. Atlas_Transfer+Tmpl (Base-image-grounded Physical Atlas Transfer + 12 templates, pos-lift)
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
from detectron2.data import build_detection_test_loader
from detectron2.modeling import build_model
from detectron2.structures import Boxes
from ovd.config import add_ovd_config
from kspr_offline.eval_ovcoco_detector import (
    OVCOCOEvaluator,
    register_real_ovcoco_val,
    to_zs_weight_tensor,
)


def main():
    coco_root = Path("/22liushoulong/datasets/coco_real")
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    ctrl_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_general_kspr_atlas/direct_llm_control")
    out_dir = ctrl_dir / "rkd_det_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = "/22liushoulong/projects3-food-baselines2/CLIFF_SGFE_SACB_prompt/saved_models/coco_ovd_rkd_old.pth"

    seen_names = set(json.loads((coco_root / "zero-shot" / "mscoco_seen_classes.json").read_text())) - {"background"}
    unseen_names = set(json.loads((coco_root / "zero-shot" / "mscoco_unseen_classes.json").read_text()))
    ori_cats = sorted(
        json.loads((coco_root / "zero-shot" / "instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    names_80 = [c["name"] for c in ori_cats]
    novel_mask_80 = np.array([n in unseen_names for n in names_80], dtype=bool)

    ds_name = register_real_ovcoco_val(coco_root)
    cfg = get_cfg()
    add_ovd_config(cfg)
    cfg.merge_from_file("/22liushoulong/first_paper/KSPR_Det/configs/coco/Base-OVD-RCNN-C4.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 80
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.02
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = str(probe_dir / "coco80_photo_baseline.npy")
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = str(coco_root / "zero-shot" / "instances_train2017_seen_2_oriorder_cat_info.json")
    cfg.DATASETS.TEST = (ds_name,)
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.DEVICE = "cuda"

    device = "cuda"
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")["model"]
    model.load_state_dict(ckpt, strict=False)
    model.eval().to(device)

    w_orig = ckpt["roi_heads.box_predictor.cls_score.zs_weight"][:, :80].t().numpy().astype(np.float32)
    w_orig /= np.linalg.norm(w_orig, axis=1, keepdims=True)

    def novel_swap(p80_path: Path) -> np.ndarray:
        w = w_orig.copy()
        new_w = np.load(p80_path).astype(np.float32)
        w[novel_mask_80] = new_w[novel_mask_80]
        return w

    heads = {
        "0_Photo_Baseline": to_zs_weight_tensor(w_orig, device),
        "1_Direct_LLM_Standard_Pure": to_zs_weight_tensor(novel_swap(ctrl_dir / "coco80_direct_llm_std_pure.npy"), device),
        "2_Direct_LLM_Standard+Tmpl": to_zs_weight_tensor(novel_swap(ctrl_dir / "coco80_direct_llm_std_tmpl.npy"), device),
        "3_Direct_LLM_Controlled_Pure": to_zs_weight_tensor(novel_swap(ctrl_dir / "coco80_direct_llm_ctrl_pure.npy"), device),
        "4_Direct_LLM_Controlled+Tmpl": to_zs_weight_tensor(novel_swap(ctrl_dir / "coco80_direct_llm_ctrl_tmpl.npy"), device),
        "5_Atlas_Transfer_Pure_PosLift": to_zs_weight_tensor(novel_swap(ctrl_dir / "coco80_atlas_pure_poslift.npy"), device),
        "6_Atlas_Transfer+Tmpl_PosLift": to_zs_weight_tensor(novel_swap(ctrl_dir / "coco80_atlas_tmpl_poslift.npy"), device),
    }

    evaluators = {}
    for k in heads:
        ev = OVCOCOEvaluator(ds_name, str(out_dir / k), seen_names, unseen_names)
        ev.reset()
        evaluators[k] = ev

    loader = build_detection_test_loader(cfg, ds_name)
    norm_temp = float(model.roi_heads.box_predictor.cls_score.norm_temperature)
    t0 = time.time()
    with torch.no_grad():
        for batch in tqdm(loader, desc="RKD Direct-LLM Control Eval (4836 imgs)"):
            images = model.preprocess_image(batch)
            with autocast():
                features = model.backbone(images.tensor)
            features_f = {k: v.float() for k, v in features.items()}
            proposals, _ = model.proposal_generator(images, features_f, None)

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

    print("\n" + "=" * 96)
    print("OFFICIAL 4,836-IMAGE OV-COCO RKD DETECTOR: DIRECT LLM CONTROL vs BASE->NOVEL ATLAS")
    print("=" * 96)
    print(f"{'Method':34s} | {'AP50_Novel':>10s} | {'AP50_Base':>9s} | {'AP50_All65':>10s} | {'AP_Novel':>8s} | {'d(Novel)':>8s}")
    print("-" * 96)
    b0 = res_all["0_Photo_Baseline"]["AP50_novel"]
    for k in heads:
        s = res_all[k]
        print(f"{k:34s} | {s['AP50_novel']:10.2f} | {s['AP50_base']:9.2f} | {s['AP50_all65']:10.2f} | {s['AP_novel']:8.2f} | {s['AP50_novel']-b0:+8.2f}")

    (out_dir / "direct_llm_control_rkd_results.json").write_text(json.dumps(res_all, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_dir / 'direct_llm_control_rkd_results.json'}")


if __name__ == "__main__":
    main()
