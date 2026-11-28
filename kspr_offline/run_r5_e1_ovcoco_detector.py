#!/usr/bin/env python3
"""
R5-E1 (OV-COCO Official 4,836-Image RKD Detector Extension):
Matched-protocol comparison on official OV-COCO (48 Base -> 17 Novel, zero retraining):
  0. Class-Name Baseline (a photo of a {c})
  1. DetCLIP-style Concept Dictionary Enrichment (WordNet/encyclopedic definition per class)
  2. LaMI-DETR-style Text-Only LLM Visual Concepts & Sibling Relations (no Base-crop grounding)
  3. KSPR (Ours, General-Domain Physical Correlation Atlas, Base-crop grounded VisLift > 0)
"""

import json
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
from detectron2.data import build_detection_test_loader
from detectron2.modeling import build_model
from ovd.config import add_ovd_config
from kspr_offline.eval_ovcoco_detector import (
    OVCOCOEvaluator,
    register_real_ovcoco_val,
    to_zs_weight_tensor,
)
from kspr_offline.probe_coco_prototypes import encode_texts_clip
from kspr_offline.general_domain_kspr import CLASS_PHYSICAL_FACTORS

# WordNet / dictionary-style encyclopedic concept definitions (DetCLIP paradigm)
DETCLIP_COCO_DEFS = {
    "airplane": "a powered heavier-than-air fixed-wing aircraft propelled through the atmosphere by jet engines or propellers",
    "bus": "a large motorized road vehicle designed to carry numerous passengers along scheduled public transit routes",
    "cat": "a small domesticated carnivorous mammal of the family Felidae kept as a household pet",
    "dog": "a domesticated carnivorous mammal of the family Canidae bred in many varieties as a companion or working animal",
    "cow": "a large domesticated bovine mammal raised on farms for milk, beef, and agricultural production",
    "elephant": "a very large herbivorous terrestrial mammal of the family Elephantidae native to Africa and Asia",
    "umbrella": "a collapsible handheld canopy used by people for protection against rain or sunlight",
    "tie": "a long strip of cloth worn as a formal neckwear accessory around a shirt collar",
    "snowboard": "a winter recreational board designed for gliding down snow-covered mountain slopes",
    "skateboard": "a short wheeled board ridden for recreational skating and urban street transport",
    "cup": "a small open container used for drinking hot or cold beverages",
    "knife": "a cutting instrument consisting of a sharpened blade fixed to a handle",
    "cake": "a sweet baked flour-based confection traditionally served at celebrations and desserts",
    "couch": "a long upholstered piece of domestic furniture designed to seat several people comfortably",
    "keyboard": "a panel of keys that operates a computer or electronic typewriter for text input",
    "sink": "a fixed plumbing basin with a water supply and drain used for washing in kitchens or bathrooms",
    "scissors": "a handheld cutting implement with two pivoted blades used for cutting paper or cloth",
}


def main():
    coco_root = Path("/22liushoulong/datasets/coco_real")
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    atlas_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_general_kspr_atlas")
    out_dir = atlas_dir / "r5_e1_det_eval"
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

    device = "cuda"
    ckpt = torch.load(ckpt_path, map_location="cpu")["model"]
    w_orig = ckpt["roi_heads.box_predictor.cls_score.zs_weight"][:, :80].t().numpy().astype(np.float32)
    w_orig /= np.linalg.norm(w_orig, axis=1, keepdims=True)

    # Encode DetCLIP-style & LaMI-DETR-style prototypes for the 17 Novel classes (same CLIP ViT-B/32)
    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()

    sim_txt = w_orig @ w_orig.T
    np.fill_diagonal(sim_txt, -1e9)

    w_detclip = w_orig.copy()
    w_lami = w_orig.copy()

    for idx, n in enumerate(names_80):
        if n not in unseen_names:
            continue
        # 1. DetCLIP-style concept dictionary enrichment
        d_txt = f"a photo of a {n}: {DETCLIP_COCO_DEFS[n]}."
        v_d = encode_texts_clip(clip_model, [d_txt], device)[0]
        w_detclip[idx] = v_d / np.linalg.norm(v_d)

        # 2. LaMI-DETR-style text-only LLM visual concepts + inter-class relation contrast
        sibs = [names_80[j] for j in np.argsort(-sim_txt[idx])[:2]]
        facs = [f.replace("_", " ") for f in CLASS_PHYSICAL_FACTORS.get(n, [n])[:3]]
        l_txts = [
            f"a photo of a {n}, an object visually related to {sibs[0]} and {sibs[1]}",
            f"a photo of a {n}, characterized by {', '.join(facs)} visual concepts",
            f"a photo of a {n}, distinguished from {sibs[0]} by its distinctive shape and parts",
        ]
        v_l = encode_texts_clip(clip_model, l_txts, device).mean(axis=0)
        w_lami[idx] = v_l / np.linalg.norm(v_l)

    del clip_model
    torch.cuda.empty_cache()

    w_kspr = w_orig.copy()
    w_kspr_full = np.load(atlas_dir / "coco80_full_general_kspr.npy").astype(np.float32)
    w_kspr[novel_mask_80] = w_kspr_full[novel_mask_80]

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
    cfg.MODEL.DEVICE = device

    model = build_model(cfg)
    model.load_state_dict(ckpt, strict=False)
    model.eval().to(device)

    heads = {
        "0_Class-Name_Baseline": to_zs_weight_tensor(w_orig, device),
        "1_DetCLIP-style_Concept_Dict": to_zs_weight_tensor(w_detclip, device),
        "2_LaMI-DETR-style_LLM_Relation": to_zs_weight_tensor(w_lami, device),
        "3_KSPR_General_Atlas (Ours)": to_zs_weight_tensor(w_kspr, device),
    }

    evaluators = {}
    for k in heads:
        ev = OVCOCOEvaluator(ds_name, str(out_dir / k.split()[0]), seen_names, unseen_names)
        ev.reset()
        evaluators[k] = ev

    loader = build_detection_test_loader(cfg, ds_name)
    norm_temp = float(model.roi_heads.box_predictor.cls_score.norm_temperature)
    t0 = time.time()

    with torch.no_grad():
        for batch in tqdm(loader, desc="OV-COCO R5-E1 Eval (4836 imgs)"):
            images = model.preprocess_image(batch)
            with autocast():
                features = model.backbone(images.tensor)
            features_f = {k: v.float() for k, v in features.items()}
            proposals, _ = model.proposal_generator(images, features_f, None)

            in_feats = [features_f[f] for f in model.roi_heads.in_features]
            with autocast():
                bf = model.roi_heads._shared_roi_transform(in_feats, [x.proposal_boxes for x in proposals])
                pooled = bf.mean(dim=[2, 3]).float()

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
    print("R5-E1 OFFICIAL 4,836-IMAGE OV-COCO RKD DETECTOR: DetCLIP & LaMI-DETR vs KSPR (OURS)")
    print("=" * 96)
    print(f"{'Method':34s} | {'AP50_Novel':>10s} | {'AP50_Base':>9s} | {'AP50_All65':>10s} | {'AP_Novel':>8s} | {'d(Novel)':>8s}")
    print("-" * 96)
    b0 = res_all["0_Class-Name_Baseline"]["AP50_novel"]
    for k in heads:
        s = res_all[k]
        print(f"{k:34s} | {s['AP50_novel']:10.2f} | {s['AP50_base']:9.2f} | {s['AP50_all65']:10.2f} | {s['AP_novel']:8.2f} | {s['AP50_novel']-b0:+8.2f}")

    (out_dir / "r5_e1_ovcoco_rkd_results.json").write_text(json.dumps(res_all, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_dir / 'r5_e1_ovcoco_rkd_results.json'}")


if __name__ == "__main__":
    main()
