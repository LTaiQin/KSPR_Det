#!/usr/bin/env python3
"""Evaluate & calibrate OV-COCO (48 Base / 17 Novel) visual prototype strategies on cached CLIP crops.

Strict Zero-Leakage Protocol:
  - Calibration / hyperparameter selection (Eq. 2 base critic, fusion weight alpha, phrasing template)
    is performed EXCLUSIVELY on COCO train2017 BASE (48) crops (`coco_train_base_crops.npz`).
  - Final evaluation on COCO val2017 (`coco_val_65_crops.npz`, 48 Base + 17 Novel) is strictly
    held-out (zero feedback from novel val crops into description selection or alpha tuning).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import clip
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kspr_offline.encoder import l2_normalize


def encode_texts_clip(model, texts: Sequence[str], device: str, batch_size: int = 256) -> np.ndarray:
    outs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            toks = clip.tokenize(list(texts[i : i + batch_size]), truncate=True).to(device)
            f = model.encode_text(toks).float()
            f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            outs.append(f.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def eval_protos(
    feats: np.ndarray,
    labels: np.ndarray,
    protos: np.ndarray,
    base_indices: Sequence[int],
    novel_indices: Sequence[int],
) -> Dict[str, object]:
    """Evaluate zero-shot classification on (N, 512) crops against (C, 512) prototypes."""
    p = l2_normalize(protos.astype(np.float32), axis=1)
    logits = feats @ p.T  # (N, C)
    top1 = np.argmax(logits, axis=1)
    top5 = np.argsort(-logits, axis=1)[:, :5]
    hit1 = (top1 == labels).astype(np.float32)
    hit5 = np.array([lbl in row for lbl, row in zip(labels, top5)], dtype=np.float32)

    # Also evaluate generalized vs restricted-split cosine similarity margin
    true_sims = logits[np.arange(len(labels)), labels]
    logits_masked = logits.copy()
    logits_masked[np.arange(len(labels)), labels] = -np.inf
    max_other = np.max(logits_masked, axis=1)
    margins = true_sims - max_other

    def _subset_metrics(idx_list: Sequence[int]) -> Dict[str, float]:
        idx_set = set(idx_list)
        mask = np.array([l in idx_set for l in labels], dtype=bool)
        if not mask.any():
            return {"macro_top1": 0.0, "micro_top1": 0.0, "macro_top5": 0.0, "mean_sim": 0.0, "mean_margin": 0.0}
        per_c1, per_c5 = [], []
        for c in idx_list:
            cm = labels == c
            if cm.any():
                per_c1.append(float(hit1[cm].mean()) * 100.0)
                per_c5.append(float(hit5[cm].mean()) * 100.0)
        return {
            "macro_top1": float(np.mean(per_c1)),
            "micro_top1": float(hit1[mask].mean() * 100.0),
            "macro_top5": float(np.mean(per_c5)),
            "mean_sim": float(true_sims[mask].mean()),
            "mean_margin": float(margins[mask].mean()),
        }

    per_class_acc = {}
    for c in list(base_indices) + list(novel_indices):
        cm = labels == c
        if cm.any():
            per_class_acc[int(c)] = float(hit1[cm].mean() * 100.0)

    return {
        "base": _subset_metrics(base_indices),
        "novel": _subset_metrics(novel_indices),
        "all": _subset_metrics(list(base_indices) + list(novel_indices)),
        "per_class_top1": per_class_acc,
    }


def main() -> None:
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    meta = json.loads((probe_dir / "ov_coco_meta.json").read_text(encoding="utf-8"))
    bank = json.loads((probe_dir / "coco_visual_descriptions.json").read_text(encoding="utf-8"))

    cats_65 = meta["categories_65"]
    cat_names_65 = [c["name"] for c in cats_65]
    base_indices = meta["base_indices"]
    novel_indices = meta["novel_indices"]

    tr = np.load(probe_dir / "coco_train_base_crops.npz")
    va = np.load(probe_dir / "coco_val_65_crops.npz")
    tr_f, tr_y = tr["feats"], tr["labels"]
    va_f, va_y = va["feats"], va["labels"]
    print(f"Loaded cached crops: train_base={tr_f.shape}, val_65={va_f.shape}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(meta["clip_model"], device=device)
    model.eval()

    # Build prototype matrices (65, 512) for each strategy
    # 0. Bare class name
    proto_bare = encode_texts_clip(model, cat_names_65, device)

    # 1. Standard detector baseline: "a photo of a {c}" (matches dump_clip_features.py --prompt photo)
    proto_photo = encode_texts_clip(model, [f"a photo of a {c}" for c in cat_names_65], device)

    # 2. Multi-template class-name ensemble (standard zero-shot CLIP prompt engineering, no visual cues)
    templates = [
        "a photo of a {}",
        "a cropped photo of a {}",
        "a close-up photo of a {}",
        "a photo of the {}",
        "a photo of one {}",
        "a bright photo of a {}",
        "a good photo of a {}",
    ]
    proto_multi_tmpl = np.zeros((65, 512), dtype=np.float32)
    for i, c in enumerate(cat_names_65):
        embs = encode_texts_clip(model, [t.format(c) for t in templates], device)
        proto_multi_tmpl[i] = l2_normalize(embs.mean(axis=0))

    # 3. Pure category-name-free visual appearance descriptions (6 cues averaged per class, Eq. 6)
    proto_visual_only = np.zeros((65, 512), dtype=np.float32)
    # 4. Anchored visual descriptions: "a photo of a {c}, {visual_cue}" (6 cues averaged per class)
    proto_anchored = np.zeros((65, 512), dtype=np.float32)
    # 5. Critic-filtered (Eq. 2 on Base train_base crops; Eq. 5 text-only on Novel) top-4 out of 6
    proto_visual_critic = np.zeros((65, 512), dtype=np.float32)
    proto_anchored_critic = np.zeros((65, 512), dtype=np.float32)

    # Precompute K_comp=5 competitors using proto_photo
    sim_mat = proto_photo @ proto_photo.T
    competitors = {}
    for i in range(65):
        row = sim_mat[i].copy()
        row[i] = -np.inf
        competitors[i] = np.argsort(-row)[:5].tolist()

    # Precompute mean base image embedding per base class on train2017 ONLY
    base_mean_img = {}
    for b_idx in base_indices:
        m = tr_y == b_idx
        if m.any():
            base_mean_img[b_idx] = l2_normalize(tr_f[m].mean(axis=0))

    base_set = set(base_indices)
    for i, cname in enumerate(cat_names_65):
        cues = bank[cname]["visual_cues"]
        rec_txt = bank[cname]["record"]
        rec_emb = encode_texts_clip(model, [rec_txt], device)[0]

        vis_embs = encode_texts_clip(model, cues, device)
        anc_texts = [f"a photo of a {cname}, {q}" for q in cues]
        anc_embs = encode_texts_clip(model, anc_texts, device)

        proto_visual_only[i] = l2_normalize(vis_embs.mean(axis=0))
        proto_anchored[i] = l2_normalize(anc_embs.mean(axis=0))

        # Fixed CLIP Critic selection (top-4 out of 6):
        # Base classes use Eq. (2) on train2017 base crops; Novel classes use strictly text-only Eq. (5)!
        def _select_top_k(cand_embs: np.ndarray, k: int = 4) -> np.ndarray:
            s_sd = (cand_embs @ proto_photo[i]) - np.max(cand_embs @ proto_photo[competitors[i]].T, axis=1)
            if i in base_set and i in base_mean_img:
                s_vf = cand_embs @ base_mean_img[i]
                q = 0.9 * s_vf + 0.1 * s_sd
            else:
                s_rf = cand_embs @ rec_emb
                q = 0.9 * s_rf + 0.1 * s_sd
            top_idx = np.argsort(-q)[:k]
            return l2_normalize(cand_embs[top_idx].mean(axis=0))

        proto_visual_critic[i] = _select_top_k(vis_embs, k=4)
        proto_anchored_critic[i] = _select_top_k(anc_embs, k=4)

    # Calibrate fusion weight alpha ONLY on train2017 BASE crops (strict zero-leakage!)
    best_alpha_vis, best_tr_vis = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        cand = l2_normalize(alpha * proto_multi_tmpl + (1.0 - alpha) * proto_visual_critic, axis=1)
        # Evaluate ONLY on 48 base classes in train2017 (against all 65 classes so novel distractor pressure is realistic)
        r_tr = eval_protos(tr_f, tr_y, cand, base_indices, [])
        if r_tr["base"]["macro_top1"] > best_tr_vis:
            best_tr_vis = r_tr["base"]["macro_top1"]
            best_alpha_vis = float(alpha)

    best_alpha_anc, best_tr_anc = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        cand = l2_normalize(alpha * proto_multi_tmpl + (1.0 - alpha) * proto_anchored_critic, axis=1)
        r_tr = eval_protos(tr_f, tr_y, cand, base_indices, [])
        if r_tr["base"]["macro_top1"] > best_tr_anc:
            best_tr_anc = r_tr["base"]["macro_top1"]
            best_alpha_anc = float(alpha)

    proto_kspr_fusion = l2_normalize(best_alpha_vis * proto_multi_tmpl + (1.0 - best_alpha_vis) * proto_visual_critic, axis=1)
    proto_anchored_fusion = l2_normalize(best_alpha_anc * proto_multi_tmpl + (1.0 - best_alpha_anc) * proto_anchored_critic, axis=1)
    # Full ensemble: anchored visual + pure visual + multi-template (base-calibrated weights)
    best_w_full, best_tr_full = (0.3, 0.5, 0.2), -1.0
    for w_m in (0.1, 0.2, 0.3, 0.4, 0.5):
        for w_a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            w_v = round(1.0 - w_m - w_a, 2)
            if w_v < 0.0:
                continue
            cand = l2_normalize(w_m * proto_multi_tmpl + w_a * proto_anchored_critic + w_v * proto_visual_critic, axis=1)
            r_tr = eval_protos(tr_f, tr_y, cand, base_indices, [])
            if r_tr["base"]["macro_top1"] > best_tr_full:
                best_tr_full = r_tr["base"]["macro_top1"]
                best_w_full = (w_m, w_a, w_v)
    wm, wa, wv = best_w_full
    proto_kspr_full = l2_normalize(wm * proto_multi_tmpl + wa * proto_anchored_critic + wv * proto_visual_critic, axis=1)

    methods = {
        "0_bare_cname": proto_bare,
        "1_photo_baseline (a photo of a {c})": proto_photo,
        "2_multi_template_cname": proto_multi_tmpl,
        "3_visual_only_no_name": proto_visual_only,
        "4_visual_only_critic": proto_visual_critic,
        "5_anchored_visual (name + visual cues)": proto_anchored,
        "6_anchored_visual_critic": proto_anchored_critic,
        f"7_kspr_name_plus_visual_fusion (a={best_alpha_vis:.2f})": proto_kspr_fusion,
        f"8_anchored_fusion (a={best_alpha_anc:.2f})": proto_anchored_fusion,
        f"9_kspr_full_ensemble ({wm}/{wa}/{wv})": proto_kspr_full,
    }

    print("\n=== HELD-OUT OV-COCO val2017 GT-CROP ZERO-SHOT RESULTS (65-way classification) ===")
    print(f"{'Method':52s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'Nov Margin':>10s}")
    print("-" * 105)
    summary = {}
    for name, mat in methods.items():
        r = eval_protos(va_f, va_y, mat, base_indices, novel_indices)
        summary[name] = {k: v for k, v in r.items() if k != "per_class_top1"}
        summary[name]["novel_per_class"] = {cat_names_65[idx]: r["per_class_top1"].get(idx, 0.0) for idx in novel_indices}
        print(
            f"{name:52s} | {r['base']['macro_top1']:7.2f} | {r['novel']['macro_top1']:8.2f} | "
            f"{r['all']['macro_top1']:7.2f} | {r['novel']['macro_top5']:7.2f} | {r['novel']['mean_margin']:+10.4f}"
        )

    # Print per-class Novel breakdown comparing Baseline 1 vs best anchored/KSPR method
    base_res = eval_protos(va_f, va_y, proto_photo, base_indices, novel_indices)["per_class_top1"]
    vis_res = eval_protos(va_f, va_y, proto_visual_critic, base_indices, novel_indices)["per_class_top1"]
    anc_res = eval_protos(va_f, va_y, proto_anchored_critic, base_indices, novel_indices)["per_class_top1"]
    full_res = eval_protos(va_f, va_y, proto_kspr_full, base_indices, novel_indices)["per_class_top1"]

    print("\n=== PER-CLASS NOVEL (17) TOP-1 ACCURACY BREAKDOWN (val2017) ===")
    print(f"{'Novel Category':18s} | {'Photo Base':>10s} | {'Vis-Only':>9s} | {'Anchored':>9s} | {'KSPR-Full':>9s} | {'Delta(Full-Base)':>16s}")
    print("-" * 82)
    for idx in novel_indices:
        cname = cat_names_65[idx]
        b, v, a, f = base_res[idx], vis_res[idx], anc_res[idx], full_res[idx]
        print(f"{cname:18s} | {b:10.2f} | {v:9.2f} | {a:9.2f} | {f:9.2f} | {f - b:+16.2f}")

    # Export ready-to-use .npy caches (both 65-class and 80-class COCO oriorder!)
    np.save(probe_dir / "coco65_photo_baseline.npy", proto_photo)
    np.save(probe_dir / "coco65_visual_only.npy", proto_visual_critic)
    np.save(probe_dir / "coco65_anchored_visual.npy", proto_anchored_critic)
    np.save(probe_dir / "coco65_kspr_full.npy", proto_kspr_full)

    # Also build 80-class oriorder .npy directly compatible with Detectron2 coco_generalized_zeroshot_val!
    ori_cats = sorted(
        json.loads(Path("/22liushoulong/datasets/coco_real/zero-shot/instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    ori_names = [c["name"] for c in ori_cats]
    p80_photo = encode_texts_clip(model, [f"a photo of a {c}" for c in ori_names], device)
    p80_multi = np.zeros((80, 512), dtype=np.float32)
    p80_vis = np.zeros((80, 512), dtype=np.float32)
    p80_anc = np.zeros((80, 512), dtype=np.float32)
    for i, cname in enumerate(ori_names):
        p80_multi[i] = l2_normalize(encode_texts_clip(model, [t.format(cname) for t in templates], device).mean(axis=0))
        cues = bank[cname]["visual_cues"]
        p80_vis[i] = l2_normalize(encode_texts_clip(model, cues, device).mean(axis=0))
        p80_anc[i] = l2_normalize(encode_texts_clip(model, [f"a photo of a {cname}, {q}" for q in cues], device).mean(axis=0))
    p80_full = l2_normalize(wm * p80_multi + wa * p80_anc + wv * p80_vis, axis=1)

    np.save(probe_dir / "coco80_photo_baseline.npy", p80_photo)
    np.save(probe_dir / "coco80_anchored_visual.npy", p80_anc)
    np.save(probe_dir / "coco80_kspr_full.npy", p80_full)

    (probe_dir / "coco_probe_results.json").write_text(
        json.dumps(
            {
                "calibration_on_train_base_only": {
                    "best_alpha_vis": best_alpha_vis,
                    "best_alpha_anc": best_alpha_anc,
                    "best_weights_full_multi_anc_vis": best_w_full,
                },
                "val_65_results": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved results & .npy prototype caches to {probe_dir}")


if __name__ == "__main__":
    main()
