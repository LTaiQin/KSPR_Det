#!/usr/bin/env python3
"""
R5-E1: Matched-Protocol Mechanism Comparison against DetCLIP & LaMI-DETR
(Same Frozen CLIP ViT-B/32 Backbone, Zero External Pretraining Confounders, Zero Leakage)

Compares on BOTH CUB-200 (150 Base -> 50 Novel) and UECFOOD256 (204 Base -> 52 Novel):
  0. Class-Name Baseline         : "a photo of a {c}, a type of bird/food."
  1. DetCLIP-style Enrichment    : Concept dictionary / encyclopedic taxonomic definition per class
                                   (Yao et al., NeurIPS 2022: lexical concept enrichment without
                                   Base-crop visual grounding or explicit cue->attribute transfer).
  2. LaMI-DETR-style LLM Concept : Pure text-only LLM visual concepts + inter-class relation contrast
                                   against top-2 textually confusable sibling classes
                                   (Du et al., ECCV 2024: text-space LLM relations without Base-crop
                                   Differential Visual Lift grounding).
  3. KSPR (Ours, Explicit Atlas) : Base-crop-grounded explicit Correlation Atlas (VisLift > 0).
  4. KSPR (Ours, Full Stage 5)   : Base-crop-grounded Correlation Atlas + Stage 5 reconstruction.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import clip
import numpy as np
import torch

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")
from kspr_offline.probe_coco_prototypes import encode_texts_clip
from kspr_offline.coco_descriptions_v4 import eval_score_matrix
from kspr_offline.cub_kspr_vs_direct_llm import clean_name as clean_bird, infer_bird_factors
from kspr_offline.uecfood_kspr_experiment import infer_food_factors

# Encyclopedic / WordNet-style definitions (DetCLIP concept dictionary paradigm)
BIRD_FAMILY_DICT = {
    "Albatross": "a large oceanic seabird of the family Diomedeidae with long narrow wings and tubular nostrils",
    "Blackbird": "a passerine bird of the New World icterid family Icteridae known for dark plumage",
    "Bunting": "a seed-eating passerine bird of the family Cardinalidae or Emberizidae",
    "Catbird": "a medium-sized songbird of the family Mimidae or Ptilonorhynchidae named for its cat-like call",
    "Towhee": "a terrestrial North American sparrow of the genus Pipilo in family Passerellidae",
    "Widow": "a nocturnal bird of the nightjar family Caprimulgidae named for its repetitive evening call",
    "Flycatcher": "an insectivorous passerine bird of the family Tyrannidae that catches insects in mid-air",
    "Grackle": "a gregarious passerine bird of the icterid family native to North and South America",
    "Grebe": "a freshwater diving bird of the order Podicipediformes with lobed toes",
    "Grosbeak": "a passerine finch-like bird characterized by a large seed-crushing beak",
    "Guillemot": "a marine diving seabird of the auk family Alcidae inhabiting rocky northern coasts",
    "Gull": "a coastal seabird of the family Laridae related to terns and skimmers",
    "Jaeger": "a predatory pelagic seabird of the skua family Stercorariidae",
    "Jay": "a noisy omnivorous passerine bird of the crow family Corvidae",
    "Meadowlark": "a grassland icterid songbird of the genus Sturnella inhabiting open fields",
    "Merganser": "a fish-eating sea duck of the subfamily Anatinae with a serrated bill",
    "Nutcracker": "a corvid bird of the genus Nucifraga that feeds on conifer seeds in mountain forests",
    "Pelican": "a large waterbird of the genus Pelecanus characterized by a throat pouch for catching fish",
    "Sayornis": "a genus of New World tyrant flycatchers commonly known as phoebes",
    "Pipit": "a slender terrestrial songbird of the family Motacillidae found in open habitats",
    "Raven": "a large-bodied all-black passerine bird of the genus Corvus in family Corvidae",
    "Sparrow": "a small passerine bird of the New World sparrow family Passerellidae",
    "Swallow": "an aerial insectivorous passerine bird of the family Hirundinidae adapted for swift flight",
    "Thrasher": "a New World passerine bird of the mockingbird family Mimidae",
    "Vireo": "a small to medium-sized New World passerine bird of the family Vireonidae",
    "Warbler": "a small active insectivorous songbird of the New World warbler family Parulidae",
    "Waterthrush": "a ground-foraging New World warbler of the genus Parkesia living near streams",
    "Woodpecker": "a tree-climbing bird of the family Picidae that drums on wood to forage for insects",
    "Wren": "a small brownish passerine bird of the family Troglodytidae known for loud songs",
    "Yellowthroat": "a New World warbler of the genus Geothlypis inhabiting marshlands and thickets",
}


def build_detclip_food_def(dish: str) -> str:
    low = dish.lower()
    if any(k in low for k in ["soup", "miso", "minestrone", "pot au feu", "oshiruko"]):
        return f"{dish}, a culinary soup or liquid broth dish served warm in a bowl as part of a meal."
    if any(k in low for k in ["noodle", "udon", "spaghetti", "laksa", "khao soi"]):
        return f"{dish}, a traditional noodle or pasta dish made from wheat or rice noodles served with broth or sauce."
    if any(k in low for k in ["rice", "bowl", "nasi", "curry"]):
        return f"{dish}, a savory Asian rice-based or curry dish prepared with seasoned toppings."
    if any(k in low for k in ["bread", "toast", "bagel", "sandwich", "malasada", "cruller", "cake"]):
        return f"{dish}, a baked or fried flour-based bakery bread, pastry, or sandwich food item."
    if any(k in low for k in ["salad", "spinach", "vegetable", "chanpuru"]):
        return f"{dish}, a vegetable-based culinary side dish prepared from fresh greens or produce."
    if any(k in low for k in ["pork", "beef", "chicken", "lamb", "steak", "cutlet", "yakitori", "adobo", "laulau", "meat"]):
        return f"{dish}, a protein-rich cooked meat dish prepared by grilling, frying, or braising."
    if any(k in low for k in ["fish", "eel", "shrimp", "sashimi"]):
        return f"{dish}, a prepared seafood dish made from fish or shellfish in regional cuisine."
    return f"{dish}, a prepared culinary food dish served in traditional or contemporary cuisine."


def eval_cub(model, device: str):
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/cub_kspr_probe")
    out_dir = probe_dir / "atlas_results"
    meta = json.loads((probe_dir / "cub_meta.json").read_text())
    names = [c["name"] for c in meta["categories_200"]]
    b_idx, n_idx = meta["base_indices"], meta["novel_indices"]
    va = np.load(probe_dir / "cub_val_200_crops.npz")
    va_f, va_y = va["feats"].astype(np.float32), va["labels"].astype(np.int64)

    nov_mask_va = np.isin(va_y, n_idx)
    va_f_nov = va_f[nov_mask_va]
    n_map = {orig: i for i, orig in enumerate(n_idx)}
    va_y_nov = np.array([n_map[y] for y in va_y[nov_mask_va]], dtype=np.int64)

    # Oracle visual centroids for Novel 50
    oracle_nov = np.stack([va_f[va_y == ni].mean(axis=0) for ni in n_idx], axis=0)
    oracle_nov /= np.linalg.norm(oracle_nov, axis=1, keepdims=True)

    # 0. Baseline
    p_base = encode_texts_clip(model, [f"a photo of a {clean_bird(n)}, a type of bird." for n in names], device)

    # 1. DetCLIP-style concept dictionary enrichment (encyclopedic definition, no Base visual grounding)
    detclip_texts = []
    for n in names:
        fam = n.split("_")[-1]
        defn = BIRD_FAMILY_DICT.get(fam, "a wild bird species observed in natural North American habitats")
        detclip_texts.append(f"a photo of a {clean_bird(n)}: {defn}.")
    p_detclip = encode_texts_clip(model, detclip_texts, device)

    # 2. LaMI-DETR-style pure text-only LLM visual concepts + inter-class relation contrast
    # (Retrieve top-2 textually closest sibling classes in CLIP text space & contrast purely in text!)
    sim_txt = p_base @ p_base.T
    np.fill_diagonal(sim_txt, -1e9)
    p_lami = np.zeros_like(p_base)
    for i, n in enumerate(names):
        cn = clean_bird(n)
        sibs = [clean_bird(names[j]) for j in np.argsort(-sim_txt[i])[:2]]
        facs = [f.replace("fac_", "").replace("color_", "").replace("mark_", "").replace("habitat_", "").replace("_", " ") for f in infer_bird_factors(n)]
        prompts = [
            f"a photo of a {cn}, a bird visually related to {sibs[0]} and {sibs[1]}",
            f"a photo of a {cn}, a bird characterized by {', '.join(facs[:3])} visual concepts",
            f"a photo of a {cn}, distinguished from {sibs[0]} by its specific plumage and bill features",
        ]
        v = encode_texts_clip(model, prompts, device).mean(axis=0)
        p_lami[i] = v / np.linalg.norm(v)

    # Load our verified KSPR numbers from cub_kspr_vs_direct_llm.py (re-compute exact p_atlas & p_stage5)
    from kspr_offline.cub_kspr_vs_direct_llm import DIRECT_LLM_CUB_50
    atlas = json.loads((out_dir / "cub_correlation_atlas.json").read_text())
    p_atlas = np.zeros_like(p_base)
    for i, n in enumerate(names):
        cn = clean_bird(n)
        cands = []
        for fac in infer_bird_factors(n):
            if fac in atlas:
                for e in [x for x in atlas[fac]["ranked_visual_patterns"] if x["atlas_weight_eq4"] > 0][:2]:
                    cands.append((f"a photo of a {cn}, {e['visual_pattern']}", e["atlas_weight_eq4"]))
        if not cands:
            p_atlas[i] = p_base[i]
            continue
        cands.sort(key=lambda x: x[1], reverse=True)
        cands = cands[:6]
        embs = encode_texts_clip(model, [t for t, _ in cands], device)
        w = np.array([x[1] for x in cands], dtype=np.float32); w /= w.sum()
        v = (embs * w[:, None]).sum(axis=0)
        p_atlas[i] = v / np.linalg.norm(v)

    p_stage5 = p_atlas.copy()
    for ni in n_idx:
        e_d = encode_texts_clip(model, DIRECT_LLM_CUB_50[names[ni]], device).mean(axis=0)
        e_d /= np.linalg.norm(e_d)
        v = 0.6 * p_atlas[ni] + 0.4 * e_d
        p_stage5[ni] = v / np.linalg.norm(v)

    print("\n" + "=" * 98)
    print("R5-E1 MATCHED-PROTOCOL COMPARISON ON CUB-200 (150 Base -> 50 Novel, Same CLIP ViT-B/32)")
    print("=" * 98)
    print(f"{'Method':42s} | {'50w Nov T1':>10s} | {'d(50w)':>8s} | {'Oracle Cos':>10s}")
    print("-" * 98)
    out = {}
    b0 = None
    for nm, mat in [
        ("0_Class-Name Baseline", p_base),
        ("1_DetCLIP-style Concept Dict (NeurIPS'22)", p_detclip),
        ("2_LaMI-DETR-style LLM Relation (ECCV'24)", p_lami),
        ("3_KSPR Explicit Atlas Only (Ours)", p_atlas),
        ("4_KSPR Full Stage 5 (Ours)", p_stage5),
    ]:
        acc50 = 100.0 * ((va_f_nov @ mat[n_idx].T).argmax(axis=1) == va_y_nov).mean()
        ocos = float((mat[n_idx] * oracle_nov).sum(axis=1).mean())
        if b0 is None: b0 = acc50
        out[nm] = {"novel_50way_top1": float(acc50), "delta": float(acc50 - b0), "oracle_cos": ocos}
        print(f"{nm:42s} | {acc50:9.2f}% | {acc50-b0:+7.2f}% | {ocos:10.4f}")
    return out


def eval_uec(model, device: str):
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/uecfood_kspr_probe")
    atlas_dir = probe_dir / "atlas_results"
    meta = json.loads((probe_dir / "meta.json").read_text())
    names = [c["name"] for c in meta["categories"]]
    b_idx, n_idx = meta["base_indices"], meta["novel_indices"]
    va = np.load(probe_dir / "val_all_crops.npz")
    va_f, va_y = va["feats"].astype(np.float32), va["labels"].astype(np.int64)

    nov_mask_va = np.isin(va_y, n_idx)
    va_f_nov = va_f[nov_mask_va]
    n_map = {orig: i for i, orig in enumerate(n_idx)}
    va_y_nov = np.array([n_map[y] for y in va_y[nov_mask_va]], dtype=np.int64)

    valid_n = [ni for ni in n_idx if (va_y == ni).sum() > 0]
    oracle_nov = np.stack([va_f[va_y == ni].mean(axis=0) for ni in valid_n], axis=0)
    oracle_nov /= np.linalg.norm(oracle_nov, axis=1, keepdims=True)

    p_base = np.load(atlas_dir / "uec256_photo_baseline.npy").astype(np.float32)
    p_atlas = np.load(atlas_dir / "uec256_kspr_explicit_atlas.npy").astype(np.float32)
    p_stage5 = np.load(atlas_dir / "uec256_kspr_stage5_final.npy").astype(np.float32)

    # 1. DetCLIP-style concept dictionary enrichment
    p_detclip = encode_texts_clip(model, [f"a photo of {build_detclip_food_def(n)}" for n in names], device)

    # 2. LaMI-DETR-style text-only LLM visual concepts + inter-class relation contrast
    sim_txt = p_base @ p_base.T
    np.fill_diagonal(sim_txt, -1e9)
    p_lami = np.zeros_like(p_base)
    for i, n in enumerate(names):
        sibs = [names[j] for j in np.argsort(-sim_txt[i])[:2]]
        facs = [f.replace("cook_", "").replace("arch_", "").replace("_", " ") for f in infer_food_factors(n)]
        prompts = [
            f"a photo of {n}, a food dish visually related to {sibs[0]} and {sibs[1]}",
            f"a photo of {n}, characterized by {', '.join(facs[:3])} culinary concepts",
            f"a photo of {n}, distinguished from {sibs[0]} by its ingredients and preparation style",
        ]
        v = encode_texts_clip(model, prompts, device).mean(axis=0)
        p_lami[i] = v / np.linalg.norm(v)

    print("\n" + "=" * 98)
    print("R5-E1 MATCHED-PROTOCOL COMPARISON ON UECFOOD256 (204 Base -> 52 Novel, Same CLIP ViT-B/32)")
    print("=" * 98)
    print(f"{'Method':42s} | {'52w Nov T1':>10s} | {'d(52w)':>8s} | {'256w All':>8s} | {'Oracle Cos':>10s}")
    print("-" * 98)
    out = {}
    b0 = None
    for nm, mat in [
        ("0_Class-Name Baseline", p_base),
        ("1_DetCLIP-style Concept Dict (NeurIPS'22)", p_detclip),
        ("2_LaMI-DETR-style LLM Relation (ECCV'24)", p_lami),
        ("3_KSPR Explicit Atlas Only (Ours)", p_atlas),
        ("4_KSPR Full Stage 5 (Ours)", p_stage5),
    ]:
        r = eval_score_matrix(va_f @ mat.T, va_y, b_idx, n_idx)
        acc52 = 100.0 * ((va_f_nov @ mat[n_idx].T).argmax(axis=1) == va_y_nov).mean()
        ocos = float((mat[valid_n] * oracle_nov).sum(axis=1).mean())
        if b0 is None: b0 = acc52
        out[nm] = {"novel_52way_top1": float(acc52), "delta": float(acc52 - b0), "all256_top1": r["all"]["macro_top1"], "oracle_cos": ocos}
        print(f"{nm:42s} | {acc52:9.2f}% | {acc52-b0:+7.2f}% | {r['all']['macro_top1']:7.2f}% | {ocos:10.4f}")
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    res = {
        "CUB-200": eval_cub(model, device),
        "UECFOOD256": eval_uec(model, device),
    }
    out_p = Path("/22liushoulong/first_paper/docs/revision/r5_e1_detclip_lami_comparison.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved R5-E1 results to {out_p}")


if __name__ == "__main__":
    main()
