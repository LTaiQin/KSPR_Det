#!/usr/bin/env python3
"""
Cross-Domain Fine-Grained Validation on Stanford Dogs (90 Base -> 30 Novel, 20,580 GT crops):
  Direct-LLM Per-Class Descriptions (No Base Images, No Atlas)
  vs.
  KSPR Base-Image-Grounded Canine-Morphological Correlation Atlas Transfer (Algorithm 1)

Strict Zero-Leakage Protocol:
  - Stage 2 & 3 (Visual Grounding & Correlation Atlas Mining) use ONLY the 90 Base breeds'
    10,724 train2017 crops. ZERO unseen images ever touched!
  - Evaluation is strictly on held-out val2017 (9,856 crops across all 120 breeds).
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import clip
import numpy as np
import torch

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")
from kspr_offline.probe_coco_prototypes import encode_texts_clip
from kspr_offline.coco_descriptions_v4 import eval_score_matrix

DOG_FACTOR_PATTERNS: Dict[str, List[str]] = {
    "group_terrier": [
        "a compact sturdy feisty terrier dog with crisp alert folded or pointed ears and squared muzzle",
        "a small-to-medium agile terrier with wiry, rough, or neat trimmed coat and upright tail",
        "a tenacious stocky terrier breed with bright dark eyes and sturdy straight legs",
    ],
    "group_sighthound": [
        "a tall ultra-slender graceful sighthound with deep narrow chest, tucked-up waist, and long lean legs",
        "an athletic long-muzzled running hound with sleek aerodynamic profile and curved slender tail",
        "a swift narrow-headed hunting hound with arched loin and elegant tall stature",
    ],
    "group_scenthound": [
        "a muscular medium-to-large hunting hound with long pendulous drooping ears and broad expressive muzzle",
        "an athletic smooth-coated hound with deep chest, sturdy legs, and strong scent-tracking build",
    ],
    "group_sporting_gun": [
        "a graceful medium-to-large sporting gun dog with long feathered drooping ears and silky waved coat",
        "an athletic field-hunting setter or spaniel with gentle expressive eyes, feathered legs, and flowing tail",
    ],
    "group_herding_shepherd": [
        "an alert intelligent herding dog with pointed upright ears, wedge-shaped head, and thick double coat",
        "an agile medium-to-large working shepherd with keen expression and muscular balanced frame",
    ],
    "group_spitz_northern": [
        "a plush thick-coated northern spitz dog with small triangular upright ears and curled fluffy tail over the back",
        "a sturdy wolf-like or lion-maned double-coated dog with dense insulated fur and broad wedge head",
    ],
    "group_mastiff_molosser": [
        "a powerful heavy-boned muscular working dog with broad massive head, strong jaw, and deep chest",
        "a sturdy solid-framed mastiff or guard dog with thick neck and commanding square build",
    ],
    "group_toy_companion": [
        "a tiny petite toy companion dog with delicate fine-boned legs, large round dark eyes, and small compact body",
        "a miniature lap dog with expressive face and dainty lightweight proportions",
    ],
    "coat_wire_rough": [
        "with dense rough wiry textured fur, bushy eyebrows, and bearded snout",
        "with coarse shaggy weather-resistant double coat and tufted facial hair",
    ],
    "coat_silky_long": [
        "with long flowing silky straight or softly waved coat draping down the sides and ears",
        "with rich glossy long feathered fur along the chest, legs, and tail",
    ],
    "coat_curly_corded": [
        "with dense tightly curled woolly ringlets or distinctive long rope-like corded fur",
    ],
    "coat_short_smooth": [
        "with sleek close-lying smooth short glossy fur revealing clean muscular contours",
    ],
    "face_short_muzzle": [
        "with short pushed-in flat brachycephalic muzzle, wrinkled forehead, and prominent round eyes",
    ],
    "color_white_cream": [
        "with bright snowy-white or soft wheaten-cream fur coat",
    ],
    "color_black_dark": [
        "with sleek glossy jet-black or black-and-tan dark fur coat",
    ],
    "color_red_mahogany": [
        "with rich warm mahogany-red, chestnut, or golden-fawn coat color",
    ],
}

GENERIC_DOG_FILLERS = [
    "which is a domesticated pet dog breed kept by families around the world",
    "which is a four-legged canine mammal photographed indoors or on grass",
    "which is a recognized pedigree dog breed registered in kennel clubs",
    "which is a loyal companion animal with paws, tail, and wet nose",
]


def infer_dog_factors(raw_name: str) -> List[str]:
    low = raw_name.lower()
    facs = []
    if any(k in low for k in ["terrier", "schnauzer", "pinscher", "affenpinscher", "cairn", "scottish_terrier"]):
        facs.append("group_terrier")
    if any(k in low for k in ["whippet", "afghan", "wolfhound", "deerhound", "borzoi", "saluki", "greyhound", "ibizan", "basenji", "ridgeback"]):
        facs.append("group_sighthound")
    if any(k in low for k in ["hound", "beagle", "bluetick", "redbone", "walker", "bloodhound", "basset", "vizsla", "weimaraner", "pointer", "ridgeback"]):
        if "group_sighthound" not in facs or "ridgeback" in low:
            facs.append("group_scenthound")
    if any(k in low for k in ["setter", "spaniel", "retriever", "pointer", "vizsla", "weimaraner"]):
        facs.append("group_sporting_gun")
    if any(k in low for k in ["shepherd", "collie", "malinois", "groenendael", "kelpie", "komondor", "kuvasz", "pembroke", "cardigan", "corgi", "briard", "schipperke"]):
        facs.append("group_herding_shepherd")
    if any(k in low for k in ["malamute", "husky", "samoyed", "chow", "pomeranian", "keeshond", "elkhound", "akita", "spitz"]):
        facs.append("group_spitz_northern")
    if any(k in low for k in ["boxer", "mastiff", "rottweiler", "leonberg", "bernese", "newfoundland", "great_dane", "great_pyrenees", "saint_bernard", "bull", "staffordshire", "doberman", "pug"]):
        facs.append("group_mastiff_molosser")
    if any(k in low for k in ["toy", "miniature", "chihuahua", "maltese", "pekinese", "shih", "papillon", "pug", "pomeranian", "yorkshire", "silky", "norfolk", "japanese_spaniel", "pembroke"]):
        facs.append("group_toy_companion")

    # Coat
    if any(k in low for k in ["wire", "schnauzer", "wolfhound", "deerhound", "airedale", "norfolk", "wheaten", "west_highland", "cairn", "scottish", "irish_terrier", "lakeland", "sealyham"]):
        facs.append("coat_wire_rough")
    if any(k in low for k in ["afghan", "setter", "silky", "tibetan", "spaniel", "maltese", "shih", "yorkshire", "groenendael", "leonberg", "collie", "papillon"]):
        facs.append("coat_silky_long")
    if any(k in low for k in ["poodle", "komondor", "water_spaniel", "curly", "bedlington", "kerry"]):
        facs.append("coat_curly_corded")
    if any(k in low for k in ["whippet", "weimaraner", "redbone", "ridgeback", "boxer", "pug", "pinscher", "staffordshire", "toy_terrier", "hairless", "doberman", "beagle", "vizsla"]):
        facs.append("coat_short_smooth")
    if any(k in low for k in ["pug", "boxer", "pekinese", "shih", "bulldog", "boston", "griffon"]):
        facs.append("face_short_muzzle")

    # Colors
    if any(k in low for k in ["white", "west_highland", "komondor", "samoyed", "maltese", "pyrenees", "wheaten"]):
        facs.append("color_white_cream")
    if any(k in low for k in ["black", "groenendael", "gordon", "giant_schnauzer", "pinscher", "rottweiler", "newfoundland", "scottish_terrier"]):
        facs.append("color_black_dark")
    if any(k in low for k in ["red", "irish_setter", "redbone", "ridgeback", "vizsla", "chow", "leonberg", "pembroke", "norfolk"]):
        facs.append("color_red_mahogany")

    if not facs:
        facs.append("group_terrier")
    return list(dict.fromkeys(facs))


DIRECT_LLM_DOGS_30: Dict[str, List[str]] = {
    "toy_terrier": [
        "a photo of a toy terrier, a tiny sleek black-and-tan or white-and-tan dog with tall pointed candle-flame ears",
        "a photo of a toy terrier, a dainty fine-boned miniature terrier with smooth glossy short coat and bright dark eyes",
    ],
    "Rhodesian_ridgeback": [
        "a photo of a Rhodesian ridgeback, a large muscular athletic wheaten-red hound with a distinctive ridge of hair along its spine",
        "a photo of a Rhodesian ridgeback, a sleek short-coated brown hunting dog with drooping ears and strong broad chest",
    ],
    "Afghan_hound": [
        "a photo of an Afghan hound, a tall aristocratic sighthound draped in long flowing silky hair and a dramatic topknot",
        "a photo of an Afghan hound, an elegant narrow-muzzled dog with feathered drooping ears and ring-tipped tail",
    ],
    "redbone": [
        "a photo of a redbone coonhound, a sleek solid rich mahogany-red hunting hound with long velvety drooping ears",
        "a photo of a redbone coonhound, an athletic smooth-coated red dog with deep chest and gentle dark eyes",
    ],
    "Irish_wolfhound": [
        "a photo of an Irish wolfhound, a towering giant rough-coated grey-or-brindle sighthound with shaggy eyebrows and beard",
        "a photo of an Irish wolfhound, an immense long-legged wiry-furred hound with small folded rose ears",
    ],
    "whippet": [
        "a photo of a whippet, a sleek medium-small greyhound-like sighthound with deeply arched loin and smooth short coat",
        "a photo of a whippet, a slender aerodynamic running dog with narrow pointed muzzle and tucked-up belly",
    ],
    "Scottish_deerhound": [
        "a photo of a Scottish deerhound, a tall slender wiry dark-grey sighthound with shaggy coarse fur and long lean legs",
        "a photo of a Scottish deerhound, an aristocratic rough-coated hunting hound with small dark folded ears and curved tail",
    ],
    "Weimaraner": [
        "a photo of a Weimaraner, a sleek athletic large dog with unmistakable smooth silvery-grey short coat and pale amber-blue eyes",
        "a photo of a Weimaraner, a graceful silver-coated sporting pointer with long velvety drooping ears",
    ],
    "American_Staffordshire_terrier": [
        "a photo of an American Staffordshire terrier, a stocky powerfully muscled short-coated terrier with broad blocky head and strong jaw",
        "a photo of an American Staffordshire terrier, a compact athletic smooth-furred dog with wide chest and half-pricked ears",
    ],
    "Norfolk_terrier": [
        "a photo of a Norfolk terrier, a tiny compact rugged red-or-wheaten terrier with neat folded drop ears and wiry coat",
        "a photo of a Norfolk terrier, a small sturdy short-legged shaggy terrier with dark bright eyes and bushy muzzle",
    ],
    "wire-haired_fox_terrier": [
        "a photo of a wire-haired fox terrier, a crisp white terrier with bold black-and-tan patches, dense wiry coat, and long rectangular bearded muzzle",
        "a photo of a wire-haired fox terrier, an alert square-built terrier with neat V-shaped folded ears and upright tail",
    ],
    "giant_schnauzer": [
        "a photo of a giant schnauzer, a large powerful jet-black or salt-and-pepper working dog with dense wiry coat, bushy eyebrows, and full beard",
        "a photo of a giant schnauzer, a bold square-framed rough-coated dog with sturdy feathered legs",
    ],
    "Tibetan_terrier": [
        "a photo of a Tibetan terrier, a medium-sized shaggy dog covered in profuse long straight-or-wavy fur falling over its eyes",
        "a photo of a Tibetan terrier, a compact heavily coated companion dog with large flat snowshoe paws and curled plumed tail",
    ],
    "silky_terrier": [
        "a photo of a silky terrier, a tiny low-set toy terrier with glossy parted steel-blue and rich tan silky long coat",
        "a photo of a silky terrier, a dainty small terrier with sharp V-shaped upright pointed ears and bright dark eyes",
    ],
    "soft-coated_wheaten_terrier": [
        "a photo of a soft-coated wheaten terrier, a medium square-built terrier covered in abundant soft wavy warm golden-wheaten fur",
        "a photo of a soft-coated wheaten terrier, a cheerful shaggy cream-colored terrier with long facial bangs framing its black nose",
    ],
    "West_Highland_white_terrier": [
        "a photo of a West Highland white terrier, a small sturdy pure snowy-white terrier with sharp pointed upright ears and round fluffy head",
        "a photo of a West Highland white terrier, a compact white double-coated terrier with dark button eyes, black nose, and carrot-shaped tail",
    ],
    "Irish_setter": [
        "a photo of an Irish setter, a tall graceful sporting dog with dazzling glossy rich mahogany-red silky coat and long feathered ears",
        "a photo of an Irish setter, an elegant slender red gun dog with flowing fringes along its chest, belly, and tail",
    ],
    "Gordon_setter": [
        "a photo of a Gordon setter, a sturdy handsome sporting dog with glossy coal-black silky coat and crisp rich chestnut-tan markings on muzzle and paws",
        "a photo of a Gordon setter, a large feathered black-and-tan setter with long drooping ears and expressive brown eyes",
    ],
    "Irish_water_spaniel": [
        "a photo of an Irish water spaniel, a tall curly-coated liver-brown retriever with dense tight ringlets, topknot curls, and smooth hairless rat tail",
        "a photo of an Irish water spaniel, a distinctive dark chocolate-brown curly water dog with long ringlet-covered ears",
    ],
    "groenendael": [
        "a photo of a groenendael Belgian shepherd, an elegant medium-large solid jet-black herding dog with long straight coat and full neck ruff",
        "a photo of a groenendael Belgian shepherd, an alert all-black shepherd with sharp triangular upright ears and long pointed muzzle",
    ],
    "komondor": [
        "a photo of a komondor, a massive white Hungarian sheepdog unmistakably covered from head to toe in long heavy white mop-like corded dreadlocks",
        "a photo of a komondor, a giant corded white flock-guardian dog with dense rope-like fur tassels concealing its eyes",
    ],
    "miniature_pinscher": [
        "a photo of a miniature pinscher, a tiny sleek proud black-and-rust or stag-red toy dog with smooth glossy coat and slender athletic legs",
        "a photo of a miniature pinscher, a miniature Doberman-like dog with sharp pointed ears and compact taut body",
    ],
    "boxer": [
        "a photo of a boxer dog, a muscular square-built fawn-or-brindle working dog with blunt black-masked short muzzle and white chest markings",
        "a photo of a boxer dog, an athletic sleek short-coated dog with deep chest, folded ears, and expressive wrinkled brow",
    ],
    "malamute": [
        "a photo of an Alaskan malamute, a massive heavy-boned wolf-like Arctic sled dog with thick grey-and-white double coat and plumed tail curled over back",
        "a photo of an Alaskan malamute, a powerful broad-headed northern dog with triangular upright ears and white facial mask",
    ],
    "pug": [
        "a photo of a pug, a compact chunky fawn-or-black toy dog with deeply wrinkled flat round face, black mask, and big bulging dark eyes",
        "a photo of a pug, a small smooth-coated brachycephalic dog with velvety folded ears and tightly curled tail over its hip",
    ],
    "Leonberg": [
        "a photo of a Leonberger, a giant lion-like golden-brown working dog with a striking jet-black facial mask and lush shaggy neck mane",
        "a photo of a Leonberger, a massive double-coated mountain dog with dark-tipped tawny fur and drooping ears",
    ],
    "chow": [
        "a photo of a chow chow, a stocky plush bear-like spitz dog with an extraordinarily dense lion-like ruff, tiny round upright ears, and scowling face",
        "a photo of a chow chow, a fluffy cinnamon-red or black compact dog with thick fuzzy fur and curled tail over its back",
    ],
    "Pembroke": [
        "a photo of a Pembroke Welsh corgi, a low-slung long-bodied herding dog with short stubby legs, big upright fox-like ears, and red-and-white coat",
        "a photo of a Pembroke Welsh corgi, a cheerful short-legged fox-faced corgi with fluffy white chest and virtually no tail",
    ],
    "toy_poodle": [
        "a photo of a toy poodle, a tiny refined curly-coated dog with dense fluffy woolly curls, slender muzzle, and drooping feathered ears",
        "a photo of a toy poodle, a miniature white, apricot, or black curly-furred companion dog with rounded pom-pom styling",
    ],
    "Mexican_hairless": [
        "a photo of a Mexican hairless Xoloitzcuintli dog, a sleek completely hairless dark slate-grey athletic dog with smooth bare skin and tall bat-like ears",
        "a photo of a Mexican hairless dog, a slender primitive breed with smooth hairless dark body, wrinkled brow, and almond eyes",
    ],
}


def clean_dog_name(raw: str) -> str:
    return raw.replace("_", " ")


def main():
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/dogs_kspr_probe")
    out_dir = probe_dir / "atlas_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((probe_dir / "meta.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in meta["categories"]]
    b_idx, n_idx = meta["base_indices"], meta["novel_indices"]
    base_names = [names[i] for i in b_idx]

    tr = np.load(probe_dir / "train_base_crops.npz")
    va = np.load(probe_dir / "val_all_crops.npz")
    tr_f, tr_y = tr["feats"].astype(np.float32), tr["labels"].astype(np.int64)
    va_f, va_y = va["feats"].astype(np.float32), va["labels"].astype(np.int64)
    print(f"[Stanford Dogs] Base train: {tr_f.shape} ({len(b_idx)} Base) | Held-out val: {va_f.shape} ({len(n_idx)} Novel)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    base_vis = {}
    for bi in b_idx:
        c = tr_f[tr_y == bi].mean(axis=0)
        base_vis[names[bi]] = c / np.linalg.norm(c)
    all_base_mat = np.stack([base_vis[bn] for bn in base_names], axis=0)
    bname_to_pos = {bn: i for i, bn in enumerate(base_names)}

    dog_factors = {n: infer_dog_factors(n) for n in names}
    factor_to_base = defaultdict(list)
    for bn in base_names:
        for f in dog_factors[bn]:
            factor_to_base[f].append(bn)

    atlas = {}
    for fac, blist in sorted(factor_to_base.items()):
        if len(blist) < 2:
            continue
        pids = [bname_to_pos[bn] for bn in blist]
        nids = [i for i in range(len(base_names)) if i not in set(pids)]
        pos_mat, neg_mat = all_base_mat[pids], all_base_mat[nids]

        cands = DOG_FACTOR_PATTERNS.get(fac, []) + GENERIC_DOG_FILLERS
        embs = encode_texts_clip(model, [f"a photo of a dog, {p}" for p in cands], device)
        ranked = []
        for pat, emb in zip(cands, embs):
            ps, ns = float((pos_mat @ emb).mean()), float((neg_mat @ emb).mean())
            ranked.append({
                "visual_pattern": pat,
                "atlas_weight_eq4": ps - ns,
                "mean_base_vis_sim": ps,
                "mean_neg_base_sim": ns,
                "base_support_count": len(blist),
            })
        ranked.sort(key=lambda x: x["atlas_weight_eq4"], reverse=True)
        atlas[fac] = {"num_base_classes": len(blist), "base_classes": blist, "ranked_visual_patterns": ranked}

    (out_dir / "dogs_correlation_atlas.json").write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    n_pos = sum(1 for v in atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] > 0)
    n_neg = sum(1 for v in atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] <= 0)
    print(f"[Atlas Mined] {len(atlas)} canine factors grounded on 90 Base breeds | {n_pos} pos-lift kept, {n_neg} rejected.")

    rng = random.Random(42)
    fkeys = sorted(atlas.keys())
    skeys = fkeys.copy()
    while any(a == b for a, b in zip(fkeys, skeys)):
        rng.shuffle(skeys)
    shuf_atlas = {k: atlas[sk] for k, sk in zip(fkeys, skeys)}

    p_base = encode_texts_clip(model, [f"a photo of a {clean_dog_name(n)}, a type of dog." for n in names], device)

    def build_sym_atlas(atlas_obj: dict) -> np.ndarray:
        out = np.zeros((len(names), 512), dtype=np.float32)
        for i, n in enumerate(names):
            cn = clean_dog_name(n)
            cands = []
            for fac in dog_factors[n]:
                if fac in atlas_obj:
                    for e in [x for x in atlas_obj[fac]["ranked_visual_patterns"] if x["atlas_weight_eq4"] > 0][:2]:
                        cands.append((f"a photo of a {cn}, {e['visual_pattern']}", e["atlas_weight_eq4"]))
            if not cands:
                out[i] = p_base[i]
                continue
            cands.sort(key=lambda x: x[1], reverse=True)
            cands = cands[:6]
            embs = encode_texts_clip(model, [t for t, _ in cands], device)
            w = np.array([x[1] for x in cands], dtype=np.float32)
            w /= w.sum()
            v = (embs * w[:, None]).sum(axis=0)
            out[i] = v / np.linalg.norm(v)
        return out

    p_shuf = build_sym_atlas(shuf_atlas)
    p_atlas = build_sym_atlas(atlas)

    p_direct = p_base.copy()
    p_stage5 = p_atlas.copy()
    for ni in n_idx:
        e_d = encode_texts_clip(model, DIRECT_LLM_DOGS_30[names[ni]], device).mean(axis=0)
        e_d /= np.linalg.norm(e_d)
        p_direct[ni] = e_d
        v = 0.6 * p_atlas[ni] + 0.4 * e_d
        p_stage5[ni] = v / np.linalg.norm(v)

    nov_mask_va = np.isin(va_y, n_idx)
    va_f_nov = va_f[nov_mask_va]
    n_map = {orig: i for i, orig in enumerate(n_idx)}
    va_y_nov = np.array([n_map[y] for y in va_y[nov_mask_va]], dtype=np.int64)

    print("\n" + "=" * 108)
    print("STANFORD DOGS CROSS-DOMAIN FINE-GRAINED BENCHMARK (90 Base -> 30 Novel, Held-out 9,856 val crops)")
    print("=" * 108)
    print(f"{'Method':44s} | {'120w Base':>9s} | {'120w Nov':>8s} | {'120w All':>8s} | {'30w Nov':>8s} | {'d(30w)':>7s}")
    print("-" * 108)
    res = {}
    b0_30 = None
    for nm, mat in [
        ("0_Photo_Baseline (a photo of a {c}, dog)", p_base),
        ("1_R7_Shuffled_Atlas_Sym (Mismatched)", p_shuf),
        ("2_Direct_LLM_Pure (No Base Img, No Atlas)", p_direct),
        ("3_KSPR_Text_Atlas_Sym (Base->Novel Only)", p_atlas),
        ("4_KSPR_Stage5_Atlas+LLM_Sym (Full Text)", p_stage5),
    ]:
        r = eval_score_matrix(va_f @ mat.T, va_y, b_idx, n_idx)
        acc30 = 100.0 * ((va_f_nov @ mat[n_idx].T).argmax(axis=1) == va_y_nov).mean()
        if b0_30 is None:
            b0_30 = acc30
        res[nm] = {
            "all_base_top1": r["base"]["macro_top1"],
            "all_novel_top1": r["novel"]["macro_top1"],
            "all_top1": r["all"]["macro_top1"],
            "novel_30way_top1": float(acc30),
        }
        print(
            f"{nm:44s} | {r['base']['macro_top1']:8.2f}% | {r['novel']['macro_top1']:7.2f}% | "
            f"{r['all']['macro_top1']:7.2f}% | {acc30:7.2f}% | {acc30-b0_30:+6.2f}%"
        )
    (out_dir / "dogs_kspr_vs_direct_llm_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
