#!/usr/bin/env python3
"""
Cross-Domain Fine-Grained Validation on Stanford Cars (146 Base -> 50 Novel, 8,144 GT crops):
  Direct-LLM Per-Class Descriptions (No Base Images, No Atlas)
  vs.
  KSPR Base-Image-Grounded Automotive-Structural Correlation Atlas Transfer (Algorithm 1)

Strict Zero-Leakage Protocol:
  - Stage 2 & 3 (Visual Grounding & Correlation Atlas Mining) use ONLY the 146 Base classes'
    4,235 train2017 crops. ZERO unseen images ever touched!
  - Evaluation is strictly on held-out val2017 (3,909 crops across all 196 car models).
"""

import json
import random
import re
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

CAR_FACTOR_PATTERNS: Dict[str, List[str]] = {
    "body_suv": [
        "a tall boxy sport utility vehicle with high ground clearance, roof rails, and large rugged tires",
        "a four-door elevated SUV with upright rear tailgate, flared wheel arches, and bold front grille",
        "a sturdy high-riding utility crossover with spacious greenhouse and tall vertical stance",
    ],
    "body_sedan": [
        "a classic three-box four-door passenger sedan with distinct hood, cabin, and rear trunk deck",
        "a sleek low-slung four-door saloon with balanced proportions and smooth side beltline",
        "a mainstream or executive four-door sedan with framed side windows and clean horizontal profile",
    ],
    "body_coupe": [
        "a low sleek two-door coupe with long sculpted hood, sloping fastback roofline, and wide stance",
        "a sporty two-door hardtop with aggressive aerodynamics, flared rear fenders, and low profile",
        "a streamlined two-door performance car with tight cabin greenhouse and large alloy wheels",
    ],
    "body_convertible": [
        "an open-top two-door convertible roadster with retracted roof, low windshield, and exposed cabin seats",
        "a sleek drop-top cabriolet with flat rear tonneau deck and sporty open-air silhouette",
        "a stylish convertible car with soft-top or open roof and low wide proportions",
    ],
    "body_hatchback": [
        "a compact stubby two-box hatchback with steep rear liftgate, short overhangs, and upright cabin",
        "a nimble city hatchback with rounded or angular rear hatch and compact wheelbase",
        "a practical small five-door or three-door hatchback with tall roofline and compact proportions",
    ],
    "body_van_minivan": [
        "a tall boxy long-wheelbase utility or passenger van with flat vertical sides and sliding doors",
        "a high-roof commercial cargo or passenger van with short stubby hood and massive boxy rear cabin",
        "a spacious rectangular van with large side panels, tall windshield, and upright rear doors",
    ],
    "body_pickup": [
        "a rugged pickup truck with separate cab and open rectangular rear cargo bed",
        "a heavy-duty utility truck with high suspension, bold chrome grille, and large off-road wheels",
    ],
    "body_wagon": [
        "an elongated station wagon with extended flat roofline over a large rear cargo window",
    ],
    "seg_supercar_exotic": [
        "an ultra-low wedge-shaped exotic supercar with aggressive side air intakes, sharp angular bodywork, and wide rear tires",
        "a mid-engine performance supercar with dramatic sculpted aerodynamic vents, low nose, and massive diffuser",
        "a sleek exotic sports car with razor-sharp headlights, low wide track, and bold supercar stance",
    ],
    "seg_luxury_executive": [
        "a stately full-size luxury flagship with imposing upright chrome grille, long refined hood, and elegant formal proportions",
        "a prestigious executive automobile with polished metallic trim, long wheelbase, and dignified boxy or sculpted styling",
        "an opulent chauffeur-grade luxury car with gleaming chrome accents and regal upright front fascia",
    ],
    "seg_offroad_boxy": [
        "a rugged boxy off-road 4x4 with flat vertical windshield, square fender flares, and heavy-duty stance",
        "a utilitarian trail-ready SUV with upright rectangular proportions, chunky tires, and bold vertical grille slots",
        "a tough angular off-roader with high bumper clearance and squared-off roof silhouette",
    ],
    "seg_compact_urban": [
        "a tiny playful urban subcompact car with short stubby hood, cute rounded headlights, and tight footprint",
        "a small agile economy city car with short overhang, upright glasshouse, and compact wheels",
    ],
    "seg_commercial_van": [
        "a utilitarian high-roof white or silver commercial fleet van with plain flat body panels and tall slab sides",
        "a heavy-duty boxy cargo van with black plastic bumpers and towering rectangular roofline",
    ],
    "seg_sport_performance": [
        "an athletic performance car with large multi-spoke alloy rims, low ground-hugging bumper, and sporty rear spoiler",
        "a dynamic sports machine with aggressive front splitter, dual exhausts, and taut muscular fenders",
    ],
    "era_1990s_retro": [
        "a classic 1990s vintage automobile with boxy rectilinear panels, flat glass, and simple rectangular headlights",
        "an older 1990s retro car with crisp straight beltlines, black side molding strips, and period alloy wheels",
    ],
    "era_2000s_mid": [
        "a 2000s-era vehicle with smooth rounded body contours, large clear-lens headlights, and clean mid-2000s styling",
    ],
    "era_2010s_modern": [
        "a modern sculpted 2010s automobile with sharp creased character lines, swept-back projector headlights, and bold grille",
        "a contemporary aerodynamic vehicle with sleek LED-era lighting, large sculpted alloy wheels, and taut sheet metal",
    ],
}

GENERIC_CAR_FILLERS = [
    "which is a motorized passenger vehicle manufactured by an automotive company",
    "which is a four-wheeled automobile driven on paved public roads",
    "which can be purchased at car dealerships in multiple exterior paint colors",
    "which is a transportation machine photographed outdoors or in a parking lot",
]


def infer_car_factors(name: str) -> List[str]:
    low = name.lower()
    facs = []
    # Body type
    if "suv" in low:
        facs.append("body_suv")
    if "sedan" in low:
        facs.append("body_sedan")
    if "coupe" in low or "superleggera" in low or "zr1" in low or "gt-r" in low:
        facs.append("body_coupe")
    if "convertible" in low or "roadster" in low or "spyder" in low or "cabriolet" in low:
        facs.append("body_convertible")
    if "hatchback" in low:
        facs.append("body_hatchback")
    if "van" in low or "minivan" in low or "sprinter" in low:
        facs.append("body_van_minivan")
    if "cab" in low or "pickup" in low or "truck" in low or "ram" in low and "van" not in low:
        facs.append("body_pickup")
    if "wagon" in low:
        facs.append("body_wagon")

    # Segment
    if any(k in low for k in ["lamborghini", "ferrari", "bugatti", "mclaren", "spyker", "aston martin", "audi r8", "corvette", "viper", "gt-r", "porsche"]):
        facs.append("seg_supercar_exotic")
        facs.append("seg_sport_performance")
    if any(k in low for k in ["rolls-royce", "maybach", "bentley", "s-class", "e-class", "7 series", "a8", "town car", "jaguar", "cadillac", "bmw 6", "mercedes-benz"]):
        facs.append("seg_luxury_executive")
    if any(k in low for k in ["jeep", "land rover", "hummer", "4runner", "sequoia", "yukon", "expedition", "durango", "xc90", "tribute"]):
        facs.append("seg_offroad_boxy")
    if any(k in low for k in ["mini ", "smart ", "fiat", "beetle", "golf", "leaf", "juke", "scion", "fit", "fiesta", "accent", "c30", "sx4"]):
        facs.append("seg_compact_urban")
    if any(k in low for k in ["sprinter", "nv passenger", "cargo van", "express", "e-series", "savana", "econoline"]):
        facs.append("seg_commercial_van")
    if any(k in low for k in ["coupe", "convertible", "roadster", "type r", "type-s", "lancer", "240sx", "sl-class", "panamera", "model s"]):
        if "seg_sport_performance" not in facs:
            facs.append("seg_sport_performance")

    # Era from year
    m = re.search(r"(19\d\d|20\d\d)", name)
    if m:
        yr = int(m.group(1))
        if yr <= 1999:
            facs.append("era_1990s_retro")
        elif yr <= 2008:
            facs.append("era_2000s_mid")
        else:
            facs.append("era_2010s_modern")

    if not facs:
        facs.append("body_sedan")
    return list(dict.fromkeys(facs))


def generate_direct_llm_car_desc(name: str) -> List[str]:
    """Fair, high-quality direct per-class automotive descriptions (NO Base images, NO Atlas)."""
    low = name.lower()
    m = re.search(r"(19\d\d|20\d\d)", name)
    yr = m.group(1) if m else ""
    brand = name.split()[0]

    # Specific iconic visual cues per make/model (what a strong LLM naturally writes directly)
    specifics = {
        "jeep wrangler": "an iconic boxy off-road Jeep with round headlights, seven-slot vertical grille, and exposed fender flares",
        "jeep liberty": "a compact upright Jeep SUV with seven vertical grille slots, square wheel arches, and boxy rear hatch",
        "jeep patriot": "a small squared-off Jeep crossover with round headlights, seven-slot front grille, and flat roof",
        "lamborghini aventador": "an extreme razor-edged mid-engine supercar with hexagonal air intakes, scissor doors, and low wedge silhouette",
        "lamborghini diablo": "a classic wide 2000s wedge supercar with low nose, dramatic side ducts, and tall rear wing",
        "lamborghini gallardo": "a compact angular V10 Italian supercar with sharp rectangular headlights and large rear diffuser",
        "lamborghini reventon": "a stealth-fighter-inspired matte-angular Lamborghini coupe with sharp polygonal bodywork",
        "land rover lr2": "a refined boxy British compact SUV with clamshell hood, rectangular mesh grille, and upright glasshouse",
        "land rover range rover": "a prestigious large square luxury SUV with floating roof pillars, rectangular headlights, and bold mesh grille",
        "lincoln town car": "a long traditional American luxury sedan with vertical waterfall chrome grille and formal boxy trunk",
        "mini cooper": "a tiny retro British roadster with big round headlights, chrome-rimmed grille, and open two-seat cabin",
        "maybach landaulet": "an ultra-long opulent luxury limousine with retractable rear soft-top roof and massive chrome grille",
        "mazda tribute": "a practical midsize boxy SUV with five-point Mazda grille, clean side cladding, and upright tailgate",
        "mclaren mp4-12c": "a sleek aerodynamic British supercar with sculpted boomerang side air intakes and curved glass canopy",
        "mercedes-benz 300-class": "a classic 1990s boxy German luxury convertible with wide horizontal slatted chrome grille and flat hood",
        "mercedes-benz c-class": "a compact modern German luxury sedan with star emblem grille, sharp creased flanks, and sporty proportions",
        "mercedes-benz e-class": "a midsize executive German sedan with twin-element angular headlights, chrome grille, and taut sculpted profile",
        "mercedes-benz s-class": "a flagship full-size luxury sedan with sweeping hood, prominent chrome-slatted grille, and long elegant body",
        "mercedes-benz sl-class": "a sleek long-hood German luxury coupe with single-bar star grille and wide sculpted rear haunches",
        "mercedes-benz sprinter": "a towering tall-roof commercial van with steep windshield, massive flat cargo sides, and star badge grille",
        "mitsubishi lancer": "a sporty compact Japanese sedan with aggressive trapezoidal shark-nose grille and sharp angled headlights",
        "nissan 240sx": "a sleek low 1990s Japanese rear-wheel-drive sports coupe with smooth nose and clean fastback roofline",
        "nissan juke": "a quirky compact crossover hatchback with frog-like high-mounted lights, circular lower lamps, and bulbous fenders",
        "nissan leaf": "a compact rounded electric hatchback with smooth grille-less nose, tall swept-back headlights, and vertical taillights",
        "nissan nv": "a massive long-nosed boxy commercial passenger van with big pickup-style chrome grille and tall flat roof",
        "plymouth neon": "a compact rounded late-1990s coupe with oval headlights, smooth aerodynamic nose, and simple budget styling",
        "porsche panamera": "a wide low-slung four-door luxury fastback sports sedan with rounded Porsche frog-eye headlights and sloping hatch rear",
        "ram c/v": "a boxy compact commercial cargo minivan with crosshair Ram grille and solid metal rear side panels",
        "rolls-royce ghost": "a stately British ultra-luxury sedan with towering vertical Pantheon chrome grille and rectangular headlights",
        "rolls-royce phantom drophead": "a grand open-top ultra-luxury convertible with massive vertical chrome grille, brushed steel hood, and rear-hinged doors",
        "rolls-royce phantom": "a monumental boxy flagship luxury saloon with massive vertical temple grille and imposing flat-sided proportions",
        "scion xd": "a chunky compact five-door hatchback with stubby nose, thick rear roof pillars, and boxy urban stance",
        "spyker c8": "an exotic bespoke Dutch sports car with wide oval air-intake grille, sculpted aluminum vents, and dramatic curved fenders",
        "suzuki aerio": "a tall compact economy sedan with steep windshield, short hood, and high-roofed practical silhouette",
        "suzuki kizashi": "a sleek sculpted midsize Japanese sedan with honeycomb grille, muscular fender arches, and dual exhaust tips",
        "suzuki sx4": "a compact tall-roofed small car with triangular front quarter windows and clean practical proportions",
        "tesla model s": "a sleek modern luxury electric fastback sedan with smooth oval nose cone, flush door handles, and wide athletic stance",
        "toyota 4runner": "a rugged body-on-frame midsize SUV with muscular flared wheel wells, chunky upright front end, and high clearance",
        "toyota camry": "a mainstream midsize four-door sedan with crisp horizontal grille, clean balanced proportions, and conservative trunk",
        "toyota corolla": "a compact everyday four-door sedan with tidy proportions, simple horizontal grille, and smooth practical styling",
        "toyota sequoia": "a massive full-size three-row SUV with broad chrome grille, towering stance, and long boxy body",
        "volkswagen beetle": "an unmistakable rounded retro hatchback with semicircular domed roofline, circular headlights, and bulbous fenders",
        "volkswagen golf": "a classic compact German hatchback with thick angled C-pillar, clean horizontal grille, and upright rear hatch",
        "volvo 240": "an iconic ultra-boxy 1990s Swedish sedan with flat vertical grille, rectangular headlights, and straight squared trunk",
        "volvo c30": "a sleek sporty Swedish compact hatchback with wide shoulders and distinctive all-glass rear hatch",
        "volvo xc90": "a refined midsize Swedish luxury SUV with diagonal slash grille emblem, pronounced shoulder line, and upright taillights",
        "smart fortwo": "a tiny ultra-short two-seat microcar convertible with exposed contrasting safety cell frame and stubby micro wheels",
    }

    spec = None
    for k, v in specifics.items():
        if k in low:
            spec = v
            break
    if spec is None:
        spec = f"a {name} passenger vehicle with distinctive {brand} front grille and body proportions"

    return [
        f"a photo of a {name}, {spec}",
        f"an exterior photograph of a {name} showing its front fascia, headlights, side profile, and alloy wheels",
        f"a clear street or dealership photo of a {yr} {brand} {name.replace(brand, '').strip()} automobile",
    ]


def main():
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/cars_kspr_probe")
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
    print(f"[Stanford Cars] Base train: {tr_f.shape} ({len(b_idx)} Base) | Held-out val: {va_f.shape} ({len(n_idx)} Novel)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    # 1. Base visual centroids (STRICTLY 146 Base classes from train2017 ONLY!)
    base_vis = {}
    for bi in b_idx:
        c = tr_f[tr_y == bi].mean(axis=0)
        base_vis[names[bi]] = c / np.linalg.norm(c)
    all_base_mat = np.stack([base_vis[bn] for bn in base_names], axis=0)
    bname_to_pos = {bn: i for i, bn in enumerate(base_names)}

    car_factors = {n: infer_car_factors(n) for n in names}
    factor_to_base = defaultdict(list)
    for bn in base_names:
        for f in car_factors[bn]:
            factor_to_base[f].append(bn)

    # 2. STAGE 2 & 3: STRICTLY BASE-ONLY DIFFERENTIAL VISUAL LIFT ATLAS MINING
    atlas = {}
    for fac, blist in sorted(factor_to_base.items()):
        if len(blist) < 2:
            continue
        pids = [bname_to_pos[bn] for bn in blist]
        nids = [i for i in range(len(base_names)) if i not in set(pids)]
        pos_mat, neg_mat = all_base_mat[pids], all_base_mat[nids]

        cands = CAR_FACTOR_PATTERNS.get(fac, []) + GENERIC_CAR_FILLERS
        embs = encode_texts_clip(model, [f"a photo of a car, {p}" for p in cands], device)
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

    (out_dir / "cars_correlation_atlas.json").write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    n_pos = sum(1 for v in atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] > 0)
    n_neg = sum(1 for v in atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] <= 0)
    print(f"[Atlas Mined] {len(atlas)} automotive factors grounded on 146 Base cars | {n_pos} pos-lift kept, {n_neg} rejected.")

    # R7 Shuffled Atlas
    rng = random.Random(42)
    fkeys = sorted(atlas.keys())
    skeys = fkeys.copy()
    while any(a == b for a, b in zip(fkeys, skeys)):
        rng.shuffle(skeys)
    shuf_atlas = {k: atlas[sk] for k, sk in zip(fkeys, skeys)}

    # Prototypes
    p_base = encode_texts_clip(model, [f"a photo of a {n}, a type of car." for n in names], device)

    def build_sym_atlas(atlas_obj: dict) -> np.ndarray:
        out = np.zeros((len(names), 512), dtype=np.float32)
        for i, n in enumerate(names):
            cands = []
            for fac in car_factors[n]:
                if fac in atlas_obj:
                    for e in [x for x in atlas_obj[fac]["ranked_visual_patterns"] if x["atlas_weight_eq4"] > 0][:2]:
                        cands.append((f"a photo of a {n}, {e['visual_pattern']}", e["atlas_weight_eq4"]))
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
        e_d = encode_texts_clip(model, generate_direct_llm_car_desc(names[ni]), device).mean(axis=0)
        e_d /= np.linalg.norm(e_d)
        p_direct[ni] = e_d
        v = 0.6 * p_atlas[ni] + 0.4 * e_d
        p_stage5[ni] = v / np.linalg.norm(v)

    nov_mask_va = np.isin(va_y, n_idx)
    va_f_nov = va_f[nov_mask_va]
    n_map = {orig: i for i, orig in enumerate(n_idx)}
    va_y_nov = np.array([n_map[y] for y in va_y[nov_mask_va]], dtype=np.int64)

    print("\n" + "=" * 108)
    print("STANFORD CARS CROSS-DOMAIN FINE-GRAINED BENCHMARK (146 Base -> 50 Novel, Held-out 3,909 val crops)")
    print("=" * 108)
    print(f"{'Method':44s} | {'196w Base':>9s} | {'196w Nov':>8s} | {'196w All':>8s} | {'50w Nov':>8s} | {'d(50w)':>7s}")
    print("-" * 108)
    res = {}
    b0_50 = None
    for nm, mat in [
        ("0_Photo_Baseline (a photo of a {c}, car)", p_base),
        ("1_R7_Shuffled_Atlas_Sym (Mismatched)", p_shuf),
        ("2_Direct_LLM_Pure (No Base Img, No Atlas)", p_direct),
        ("3_KSPR_Text_Atlas_Sym (Base->Novel Only)", p_atlas),
        ("4_KSPR_Stage5_Atlas+LLM_Sym (Full Text)", p_stage5),
    ]:
        r = eval_score_matrix(va_f @ mat.T, va_y, b_idx, n_idx)
        acc50 = 100.0 * ((va_f_nov @ mat[n_idx].T).argmax(axis=1) == va_y_nov).mean()
        if b0_50 is None:
            b0_50 = acc50
        res[nm] = {
            "all_base_top1": r["base"]["macro_top1"],
            "all_novel_top1": r["novel"]["macro_top1"],
            "all_top1": r["all"]["macro_top1"],
            "novel_50way_top1": float(acc50),
        }
        print(
            f"{nm:44s} | {r['base']['macro_top1']:8.2f}% | {r['novel']['macro_top1']:7.2f}% | "
            f"{r['all']['macro_top1']:7.2f}% | {acc50:7.2f}% | {acc50-b0_50:+6.2f}%"
        )
    (out_dir / "cars_kspr_vs_direct_llm_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
