#!/usr/bin/env python3
"""
UECFOOD256 Full Revision Experiment (204 Base -> 52 Novel):
  1. New-Mechanism KSPR (Differential Visual Lift > 0 + Explicit Correlation Atlas + Stage 5)
  2. R7-1 Ablation: Simple Base-Category Retrieval (NO explicit cue->attribute edges!)
  3. R5-M2d Ablation: Direct-LLM Per-Class Descriptions (NO Base images, NO Atlas!)
  4. R7 Counterfactual: Shuffled Atlas (mismatched culinary edges)
  5. R3-5 Prototype Quality: Cosine similarity to Oracle unseen visual centroids + Margin
  6. Exports 256-class .npy prototype caches for official N_CLIFF_UEC 5,742-img detector eval!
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

# =============================================================================
# STAGE 1: CULINARY-PHYSICAL FACTOR ONTOLOGY (204 Base + 52 Novel)
# =============================================================================
FOOD_FACTOR_PATTERNS: Dict[str, List[str]] = {
    "cook_deep_fried": [
        "which has a crisp golden-brown deep-fried breaded or battered crust",
        "which shows crunchy textured fried exterior with warm amber oil sheen",
        "which consists of golden fried pieces arranged neatly on a plate or bowl",
    ],
    "cook_stir_fried": [
        "which has glossy oil-coated stir-fried ingredients tossed evenly together",
        "which shows colorful pan-fried pieces with light sear marks and savory sheen",
        "which is a freshly stir-fried dish with mixed tender textures in a serving dish",
    ],
    "cook_simmered_stewed": [
        "which has tender braised or simmered ingredients bathed in rich dark savory sauce",
        "which shows glossy slow-cooked stewed chunks in a deep ceramic bowl",
        "which has soft glistening simmered food textures coated in thickened glaze or broth",
    ],
    "cook_grilled_roasted": [
        "which has charred caramelized grill marks and glossy roasted brown surface",
        "which shows juicy browned seared meat or fish with appetizing smoky glaze",
        "which has crisp roasted exterior browning and savory meat texture",
    ],
    "cook_boiled_soup": [
        "which is served in a deep bowl filled with steaming savory liquid broth",
        "which shows floating tender ingredients submerged in clear, amber, or rich soup",
        "which has glistening liquid soup surface with chopped scallions or herbs",
    ],
    "cook_raw_cold": [
        "which features fresh chilled uncooked slices or crisp cool ingredients neatly plated",
        "which shows clean bright natural fresh food colors without cooked browning",
    ],
    "cook_baked_toasted": [
        "which has warm golden-brown baked bread crust and soft airy interior crumb",
        "which shows crisp toasted edges and neat bakery pastry contours",
        "which is a freshly baked bread or pastry item with lightly browned surface",
    ],
    "cook_steamed_wrapped": [
        "which is neatly shaped, folded, or wrapped into a compact bite-sized bundle",
        "which has smooth soft steamed or hand-pressed exterior form",
    ],
    "arch_rice_bowl": [
        "which is served over a generous bed of fluffy steamed white or seasoned rice in a bowl",
        "which features savory toppings arranged directly atop cooked rice grains",
        "which is a hearty Asian rice bowl dish showing visible rice and flavorful topping",
    ],
    "arch_noodle_dish": [
        "which features long tangled wheat, rice, or pasta noodles coiled in a bowl or plate",
        "which shows glossy cooked noodle strands topped with savory meat, sauce, or greens",
        "which is a full noodle dish with clearly visible long noodle strands and garnish",
    ],
    "arch_curry_sauce": [
        "which is coated in thick aromatic golden-yellow or rich spiced brown curry sauce",
        "which shows creamy vibrant spiced curry gravy pooling around tender ingredients",
    ],
    "arch_meat_cutlet_steak": [
        "which features thick sliced or whole hearty cooked meat with rich brown crust",
        "which shows savory tender meat portions garnished with sauce or shredded cabbage",
    ],
    "arch_seafood_fish": [
        "which features flaky cooked fish, glossy glazed seafood, or crisp fried shellfish",
        "which shows distinct marine seafood texture neatly arranged for serving",
    ],
    "arch_bread_sandwich": [
        "which features sliced bread, crusty loaf, or ring-shaped baked dough with fillings",
        "which shows crisp golden baked bread layers held neatly on a plate",
    ],
    "arch_salad_greens": [
        "which features fresh vibrant green leafy vegetables or tossed chilled salad pieces",
        "which shows crisp colorful vegetable textures coated lightly in dressing or oil",
    ],
    "arch_tofu_egg": [
        "which features soft smooth pale tofu blocks or fluffy golden folded cooked egg",
        "which shows delicate silky custard-like or tender egg-and-tofu culinary texture",
    ],
    "arch_sweet_dessert": [
        "which is a smooth glossy sweet dessert or baked confection served as a treat",
        "which shows rich golden, creamy, or sweet glazed pastry dessert appearance",
    ],
}

GENERIC_FOOD_FILLERS = [
    "which is a popular food dish ordered at restaurants and eaten as a meal",
    "which is a nutritious culinary recipe prepared by chefs in a kitchen",
    "which is an everyday edible dish served at lunch or dinner time",
    "which is a well-known regional specialty enjoyed by many people",
]


def infer_food_factors(name: str) -> List[str]:
    low = name.lower()
    facs = []

    # Cooking methods
    if any(k in low for k in ["fried", "tempura", "cutlet", "katsu", "karaage", "croquette", "fritter", "nugget", "cruller", "malasada", "lumpia", "donut", "doughnut", "churro", "samosa", "spring roll", "takoyaki", "korokke", "tonkatsu"]):
        if "fried rice" not in low and "fried noodle" not in low and "stir-fried" not in low and "fried egg" not in low:
            facs.append("cook_deep_fried")
    if any(k in low for k in ["stir-fried", "stir fried", "sauteed", "saute", "fried rice", "fried noodle", "chanpuru", "nasi goreng", "yakisoba", "chow mein", "pad thai", "kinpira", "ginger pork", "fried egg"]):
        facs.append("cook_stir_fried")
    if any(k in low for k in ["simmered", "stew", "braised", "ragout", "pot au feu", "adobo", "oshiruko", "sukiyaki", "nikujaga", "oden", "curry", "seasoned beef", "mapo", "boiled", "kakuni"]):
        facs.append("cook_simmered_stewed")
    if any(k in low for k in ["grilled", "roasted", "yakitori", "kebab", "steak", "teriyaki", "eel", "unagi", "bbq", "barbecue", "dried fish", "hamburger", "hambarg", "meat loaf", "meatloaf", "sausage", "bacon", "roast"]):
        facs.append("cook_grilled_roasted")
    if any(k in low for k in ["soup", "miso", "minestrone", "pot au feu", "laksa", "khao soi", "ramen", "udon", "soba", "pho", "oshiruko", "congee", "porridge", "broth", "chowder"]):
        facs.append("cook_boiled_soup")
    if any(k in low for k in ["sashimi", "sushi", "salad", "cold tofu", "raw", "carpaccio", "ceviche", "tartare", "cold "]):
        facs.append("cook_raw_cold")
    if any(k in low for k in ["bread", "toast", "bagel", "sandwich", "cake", "pie", "pizza", "croissant", "muffin", "roll", "bun", "waffle", "pancake", "crepe", "pastry", "cookie", "tart", "moon cake", "malasada", "cruller"]):
        facs.append("cook_baked_toasted")
    if any(k in low for k in ["rice ball", "onigiri", "laulau", "dumpling", "gyoza", "dim sum", "bao", "shumai", "lumpia", "spring roll", "burrito", "taco", "wrap", "steamed", "hainan"]):
        facs.append("cook_steamed_wrapped")

    # Dish architecture
    if any(k in low for k in ["rice", "bowl", "don", "curry", "nasi", "risotto", "paella", "pilaf", "bibimbap", "biryani", "omurice", "sushi"]):
        facs.append("arch_rice_bowl")
    if any(k in low for k in ["noodle", "udon", "ramen", "soba", "spaghetti", "pasta", "macaroni", "yakisoba", "laksa", "khao soi", "pho", "pad thai", "vermicelli", "lasagna"]):
        facs.append("arch_noodle_dish")
    if any(k in low for k in ["curry", "khao soi", "laksa", "ragout"]):
        facs.append("arch_curry_sauce")
    if any(k in low for k in ["pork", "beef", "chicken", "lamb", "duck", "meat", "steak", "cutlet", "katsu", "yakitori", "kebab", "sausage", "ham", "bacon", "adobo", "laulau"]):
        facs.append("arch_meat_cutlet_steak")
    if any(k in low for k in ["fish", "eel", "shrimp", "prawn", "crab", "salmon", "tuna", "sashimi", "sushi", "oyster", "clam", "squid", "octopus", "tempura", "seafood", "mackerel"]):
        facs.append("arch_seafood_fish")
    if any(k in low for k in ["bread", "toast", "bagel", "sandwich", "burger", "hot dog", "pizza", "cruller", "malasada"]):
        facs.append("arch_bread_sandwich")
    if any(k in low for k in ["salad", "spinach", "vegetable", "cabbage", "broccoli", "chanpuru", "greens", "bean sprout"]):
        facs.append("arch_salad_greens")
    if any(k in low for k in ["tofu", "omelet", "egg", "tamago", "chawanmushi"]):
        facs.append("arch_tofu_egg")
    if any(k in low for k in ["pudding", "cake", "oshiruko", "malasada", "french toast", "kaya toast", "ice cream", "parfait", "tart", "pie", "cookie", "sweet", "dessert", "cruller", "pancake", "waffle", "crepe"]):
        facs.append("arch_sweet_dessert")

    if not facs:
        facs.append("cook_stir_fried")
    return list(dict.fromkeys(facs))


# =============================================================================
# FAIR CONTROL (R5-M2d): DIRECT-LLM VISUAL DESCRIPTIONS FOR ALL 52 UNSEEN DISHES
# (High-quality culinary descriptions, NO Base images, NO Correlation Atlas!)
# =============================================================================
DIRECT_LLM_UEC_52: Dict[str, List[str]] = {
    "eels on rice": [
        "a photo of eels on rice, grilled glossy brown glazed unagi eel fillets laid neatly over white steamed rice in a bowl",
        "a photo of eels on rice, caramelized sweet soy-glazed grilled eel pieces served in a Japanese donburi bowl",
    ],
    "tempura bowl": [
        "a photo of a tempura bowl, crispy light golden battered fried shrimp and vegetables piled atop steamed white rice",
        "a photo of a tempura bowl, crunchy deep-fried tempura pieces drizzled with dark savory sauce in a ceramic rice bowl",
    ],
    "sandwiches": [
        "a photo of sandwiches, sliced bread triangles layered with fresh lettuce, tomato, cheese, egg, or deli meat",
        "a photo of sandwiches, neatly cut bread slices stacked with colorful savory fillings on a plate",
    ],
    "udon noodle": [
        "a photo of udon noodle, thick chewy white Japanese wheat noodles submerged in clear amber broth with green scallions",
        "a photo of udon noodle, plump smooth white noodles served hot in a deep ceramic soup bowl with toppings",
    ],
    "tensin noodle": [
        "a photo of tensin noodle, Chinese-Japanese noodles topped with a fluffy round crab omelet glazed in thick amber gravy",
        "a photo of tensin noodle, a bowl of savory noodle soup crowned with a glossy golden folded egg omelet",
    ],
    "fried noodle": [
        "a photo of fried noodle, glossy brown stir-fried wheat noodles tossed with shredded cabbage, pork, and carrots",
        "a photo of fried noodle, pan-fried savory yakisoba noodles garnished with pickled red ginger on a plate",
    ],
    "spaghetti": [
        "a photo of spaghetti, long slender golden pasta strands twirled on a plate coated in rich red tomato or creamy sauce",
        "a photo of spaghetti, Italian pasta topped with savory meat sauce, herbs, or grated cheese",
    ],
    "sauteed spinach": [
        "a photo of sauteed spinach, tender dark emerald-green wilted spinach leaves glistening with light oil on a plate",
        "a photo of sauteed spinach, pan-fried leafy green spinach often speckled with garlic, butter, or bacon bits",
    ],
    "miso soup": [
        "a photo of miso soup, a small lacquer bowl of cloudy warm golden-brown broth with floating white tofu cubes and dark seaweed",
        "a photo of miso soup, traditional Japanese savory fermented soybean broth garnished with chopped green scallions",
    ],
    "omelet": [
        "a photo of an omelet, a smooth plump golden-yellow folded egg pillow resting neatly on a plate",
        "a photo of an omelet, soft cooked beaten eggs folded into an oval crescent often drizzled with red ketchup",
    ],
    "seasoned beef with potatoes": [
        "a photo of seasoned beef with potatoes, tender simmered chunks of yellow potato, sliced beef, and carrots in glossy soy broth",
        "a photo of seasoned beef with potatoes, home-style Japanese nikujaga stew served in a shallow ceramic bowl",
    ],
    "hambarg steak": [
        "a photo of hambarg steak, a thick oval browned Japanese ground meat patty topped with glossy dark demi-glace sauce",
        "a photo of hambarg steak, a juicy seared Salisbury-style patty served on a sizzling plate with vegetables",
    ],
    "dried fish": [
        "a photo of dried fish, butterflied grilled salted fish with crisp charred silver-brown skin and flaky white flesh",
        "a photo of dried fish, whole split roasted himono fish laid flat on an oblong ceramic plate with grated radish",
    ],
    "ginger pork saute": [
        "a photo of ginger pork saute, thin tender slices of glossy brown ginger-soy glazed pork served beside shredded cabbage",
        "a photo of ginger pork saute, pan-seared Japanese shogayaki pork strips glistening with caramelized savory sauce",
    ],
    "yakitori": [
        "a photo of yakitori, bite-sized charred grilled chicken pieces threaded on wooden bamboo skewers with glossy glaze",
        "a photo of yakitori, smoky seared chicken skewers arranged neatly on a plate",
    ],
    "cold tofu": [
        "a photo of cold tofu, a clean snowy-white rectangular block of chilled silken tofu topped with green scallions and bonito flakes",
        "a photo of cold tofu, fresh smooth Japanese hiyayakko tofu resting in a small shallow dish",
    ],
    "simmered pork": [
        "a photo of simmered pork, thick succulent square chunks of glossy dark mahogany braised pork belly in rich soy glaze",
        "a photo of simmered pork, tender slow-braised Japanese kakuni pork gleaming with rich caramelized sauce",
    ],
    "sashimi bowl": [
        "a photo of a sashimi bowl, colorful fresh raw sliced tuna, salmon, and white fish fanned neatly over vinegared rice in a bowl",
        "a photo of a sashimi bowl, vibrant Japanese kaisendon seafood rice bowl garnished with shiso leaf and roe",
    ],
    "potato salad": [
        "a photo of potato salad, a creamy chunky mound of mashed pale yellow potatoes speckled with diced carrots, cucumber, and ham",
        "a photo of potato salad, chilled mayonnaise-dressed potato scoop served on a small dish",
    ],
    "chinese soup": [
        "a photo of chinese soup, a bowl of clear or slightly thickened golden broth with wispy egg ribbons, tofu, and vegetables",
        "a photo of chinese soup, steaming savory Asian broth garnished with green onion rings in a ceramic bowl",
    ],
    "rice ball": [
        "a photo of a rice ball, a compact triangular hand-pressed white Japanese onigiri wrapped partially in crisp dark black nori seaweed",
        "a photo of a rice ball, neat triangular white steamed rice snack resting on a plate",
    ],
    "goya chanpuru": [
        "a photo of goya chanpuru, a colorful Okinawan stir-fry of bright green sliced bitter melon rings, crumbled tofu, egg, and pork",
        "a photo of goya chanpuru, pan-fried green bitter gourd and fluffy scrambled egg pieces tossed on a dish",
    ],
    "mango pudding": [
        "a photo of mango pudding, a smooth glossy bright golden-orange molded dessert topped with fresh mango cubes or cream",
        "a photo of mango pudding, silky vibrant yellow-orange chilled fruit custard served in a dessert cup or bowl",
    ],
    "dry curry": [
        "a photo of dry curry, savory spiced dark golden-brown minced meat curry mounded over or mixed with white rice",
        "a photo of dry curry, crumbly aromatic keema-style curry dish served on a plate with rice and egg",
    ],
    "yellow curry": [
        "a photo of yellow curry, creamy bright golden-yellow Thai curry soup filled with tender chicken, potatoes, and herbs in a bowl",
        "a photo of yellow curry, rich velvety turmeric-yellow coconut curry sauce served steaming in a ceramic dish",
    ],
    "french toast": [
        "a photo of french toast, thick golden-brown pan-fried egg-soaked bread slices dusted with powdered sugar and syrup",
        "a photo of french toast, caramelized custardy toasted bread squares stacked neatly on a breakfast plate",
    ],
    "minestrone": [
        "a photo of minestrone, a hearty bowl of vibrant red-orange tomato vegetable soup packed with diced carrots, beans, and pasta",
        "a photo of minestrone, rustic Italian chunky tomato broth filled with colorful simmered vegetables",
    ],
    "pot au feu": [
        "a photo of pot au feu, large tender chunks of boiled beef, whole carrots, cabbage, and potatoes resting in clear golden broth",
        "a photo of pot au feu, French hearty simmered meat and root vegetable stew served in a deep bowl",
    ],
    "french bread": [
        "a photo of french bread, a long crisp golden-brown baguette loaf with diagonal scored crust and airy white crumb",
        "a photo of french bread, crusty sliced artisanal white bread loaf with crisp brown exterior",
    ],
    "pork loin cutlet": [
        "a photo of a pork loin cutlet, a thick crispy golden-brown panko-breaded fried pork fillet sliced into strips beside shredded cabbage",
        "a photo of a pork loin cutlet, crunchy deep-fried Japanese tonkatsu pork loin showing juicy white meat inside golden crust",
    ],
    "bagel": [
        "a photo of a bagel, a round ring-shaped dense baked bread roll with glossy golden-brown crust and central hole",
        "a photo of a bagel, chewy circular bakery bread often topped with sesame seeds or sliced with cream cheese",
    ],
    "meat loaf": [
        "a photo of meat loaf, thick hearty rectangular slices of browned baked ground meat topped with glossy red-brown glaze",
        "a photo of meat loaf, savory baked meatloaf slices served on a dinner plate with gravy or vegetables",
    ],
    "caesar salad": [
        "a photo of caesar salad, crisp green romaine lettuce leaves tossed in creamy dressing with golden toasted croutons and shaved parmesan",
        "a photo of caesar salad, fresh leafy green salad topped with crunchy bread cubes and grated white cheese",
    ],
    "oshiruko": [
        "a photo of oshiruko, a dark sweet reddish-brown azuki red bean soup in a lacquer bowl topped with toasted white mochi rice cakes",
        "a photo of oshiruko, warm Japanese sweet red bean dessert soup with puffed lightly charred mochi",
    ],
    "lamb kebabs": [
        "a photo of lamb kebabs, seared charred chunks of spiced grilled lamb threaded on metal or wooden skewers with peppers",
        "a photo of lamb kebabs, smoky roasted meat skewers served on a platter with flatbread or salad",
    ],
    "moon cake": [
        "a photo of a moon cake, a round or square glossy golden-brown baked pastry stamped with intricate embossed Chinese patterns",
        "a photo of a moon cake, a dense decorative autumn festival pastry showing dark lotus paste or egg yolk when sliced",
    ],
    "pork cutlet": [
        "a photo of a pork cutlet, crispy golden-brown deep-fried breaded pork chop sliced cleanly on a plate with dark sauce",
        "a photo of a pork cutlet, crunchy panko-crusted fried pork fillet served with finely shredded green cabbage",
    ],
    "khao soi": [
        "a photo of khao soi, a rich golden-orange Thai coconut curry noodle soup topped with a tall tangle of crispy fried egg noodles",
        "a photo of khao soi, creamy spiced northern Thai curry noodle bowl garnished with lime, shallots, and crunchy noodles",
    ],
    "boned, sliced Hainan-style chicken with marinated rice": [
        "a photo of Hainan-style chicken with marinated rice, pale glistening poached sliced chicken arranged beside fragrant pale yellow rice and cucumber",
        "a photo of Hainan-style chicken rice, tender boneless steamed chicken slices served with seasoned rice and dipping sauces",
    ],
    "hot and sour, fish and vegetable ragout": [
        "a photo of hot and sour fish and vegetable ragout, a rich reddish-amber spicy broth filled with white fish chunks and vegetables in a pot",
        "a photo of hot and sour fish ragout, simmering tangy Southeast Asian fish stew with vibrant herbs and broth",
    ],
    "stir-fried mixed vegetables": [
        "a photo of stir-fried mixed vegetables, a colorful glossy medley of pan-fried broccoli, carrots, cabbage, mushrooms, and bell peppers",
        "a photo of stir-fried mixed vegetables, vibrant crisp-tender sauteed assorted vegetables heaped on a serving dish",
    ],
    "noodles with fish curry": [
        "a photo of noodles with fish curry, soft white rice noodles bathed in rich spiced golden-orange fish curry gravy with fresh herbs",
        "a photo of noodles with fish curry, Southeast Asian curry noodle dish served with bean sprouts and greens",
    ],
    "Pork Sticky Noodles": [
        "a photo of Pork Sticky Noodles, glossy thick dark soy-coated noodles tossed with tender sliced pork and leafy greens in a bowl",
        "a photo of Pork Sticky Noodles, savory sticky braised-sauce noodles topped with browned pork pieces",
    ],
    "malasada": [
        "a photo of malasada, plump puffy golden-brown deep-fried Portuguese doughnuts coated generously in sparkling white granulated sugar",
        "a photo of malasada, round pillowy fried dough balls dusted with white sugar without a center hole",
    ],
    "laulau": [
        "a photo of laulau, a steaming bundle of dark green steamed taro leaves unwrapped to reveal tender slow-cooked pork inside",
        "a photo of laulau, Hawaiian leaf-wrapped steamed pork parcel served alongside rice or macaroni salad",
    ],
    "adobo": [
        "a photo of adobo, tender braised chicken or pork chunks glistening in dark glossy soy-vinegar brown sauce with garlic",
        "a photo of adobo, rich savory Filipino caramelized stewed meat served in a bowl or beside white rice",
    ],
    "lumpia": [
        "a photo of lumpia, slender crisp golden-brown deep-fried cylindrical spring rolls stacked neatly on a plate",
        "a photo of lumpia, thin crunchy fried Filipino pastry rolls served with sweet dipping sauce",
    ],
    "nasi goreng": [
        "a photo of nasi goreng, rich dark caramelized Indonesian fried rice topped with a sunny-side-up fried egg and crisp crackers",
        "a photo of nasi goreng, golden-brown spiced stir-fried rice garnished with cucumber slices and fried shallots",
    ],
    "laksa": [
        "a photo of laksa, a vibrant rich orange-red spicy coconut curry noodle soup filled with rice noodles, shrimp, tofu puffs, and herbs",
        "a photo of laksa, steaming Southeast Asian creamy spiced noodle soup in a deep bowl",
    ],
    "kaya toast": [
        "a photo of kaya toast, crisp golden-brown toasted bread slices filled with pale green sweet coconut jam and thick yellow butter slabs",
        "a photo of kaya toast, neatly halved crunchy Singaporean breakfast toast squares served on a plate",
    ],
    "crullers": [
        "a photo of crullers, twisted fluted golden-brown deep-fried dough pastries with ridges and sweet glossy glaze",
        "a photo of crullers, crisp airy ridged ring-shaped or twisted fried doughnuts",
    ],
    "salt & pepper fried shrimp with shell": [
        "a photo of salt and pepper fried shrimp with shell, crispy reddish-golden deep-fried whole prawns tossed with chopped green chilies and garlic",
        "a photo of salt and pepper fried shrimp, crunchy golden shell-on fried shrimp piled high on a plate",
    ],
}


def main():
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/uecfood_kspr_probe")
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
    print(f"[UECFOOD256] Base train: {tr_f.shape} ({len(b_idx)} Base) | Held-out val: {va_f.shape} ({len(n_idx)} Novel)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    # 1. Base visual centroids (STRICTLY 204 Base classes from train2017 ONLY!)
    base_vis = {}
    for bi in b_idx:
        m = (tr_y == bi)
        c = tr_f[m].mean(axis=0)
        base_vis[names[bi]] = c / np.linalg.norm(c)
    all_base_mat = np.stack([base_vis[bn] for bn in base_names], axis=0)
    bname_to_pos = {bn: i for i, bn in enumerate(base_names)}

    # Oracle unseen visual centroids (ONLY for R3-5 post-hoc diagnostic evaluation, NEVER used in building prototypes!)
    oracle_novel_vis = {}
    for ni in n_idx:
        m = (va_y == ni)
        if m.sum() > 0:
            c = va_f[m].mean(axis=0)
            oracle_novel_vis[ni] = c / np.linalg.norm(c)

    food_factors = {n: infer_food_factors(n) for n in names}
    factor_to_base = defaultdict(list)
    for bn in base_names:
        for f in food_factors[bn]:
            factor_to_base[f].append(bn)

    # 2. STAGE 2 & 3: STRICTLY BASE-ONLY DIFFERENTIAL VISUAL LIFT ATLAS MINING
    atlas = {}
    for fac, blist in sorted(factor_to_base.items()):
        if len(blist) < 2:
            continue
        pids = [bname_to_pos[bn] for bn in blist]
        nids = [i for i in range(len(base_names)) if i not in set(pids)]
        pos_mat, neg_mat = all_base_mat[pids], all_base_mat[nids]

        cands = FOOD_FACTOR_PATTERNS.get(fac, []) + GENERIC_FOOD_FILLERS
        embs = encode_texts_clip(model, [f"a photo of a food dish, {p}" for p in cands], device)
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

    (out_dir / "uecfood_correlation_atlas.json").write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    n_pos = sum(1 for v in atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] > 0)
    n_neg = sum(1 for v in atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] <= 0)
    print(f"[Atlas Mined] {len(atlas)} culinary factors grounded on 204 Base dishes | {n_pos} pos-lift kept, {n_neg} rejected.")

    # R7 Shuffled Atlas
    rng = random.Random(42)
    fkeys = sorted(atlas.keys())
    skeys = fkeys.copy()
    while any(a == b for a, b in zip(fkeys, skeys)):
        rng.shuffle(skeys)
    shuf_atlas = {k: atlas[sk] for k, sk in zip(fkeys, skeys)}

    # =========================================================================
    # R7-1 BASELINE: SIMPLE BASE-CATEGORY RETRIEVAL (NO EXPLICIT CUE->ATTR EDGES!)
    # For each Base class, select its top crop-grounded generic visual sentence
    # from the full pattern pool (without factor-level cue->attribute Atlas).
    # For each Novel class, retrieve Top-3 most similar Base classes by Jaccard
    # overlap of structured records and directly reuse their crop-grounded cues!
    # =========================================================================
    all_pat_pool = []
    for pats in FOOD_FACTOR_PATTERNS.values():
        all_pat_pool.extend(pats)
    all_pat_pool = list(dict.fromkeys(all_pat_pool))
    pool_embs = encode_texts_clip(model, [f"a photo of a food dish, {p}" for p in all_pat_pool], device)
    # Top-2 crop-grounded descriptions per Base class
    base_top_descs = {}
    base_sims = all_base_mat @ pool_embs.T  # (204, P)
    for bi_pos, bn in enumerate(base_names):
        top2 = np.argsort(-base_sims[bi_pos])[:2]
        base_top_descs[bn] = [all_pat_pool[j] for j in top2]

    # 0. Photo Baseline
    p_base = encode_texts_clip(model, [f"a photo of {n}, a type of food." for n in names], device)

    # 2. R7-1 Simple Base-Category Retrieval
    p_simple_ret = p_base.copy()
    for ni in n_idx:
        n = names[ni]
        nf = set(food_factors[n])
        scored_b = []
        for bn in base_names:
            bf = set(food_factors[bn])
            jac = len(nf & bf) / max(1, len(nf | bf))
            scored_b.append((jac, bn))
        scored_b.sort(key=lambda x: x[0], reverse=True)
        top_b = [bn for _, bn in scored_b[:3]]
        ret_pats = []
        for bn in top_b:
            for pat in base_top_descs[bn]:
                if pat not in ret_pats:
                    ret_pats.append(pat)
        texts = [f"a photo of {n}, {pat}" for pat in ret_pats[:6]]
        v = encode_texts_clip(model, texts, device).mean(axis=0)
        p_simple_ret[ni] = v / np.linalg.norm(v)

    # Explicit Atlas builder
    def build_sym_atlas(atlas_obj: dict) -> np.ndarray:
        out = np.zeros((len(names), 512), dtype=np.float32)
        for i, n in enumerate(names):
            cands = []
            for fac in food_factors[n]:
                if fac in atlas_obj:
                    for e in [x for x in atlas_obj[fac]["ranked_visual_patterns"] if x["atlas_weight_eq4"] > 0][:2]:
                        cands.append((f"a photo of {n}, {e['visual_pattern']}", e["atlas_weight_eq4"]))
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

    # 3. Direct-LLM & 5. Stage 5 Atlas+LLM
    p_direct = p_base.copy()
    p_stage5 = p_atlas.copy()
    for ni in n_idx:
        n = names[ni]
        e_d = encode_texts_clip(model, DIRECT_LLM_UEC_52[n], device).mean(axis=0)
        e_d /= np.linalg.norm(e_d)
        p_direct[ni] = e_d
        v = 0.55 * p_atlas[ni] + 0.45 * e_d
        p_stage5[ni] = v / np.linalg.norm(v)

    # =========================================================================
    # EVALUATION: STRICT 52-WAY NOVEL + 256-WAY + R3-5 ORACLE PROTOTYPE QUALITY!
    # =========================================================================
    nov_mask_va = np.isin(va_y, n_idx)
    va_f_nov = va_f[nov_mask_va]
    n_map = {orig: i for i, orig in enumerate(n_idx)}
    va_y_nov = np.array([n_map[y] for y in va_y[nov_mask_va]], dtype=np.int64)

    print("\n" + "=" * 116)
    print("UECFOOD256 BENCHMARK (204 Base -> 52 Novel, Held-out 7,014 val crops) + R7-1 & R3-5 PROTOTYPE QUALITY")
    print("=" * 116)
    print(f"{'Method':42s} | {'52w Nov':>8s} | {'d(52w)':>7s} | {'256w All':>8s} | {'R3-5 OracleCos':>14s} | {'Nov Margin':>10s}")
    print("-" * 116)

    res = {}
    b0_52 = None
    methods = [
        ("0_Photo_Baseline", p_base),
        ("1_R7_Shuffled_Atlas (Mismatched)", p_shuf),
        ("2_R7_1_Simple_Base_Retrieval (No Edges)", p_simple_ret),
        ("3_Direct_LLM_Pure (No Base Img, No Atlas)", p_direct),
        ("4_KSPR_Explicit_Atlas_Only (Lift>0)", p_atlas),
        ("5_KSPR_Stage5_Final (Atlas+LLM, Lift>0)", p_stage5),
    ]
    for nm, mat in methods:
        r = eval_score_matrix(va_f @ mat.T, va_y, b_idx, n_idx)
        acc52 = 100.0 * ((va_f_nov @ mat[n_idx].T).argmax(axis=1) == va_y_nov).mean()
        if b0_52 is None:
            b0_52 = acc52
        # R3-5: Mean cosine similarity between reconstructed novel prototype and Oracle unseen visual centroid!
        ora_cos = float(np.mean([float(mat[ni] @ oracle_novel_vis[ni]) for ni in n_idx if ni in oracle_novel_vis]))
        res[nm] = {
            "novel_52way_top1": float(acc52),
            "all256_top1": r["all"]["macro_top1"],
            "base256_top1": r["base"]["macro_top1"],
            "novel256_top1": r["novel"]["macro_top1"],
            "r3_5_oracle_visual_cosine": ora_cos,
            "novel_margin": r["novel"]["mean_margin"],
        }
        print(
            f"{nm:42s} | {acc52:7.2f}% | {acc52-b0_52:+6.2f}% | {r['all']['macro_top1']:7.2f}% | "
            f"{ora_cos:14.4f} | {r['novel']['mean_margin']:+10.4f}"
        )

    # Save 256-class .npy caches for official N_CLIFF_UEC 5,742-image detector evaluation!
    np.save(out_dir / "uec256_photo_baseline.npy", p_base)
    np.save(out_dir / "uec256_r7_shuffled_atlas.npy", p_shuf)
    np.save(out_dir / "uec256_r7_1_simple_retrieval.npy", p_simple_ret)
    np.save(out_dir / "uec256_direct_llm.npy", p_direct)
    np.save(out_dir / "uec256_kspr_explicit_atlas.npy", p_atlas)
    np.save(out_dir / "uec256_kspr_stage5_final.npy", p_stage5)
    (out_dir / "uecfood_kspr_clip_and_r3_5_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved all 6 prototype caches & R3-5/R7-1 metrics to {out_dir}")


if __name__ == "__main__":
    main()
