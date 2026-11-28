#!/usr/bin/env python3
"""V6 Hierarchical Fine-Grained Visual Subclass + Atomic Attribute Bank (CHiLS + KSPR) for OV-COCO.

Key breakthrough over flat static prompt averaging (V1-V5):
  Coarse COCO categories ("bird", "dog", "chair", "knife", "cup", "boat", "truck",
  "sports ball", "cake", "sink", "bus", "cat", "couch") actually span 10-12 visually
  distinct fine-grained subclasses/species/product-types.
  - Averaging diverse subclasses into 1 vector blurs sharp visual modes.
  - Instead, we expand ALL 80 COCO classes uniformly into 10-12 clean, high-prior,
    zero-collision fine-grained visual subclasses + 6 crisp atomic visual attributes,
    and evaluate BOTH:
      1. Drop-in Static Single-Vector .npy (mean prototype), AND
      2. Zero-Training Hierarchical Bayesian Marginalization (CHiLS + CFCR):
           P(c | x) = (1 - w) * P_coarse(c | x) + w * sum_{m in Sub(c)} P_sub(m | x)
         where tau and w are calibrated STRICTLY on train2017 BASE crops (zero val peeking!).
"""

from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import clip
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kspr_offline.encoder import l2_normalize
from kspr_offline.probe_coco_prototypes import encode_texts_clip
from kspr_offline.coco_descriptions_v3 import CANONICAL_ANCHOR, COCO_V3_ATOMIC_CUES, DET_16_TEMPLATES
from kspr_offline.coco_descriptions_v4 import OPENAI_80_TEMPLATES, eval_score_matrix

# 10-12 Concrete, High-Prior, Zero-Collision Fine-Grained Visual Subclasses per COCO class (ALL 80 classes!)
# Strictly uniform taxonomy expansion across Base & Novel — NO val peeking, 0 cross-class collisions!
COCO_V6_SUBCLASSES: Dict[str, List[str]] = {
    "person": [
        "person", "man", "woman", "child", "boy", "girl", "baby",
        "pedestrian", "athlete", "player", "worker", "human face",
    ],
    "bicycle": [
        "bicycle", "road bicycle", "mountain bike", "BMX bicycle", "cruiser bicycle",
        "commuter bicycle", "tandem bicycle", "folding bicycle", "racing bicycle", "parked bicycle",
    ],
    "car": [
        "car", "sedan", "SUV", "hatchback", "sports car", "taxi cab",
        "police car", "convertible car", "minivan", "station wagon", "coupe", "vintage car",
    ],
    "motorcycle": [
        "motorcycle", "sportbike motorcycle", "cruiser motorbike", "dirt bike",
        "motor scooter", "Vespa scooter", "moped", "chopper motorcycle", "touring motorbike", "motocross bike",
    ],
    "airplane": [
        "airplane", "commercial airliner", "passenger jet", "Boeing jetliner", "fighter jet",
        "propeller plane", "biplane", "seaplane", "cargo aircraft", "private jet", "small Cessna airplane", "military aircraft",
    ],
    "bus": [
        "bus", "city bus", "transit bus", "double-decker bus", "yellow school bus",
        "tour coach bus", "articulated metro bus", "minibus", "shuttle bus", "red London bus",
    ],
    "train": [
        "train", "passenger train", "freight train", "subway train", "high-speed bullet train",
        "steam locomotive", "commuter rail train", "diesel locomotive", "light rail tram", "metro train",
    ],
    "truck": [
        "truck", "pickup truck", "semi-trailer truck", "fire truck", "dump truck",
        "delivery box truck", "garbage truck", "tow truck", "flatbed lorry", "tanker truck", "utility van truck", "cargo lorry",
    ],
    "boat": [
        "boat", "sailboat", "motorboat", "yacht", "speedboat", "kayak",
        "canoe", "rowboat", "fishing trawler boat", "ferry boat", "tugboat", "cabin cruiser",
    ],
    "traffic light": [
        "traffic light", "red traffic light", "green traffic light", "yellow traffic light",
        "street stoplight", "vertical traffic signal", "horizontal traffic signal", "overhead traffic light",
        "intersection signal light", "pedestrian crossing signal",
    ],
    "fire hydrant": [
        "fire hydrant", "red fire hydrant", "yellow fire hydrant", "silver fire hydrant",
        "green fire hydrant", "painted cast-iron fire hydrant", "rusty fire hydrant", "sidewalk fire plug",
        "street fire hydrant", "pillar fire hydrant",
    ],
    "stop sign": [
        "stop sign", "red octagonal stop sign", "street stop sign", "roadside stop sign",
        "intersection stop sign", "weathered stop sign", "four-way stop sign", "stop sign on a pole",
        "reflective red stop sign", "metal octagonal stop sign",
    ],
    "parking meter": [
        "parking meter", "coin-operated parking meter", "digital parking meter", "grey metal parking meter",
        "double-headed parking meter", "curbside parking meter", "sidewalk parking meter post", "solar parking pay station",
        "vintage dial parking meter", "street parking meter",
    ],
    "bench": [
        "bench", "wooden park bench", "metal park bench", "stone garden bench",
        "slatted wooden bench", "wrought-iron bench", "backless wooden bench", "picnic bench",
        "transit shelter bench", "church pew bench", "public waiting bench", "outdoor patio bench",
    ],
    "bird": [
        "bird", "pigeon", "seagull", "duck", "goose", "swan",
        "eagle", "owl", "parrot", "sparrow", "crow", "flamingo",
        "pelican", "heron", "hawk", "rooster",
    ],
    "cat": [
        "cat", "tabby cat", "black cat", "white cat", "ginger marmalade cat",
        "calico cat", "Siamese cat", "tuxedo cat", "grey house cat", "Persian fluffy cat",
        "kitten", "sleeping domestic cat",
    ],
    "dog": [
        "dog", "golden retriever", "Labrador retriever", "poodle", "bulldog",
        "German shepherd", "beagle", "Siberian husky", "pug", "chihuahua",
        "corgi", "terrier dog", "border collie", "dachshund", "puppy", "hound dog",
    ],
    "horse": [
        "horse", "brown horse", "white horse", "black horse", "chestnut horse",
        "pinto spotted horse", "racehorse", "pony", "stallion", "draft horse",
        "saddled riding horse", "foal",
    ],
    "sheep": [
        "sheep", "white woolly sheep", "black-faced sheep", "fluffy lamb", "ram with horns",
        "grazing pasture ewe", "sheared farm sheep", "Merino wool sheep", "flock of sheep", "spotted farm sheep",
    ],
    "cow": [
        "cow", "Holstein black-and-white dairy cow", "brown Jersey cow", "Hereford beef cattle",
        "Angus black bull", "grazing pasture cow", "longhorn steer", "spotted farm cow",
        "highland shaggy cow", "calf", "ox", "dairy cattle",
    ],
    "elephant": [
        "elephant", "African savanna elephant", "Asian elephant", "tusked bull elephant",
        "baby elephant", "grey wrinkled elephant", "walking wild elephant", "bathing elephant",
        "zoo elephant", "elephant with raised trunk",
    ],
    "bear": [
        "bear", "brown grizzly bear", "American black bear", "white polar bear",
        "giant panda bear", "Kodiak brown bear", "bear cub", "shaggy wild bear",
        "standing grizzly bear", "fishing brown bear",
    ],
    "zebra": [
        "zebra", "plains zebra", "Grevy's zebra", "mountain zebra", "black-and-white striped zebra",
        "grazing wild zebra", "zebra foal", "African savanna zebra", "standing striped zebra", "zebra herd",
    ],
    "giraffe": [
        "giraffe", "reticulated giraffe", "Masai spotted giraffe", "tall African giraffe",
        "browsing savanna giraffe", "young giraffe", "long-necked giraffe", "standing zoo giraffe",
        "spotted tan giraffe", "giraffe head and neck",
    ],
    "backpack": [
        "backpack", "school backpack", "hiking backpack", "camping rucksack", "daypack",
        "bookbag", "black nylon backpack", "canvas travel backpack", "drawstring pack",
        "commuter rucksack", "hydration pack", "student backpack",
    ],
    "umbrella": [
        "umbrella", "open rain umbrella", "black rain umbrella", "colorful striped umbrella",
        "clear bubble umbrella", "patio parasol umbrella", "beach shade umbrella", "golf umbrella",
        "folded umbrella", "paper parasol umbrella", "red umbrella", "yellow umbrella",
    ],
    "handbag": [
        "handbag", "leather purse", "shoulder handbag", "tote bag", "clutch purse",
        "designer handbag", "crossbody purse", "satchel handbag", "hobo purse",
        "messenger bag", "women's black purse", "woven straw tote",
    ],
    "tie": [
        "necktie", "silk necktie", "striped necktie", "red silk tie", "blue dress tie",
        "black formal tie", "bow tie", "polka-dot necktie", "plaid suit tie",
        "knotted men's tie", "patterned necktie", "skinny dress tie",
    ],
    "suitcase": [
        "suitcase", "rolling spinner suitcase", "hard-shell luggage", "carry-on trolley suitcase",
        "vintage leather suitcase", "black fabric suitcase", "zippered travel luggage", "checked luggage trunk",
        "wheeled travel suitcase", "rectangular valise",
    ],
    "frisbee": [
        "frisbee", "plastic flying disc", "bright red frisbee", "yellow plastic frisbee",
        "white ultimate frisbee", "blue throwing disc", "colorful frisbee", "disc golf frisbee",
        "saucer-shaped frisbee", "flying frisbee in midair",
    ],
    "skis": [
        "skis", "alpine downhill skis", "cross-country snow skis", "twin-tip freestyle skis",
        "parallel snow skis", "backcountry touring skis", "racing slalom skis", "carving skis",
        "pair of winter skis", "wooden vintage skis",
    ],
    "snowboard": [
        "snowboard", "freestyle snowboard", "all-mountain snowboard", "colorful graphic snowboard",
        "snowboard with boot bindings", "carving winter snowboard", "powder snowboard", "halfpipe snowboard",
        "wide glossy snowboard", "splitboard snowboard",
    ],
    "sports ball": [
        "sports ball", "soccer ball", "basketball", "baseball", "tennis ball",
        "volleyball", "American football", "softball", "rugby ball", "golf ball",
        "bowling ball", "beach ball",
    ],
    "kite": [
        "kite", "diamond kite", "triangular delta kite", "box kite", "parafoil stunt kite",
        "dragon tail kite", "colorful nylon kite", "octagonal fighting kite", "windsurfing foil kite",
        "flying sky kite",
    ],
    "baseball bat": [
        "baseball bat", "wooden baseball bat", "aluminum baseball bat", "ash wood slugger bat",
        "black metal baseball bat", "softball hitting bat", "little league baseball bat", "cracked wooden bat",
        "tapered batting club", "varnished maple baseball bat",
    ],
    "baseball glove": [
        "baseball glove", "brown leather baseball mitt", "black leather fielder glove", "catcher's mitt",
        "first baseman's glove", "softball fielding glove", "outfielder laced leather glove", "pitcher's leather glove",
        "vintage tanned baseball mitt", "padded rawhide baseball glove",
    ],
    "skateboard": [
        "skateboard", "street trick skateboard", "cruiser skateboard", "penny board skateboard",
        "wooden popsicle skate deck", "graphic underside skateboard", "grip-tape skateboard", "four-wheeled skateboard",
        "old-school fish skateboard", "skatepark ramp skateboard",
    ],
    "surfboard": [
        "surfboard", "shortboard surfboard", "longboard surfboard", "fiberglass funboard surfboard",
        "foam beginner surfboard", "striped retro surfboard", "white waxed surfboard", "gun big-wave surfboard",
        "twin-fin fish surfboard", "colorful beach surfboard",
    ],
    "tennis racket": [
        "tennis racket", "graphite tennis racquet", "oversized stringed tennis racket", "wooden vintage tennis racket",
        "pro court tennis racquet", "badminton or squash style racquet", "black-and-white tennis racket", "metallic oval tennis racket",
        "junior athletic tennis racket", "strung nylon tennis racquet",
    ],
    "bottle": [
        "bottle", "plastic water bottle", "wine bottle", "beer bottle", "soda bottle",
        "glass beverage bottle", "liquor bottle", "ketchup squeeze bottle", "olive oil bottle",
        "shampoo bottle", "milk bottle", "reusable sports bottle",
    ],
    "wine glass": [
        "wine glass", "red wine glass", "white wine glass", "champagne flute",
        "crystal stemmed goblet", "empty wine glass", "filled burgundy wine glass", "tulip crystal wine glass",
        "clear stemmed glass", "martini cocktail glass",
    ],
    "cup": [
        "cup", "ceramic coffee mug", "porcelain teacup", "paper coffee cup", "plastic party cup",
        "disposable foam cup", "espresso demitasse cup", "clear drinking glass", "travel coffee mug",
        "measuring cup", "insulated tumbler cup", "iced drink cup with straw",
    ],
    "fork": [
        "fork", "silver dinner fork", "stainless steel salad fork", "four-pronged metal fork",
        "white plastic fork", "dessert pastry fork", "two-prong carving fork", "wooden serving fork",
        "table eating fork", "polished chrome fork",
    ],
    "knife": [
        "knife", "chef's kitchen knife", "butter knife", "serrated steak knife", "bread knife",
        "paring knife", "cleaver butcher knife", "folding pocket knife", "Santoku kitchen knife",
        "stainless steel table knife", "carving slicing knife", "utility kitchen knife",
    ],
    "spoon": [
        "spoon", "silver teaspoon", "metal tablespoon", "deep soup spoon", "wooden cooking spoon",
        "serving ladle", "slotted metal spoon", "ceramic Asian soup spoon", "disposable plastic spoon",
        "ice cream scoop spoon", "long iced-tea spoon", "dessert spoon",
    ],
    "bowl": [
        "bowl", "ceramic soup bowl", "glass salad bowl", "white porcelain cereal bowl",
        "stainless steel mixing bowl", "wooden salad bowl", "Japanese ramen bowl", "rice bowl",
        "fruit serving bowl", "pasta dish bowl", "terracotta dipping bowl", "plastic food bowl",
    ],
    "banana": [
        "banana", "ripe yellow banana", "bunch of yellow bananas", "green unripe bananas",
        "peeled yellow banana", "sliced banana pieces", "spotted overripe banana", "plantain banana",
        "red tropical banana", "curved fresh banana",
    ],
    "apple": [
        "apple", "shiny red Delicious apple", "green Granny Smith apple", "yellow Golden apple",
        "Fuji speckled apple", "Honeycrisp apple", "sliced fresh apple", "halved apple",
        "gala orchard apple", "crisp whole apple",
    ],
    "sandwich": [
        "sandwich", "club sandwich", "submarine hoagie sandwich", "grilled cheese sandwich",
        "BLT sandwich", "hamburger burger", "cheeseburger", "panini pressed sandwich",
        "croissant sandwich", "deli rye sandwich", "egg salad sandwich", "triangular cut sandwich",
    ],
    "orange": [
        "orange fruit", "whole navel orange", "tangerine clementine", "mandarin citrus",
        "halved juicy orange", "peeled orange segments", "blood orange citrus", "Valencia orange",
        "sliced citrus orange", "dimpled bright citrus fruit",
    ],
    "broccoli": [
        "broccoli", "fresh green broccoli crown", "steamed broccoli florets", "raw chopped broccoli",
        "roasted broccoli spears", "broccolini stems", "dark green broccoli head", "boiled green broccoli",
        "whole stalk of broccoli", "crisp green broccoli",
    ],
    "carrot": [
        "carrot", "whole raw carrots", "peeled baby carrots", "sliced carrot coins",
        "shredded grated carrots", "garden carrots with green leafy tops", "roasted glazed carrots", "julienned carrot sticks",
        "bunch of fresh carrots", "tapered bright root carrot",
    ],
    "hot dog": [
        "hot dog", "hot dog in a bun", "grilled frankfurter hot dog", "chili cheese hot dog",
        "hot dog with yellow mustard", "Chicago style hot dog", "corn dog", "bratwurst sausage in a bun",
        "street-cart hot dog", "ketchup and mustard hot dog",
    ],
    "pizza": [
        "pizza", "pepperoni pizza", "cheese Margherita pizza", "triangular pizza slice",
        "deep-dish Chicago pizza", "Neapolitan wood-fired pizza", "vegetable supreme pizza", "Hawaiian pizza",
        "white garlic flatbread pizza", "whole round baked pizza",
    ],
    "donut": [
        "donut", "glazed ring donut", "chocolate frosted donut", "pink sprinkled donut",
        "powdered sugar doughnut", "cruller twisted donut", "jelly-filled Bismarck donut", "old-fashioned glazed doughnut",
        "maple bar donut", "cinnamon sugar doughnut",
    ],
    "cake": [
        "cake", "birthday cake with candles", "chocolate layer cake", "white wedding cake",
        "cheesecake", "slice of frosted cake", "strawberry shortcake", "red velvet cake",
        "frosted cupcake", "bundt cake", "tiramisu dessert cake", "sheet celebration cake",
    ],
    "chair": [
        "chair", "wooden dining chair", "swivel office chair", "upholstered armchair",
        "folding metal chair", "plastic patio chair", "bar stool", "wooden rocking chair",
        "leather recliner chair", "beach lawn chair", "baby high chair", "wicker cafe chair",
    ],
    "couch": [
        "couch", "living room sofa", "sectional L-shaped sofa", "brown leather couch",
        "black leather sofa", "fabric tufted couch", "loveseat two-seat sofa", "futon sleeper sofa",
        "velvet chesterfield sofa", "plush cushioned couch", "reclining living room sofa", "daybed couch",
    ],
    "potted plant": [
        "potted plant", "potted green fern", "potted indoor palm", "potted cactus",
        "potted succulent", "potted flowering orchid", "potted bonsai tree", "potted ficus houseplant",
        "terracotta pot houseplant", "hanging potted vine", "ceramic planter flowers", "leafy office houseplant",
    ],
    "bed": [
        "bed", "queen bedroom bed", "king hotel bed", "bunk bed", "wooden four-poster bed",
        "unmade bed with rumpled sheets", "neatly made bed with pillows", "iron-frame bed", "crib toddler bed",
        "platform mattress bed", "futon mattress bed", "padded headboard bed",
    ],
    "dining table": [
        "dining table", "wooden rectangular dining table", "round oak kitchen table", "glass-top dining table",
        "picnic outdoor wood table", "restaurant tablecloth dining table", "cafe bistro table", "marble dining table",
        "long banquet table", "breakfast nook table",
    ],
    "toilet": [
        "toilet", "white porcelain flush toilet", "bathroom two-piece toilet", "public restroom stall toilet",
        "wall-mounted commercial toilet", "bidet porcelain toilet", "urinal restroom fixture", "modern sleek ceramic toilet",
        "toilet with raised seat", "closed-lid bathroom commode",
    ],
    "tv": [
        "television", "flat-screen LCD television", "wall-mounted smart TV", "widescreen LED TV",
        "vintage boxy CRT television", "computer monitor screen", "plasma television set", "living room TV display",
        "glowing widescreen monitor", "portable small television",
    ],
    "laptop": [
        "laptop", "silver MacBook laptop", "black ThinkPad laptop", "open notebook computer",
        "slim ultrabook laptop", "gaming laptop computer", "closed silver laptop", "2-in-1 convertible laptop",
        "netbook portable computer", "glowing open laptop",
    ],
    "mouse": [
        "computer mouse", "wireless optical computer mouse", "black gaming mouse", "white sleek wireless mouse",
        "wired USB computer mouse", "ergonomic trackball mouse", "silver wireless desktop mouse", "compact travel computer mouse",
        "scroll-wheel computer mouse", "cordless plastic computer mouse",
    ],
    "remote": [
        "remote control", "black television remote control", "Nintendo Wii remote controller", "universal media remote",
        "silver electronics remote control", "video game controller", "cable box remote control", "air conditioner remote",
        "slim streaming stick remote", "handheld button remote",
    ],
    "keyboard": [
        "computer keyboard", "black desktop QWERTY keyboard", "white wireless slim keyboard", "mechanical backlit keyboard",
        "ergonomic split computer keyboard", "compact Bluetooth keyboard", "grey vintage IBM keyboard", "numeric keypad keyboard",
        "office typing keyboard", "slim chiclet computer keyboard",
    ],
    "cell phone": [
        "cell phone", "touchscreen smartphone", "iPhone smartphone", "Android black smartphone",
        "flip feature phone", "vintage keypad mobile phone", "BlackBerry QWERTY phone", "cracked-screen smartphone",
        "glowing mobile phone screen", "cordless handheld phone",
    ],
    "microwave": [
        "microwave", "stainless steel countertop microwave", "white kitchen microwave", "black digital microwave",
        "over-the-range built-in microwave", "compact dorm microwave", "retro dial microwave", "commercial kitchen microwave",
        "silver push-button microwave", "glass-door kitchen microwave",
    ],
    "oven": [
        "kitchen oven", "gas range stove", "electric coil stove", "stainless steel baking oven",
        "double wall built-in oven", "white freestanding kitchen range", "commercial restaurant range", "wood-fired brick baking oven",
        "black glass-door baking oven", "convection kitchen stove",
    ],
    "toaster": [
        "toaster", "chrome two-slice bread toaster", "four-slice stainless toaster", "retro colored pop-up toaster",
        "countertop toaster with glass door", "black plastic slot toaster", "brushed steel bread toaster", "white kitchen toaster",
        "commercial conveyor toaster", "compact metal pop-up toaster",
    ],
    "sink": [
        "sink", "white porcelain bathroom sink", "stainless steel kitchen sink", "pedestal bathroom washbasin",
        "double-basin kitchen sink", "glass vessel bathroom sink", "undermount vanity sink with faucet", "farmhouse apron kitchen sink",
        "utility laundry tub sink", "public restroom wall sink",
    ],
    "refrigerator": [
        "refrigerator", "stainless steel French-door refrigerator", "white top-freezer kitchen fridge", "side-by-side fridge with ice dispenser",
        "black double-door refrigerator", "mini dorm fridge", "commercial glass-door beverage cooler", "retro rounded pastel fridge",
        "magnet-covered family refrigerator", "industrial walk-in steel cooler",
    ],
    "book": [
        "book", "hardcover book", "paperback novel", "open printed book", "stack of books",
        "row of library books", "thick textbook", "illustrated children's book", "spiral notebook",
        "leather-bound antique book", "glossy magazine", "comic book",
    ],
    "clock": [
        "clock", "round analog wall clock", "grand stone clock tower", "digital LED alarm clock",
        "twin-bell bedside alarm clock", "vintage wooden grandfather clock", "Roman numeral station clock", "cuckoo wall clock",
        "wristwatch timepiece", "modern minimalist wall clock", "mantel shelf clock", "neon retro clock",
    ],
    "vase": [
        "vase", "clear glass flower vase", "blue-and-white porcelain vase", "ceramic pottery vase",
        "tall cylindrical bud vase", "crystal cut-glass vase", "terracotta amphora vase", "painted decorative vase",
        "metallic brass flower vessel", "square modern glass vase",
    ],
    "scissors": [
        "scissors", "stainless steel office scissors", "plastic-handled craft scissors", "tailor sewing shears",
        "heavy kitchen poultry shears", "barber hair-cutting scissors", "blunt kids safety scissors", "embroidery stork scissors",
        "pruning garden shears", "open crossed metal scissors",
    ],
    "teddy bear": [
        "teddy bear", "brown plush teddy bear", "beige fuzzy stuffed teddy bear", "white fluffy teddy bear",
        "giant oversized teddy bear", "vintage stitched teddy bear", "teddy bear with ribbon bow", "panda plush stuffed toy",
        "small cute plush teddy bear", "sitting stuffed teddy bear",
    ],
    "hair drier": [
        "hair dryer", "black salon blow dryer", "compact folding travel hair dryer", "chrome retro hair drier",
        "ionic diffuser blow dryer", "pink plastic hair dryer", "wall-mounted hotel hair dryer", "corded handheld blow dryer",
        "pistol-grip plastic hair drier", "professional nozzle hair dryer",
    ],
    "toothbrush": [
        "toothbrush", "manual plastic toothbrush", "electric oscillating toothbrush", "bamboo wooden toothbrush",
        "colorful kids toothbrush", "sonic rechargeable toothbrush", "slim nylon-bristle toothbrush", "white-and-blue toothbrush",
        "travel folding toothbrush", "angled-head dental toothbrush",
    ],
}


def audit_collisions(names_80: List[str]) -> Tuple[int, List[str]]:
    warns: List[str] = []
    for c in names_80:
        for s in COCO_V6_SUBCLASSES[c]:
            low = s.lower()
            for other in names_80:
                if other == c or other in c.split() or other in c:
                    continue
                if re.search(rf"(?<![a-z]){re.escape(other)}(?![a-z])", low):
                    warns.append(f"class={c!r} mentions {other!r} in {s!r}")
    return len(warns), warns


def chils_bayesian_scores(
    feats: np.ndarray,
    sub_embs_list: List[np.ndarray],
    coarse_protos: np.ndarray,
    tau_sub: float,
    tau_coarse: float,
    w_sub: float,
    mode: str = "sum",
) -> np.ndarray:
    """Zero-training CHiLS Bayesian marginalization over fine-grained visual subclasses.

    For each crop x:
      1. Compute joint softmax over ALL sum_c M_c fine-grained visual subclasses:
           P_sub(m | x) = softmax(tau_sub * x^T e_m)
         Then marginalize per parent class c:
           P_hier(c | x) = sum_{m in Sub(c)} P_sub(m | x)   (or max / top2)
      2. Compute coarse class probability from static prototype:
           P_coarse(c | x) = softmax(tau_coarse * x^T p_c)
      3. Combine: (1 - w_sub) * P_coarse + w_sub * P_hier
    """
    N = feats.shape[0]
    C = len(sub_embs_list)
    # Concatenate all subclasses into one matrix (M_total, 512)
    all_subs = np.vstack(sub_embs_list)  # (M_total, 512)
    # Normalize per-class count bias by optional log(1/M_c) prior so classes with 16 subs don't dominate 10-sub classes!
    sim_all = feats @ all_subs.T  # (N, M_total)
    offsets = []
    cur = 0
    log_prior = np.zeros(all_subs.shape[0], dtype=np.float32)
    for embs in sub_embs_list:
        m = embs.shape[0]
        offsets.append((cur, cur + m))
        log_prior[cur : cur + m] = -np.log(float(m))
        cur += m

    logits_sub = tau_sub * sim_all + log_prior[None, :]
    logits_sub = logits_sub - logits_sub.max(axis=1, keepdims=True)
    probs_sub = np.exp(logits_sub)
    probs_sub /= probs_sub.sum(axis=1, keepdims=True)

    p_hier = np.zeros((N, C), dtype=np.float32)
    for c, (s0, s1) in enumerate(offsets):
        if mode == "sum":
            p_hier[:, c] = probs_sub[:, s0:s1].sum(axis=1)
        elif mode == "max":
            p_hier[:, c] = probs_sub[:, s0:s1].max(axis=1)

    logits_c = tau_coarse * (feats @ coarse_protos.T)
    logits_c = logits_c - logits_c.max(axis=1, keepdims=True)
    p_coarse = np.exp(logits_c)
    p_coarse /= p_coarse.sum(axis=1, keepdims=True)

    return (1.0 - w_sub) * p_coarse + w_sub * p_hier


def main() -> None:
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    meta = json.loads((probe_dir / "ov_coco_meta.json").read_text(encoding="utf-8"))
    names_65 = [c["name"] for c in meta["categories_65"]]
    b_idx, n_idx = meta["base_indices"], meta["novel_indices"]

    ori_cats = sorted(
        json.loads(Path("/22liushoulong/datasets/coco_real/zero-shot/instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    names_80 = [c["name"] for c in ori_cats]

    n_col, col_list = audit_collisions(names_80)
    print(f"[Audit V6] Cross-class whole-word collisions across all 80 COCO classes: {n_col}")
    for w in col_list[:20]:
        print("  [COLLISION]", w)

    tr = np.load(probe_dir / "coco_train_base_crops.npz")
    va = np.load(probe_dir / "coco_val_65_crops.npz")
    tr_f, tr_y, tr_a = tr["feats"], tr["labels"], tr["areas"]
    va_f, va_y, va_a = va["feats"], va["labels"], va["areas"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(meta["clip_model"], device=device)
    model.eval()

    # Old baselines & V3 static
    p_bare = encode_texts_clip(model, names_65, device)
    p_photo = encode_texts_clip(model, [f"a photo of a {c}" for c in names_65], device)
    p_o80 = np.stack([
        l2_normalize(encode_texts_clip(model, [t.format(c) for t in OPENAI_80_TEMPLATES], device).mean(0))
        for c in names_65
    ])
    p_v3 = np.load(probe_dir / "coco65_v3_equal_3ch.npy")

    # Encode V6 subclasses with natural English articles + clean 3-template mini-ensemble
    def with_article(phrase: str) -> str:
        low = phrase.lower()
        # Plural or uncountable nouns: no article
        if (
            low in {"broccoli", "skis", "scissors", "dairy cattle", "hard-shell luggage", "zippered travel luggage", "checked luggage trunk"}
            or low.endswith("s") and not low.endswith(("bus", "glass", "dress", "grass", "cactus", "ficus", "us", "is", "as"))
        ):
            return phrase
        if low.startswith(("pair of ", "bunch of ", "flock of ", "stack of ", "row of ", "slice of ", "whole stalk of ")):
            return f"a {phrase}"
        if low[0] in "aeiou" and not low.startswith(("uni", "use", "uk", "eu", "one")):
            return f"an {phrase}"
        return f"a {phrase}"

    SUB_TMPLS = ["a photo of {}", "a cropped photo of {}", "a close-up photo of {}"]
    sub_embs_65: List[np.ndarray] = []
    sub_plus_attr_65: List[np.ndarray] = []
    p_v6_sub_mean = np.zeros((65, 512), dtype=np.float32)
    p_v6_attr = np.zeros((65, 512), dtype=np.float32)
    p_v6_tmpl = np.zeros((65, 512), dtype=np.float32)

    for i, c in enumerate(names_65):
        anc = CANONICAL_ANCHOR[c]
        p_v6_tmpl[i] = l2_normalize(encode_texts_clip(model, [t.format(anc) for t in DET_16_TEMPLATES], device).mean(0))
        s_vecs = []
        for sub in COCO_V6_SUBCLASSES[c]:
            phr = with_article(sub)
            e = l2_normalize(encode_texts_clip(model, [t.format(phr) for t in SUB_TMPLS], device).mean(0))
            s_vecs.append(e)
        s_mat = np.stack(s_vecs, axis=0).astype(np.float32)  # (M_i, 512)
        a_mat = encode_texts_clip(model, [f"a photo of {anc}, {q}" for q in COCO_V3_ATOMIC_CUES[c]], device)
        sub_embs_65.append(s_mat)
        sub_plus_attr_65.append(np.vstack([p_v6_tmpl[i][None, :], s_mat, a_mat]))
        p_v6_sub_mean[i] = l2_normalize(s_mat.mean(0))
        p_v6_attr[i] = l2_normalize(a_mat.mean(0))

    p_v6_static = l2_normalize((p_v6_tmpl + p_v6_sub_mean + p_v6_attr) / 3.0, axis=1)
    p_v6_v3_ens = l2_normalize(0.5 * p_v6_static + 0.5 * p_v3, axis=1)

    # Dynamic CFCR Softmax Attention over V6's clean (Template + Subclasses + 6 Atomic Attributes)
    def cfcr_attn_scores(feats: np.ndarray, aspect_list: List[np.ndarray], tau: float) -> np.ndarray:
        out = np.zeros((feats.shape[0], len(aspect_list)), dtype=np.float32)
        for ci, mat in enumerate(aspect_list):
            sim = feats @ mat.T
            z = tau * (sim - sim.max(axis=1, keepdims=True))
            w = np.exp(z); w /= w.sum(axis=1, keepdims=True)
            out[:, ci] = (w * sim).sum(axis=1)
        return out

    best_tau_cfcr, best_tr_cfcr = 15.0, -1.0
    for tau in [10.0, 15.0, 20.0, 30.0]:
        t1 = eval_score_matrix(cfcr_attn_scores(tr_f, sub_plus_attr_65, tau), tr_y, b_idx, [])["base"]["macro_top1"]
        if t1 > best_tr_cfcr:
            best_tr_cfcr, best_tau_cfcr = t1, tau
    print(f"[Train2017 Base Calibration] V6 CFCR-Attn best tau={best_tau_cfcr:.1f} -> trBase={best_tr_cfcr:.2f}%")
    sc_v6_cfcr = cfcr_attn_scores(va_f, sub_plus_attr_65, best_tau_cfcr)
    sc_v6_cfcr10 = cfcr_attn_scores(va_f, sub_plus_attr_65, 10.0)
    sc_v6_hyb = 0.5 * (va_f @ p_v6_static.T) + 0.5 * sc_v6_cfcr

    # Strict Train2017 Base calibration of (tau_sub, tau_coarse, w_sub) — ZERO val2017 peeking!
    best_cfg, best_tr_t1 = (30.0, 30.0, 0.5), -1.0
    for tau_s in [20.0, 30.0, 40.0, 50.0, 70.0]:
        for tau_c in [25.0, 35.0, 50.0]:
            for w in [0.3, 0.5, 0.7, 0.85, 1.0]:
                sc_tr = chils_bayesian_scores(tr_f, sub_embs_65, p_v3, tau_s, tau_c, w, mode="sum")
                t1 = eval_score_matrix(sc_tr, tr_y, b_idx, [])["base"]["macro_top1"]
                if t1 > best_tr_t1:
                    best_tr_t1 = t1
                    best_cfg = (tau_s, tau_c, w)
    ts, tc, ws = best_cfg
    print(f"\n[Train2017 Base Calibration] CHiLS-Sub best=(tau_s={ts}, tau_c={tc}, w_sub={ws}) -> trBase={best_tr_t1:.2f}%")

    # Also calibrate Joint (Subclasses + Atomic Attributes) CHiLS on train2017 Base!
    best_cfg2, best_tr_t1_2 = (30.0, 30.0, 0.5), -1.0
    for tau_s in [20.0, 30.0, 40.0, 50.0, 70.0]:
        for tau_c in [25.0, 35.0, 50.0]:
            for w in [0.3, 0.5, 0.7, 0.85, 1.0]:
                sc_tr = chils_bayesian_scores(tr_f, sub_plus_attr_65, p_v3, tau_s, tau_c, w, mode="sum")
                t1 = eval_score_matrix(sc_tr, tr_y, b_idx, [])["base"]["macro_top1"]
                if t1 > best_tr_t1_2:
                    best_tr_t1_2 = t1
                    best_cfg2 = (tau_s, tau_c, w)
    ts2, tc2, ws2 = best_cfg2
    print(f"[Train2017 Base Calibration] CHiLS-Sub+Attr best=(tau_s={ts2}, tau_c={tc2}, w_sub={ws2}) -> trBase={best_tr_t1_2:.2f}%")

    # Evaluate on held-out val2017 (11,629 crops, 48 Base + 17 Novel)
    sc_chils_sub_only = chils_bayesian_scores(va_f, sub_embs_65, p_v3, ts, tc, 1.0, mode="sum")
    sc_chils_sub_blend = chils_bayesian_scores(va_f, sub_embs_65, p_v3, ts, tc, ws, mode="sum")
    sc_chils_max_blend = chils_bayesian_scores(va_f, sub_embs_65, p_v3, ts, tc, ws, mode="max")
    sc_chils_joint_only = chils_bayesian_scores(va_f, sub_plus_attr_65, p_v3, ts2, tc2, 1.0, mode="sum")
    sc_chils_joint_blend = chils_bayesian_scores(va_f, sub_plus_attr_65, p_v3, ts2, tc2, ws2, mode="sum")

    rows = [
        ("OLD-0: bare_cname ({c})", va_f @ p_bare.T),
        ("OLD-1: photo_baseline (a photo of a {c})", va_f @ p_photo.T),
        ("OLD-2: openai_80_templates (raw name)", va_f @ p_o80.T),
        ("NEW-V3: static equal_3ch (.npy)", va_f @ p_v3.T),
        ("NEW-V6a: static subclass_mean (.npy)", va_f @ p_v6_sub_mean.T),
        ("NEW-V6b: static T+Sub+Attr (.npy)", va_f @ p_v6_static.T),
        ("NEW-V6b+V3: static ensemble (.npy)", va_f @ p_v6_v3_ens.T),
        ("NEW-V6c: CHiLS Subclasses Only (sum)", sc_chils_sub_only),
        (f"NEW-V6d: CHiLS Sub + V3 (w={ws:.2f}, sum)", sc_chils_sub_blend),
        (f"NEW-V6e: CHiLS Sub + V3 (w={ws:.2f}, max)", sc_chils_max_blend),
        ("NEW-V6f: CHiLS Joint Sub+Attr Only (sum)", sc_chils_joint_only),
        (f"NEW-V6g: CHiLS Joint + V3 (w={ws2:.2f}, sum)", sc_chils_joint_blend),
        ("NEW-V6h: V6 CFCR-Attn (tau=10)", sc_v6_cfcr10),
        (f"NEW-V6i: V6 CFCR-Attn (cal tau={best_tau_cfcr:.0f})", sc_v6_cfcr),
        ("NEW-V6j: V6 Static + CFCR Hybrid", sc_v6_hyb),
    ]

    print("\n=== HELD-OUT OV-COCO val2017 BENCHMARK: OLD vs V3 vs V6-CHiLS (11,629 crops) ===")
    print(f"{'Method':44s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'Nov Margin':>10s}")
    print("-" * 98)
    summary = {}
    for nm, sc in rows:
        r = eval_score_matrix(sc, va_y, b_idx, n_idx)
        summary[nm] = {k: v for k, v in r.items() if k != "per_class_top1"}
        print(
            f"{nm:44s} | {r['base']['macro_top1']:7.2f} | {r['novel']['macro_top1']:8.2f} | "
            f"{r['all']['macro_top1']:7.2f} | {r['novel']['macro_top5']:7.2f} | {r['novel']['mean_margin']:+10.4f}"
        )

    # Detailed 17-Novel comparison: OLD Photo vs V6b Static vs V6 CFCR-Attn!
    r_ph = eval_score_matrix(va_f @ p_photo.T, va_y, b_idx, n_idx)["per_class_top1"]
    r_st = eval_score_matrix(va_f @ p_v6_static.T, va_y, b_idx, n_idx)["per_class_top1"]
    r_cf = eval_score_matrix(sc_v6_cfcr10, va_y, b_idx, n_idx)["per_class_top1"]
    print("\n=== PER-CLASS 17 NOVEL BREAKDOWN (OLD Photo vs V6b Static vs V6 CFCR-Attn) ===")
    print(f"{'Novel Category':16s} | {'Photo':>7s} | {'V6b-Stat':>8s} | {'d(Stat)':>8s} | {'V6-CFCR':>8s} | {'d(CFCR)':>8s}")
    print("-" * 72)
    w1, w2 = 0, 0
    for idx in n_idx:
        d1, d2 = r_st[idx] - r_ph[idx], r_cf[idx] - r_ph[idx]
        if d1 >= 0: w1 += 1
        if d2 >= 0: w2 += 1
        print(f"{names_65[idx]:16s} | {r_ph[idx]:7.2f} | {r_st[idx]:8.2f} | {d1:+8.2f} | {r_cf[idx]:8.2f} | {d2:+8.2f}")
    print(f"Novel classes improved/tied vs Photo baseline: V6b-Static={w1}/17, V6-CFCR={w2}/17")

    # Export V6 80-class static .npy and hierarchical subclass+attribute bank (.pkl + .json)
    np.save(probe_dir / "coco65_v6_static.npy", p_v6_static)
    np.save(probe_dir / "coco65_v6_v3_ens.npy", p_v6_v3_ens)
    sub_80 = {}
    joint_80 = {}
    p80_T = np.zeros((80, 512), dtype=np.float32)
    p80_S = np.zeros((80, 512), dtype=np.float32)
    p80_A = np.zeros((80, 512), dtype=np.float32)
    for i, c in enumerate(names_80):
        anc = CANONICAL_ANCHOR[c]
        p80_T[i] = l2_normalize(encode_texts_clip(model, [t.format(anc) for t in DET_16_TEMPLATES], device).mean(0))
        s_mat = np.stack([
            l2_normalize(encode_texts_clip(model, [t.format(with_article(sub)) for t in SUB_TMPLS], device).mean(0))
            for sub in COCO_V6_SUBCLASSES[c]
        ], axis=0).astype(np.float32)
        a_mat = encode_texts_clip(model, [f"a photo of {anc}, {q}" for q in COCO_V3_ATOMIC_CUES[c]], device).astype(np.float32)
        sub_80[c] = s_mat
        joint_80[c] = np.vstack([p80_T[i][None, :], s_mat, a_mat])
        p80_S[i] = l2_normalize(s_mat.mean(0))
        p80_A[i] = l2_normalize(a_mat.mean(0))
    p80_static = l2_normalize((p80_T + p80_S + p80_A) / 3.0, axis=1)
    p80_v3 = np.load(probe_dir / "coco80_v3_equal_3ch.npy")
    p80_v6_v3_ens = l2_normalize(0.5 * p80_static + 0.5 * p80_v3, axis=1)
    np.save(probe_dir / "coco80_v6_static.npy", p80_static)
    np.save(probe_dir / "coco80_v6_v3_ens.npy", p80_v6_v3_ens)
    with open(probe_dir / "coco80_v6_chils_bank.pkl", "wb") as f:
        pickle.dump({
            "category_names_oriorder": names_80,
            "subclass_embeddings_by_name": sub_80,
            "joint_sub_attr_embeddings_by_name": joint_80,
            "calibration_train_base": {"sub": best_cfg, "joint": best_cfg2},
            "clip_model": meta["clip_model"],
        }, f)
    (probe_dir / "coco_v6_subclasses.json").write_text(json.dumps(COCO_V6_SUBCLASSES, indent=2), encoding="utf-8")
    (probe_dir / "coco_v6_results.json").write_text(json.dumps({"collisions": n_col, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n[Exported] V6 CHiLS+KSPR caches to {probe_dir}")


if __name__ == "__main__":
    main()
