#!/usr/bin/env python3
"""V3 Dual-Channel Visual Description Bank & Zero-Leakage OV-COCO Probe.

Applies the four empirically validated CLIP alignment principles discovered on
COCO train2017 BASE crops (strictly zero val2017 peeking):

  1. Lexical Disambiguation + Universal Name Anchoring:
     Every visual prompt anchors the disambiguated canonical class name
     (e.g., "computer mouse", "television", "remote control", "necktie").
  2. Dual Complementary Visual Channels (General-Domain KSPR Analogue):
     - Channel A (Visual Subtypes & Material/Form Variants): 6 concise 4-7 word
       phrases capturing intra-class appearance diversity (analogous to dish
       preparation/style variants in fine-grained food).
     - Channel B (Atomic Distinctive Visual Attributes): 6 concise single-cue
       sentences ("a photo of <anchor>, which has <1 distinctive visual part/
       geometry/material>") avoiding long multi-clause dilution.
  3. Zero Cross-Class Competitor Word Collisions:
     Automated whole-word audit ensuring no class description mentions another
     COCO category word (preventing CLIP's bag-of-nouns false activations).
  4. Strict Base-Only Calibration:
     Ensemble weights (w_tmpl, w_sub, w_attr) and Eq. (2) visual critic
     parameters are calibrated ONLY on train2017 BASE (48 classes, 5,760 crops).
     COCO val2017 (48 Base + 17 Novel, 11,629 crops) is evaluated strictly held-out.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import clip
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kspr_offline.encoder import l2_normalize
from kspr_offline.probe_coco_prototypes import encode_texts_clip, eval_protos

# Disambiguated noun phrase with natural English article/form (for Channel B & templates)
CANONICAL_ANCHOR: Dict[str, str] = {
    "person": "a person",
    "bicycle": "a bicycle",
    "car": "a car",
    "motorcycle": "a motorcycle",
    "airplane": "an airplane",
    "bus": "a bus",
    "train": "a train",
    "truck": "a truck",
    "boat": "a boat",
    "traffic light": "a traffic light",
    "fire hydrant": "a fire hydrant",
    "stop sign": "a stop sign",
    "parking meter": "a parking meter",
    "bench": "a bench",
    "bird": "a bird",
    "cat": "a cat",
    "dog": "a dog",
    "horse": "a horse",
    "sheep": "a sheep",
    "cow": "a cow",
    "elephant": "an elephant",
    "bear": "a bear",
    "zebra": "a zebra",
    "giraffe": "a giraffe",
    "backpack": "a backpack",
    "umbrella": "an umbrella",
    "handbag": "a handbag",
    "tie": "a necktie",
    "suitcase": "a suitcase",
    "frisbee": "a frisbee",
    "skis": "a pair of skis",
    "snowboard": "a snowboard",
    "sports ball": "a sports ball",
    "kite": "a kite",
    "baseball bat": "a baseball bat",
    "baseball glove": "a baseball glove",
    "skateboard": "a skateboard",
    "surfboard": "a surfboard",
    "tennis racket": "a tennis racket",
    "bottle": "a bottle",
    "wine glass": "a wine glass",
    "cup": "a cup",
    "fork": "a fork",
    "knife": "a knife",
    "spoon": "a spoon",
    "bowl": "a bowl",
    "banana": "a banana",
    "apple": "an apple",
    "sandwich": "a sandwich",
    "orange": "an orange fruit",
    "broccoli": "broccoli",
    "carrot": "a carrot",
    "hot dog": "a hot dog",
    "pizza": "a pizza",
    "donut": "a donut",
    "cake": "a cake",
    "chair": "a chair",
    "couch": "a couch",
    "potted plant": "a potted plant",
    "bed": "a bed",
    "dining table": "a dining table",
    "toilet": "a toilet",
    "tv": "a television",
    "laptop": "a laptop",
    "mouse": "a computer mouse",
    "remote": "a remote control",
    "keyboard": "a computer keyboard",
    "cell phone": "a cell phone",
    "microwave": "a microwave",
    "oven": "a kitchen oven",
    "toaster": "a toaster",
    "sink": "a sink",
    "refrigerator": "a refrigerator",
    "book": "a book",
    "clock": "a clock",
    "vase": "a vase",
    "scissors": "a pair of scissors",
    "teddy bear": "a teddy bear",
    "hair drier": "a hair dryer",
    "toothbrush": "a toothbrush",
}

# Channel A: Concise Visual Subtypes & Material/Form Variants (6 per class, all 80 COCO classes)
# Strictly collision-free (no other COCO category word appears!).
COCO_V3_SUBTYPES: Dict[str, List[str]] = {
    "person": [
        "a photo of a person",
        "a photo of a standing person",
        "a photo of a seated person",
        "a photo of a walking pedestrian",
        "a photo of a human face and shoulders",
        "a photo of an athlete in motion",
    ],
    "bicycle": [
        "a photo of a bicycle",
        "a photo of a road bicycle",
        "a photo of a mountain bicycle",
        "a photo of a parked bicycle",
        "a photo of a commuter bicycle",
        "a photo of a two-wheeled pedal bicycle",
    ],
    "car": [
        "a photo of a car",
        "a photo of a parked sedan car",
        "a photo of a hatchback car",
        "a photo of an SUV passenger car",
        "a photo of a street automobile",
        "a photo of a compact passenger car",
    ],
    "motorcycle": [
        "a photo of a motorcycle",
        "a photo of a sport motorcycle",
        "a photo of a cruiser motorbike",
        "a photo of a parked motorcycle",
        "a photo of a motor scooter",
        "a photo of a street motorbike",
    ],
    "airplane": [
        "a photo of an airplane",
        "a photo of a commercial jet airplane",
        "a photo of a passenger airliner",
        "a photo of a propeller airplane",
        "a photo of a parked aircraft on a runway",
        "a photo of a flying airplane in the sky",
    ],
    "bus": [
        "a photo of a bus",
        "a photo of a city transit bus",
        "a photo of a double-decker bus",
        "a photo of a school bus",
        "a photo of a passenger coach bus",
        "a photo of a public shuttle bus",
    ],
    "train": [
        "a photo of a train",
        "a photo of a passenger train",
        "a photo of a freight locomotive train",
        "a photo of a subway commuter train",
        "a photo of a high-speed bullet train",
        "a photo of linked rail carriages on tracks",
    ],
    "truck": [
        "a photo of a truck",
        "a photo of a pickup truck",
        "a photo of a delivery box truck",
        "a photo of a semi-trailer freight truck",
        "a photo of a utility work truck",
        "a photo of a heavy commercial lorry",
    ],
    "boat": [
        "a photo of a boat",
        "a photo of a sailboat on water",
        "a photo of a small motorboat",
        "a photo of a wooden rowboat or canoe",
        "a photo of a white yacht cruiser",
        "a photo of a docked fishing boat",
    ],
    "traffic light": [
        "a photo of a traffic light",
        "a photo of a street traffic signal",
        "a photo of an overhead stoplight",
        "a photo of a vertical traffic light",
        "a photo of a horizontal traffic signal",
        "a photo of a glowing roadside traffic light",
    ],
    "fire hydrant": [
        "a photo of a fire hydrant",
        "a photo of a painted metal fire hydrant",
        "a photo of a sidewalk fire plug",
        "a photo of a yellow or red fire hydrant",
        "a photo of a cast-iron street fire hydrant",
        "a photo of a weathered roadside fire hydrant",
    ],
    "stop sign": [
        "a photo of a stop sign",
        "a photo of a red octagonal stop sign",
        "a photo of a street stop sign on a pole",
        "a photo of a roadside stop sign",
        "a photo of a weathered red stop sign",
        "a photo of an intersection stop sign",
    ],
    "parking meter": [
        "a photo of a parking meter",
        "a photo of a curbside metal parking meter",
        "a photo of a coin-operated parking meter",
        "a photo of a digital street parking meter",
        "a photo of a sidewalk parking meter post",
        "a photo of a twin-head street parking meter",
    ],
    "bench": [
        "a photo of a bench",
        "a photo of a wooden park bench",
        "a photo of a metal outdoor bench",
        "a photo of a slatted garden bench",
        "a photo of a backless stone or wood bench",
        "a photo of a public waiting bench",
    ],
    "bird": [
        "a photo of a bird",
        "a photo of a perched songbird",
        "a photo of a flying bird with spread wings",
        "a photo of a seabird or gull",
        "a photo of a waterfowl duck or goose",
        "a photo of a standing wild bird",
    ],
    "cat": [
        "a photo of a cat",
        "a photo of a domestic house cat",
        "a photo of a tabby cat",
        "a photo of a fluffy kitten",
        "a photo of a curled-up sleeping cat",
        "a photo of a sitting indoor feline",
    ],
    "dog": [
        "a photo of a dog",
        "a photo of a pet dog",
        "a photo of a furry puppy",
        "a photo of a golden or brown hound dog",
        "a photo of a small terrier dog",
        "a photo of an outdoor domestic canine",
    ],
    "horse": [
        "a photo of a horse",
        "a photo of a brown or white horse",
        "a photo of a saddled riding horse",
        "a photo of a grazing pasture horse",
        "a photo of a pony or stallion",
        "a photo of a trotting equine horse",
    ],
    "sheep": [
        "a photo of a sheep",
        "a photo of a woolly farm sheep",
        "a photo of a white fleece lamb",
        "a photo of a grazing pasture sheep",
        "a photo of a fluffy curly-wool ewe",
        "a photo of a standing herd sheep",
    ],
    "cow": [
        "a photo of a cow",
        "a photo of a black-and-white dairy cow",
        "a photo of a brown beef cow",
        "a photo of a grazing pasture cattle cow",
        "a photo of a farm calf or bull",
        "a photo of a standing bovine cow",
    ],
    "elephant": [
        "a photo of an elephant",
        "a photo of a grey African elephant",
        "a photo of an Asian elephant",
        "a photo of a wild walking elephant",
        "a photo of a baby elephant calf",
        "a photo of a giant tusked elephant",
    ],
    "bear": [
        "a photo of a bear",
        "a photo of a brown grizzly bear",
        "a photo of a black bear",
        "a photo of a white polar bear",
        "a photo of a wild furry bear",
        "a photo of a standing or walking bear",
    ],
    "zebra": [
        "a photo of a zebra",
        "a photo of a striped plains zebra",
        "a photo of a grazing wild zebra",
        "a photo of a black-and-white zebra",
        "a photo of a standing savanna zebra",
        "a photo of a zebra foal",
    ],
    "giraffe": [
        "a photo of a giraffe",
        "a photo of a tall spotted giraffe",
        "a photo of a wild savanna giraffe",
        "a photo of a browsing giraffe",
        "a photo of a long-necked giraffe",
        "a photo of a standing African giraffe",
    ],
    "backpack": [
        "a photo of a backpack",
        "a photo of a school backpack",
        "a photo of a hiking rucksack backpack",
        "a photo of a nylon daypack backpack",
        "a photo of a canvas travel backpack",
        "a photo of a zippered cloth backpack",
    ],
    "umbrella": [
        "a photo of an umbrella",
        "a photo of an open rain umbrella",
        "a photo of a colorful handheld umbrella",
        "a photo of a wide patio parasol umbrella",
        "a photo of a beach shade umbrella",
        "a photo of a folded rain umbrella",
    ],
    "handbag": [
        "a photo of a handbag",
        "a photo of a leather handbag",
        "a photo of a shoulder purse",
        "a photo of a tote handbag",
        "a photo of a fabric handbag",
        "a photo of a clutch purse",
    ],
    "tie": [
        "a photo of a necktie",
        "a photo of a silk necktie",
        "a photo of a striped dress tie",
        "a photo of a solid-colored necktie",
        "a photo of a knotted suit tie",
        "a photo of a patterned formal necktie",
    ],
    "suitcase": [
        "a photo of a suitcase",
        "a photo of a rolling travel suitcase",
        "a photo of a hard-shell luggage suitcase",
        "a photo of a fabric zippered suitcase",
        "a photo of a carry-on wheeled luggage",
        "a photo of a rectangular travel trunk",
    ],
    "frisbee": [
        "a photo of a frisbee",
        "a photo of a plastic frisbee",
        "a photo of a colorful flying frisbee disc",
        "a photo of a round throwing frisbee",
        "a photo of a frisbee gliding in air",
        "a photo of a saucer-shaped frisbee disc",
    ],
    "skis": [
        "a photo of skis",
        "a photo of a pair of snow skis",
        "a photo of alpine downhill skis",
        "a photo of cross-country snow skis",
        "a photo of parallel winter skis",
        "a photo of twin narrow snow skis",
    ],
    "snowboard": [
        "a photo of a snowboard",
        "a photo of a winter snowboard on snow",
        "a photo of a colorful graphic snowboard",
        "a photo of a freestyle snowboard",
        "a photo of a snowboard with boot bindings",
        "a photo of a wide glossy snowboard",
    ],
    "sports ball": [
        "a photo of a sports ball",
        "a photo of a soccer ball",
        "a photo of a basketball",
        "a photo of a volleyball",
        "a photo of a tennis ball",
        "a photo of a white stitched baseball",
    ],
    "kite": [
        "a photo of a kite",
        "a photo of a colorful flying kite",
        "a photo of a diamond kite in the sky",
        "a photo of a triangular delta kite",
        "a photo of a stunt nylon kite",
        "a photo of a box kite aloft",
    ],
    "baseball bat": [
        "a photo of a baseball bat",
        "a photo of a wooden baseball bat",
        "a photo of a metal aluminum baseball bat",
        "a photo of a softball hitting bat",
        "a photo of a tapered wooden batting club",
        "a photo of a black or tan baseball bat",
    ],
    "baseball glove": [
        "a photo of a baseball glove",
        "a photo of a brown leather baseball glove",
        "a photo of a fielder's leather mitt",
        "a photo of a catcher's baseball mitt",
        "a photo of a black leather softball glove",
        "a photo of a laced leather baseball mitt",
    ],
    "skateboard": [
        "a photo of a skateboard",
        "a photo of a wooden street skateboard",
        "a photo of a longboard skateboard",
        "a photo of a trick skateboard deck",
        "a photo of a colorful graphic skateboard",
        "a photo of a four-wheeled skateboard",
    ],
    "surfboard": [
        "a photo of a surfboard",
        "a photo of a longboard surfboard",
        "a photo of a shortboard surfboard",
        "a photo of a fiberglass surfboard",
        "a photo of a colorful beach surfboard",
        "a photo of a surfboard in ocean waves",
    ],
    "tennis racket": [
        "a photo of a tennis racket",
        "a photo of a stringed tennis racquet",
        "a photo of a graphite tennis racket",
        "a photo of a court tennis racket",
        "a photo of a metal oval tennis racket",
        "a photo of an athletic tennis racquet",
    ],
    "bottle": [
        "a photo of a bottle",
        "a photo of a plastic water bottle",
        "a photo of a glass beverage bottle",
        "a photo of a wine or beer bottle",
        "a photo of a soda bottle",
        "a photo of a condiment squeeze bottle",
    ],
    "wine glass": [
        "a photo of a wine glass",
        "a photo of a clear stemmed wine glass",
        "a photo of a red wine glass",
        "a photo of a champagne flute glass",
        "a photo of a crystal goblet glass",
        "a photo of an empty stemmed wine glass",
    ],
    "cup": [
        "a photo of a cup",
        "a photo of a coffee mug cup",
        "a photo of a ceramic teacup",
        "a photo of a paper coffee cup",
        "a photo of a plastic drinking cup",
        "a photo of a glass drinking tumbler",
    ],
    "fork": [
        "a photo of a fork",
        "a photo of a metal dinner fork",
        "a photo of a silver salad fork",
        "a photo of a stainless steel fork",
        "a photo of a disposable plastic fork",
        "a photo of a table eating fork",
    ],
    "knife": [
        "a photo of a knife",
        "a photo of a kitchen chef knife",
        "a photo of a metal butter knife",
        "a photo of a serrated steak knife",
        "a photo of a stainless steel table knife",
        "a photo of a utility paring knife",
    ],
    "spoon": [
        "a photo of a spoon",
        "a photo of a metal table spoon",
        "a photo of a silver teaspoon",
        "a photo of a soup spoon",
        "a photo of a wooden cooking spoon",
        "a photo of a disposable plastic spoon",
    ],
    "bowl": [
        "a photo of a bowl",
        "a photo of a ceramic soup bowl",
        "a photo of a glass salad bowl",
        "a photo of a metal mixing bowl",
        "a photo of a wooden food bowl",
        "a photo of a white porcelain bowl",
    ],
    "banana": [
        "a photo of a banana",
        "a photo of a ripe yellow banana",
        "a photo of a bunch of yellow bananas",
        "a photo of a peeled banana",
        "a photo of a green unripe banana",
        "a photo of curved tropical bananas",
    ],
    "apple": [
        "a photo of an apple",
        "a photo of a shiny red apple",
        "a photo of a crisp green apple",
        "a photo of a fresh whole apple",
        "a photo of a sliced apple",
        "a photo of a yellow-red orchard apple",
    ],
    "sandwich": [
        "a photo of a sandwich",
        "a photo of a sliced club sandwich",
        "a photo of a submarine hoagie sandwich",
        "a photo of a toasted burger sandwich",
        "a photo of a deli bread sandwich",
        "a photo of a triangular cut sandwich",
    ],
    "orange": [
        "a photo of an orange fruit",
        "a photo of a whole navel orange",
        "a photo of a bright citrus orange",
        "a photo of a peeled tangerine orange",
        "a photo of a halved juicy orange",
        "a photo of fresh citrus oranges",
    ],
    "broccoli": [
        "a photo of broccoli",
        "a photo of fresh green broccoli",
        "a photo of broccoli florets",
        "a photo of steamed green broccoli",
        "a photo of raw broccoli heads",
        "a photo of cooked broccoli crowns",
    ],
    "carrot": [
        "a photo of a carrot",
        "a photo of fresh raw carrots",
        "a photo of a whole tapered carrot",
        "a photo of baby peeled carrots",
        "a photo of sliced root carrots",
        "a photo of a bunch of garden carrots",
    ],
    "hot dog": [
        "a photo of a hot dog",
        "a photo of a hot dog in a bun",
        "a photo of a grilled frankfurter hot dog",
        "a photo of a hot dog with mustard",
        "a photo of a sausage roll hot dog",
        "a photo of a street-food hot dog",
    ],
    "pizza": [
        "a photo of a pizza",
        "a photo of a whole round pizza",
        "a photo of a triangular pizza slice",
        "a photo of a pepperoni cheese pizza",
        "a photo of a baked flatbread pizza",
        "a photo of a wood-fired crust pizza",
    ],
    "donut": [
        "a photo of a donut",
        "a photo of a glazed ring donut",
        "a photo of a chocolate frosted donut",
        "a photo of a sprinkled pastry donut",
        "a photo of a powdered sugar doughnut",
        "a photo of a fried sweet doughnut",
    ],
    "cake": [
        "a photo of a cake",
        "a photo of a frosted birthday cake",
        "a photo of a chocolate layer cake",
        "a photo of a slice of frosted cake",
        "a photo of a decorated wedding cake",
        "a photo of a cupcake or dessert cake",
    ],
    "chair": [
        "a photo of a chair",
        "a photo of a wooden dining chair",
        "a photo of a swivel office chair",
        "a photo of a cushioned armchair",
        "a photo of a folding metal chair",
        "a photo of a plastic patio chair",
    ],
    "couch": [
        "a photo of a couch",
        "a photo of a living room sofa",
        "a photo of a fabric upholstered couch",
        "a photo of a leather sofa couch",
        "a photo of a corner sectional couch",
        "a photo of a cushioned loveseat sofa",
    ],
    "potted plant": [
        "a photo of a potted plant",
        "a photo of an indoor potted houseplant",
        "a photo of a leafy green potted plant",
        "a photo of a flowering potted plant",
        "a photo of a potted fern or palm",
        "a photo of a ceramic planter houseplant",
    ],
    "bed": [
        "a photo of a bed",
        "a photo of a made bedroom bed",
        "a photo of a double mattress bed",
        "a photo of a hotel bed with pillows",
        "a photo of a wooden-frame bed",
        "a photo of an unmade bed with blankets",
    ],
    "dining table": [
        "a photo of a dining table",
        "a photo of a wooden dining table",
        "a photo of a rectangular kitchen table",
        "a photo of a round dining table",
        "a photo of a restaurant table",
        "a photo of a glass-top dining table",
    ],
    "toilet": [
        "a photo of a toilet",
        "a photo of a white porcelain toilet",
        "a photo of a bathroom flush toilet",
        "a photo of a ceramic commode toilet",
        "a photo of a public restroom toilet",
        "a photo of a toilet with tank and lid",
    ],
    "tv": [
        "a photo of a television",
        "a photo of a flat-screen TV",
        "a photo of a TV screen display",
        "a photo of a wall-mounted television",
        "a photo of a desktop TV monitor",
        "a photo of an old boxy CRT television",
    ],
    "laptop": [
        "a photo of a laptop",
        "a photo of an open laptop computer",
        "a photo of a silver notebook laptop",
        "a photo of a black clamshell laptop",
        "a photo of a portable laptop on a desk",
        "a photo of a closed slim laptop",
    ],
    "mouse": [
        "a photo of a computer mouse",
        "a photo of a wireless computer mouse",
        "a photo of a black optical computer mouse",
        "a photo of a white desktop computer mouse",
        "a photo of a wired USB computer mouse",
        "a photo of a computer mouse on a desk",
    ],
    "remote": [
        "a photo of a remote control",
        "a photo of a television remote control",
        "a photo of a black handheld remote",
        "a photo of a silver electronic remote",
        "a photo of a wireless media remote control",
        "a photo of a button-covered remote control",
    ],
    "keyboard": [
        "a photo of a computer keyboard",
        "a photo of a black desktop keyboard",
        "a photo of a wireless white keyboard",
        "a photo of a mechanical typing keyboard",
        "a photo of a QWERTY computer keyboard",
        "a photo of a keyboard on an office desk",
    ],
    "cell phone": [
        "a photo of a cell phone",
        "a photo of a touchscreen smartphone",
        "a photo of a black mobile phone",
        "a photo of a flip feature cell phone",
        "a photo of a handheld mobile smartphone",
        "a photo of a glowing smartphone screen",
    ],
    "microwave": [
        "a photo of a microwave",
        "a photo of a countertop microwave",
        "a photo of a stainless steel microwave",
        "a photo of a white kitchen microwave",
        "a photo of a black digital microwave",
        "a photo of a built-in kitchen microwave",
    ],
    "oven": [
        "a photo of a kitchen oven",
        "a photo of a cooking stove oven",
        "a photo of a stainless steel gas oven",
        "a photo of a built-in wall baking oven",
        "a photo of an electric range oven",
        "a photo of a home kitchen stove",
    ],
    "toaster": [
        "a photo of a toaster",
        "a photo of a chrome bread toaster",
        "a photo of a two-slice kitchen toaster",
        "a photo of a stainless steel toaster",
        "a photo of a countertop pop-up toaster",
        "a photo of a four-slice slot toaster",
    ],
    "sink": [
        "a photo of a sink",
        "a photo of a bathroom porcelain sink",
        "a photo of a stainless steel kitchen sink",
        "a photo of a washbasin sink with faucet",
        "a photo of a pedestal bathroom sink",
        "a photo of a double-basin countertop sink",
    ],
    "refrigerator": [
        "a photo of a refrigerator",
        "a photo of a stainless steel refrigerator",
        "a photo of a white kitchen fridge",
        "a photo of a double-door refrigerator",
        "a photo of a commercial glass-door fridge",
        "a photo of a tall freezer refrigerator",
    ],
    "book": [
        "a photo of a book",
        "a photo of a hardcover printed book",
        "a photo of an open paperback book",
        "a photo of a stack of library books",
        "a photo of a row of book spines",
        "a photo of a thick textbook",
    ],
    "clock": [
        "a photo of a clock",
        "a photo of a round analog wall clock",
        "a photo of a street tower clock",
        "a photo of a bedside alarm clock",
        "a photo of a digital LED clock",
        "a photo of a vintage pendulum clock",
    ],
    "vase": [
        "a photo of a vase",
        "a photo of a ceramic flower vase",
        "a photo of a clear glass vase",
        "a photo of a painted porcelain vase",
        "a photo of a tall narrow decorative vase",
        "a photo of a floral vessel vase",
    ],
    "scissors": [
        "a photo of scissors",
        "a photo of a pair of metal scissors",
        "a photo of office craft scissors",
        "a photo of stainless steel kitchen shears",
        "a photo of plastic-handled scissors",
        "a photo of sewing cutting scissors",
    ],
    "teddy bear": [
        "a photo of a teddy bear",
        "a photo of a brown plush teddy bear",
        "a photo of a soft stuffed teddy bear",
        "a photo of a fuzzy toy teddy bear",
        "a photo of a sitting plush teddy bear",
        "a photo of a beige stuffed plush toy",
    ],
    "hair drier": [
        "a photo of a hair dryer",
        "a photo of a handheld blow dryer",
        "a photo of a black plastic hair dryer",
        "a photo of a salon hair drier",
        "a photo of a compact travel hair dryer",
        "a photo of a corded electric hair dryer",
    ],
    "toothbrush": [
        "a photo of a toothbrush",
        "a photo of a plastic manual toothbrush",
        "a photo of an electric toothbrush",
        "a photo of a colorful bristled toothbrush",
        "a photo of a dental hygiene toothbrush",
        "a photo of a slim bathroom toothbrush",
    ],
}

# Channel B: Atomic Visual Attributes (6 single-fact cues per class, ALWAYS anchored with CANONICAL_ANCHOR!)
# Format: "a photo of {CANONICAL_ANCHOR[c]}, {cue}"
COCO_V3_ATOMIC_CUES: Dict[str, List[str]] = {
    "person": [
        "which has a human head, face, and hair",
        "which has a clothed torso and two arms",
        "which stands or walks upright on two legs",
        "which wears everyday fabric garments",
        "which has visible hands, shoulders, and posture",
        "which appears in an upright or seated human silhouette",
    ],
    "bicycle": [
        "which has two thin circular spoked wheels",
        "which has a triangular tubular metal frame",
        "which has front steering handlebars and brake levers",
        "which has a narrow saddle seat atop a post",
        "which has foot pedals and a metal drive chain",
        "which has slim rubber tires and wire spokes",
    ],
    "car": [
        "which has four rubber tires in wheel arches",
        "which has a sloped glass windshield and side windows",
        "which has a glossy painted metal body and hood",
        "which has front headlights, grille, and bumper",
        "which has rear red taillights and trunk",
        "which has hinged side doors and wing mirrors",
    ],
    "motorcycle": [
        "which has two thick treaded tires on sturdy rims",
        "which has wide front handlebars and a headlight",
        "which has an exposed metallic engine block",
        "which has a sculpted fuel tank and padded seat",
        "which has a chrome exhaust muffler pipe",
        "which has front suspension struts and a curved mudguard",
    ],
    "airplane": [
        "which has a long cylindrical metallic fuselage",
        "which has two wide rigid outstretched wings",
        "which has a tall vertical tail fin and rudder",
        "which has underslung turbine engines or propellers",
        "which has a pointed cockpit nose and small windows",
        "which has wheeled landing gear or sleek wingtips",
    ],
    "bus": [
        "which has a long tall boxy rectangular body",
        "which has a continuous row of large side windows",
        "which has a wide flat vertical front windshield",
        "which has an illuminated route sign above the glass",
        "which has large heavy rubber wheels and high sides",
        "which has a flat roof and folding passenger doors",
    ],
    "train": [
        "which runs along parallel steel railway tracks",
        "which has long linked metallic passenger or freight cars",
        "which has a heavy front locomotive engine",
        "which has uniform rows of side carriage windows",
        "which has steel wheel bogies and couplings",
        "which has an aerodynamic or flat steel front nose",
    ],
    "truck": [
        "which has a high boxy driver cab and wide grille",
        "which has a large rectangular cargo box or open rear deck",
        "which sits high on heavy rugged tires",
        "which has tall flat vertical trailer sides",
        "which has large rectangular side mirrors and bumper",
        "which has a sturdy heavy-duty steel chassis",
    ],
    "boat": [
        "which has a curved pointed fiberglass or wooden hull",
        "which floats on water with visible reflections",
        "which has an open deck, cockpit, or cabin roof",
        "which has a tall mast and sails or stern motor",
        "which has tapered bow edges and deck railings",
        "which has a buoyant curved watercraft silhouette",
    ],
    "traffic light": [
        "which has three stacked circular signal lenses",
        "which has a dark rectangular metal or plastic housing",
        "which has curved hooded visors over round lights",
        "which glows red, yellow, or green on a dark face",
        "which mounts overhead on a street pole or cable",
        "which has three aligned round glass lamps",
    ],
    "fire hydrant": [
        "which is a stout short vertical cast-iron street pillar",
        "which has twin threaded circular side hose nozzles",
        "which has a domed bolted top cap and valve nut",
        "which has thick weathered painted metal ridges",
        "which has short hanging chains on side outlets",
        "which stands upright near a sidewalk curb",
    ],
    "stop sign": [
        "which is a flat red eight-sided octagonal metal plate",
        "which has four bold white capital letters across center",
        "which has a crisp thin white outer border",
        "which mounts flat atop a narrow vertical steel post",
        "which has a bright reflective red matte surface",
        "which shows an unmistakable octagonal traffic outline",
    ],
    "parking meter": [
        "which has a rounded chunky cast-metal top head",
        "which sits atop a thin vertical steel pipe post",
        "which has a small glass dial or digital display window",
        "which has a coin slot and small keypad buttons",
        "which has a grey weathered painted metal casing",
        "which stands upright along a street curb",
    ],
    "bench": [
        "which has long horizontal parallel wooden slats",
        "which is supported by curved iron or stone end legs",
        "which has a wide multi-seat horizontal plank surface",
        "which has an angled slatted wooden backrest",
        "which has sturdy metal side armrests and frame",
        "which is a long outdoor seating structure",
    ],
    "bird": [
        "which is covered in layered textured feathers",
        "which has a sharp pointed beak or smooth bill",
        "which has folded or outstretched feathered wings",
        "which has slender legs and thin clawed feet",
        "which has small dark eyes on a feathered head",
        "which has a fanned feather tail",
    ],
    "cat": [
        "which has two upright pointed triangular ears",
        "which has long fine facial whiskers and a tiny nose",
        "which has almond-shaped eyes and soft fur coat",
        "which has four compact soft padded paws",
        "which has a long flexible furry tail",
        "which has a small rounded feline face",
    ],
    "dog": [
        "which has an elongated muzzle and dark wet nose",
        "which has floppy or erect furry ears",
        "which has a short, smooth, or shaggy fur coat",
        "which stands on four furry legs and paws",
        "which has expressive eyes and a wagging tail",
        "which has a broad canine snout and open or closed mouth",
    ],
    "horse": [
        "which has a long muscular arched neck",
        "which has a coarse flowing hair mane and long tail",
        "which stands on four tall slender hooved legs",
        "which has an elongated head and small pointed ears",
        "which has a smooth glossy brown, black, or white coat",
        "which has a strong broad back and hard hooves",
    ],
    "sheep": [
        "which is covered in thick curly woolly fleece",
        "which has a narrow smooth face and small side ears",
        "which stands on four thin short dark legs",
        "which has a plump rounded wool-covered torso",
        "which has dense lumpy off-white or dark wool",
        "which has a compact woolly farm silhouette",
    ],
    "cow": [
        "which has a large heavy boxy torso",
        "which has a wide blunt flat wet muzzle",
        "which has patched black-and-white or solid short hide",
        "which has large side-set ears and optional horns",
        "which stands on four sturdy hooved legs",
        "which has a long slender tufted tail",
    ],
    "elephant": [
        "which has a long muscular flexible trunk",
        "which has massive broad flapping fan-like ears",
        "which has thick deeply wrinkled grey hide",
        "which has four huge cylindrical pillar legs",
        "which has curved pale ivory tusks beside the trunk",
        "which has a towering heavy domed back",
    ],
    "bear": [
        "which has thick coarse shaggy dark or white fur",
        "which has small rounded ears on a broad head",
        "which has a heavy muscular body and humped shoulders",
        "which has a blunt dark muzzle and snout",
        "which walks on four thick clawed furry paws",
        "which has a bulky stocky wild mammal silhouette",
    ],
    "zebra": [
        "which is covered in bold black-and-white stripes",
        "which has a short stiff upright striped mane",
        "which stands on four slender striped hooved legs",
        "which has a dark muzzle and crisp facial stripes",
        "which has vertical high-contrast hide bands",
        "which has a sleek muscular equine body",
    ],
    "giraffe": [
        "which has an extraordinarily long slender neck",
        "which is covered in tan-brown polygonal spots",
        "which stands on four very tall spindly legs",
        "which has a tiny head with two horn-like ossicones",
        "which has a steeply sloped spotted back",
        "which has a pale cream coat patterned with brown patches",
    ],
    "backpack": [
        "which has two padded fabric shoulder straps",
        "which has a soft dome-topped zippered cloth body",
        "which has stitched front storage pockets and zippers",
        "which is made of durable nylon or canvas fabric",
        "which has plastic buckle clips and a top loop",
        "which has side mesh pockets and webbing straps",
    ],
    "umbrella": [
        "which has a wide domed octagonal fabric canopy",
        "which has radiating thin metal wire ribs underneath",
        "which has a slim central vertical shaft and handle",
        "which has scalloped pointed fabric panel edges",
        "which has a curved hooked grip or straight pole",
        "which has a stretched taut waterproof shade dome",
    ],
    "handbag": [
        "which has curved arched top carry handles",
        "which has a structured leather or stitched cloth body",
        "which has a shoulder strap and metallic clasp hardware",
        "which has a zippered or flap top opening",
        "which has a compact rectangular or slouchy pouch shape",
        "which has decorative buckles, seams, or leather grain",
    ],
    "tie": [
        "which is a long narrow tapered silk fabric strip",
        "which hangs vertically down the front of a collared shirt",
        "which has a compact triangular knot at the top",
        "which ends in a sharp pointed V-shaped bottom tip",
        "which shows woven diagonal stripes, sheen, or pattern",
        "which rests centered over a formal dress shirt",
    ],
    "suitcase": [
        "which is a boxy rectangular structured travel case",
        "which has a telescoping metal pull handle",
        "which has small corner caster wheels at the base",
        "which has a ribbed hard plastic or zippered cloth shell",
        "which has side carry grips, zippers, or metal latches",
        "which has flat vertical sides and rounded corners",
    ],
    "frisbee": [
        "which is a flat circular molded plastic disc",
        "which has a smoothly rolled curved outer rim lip",
        "which has concentric grip ridges near the edge",
        "which has a bright solid color or printed graphic top",
        "which appears thin and saucer-shaped when seen edge-on",
        "which has a smooth symmetric round plastic surface",
    ],
    "skis": [
        "which are two very long thin parallel snow planks",
        "which have narrow curved upturned front tips",
        "which have mechanical boot bindings mounted at center",
        "which have glossy graphic laminated top surfaces",
        "which appear as twin skinny straight gliding boards",
        "which have sharp metal edges along long flat runners",
    ],
    "snowboard": [
        "which is a single wide flat plank with oval upturned ends",
        "which has two angled strap bindings bolted across it",
        "which has a wide glossy colorful graphic deck",
        "which has rounded symmetric nose and tail curves",
        "which has high-back buckled foot cradles",
        "which has a gently waisted wide laminated edge",
    ],
    "sports ball": [
        "which has a perfectly round spherical shape",
        "which has stitched leather, rubber, or felt panels",
        "which has distinct geometric seam lines or ribs",
        "which has a textured grippy athletic surface",
        "which has high-contrast patterned game panels",
        "which appears as a symmetric circular playing sphere",
    ],
    "kite": [
        "which has a lightweight diamond or delta nylon sail",
        "which floats high aloft against open sky",
        "which has a long fluttering ribbon tail or streamers",
        "which has thin cross-spar rods stretching bright cloth",
        "which has crisp geometric colorful fabric panels",
        "which is tethered by a thin angled string",
    ],
    "baseball bat": [
        "which is a straight tapered cylindrical wood or metal club",
        "which widens smoothly from a thin grip to a thick barrel",
        "which has a small flared knob at the handle end",
        "which has taped grip wrapping near the bottom",
        "which has a smooth varnished wood or glossy alloy finish",
        "which has a rounded blunt top barrel end",
    ],
    "baseball glove": [
        "which is an oversized padded stitched leather hand mitt",
        "which has a deep concave catching pocket",
        "which has interlaced rawhide webbing between thumb and fingers",
        "which has thick laced leather finger stalls",
        "which has worn creased brown or dark leather texture",
        "which has thick curved padded edges",
    ],
    "skateboard": [
        "which has a short narrow oval wooden deck",
        "which rolls on four small solid urethane wheels",
        "which has rough black grip tape on the top deck",
        "which has two metal wheel-axle trucks underneath",
        "which has gently upturned curved nose and tail ends",
        "which has colorful printed graphics on the underside",
    ],
    "surfboard": [
        "which is a long sleek pointed fiberglass water board",
        "which has smooth curved outer rails and a tapered nose",
        "which has glossy waxed resin finish and central stripe",
        "which has small curved stabilizing fins near the tail",
        "which has an elongated streamlined teardrop silhouette",
        "which has bright painted stripes or plain white foam core",
    ],
    "tennis racket": [
        "which has a large oval frame filled with criss-cross strings",
        "which has a forked triangular throat neck",
        "which has a straight tape-wrapped hand grip handle",
        "which has a crisp square grid of taut nylon strings",
        "which has a slim painted graphite or alloy rim",
        "which has an unmistakable oval-head-and-handle silhouette",
    ],
    "bottle": [
        "which has an upright cylindrical glass or plastic body",
        "which tapers into a slender narrow top neck",
        "which has a sealed screw cap, cork, or nozzle top",
        "which has a wrapped printed paper or plastic label",
        "which has smooth reflective translucent or clear walls",
        "which holds visible liquid inside a tall round container",
    ],
    "wine glass": [
        "which has a transparent tulip-shaped curved glass goblet",
        "which stands on a very thin vertical glass stem",
        "which rests on a flat circular glass foot base",
        "which has crisp light reflections on thin clear crystal",
        "which has a delicate narrow circular drinking rim",
        "which has a classic goblet-stem-foot silhouette",
    ],
    "cup": [
        "which is a compact cylindrical drinking vessel",
        "which has a curved C-shaped side finger handle or smooth walls",
        "which is made of ceramic, paper, plastic, or clear glass",
        "which has an open circular top drinking rim",
        "which has a flat circular base slightly narrower than its rim",
        "which is a hand-sized everyday beverage container",
    ],
    "fork": [
        "which has a slender flat metallic or plastic handle",
        "which ends in three or four parallel pointed prongs",
        "which has narrow vertical gaps between slim tines",
        "which has a shiny reflective stainless silver finish",
        "which has a narrow neck curving into pronged teeth",
        "which is a slim elongated eating utensil",
    ],
    "knife": [
        "which has a flat tapered metal cutting blade",
        "which has a solid wood, plastic, or steel grip handle",
        "which has a straight sharp or finely serrated edge",
        "which has a shiny metallic blade tapering to a tip",
        "which has a clean elongated blade-and-handle outline",
        "which is a flat straight culinary or table cutting tool",
    ],
    "spoon": [
        "which has a thin elongated straight handle",
        "which ends in a smooth oval concave cupped scoop",
        "which has a shiny reflective metal or smooth wooden finish",
        "which has a rounded elliptical head with no prongs",
        "which curves gently at the neck into a shallow scoop",
        "which is a sleek oval-headed eating or stirring utensil",
    ],
    "bowl": [
        "which has a wide open circular top rim",
        "which has a deep concave hemispherical interior",
        "which has smooth curved ceramic, glass, or metal walls",
        "which rests on a narrower flat circular base",
        "which is a round dish-like container for food or soup",
        "which has a deep curved basin silhouette",
    ],
    "banana": [
        "which has a distinctive elongated crescent curved shape",
        "which has a smooth bright yellow or pale green peel",
        "which has dark woody stem ends and gentle ridges",
        "which grows clustered in curved hanging bunches",
        "which has soft creamy flesh when peeled open",
        "which has brown speckles on ripe yellow skin",
    ],
    "apple": [
        "which has a compact rounded spherical fruit shape",
        "which has smooth waxy shiny red, green, or yellow skin",
        "which has a recessed top dimple with a thin brown stem",
        "which has crisp glossy natural surface highlights",
        "which has subtle mottled streaks across round skin",
        "which has pale white flesh when cut open",
    ],
    "sandwich": [
        "which has two outer bread slices, roll halves, or bun",
        "which shows stacked colorful fillings between bread",
        "which has visible layers of lettuce, tomato, cheese, or meat",
        "which has soft golden crust and pale bread crumb edges",
        "which is often cut diagonally into neat triangles",
        "which has a layered handheld bread-and-filling profile",
    ],
    "orange": [
        "which has a round spherical citrus fruit shape",
        "which has a bright tangerine-colored dimpled porous peel",
        "which has tiny pebbled oil glands across its rind",
        "which reveals radial juicy citrus segments when halved",
        "which has white pith lining inside a thick citrus rind",
        "which has a small green or brown stem button at top",
    ],
    "broccoli": [
        "which has dense bumpy clusters of dark green florets",
        "which has thick firm pale-green branching stalks",
        "which has a miniature tree-like crown silhouette",
        "which has granular beaded deep-green bud texture",
        "which has compact tightly packed green vegetable heads",
        "which shows crisp matte forest-green florets",
    ],
    "carrot": [
        "which has a long slim tapered conical root shape",
        "which has a vivid bright reddish-amber root skin",
        "which has fine faint horizontal root rings along its body",
        "which tapers smoothly to a blunt rounded tip",
        "which sometimes has feathery green leafy tops",
        "which shows bright solid crisp root flesh when sliced",
    ],
    "hot dog": [
        "which has a glossy browned cylindrical sausage frankfurter",
        "which sits nestled inside a soft split oblong bread bun",
        "which often has squiggly yellow mustard or red ketchup lines",
        "which has rounded sausage ends peeking past the bun",
        "which is an elongated handheld bun-and-sausage snack",
        "which may be topped with chopped relish or onions",
    ],
    "pizza": [
        "which has a flat round or triangular baked dough crust",
        "which is topped with melted bubbly golden mozzarella cheese",
        "which has red tomato sauce beneath melted cheese",
        "which has scattered round pepperoni or vegetable toppings",
        "which has a raised slightly charred golden outer crust rim",
        "which shows radial slice cuts across a flat circular pie",
    ],
    "donut": [
        "which has a plump fried ring shape with a center hole",
        "which is coated in glossy icing, glaze, or sugar",
        "which has golden browned fried dough around its edges",
        "which is often topped with colorful sprinkles or chocolate",
        "which has a soft puffy circular pastry silhouette",
        "which has a smooth shiny sweet glaze surface",
    ],
    "cake": [
        "which has thick creamy frosting covering baked sponge layers",
        "which has a tall round, square, or triangular wedge shape",
        "which has piped icing borders, berries, or candles on top",
        "which shows distinct moist crumb and cream layers when sliced",
        "which has smooth or swirled buttercream icing sides",
        "which is a decorated sweet baked dessert",
    ],
    "chair": [
        "which has a flat single-seat platform and upright backrest",
        "which stands on four straight legs or a wheeled swivel base",
        "which has wooden, metal, plastic, or upholstered frame",
        "which is sized for a single seated individual",
        "which often has side armrests and vertical back slats",
        "which has an L-shaped upright seating silhouette",
    ],
    "couch": [
        "which is a long wide multi-seat upholstered lounge sofa",
        "which has plush thick seat cushions and padded backrest",
        "which has raised padded armrests at both ends",
        "which is covered in woven fabric or smooth leather",
        "which sits low to the floor with soft throw pillows",
        "which has a wide horizontal cushioned seating profile",
    ],
    "potted plant": [
        "which has lush green foliage stems growing from a container",
        "which sits inside a terracotta, ceramic, or plastic planter",
        "which has branching leaves, fronds, or colorful blooms",
        "which shows dark potting soil at the base of green stems",
        "which combines organic green leaves with a solid pot base",
        "which has an upright leafy indoor decorative silhouette",
    ],
    "bed": [
        "which has a large wide rectangular padded mattress",
        "which is covered with draped cloth sheets and a quilt",
        "which has stacked rectangular stuffed pillows at the head",
        "which has a wooden or metal headboard frame behind it",
        "which has soft folded blankets over a flat sleeping surface",
        "which fills a large horizontal rectangular bedroom footprint",
    ],
    "dining table": [
        "which has a large flat horizontal wooden or glass tabletop",
        "which is supported by sturdy vertical corner or pedestal legs",
        "which has a wide smooth rectangular or round eating surface",
        "which often has place mats, cloth, or dishes resting atop it",
        "which stands at waist height as a spacious eating surface",
        "which has clean straight tabletop edges and apron frame",
    ],
    "toilet": [
        "which is made of glossy white molded porcelain",
        "which has a hollow oval water basin with hinged oval seat",
        "which has a rectangular ceramic water tank behind the seat",
        "which has a small metallic flush lever or top push button",
        "which rests on a sculpted vertical porcelain floor pedestal",
        "which has an unmistakable bathroom porcelain commode silhouette",
    ],
    "tv": [
        "which has a wide flat rectangular video display screen",
        "which is framed by a thin dark plastic or metal bezel",
        "which shows glowing colorful video imagery or glossy black glass",
        "which rests on a center pedestal stand or mounts on a wall",
        "which has a wide rectangular 16:9 screen silhouette",
        "which sits on a media console as a large display monitor",
    ],
    "laptop": [
        "which has a hinged clamshell opening into screen and base",
        "which has a flat rectangular glowing LCD display lid",
        "which has a flat built-in typing deck and central trackpad",
        "which has a thin metallic silver or matte black housing",
        "which opens at an obtuse L-shaped viewing angle",
        "which is a compact portable folding computer",
    ],
    "mouse": [
        "which has a small palm-sized domed oval plastic body",
        "which has two divided front click buttons and a scroll wheel",
        "which has a smooth contoured ergonomic shell",
        "which rests flat on a desk surface beside a computer",
        "which is either wireless or attached to a thin cable",
        "which has a sleek compact teardrop pointing silhouette",
    ],
    "remote": [
        "which is a narrow slim rectangular handheld plastic bar",
        "which is covered in dense rows of tiny rubber buttons",
        "which has a circular directional pad and numbered keypad",
        "which has small color-coded power and volume keys",
        "which has a matte black or silver elongated casing",
        "which fits comfortably in one hand as an electronic controller",
    ],
    "keyboard": [
        "which is a wide flat rectangular board packed with square keys",
        "which has staggered horizontal rows of labeled letter keys",
        "which has a long horizontal spacebar along the bottom row",
        "which has matte black, grey, or white plastic keycaps",
        "which has a crisp grid-like pattern of uniform key tops",
        "which rests flat as a rectangular typing input panel",
    ],
    "cell phone": [
        "which is a sleek palm-sized thin rectangular glass slab",
        "which has a glowing rectangular touchscreen displaying icons",
        "which has rounded corners and slim metallic side edges",
        "which has small circular camera lenses on the back panel",
        "which is held easily in one hand or rests flat",
        "which has a dark reflective pocket-sized display screen",
    ],
    "microwave": [
        "which is a compact boxy rectangular countertop appliance",
        "which has a dark tinted rectangular glass door with mesh",
        "which has a vertical side control panel with digital timer",
        "which has a neat grid of numeric touch pads beside the door",
        "which has a side-hinged front door and handle or push button",
        "which has a smooth white, black, or stainless metal cabinet",
    ],
    "oven": [
        "which has a large wide pull-down front glass baking door",
        "which has a long horizontal metal bar handle across top",
        "which has rows of round rotary heat-control dials",
        "which has flat stovetop burner grates on top of the range",
        "which is a large floor-standing or built-in kitchen appliance",
        "which shows metal baking racks behind its dark glass window",
    ],
    "toaster": [
        "which is a small compact glossy chrome or metal box",
        "which has two or four narrow parallel bread slots on top",
        "which has a small push-down side lever and browning dial",
        "which has rounded shiny metallic corners and compact height",
        "which sits as a miniature bread-browning countertop unit",
        "which shows parallel top openings in a shiny steel shell",
    ],
    "sink": [
        "which has a recessed hollow porcelain or stainless metal basin",
        "which has a curved shiny chrome water faucet spout above it",
        "which has a small round metallic drain hole in the bottom",
        "which has hot-and-cold water handles or lever next to the spout",
        "which is inset into a flat vanity counter or kitchen counter",
        "which has smooth concave basin walls under a metal tap",
    ],
    "refrigerator": [
        "which is a tall large upright boxy kitchen cabinet",
        "which has smooth flat white, black, or stainless steel doors",
        "which has long vertical metallic door handles",
        "which has separate upper and lower freezer and fridge doors",
        "which sometimes has a recessed water-and-ice dispenser",
        "which stands nearly full height as a massive kitchen unit",
    ],
    "book": [
        "which has a flat rectangular printed front cover and spine",
        "which has a thick crisp white edge of stacked paper pages",
        "which opens flat into two facing columns of printed text",
        "which has colorful cover typography, artwork, or cloth binding",
        "which has straight rectangular corners and glued spine",
        "which sits flat, open, or stacked vertically in rows",
    ],
    "clock": [
        "which has a circular or square dial face marked with numbers",
        "which has pointed hour and minute hands radiating from center",
        "which has twelve evenly spaced hour ticks around its rim",
        "which has a clear protective glass face and solid bezel frame",
        "which displays glowing digital time digits or analog hands",
        "which hangs on a wall, stands on a desk, or tops a tower",
    ],
    "vase": [
        "which is a tall sculpted hollow ceramic or glass vessel",
        "which has a gracefully curved rounded belly and narrow neck",
        "which has an open circular top mouth for holding stems",
        "which has glossy glazed, painted, or clear glass walls",
        "which stands upright as a symmetric decorative container",
        "which tapers smoothly from a stable flat base to a flared rim",
    ],
    "scissors": [
        "which has two flat pointed metal blades joined at a center pivot",
        "which forms an X-shaped crossing silhouette when opened",
        "which has twin oval finger-loop handles at the back",
        "which has shiny metallic cutting blades and colored grip rings",
        "which tapers into sharp straight metal shearing points",
        "which has symmetric twin looped rings attached to crossed blades",
    ],
    "teddy bear": [
        "which is a soft fuzzy brown or beige plush stuffed toy",
        "which has tiny rounded plush ears and stitched snout",
        "which has glossy black button eyes and soft padded limbs",
        "which has a chubby huggable plush body and short legs",
        "which has velvety fur texture and stitched cloth seams",
        "which sits upright as a cute stuffed fabric figure",
    ],
    "hair drier": [
        "which has an L-shaped or T-shaped molded plastic body",
        "which has a cylindrical air-blowing barrel and pistol handle",
        "which has a tapered front nozzle and rear circular vent grille",
        "which has small rocker power switches on the vertical grip",
        "which has a glossy plastic casing and thick power cord",
        "which has a perpendicular barrel-and-grip handheld silhouette",
    ],
    "toothbrush": [
        "which has a very slim narrow elongated plastic handle",
        "which ends in a tiny compact rectangular tuft of bristles",
        "which has dense short upright white or colored nylon bristles",
        "which has a contoured rubberized slim grip shaft",
        "which has a miniature oblong brush head at one tip",
        "which is a lightweight narrow handheld dental stick",
    ],
}

DET_16_TEMPLATES = [
    "a photo of {}.",
    "a cropped photo of {}.",
    "a close-up photo of {}.",
    "a bright photo of {}.",
    "a dark photo of {}.",
    "a blurry photo of {}.",
    "a low resolution photo of {}.",
    "a realistic photograph of {}.",
    "a clear photo of {}.",
    "a photo of a hard to see {}.",
    "a good photo of {}.",
    "a photo of {} in a scene.",
]


def audit_collisions(all_names_80: List[str]) -> Tuple[int, List[str]]:
    """Verify zero cross-class whole-word collisions across all 80 COCO classes."""
    warnings: List[str] = []
    # Allow benign compound self-overlap only when the class name itself contains another class name
    # (e.g., "hot dog" contains "dog", "teddy bear" contains "bear", "wine glass" vs none).
    for c in all_names_80:
        anchor = CANONICAL_ANCHOR[c]
        phrases = COCO_V3_SUBTYPES[c] + [f"a photo of {anchor}, {cue}" for cue in COCO_V3_ATOMIC_CUES[c]]
        for ph in phrases:
            low = ph.lower()
            for other in all_names_80:
                if other == c:
                    continue
                if other in c.split() or other in c:
                    # Skip unavoidable substring of class name itself (e.g. "dog" in "hot dog", "bear" in "teddy bear")
                    continue
                if re.search(rf"(?<![a-z]){re.escape(other)}(?![a-z])", low):
                    warnings.append(f"class={c!r} mentions {other!r} in {ph!r}")
    return len(warnings), warnings


def main() -> None:
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    meta = json.loads((probe_dir / "ov_coco_meta.json").read_text(encoding="utf-8"))
    cats_65 = meta["categories_65"]
    cat_names_65 = [c["name"] for c in cats_65]
    base_indices = meta["base_indices"]
    novel_indices = meta["novel_indices"]

    ori_cats = sorted(
        json.loads(Path("/22liushoulong/datasets/coco_real/zero-shot/instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    ori_names_80 = [c["name"] for c in ori_cats]
    assert set(ori_names_80) == set(CANONICAL_ANCHOR.keys()) == set(COCO_V3_SUBTYPES.keys()) == set(COCO_V3_ATOMIC_CUES.keys())

    n_col, col_list = audit_collisions(ori_names_80)
    print(f"[Audit] Cross-class whole-word collisions across all 80 COCO classes: {n_col}")
    for w in col_list[:20]:
        print("  [COLLISION]", w)

    tr = np.load(probe_dir / "coco_train_base_crops.npz")
    va = np.load(probe_dir / "coco_val_65_crops.npz")
    tr_f, tr_y = tr["feats"], tr["labels"]
    va_f, va_y = va["feats"], va["labels"]
    print(f"[Data] train_base={tr_f.shape} ({len(np.unique(tr_y))} classes), val_65={va_f.shape} ({len(np.unique(va_y))} classes)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(meta["clip_model"], device=device)
    model.eval()

    # Encode all channels for 65 OV-COCO classes
    proto_bare = encode_texts_clip(model, cat_names_65, device)
    proto_photo = encode_texts_clip(model, [f"a photo of a {c}" for c in cat_names_65], device)
    proto_tmpl_raw = np.zeros((65, 512), dtype=np.float32)
    proto_tmpl_canon = np.zeros((65, 512), dtype=np.float32)
    proto_sub = np.zeros((65, 512), dtype=np.float32)
    proto_attr = np.zeros((65, 512), dtype=np.float32)
    proto_attr_critic = np.zeros((65, 512), dtype=np.float32)

    # Precompute base image centroids from train2017 BASE ONLY (for Eq. 2 visual critic!)
    base_mean_img = {
        b: l2_normalize(tr_f[tr_y == b].mean(axis=0)) for b in base_indices if (tr_y == b).any()
    }
    base_set = set(base_indices)

    for i, cname in enumerate(cat_names_65):
        anchor = CANONICAL_ANCHOR[cname]
        proto_tmpl_raw[i] = l2_normalize(
            encode_texts_clip(model, [t.format(f"a {cname}") for t in DET_16_TEMPLATES], device).mean(axis=0)
        )
        proto_tmpl_canon[i] = l2_normalize(
            encode_texts_clip(model, [t.format(anchor) for t in DET_16_TEMPLATES], device).mean(axis=0)
        )
        sub_embs = encode_texts_clip(model, COCO_V3_SUBTYPES[cname], device)
        attr_prompts = [f"a photo of {anchor}, {cue}" for cue in COCO_V3_ATOMIC_CUES[cname]]
        attr_embs = encode_texts_clip(model, attr_prompts, device)

        proto_sub[i] = l2_normalize(sub_embs.mean(axis=0))
        proto_attr[i] = l2_normalize(attr_embs.mean(axis=0))

    # Eq. (2) / Eq. (5) CLIP Critic selection over combined 12 visual prompts (6 subtypes + 6 atomic attrs)
    sim_mat = proto_tmpl_canon @ proto_tmpl_canon.T
    competitors = {i: np.argsort(-(np.where(np.arange(65) == i, -np.inf, sim_mat[i])))[:5].tolist() for i in range(65)}
    proto_v3_critic = np.zeros((65, 512), dtype=np.float32)
    for i, cname in enumerate(cat_names_65):
        anchor = CANONICAL_ANCHOR[cname]
        all_prompts = COCO_V3_SUBTYPES[cname] + [f"a photo of {anchor}, {cue}" for cue in COCO_V3_ATOMIC_CUES[cname]]
        embs = encode_texts_clip(model, all_prompts, device)
        s_sd = (embs @ proto_tmpl_canon[i]) - np.max(embs @ proto_tmpl_canon[competitors[i]].T, axis=1)
        if i in base_set and i in base_mean_img:
            q = 0.85 * (embs @ base_mean_img[i]) + 0.15 * s_sd
        else:
            q = 0.85 * (embs @ proto_tmpl_canon[i]) + 0.15 * s_sd
        top_k = np.argsort(-q)[:8]
        proto_v3_critic[i] = l2_normalize(embs[top_k].mean(axis=0))

    # Strict Base-Only Simplex Calibration on train2017 BASE crops (5,760 crops, 48 base classes)
    best_w = (0.2, 0.4, 0.4)
    best_tr_score = -1.0
    for wt in np.linspace(0.0, 0.6, 7):
        for ws in np.linspace(0.0, 1.0 - wt, 11):
            wa = max(0.0, 1.0 - wt - ws)
            cand = l2_normalize(wt * proto_tmpl_canon + ws * proto_sub + wa * proto_attr, axis=1)
            r_tr = eval_protos(tr_f, tr_y, cand, base_indices, [])["base"]
            score = r_tr["macro_top1"] + 50.0 * r_tr["mean_margin"]  # jointly reward accuracy & margin
            if score > best_tr_score:
                best_tr_score = score
                best_w = (float(wt), float(ws), float(wa))

    wt, ws, wa = best_w
    proto_v3_equal = l2_normalize((proto_tmpl_canon + proto_sub + proto_attr) / 3.0, axis=1)
    proto_v3_sub_attr = l2_normalize(0.5 * proto_sub + 0.5 * proto_attr, axis=1)
    proto_v3_cal = l2_normalize(wt * proto_tmpl_canon + ws * proto_sub + wa * proto_attr, axis=1)
    proto_v3_critic_cal = l2_normalize(0.3 * proto_tmpl_canon + 0.7 * proto_v3_critic, axis=1)

    # Load V1 & V2 cached prototypes for clean apples-to-apples comparison
    proto_v1_full = np.load(probe_dir / "coco65_kspr_full.npy")
    proto_v2_fused = np.load(probe_dir / "coco65_v2_fused.npy")

    print(f"\n[Base train2017 Calibration] Optimal simplex weights: w_tmpl={wt:.2f}, w_sub={ws:.2f}, w_attr={wa:.2f}")

    methods = {
        "0_bare_cname": proto_bare,
        "1_photo_baseline (a photo of a {c})": proto_photo,
        "2_det12_templates (raw name)": proto_tmpl_raw,
        "3_det12_templates (disambiguated)": proto_tmpl_canon,
        "4_v1_kspr_ensemble": proto_v1_full,
        "5_v2_concise_fused": proto_v2_fused,
        "6_v3_subtypes_only (Ch.A)": proto_sub,
        "7_v3_atomic_attrs_only (Ch.B)": proto_attr,
        "8_v3_sub_plus_attr (Ch.A+B 50/50)": proto_v3_sub_attr,
        "9_v3_equal_3ch (T+A+B)": proto_v3_equal,
        f"10_v3_calibrated ({wt:.1f}T+{ws:.1f}A+{wa:.1f}B)": proto_v3_cal,
        "11_v3_critic_fused": proto_v3_critic_cal,
    }

    print("\n=== TRAIN2017 BASE CALIBRATION SUMMARY (5,760 crops, 48 Base classes, 65-way) ===")
    print(f"{'Method':42s} | {'Base T1':>7s} | {'Base T5':>7s} | {'Margin':>9s}")
    print("-" * 74)
    train_summary = {}
    for name, mat in methods.items():
        r = eval_protos(tr_f, tr_y, mat, base_indices, [])["base"]
        train_summary[name] = r
        print(f"{name:42s} | {r['macro_top1']:7.2f} | {r['macro_top5']:7.2f} | {r['mean_margin']:+9.4f}")

    print("\n=== HELD-OUT OV-COCO val2017 GT-CROP RESULTS (11,629 crops, 48 Base + 17 Novel) ===")
    print(f"{'Method':42s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'Nov Margin':>10s}")
    print("-" * 96)
    val_summary = {}
    for name, mat in methods.items():
        r = eval_protos(va_f, va_y, mat, base_indices, novel_indices)
        val_summary[name] = {k: v for k, v in r.items() if k != "per_class_top1"}
        print(
            f"{name:42s} | {r['base']['macro_top1']:7.2f} | {r['novel']['macro_top1']:8.2f} | "
            f"{r['all']['macro_top1']:7.2f} | {r['novel']['macro_top5']:7.2f} | {r['novel']['mean_margin']:+10.4f}"
        )

    # Detailed per-class breakdown on all 17 Novel classes
    b_pc = eval_protos(va_f, va_y, proto_photo, base_indices, novel_indices)["per_class_top1"]
    s_pc = eval_protos(va_f, va_y, proto_sub, base_indices, novel_indices)["per_class_top1"]
    a_pc = eval_protos(va_f, va_y, proto_attr, base_indices, novel_indices)["per_class_top1"]
    v3_pc = eval_protos(va_f, va_y, proto_v3_cal, base_indices, novel_indices)["per_class_top1"]

    print("\n=== PER-CLASS HELD-OUT NOVEL (17) TOP-1 ACCURACY BREAKDOWN (V3 vs Photo Baseline) ===")
    print(f"{'Novel Category':16s} | {'Photo':>7s} | {'Ch.A Sub':>8s} | {'Ch.B Atr':>8s} | {'V3 Cal':>7s} | {'Delta':>8s}")
    print("-" * 70)
    wins, losses = 0, 0
    for idx in novel_indices:
        cname = cat_names_65[idx]
        d = v3_pc[idx] - b_pc[idx]
        if d >= 0:
            wins += 1
        else:
            losses += 1
        print(f"{cname:16s} | {b_pc[idx]:7.2f} | {s_pc[idx]:8.2f} | {a_pc[idx]:8.2f} | {v3_pc[idx]:7.2f} | {d:+8.2f}")
    print("-" * 70)
    print(f"Novel classes improved/tied vs Photo baseline: {wins}/17 (dropped: {losses}/17)")

    # Export ready-to-use 65-class and 80-class oriorder .npy prototype caches!
    np.save(probe_dir / "coco65_v3_subtypes.npy", proto_sub)
    np.save(probe_dir / "coco65_v3_attrs.npy", proto_attr)
    np.save(probe_dir / "coco65_v3_sub_attr.npy", proto_v3_sub_attr)
    np.save(probe_dir / "coco65_v3_equal_3ch.npy", proto_v3_equal)
    np.save(probe_dir / "coco65_v3_calibrated.npy", proto_v3_cal)
    np.save(probe_dir / "coco65_v3_critic.npy", proto_v3_critic_cal)

    p80_tmpl = np.zeros((80, 512), dtype=np.float32)
    p80_sub = np.zeros((80, 512), dtype=np.float32)
    p80_attr = np.zeros((80, 512), dtype=np.float32)
    for i, cname in enumerate(ori_names_80):
        anchor = CANONICAL_ANCHOR[cname]
        p80_tmpl[i] = l2_normalize(
            encode_texts_clip(model, [t.format(anchor) for t in DET_16_TEMPLATES], device).mean(axis=0)
        )
        p80_sub[i] = l2_normalize(encode_texts_clip(model, COCO_V3_SUBTYPES[cname], device).mean(axis=0))
        attr_prompts = [f"a photo of {anchor}, {cue}" for cue in COCO_V3_ATOMIC_CUES[cname]]
        p80_attr[i] = l2_normalize(encode_texts_clip(model, attr_prompts, device).mean(axis=0))

    p80_sub_attr = l2_normalize(0.5 * p80_sub + 0.5 * p80_attr, axis=1)
    p80_equal_3ch = l2_normalize((p80_tmpl + p80_sub + p80_attr) / 3.0, axis=1)
    p80_cal = l2_normalize(wt * p80_tmpl + ws * p80_sub + wa * p80_attr, axis=1)

    np.save(probe_dir / "coco80_v3_subtypes.npy", p80_sub)
    np.save(probe_dir / "coco80_v3_attrs.npy", p80_attr)
    np.save(probe_dir / "coco80_v3_sub_attr.npy", p80_sub_attr)
    np.save(probe_dir / "coco80_v3_equal_3ch.npy", p80_equal_3ch)
    np.save(probe_dir / "coco80_v3_calibrated.npy", p80_cal)

    bank_export = {
        c: {
            "canonical_anchor": CANONICAL_ANCHOR[c],
            "channel_a_subtypes": COCO_V3_SUBTYPES[c],
            "channel_b_atomic_attributes": [f"a photo of {CANONICAL_ANCHOR[c]}, {cue}" for cue in COCO_V3_ATOMIC_CUES[c]],
        }
        for c in ori_names_80
    }
    (probe_dir / "coco_v3_descriptions.json").write_text(json.dumps(bank_export, indent=2), encoding="utf-8")
    (probe_dir / "coco_v3_results.json").write_text(
        json.dumps(
            {
                "collisions": n_col,
                "best_weights_train_base": {"w_tmpl": wt, "w_sub": ws, "w_attr": wa},
                "train_base_summary": train_summary,
                "val_65_summary": val_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Exported] V3 65-class and 80-class .npy caches + JSON bank to {probe_dir}")


if __name__ == "__main__":
    main()
