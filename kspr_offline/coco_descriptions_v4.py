#!/usr/bin/env python3
"""V4 Four-Channel Sibling-De-Collided Visual Description Bank for OV-COCO (All 80 Classes).

Built iteratively from strict train2017 BASE diagnostics (ZERO val2017 novel peeking):
  - Channel T (Crop-Tailored Templates): 14 clean real-photo/crop templates on
    lexically disambiguated anchors (no cartoon/origami/tattoo noise).
  - Channel A (Web-Prior Visual Subtypes x Multi-Crop Templates): 6-8 concrete
    visual subtypes / everyday synonyms wrapped across 4 crop templates.
  - Channel B (Sibling-De-Collided Atomic Visual Attributes): 6 concise natural
    "a photo of <anchor> with <1 unique geometric/material/part cue>." phrases,
    explicitly stripping shared generic words across confusable sibling clusters
    ({spoon,fork,knife}, {oven,microwave,toaster,refrigerator}, {chair,bench,couch,bed},
     {handbag,backpack,suitcase}, {tv,laptop,remote,mouse,keyboard,cell phone}, etc.).
  - Channel C (Distinctive Non-COCO Visual Context & Usage Cues): 4 concrete
    scene/co-occurrence captions using strictly NON-COCO background words (e.g.,
    "cutting board", "dinner plate", "snowy slope", "bathroom mirror", "shirt collar")
    matching the 40-60% background/context pixels inside COCO bounding boxes.
  - Symmetric Text-Space Distinctiveness Weighting (KSPR Eq. 5): upweights cues
    that best separate class c from its Top-K nearest text competitors symmetrically
    across BOTH Base and Novel classes (zero image-manifold asymmetry!).
  - Multi-Aspect Dynamic Matching (CFCR-style): keeps per-aspect embeddings for
    temperature-scaled soft attention matching alongside static single-vector .npy.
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
from kspr_offline.coco_descriptions_v3 import CANONICAL_ANCHOR, COCO_V3_SUBTYPES, COCO_V3_ATOMIC_CUES

# Clean photographic & detection-crop templates (validated on train2017 Base over OpenAI-80)
CLEAN_CROP_TEMPLATES = [
    "a photo of {}.",
    "a cropped photo of {}.",
    "a close-up photo of {}.",
    "a blurry photo of {}.",
    "a low resolution photo of {}.",
    "a bright photo of {}.",
    "a dark photo of {}.",
    "a photo of a hard to see {}.",
    "a real-life photo of {}.",
    "a candid photo of {}.",
    "a good photo of {}.",
    "a bad photo of {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
]

SUB_PREFIXES = [
    "a photo of ",
    "a cropped photo of ",
    "a close-up photo of ",
    "a real photo of ",
]

# Refined Channel A subtypes: upgrades weak/generic entries using train2017 Base diagnostics
# (keeps V3's strong entries and enriches polymorphic everyday classes uniformly across all 80 classes)
V4_SUBTYPE_OVERRIDES: Dict[str, List[str]] = {
    "chair": [
        "a photo of a chair",
        "a photo of a wooden dining chair",
        "a photo of a swivel office chair",
        "a photo of a cushioned armchair",
        "a photo of a plastic patio chair",
        "a photo of a metal folding chair",
        "a photo of a wooden bar stool chair",
        "a photo of an upholstered lounge chair",
    ],
    "bench": [
        "a photo of a park bench",
        "a photo of a wooden slatted bench",
        "a photo of a metal outdoor bench",
        "a photo of a stone garden bench",
        "a photo of a backless wooden bench",
        "a photo of a long public seating bench",
    ],
    "handbag": [
        "a photo of a handbag",
        "a photo of a women's leather purse",
        "a photo of a shoulder handbag",
        "a photo of a leather tote bag",
        "a photo of a designer purse",
        "a photo of a small clutch purse",
        "a photo of a fabric tote handbag",
    ],
    "backpack": [
        "a photo of a backpack",
        "a photo of a school bookbag backpack",
        "a photo of a hiking rucksack backpack",
        "a photo of a nylon daypack backpack",
        "a photo of a canvas travel backpack",
        "a photo of a black zippered backpack",
    ],
    "spoon": [
        "a photo of a spoon",
        "a photo of a silver teaspoon",
        "a photo of a metal soup spoon",
        "a photo of a tablespoon",
        "a photo of a wooden cooking spoon",
        "a photo of a deep serving ladle spoon",
        "a photo of a white ceramic soup spoon",
    ],
    "fork": [
        "a photo of a fork",
        "a photo of a silver dinner fork",
        "a photo of a four-pronged metal fork",
        "a photo of a stainless steel salad fork",
        "a photo of a plastic eating fork",
        "a photo of a dessert fork",
    ],
    "knife": [
        "a photo of a knife",
        "a photo of a kitchen chef knife",
        "a photo of a metal butter knife",
        "a photo of a serrated steak knife",
        "a photo of a bread slicing knife",
        "a photo of a paring kitchen knife",
        "a photo of a folding pocket knife",
    ],
    "bowl": [
        "a photo of a bowl",
        "a photo of a ceramic soup bowl",
        "a photo of a glass salad bowl",
        "a photo of a porcelain cereal bowl",
        "a photo of a metal mixing bowl",
        "a photo of a wooden food bowl",
        "a photo of a white rice bowl",
    ],
    "cup": [
        "a photo of a cup",
        "a photo of a ceramic coffee mug",
        "a photo of a porcelain teacup",
        "a photo of a paper coffee cup",
        "a photo of a disposable plastic cup",
        "a photo of a clear drinking glass tumbler",
        "a photo of a travel coffee mug",
    ],
    "remote": [
        "a photo of a remote control",
        "a photo of a television remote control",
        "a photo of a black button remote control",
        "a photo of a white Wii remote controller",
        "a photo of a silver handheld remote",
        "a photo of a universal media remote",
    ],
    "tv": [
        "a photo of a television",
        "a photo of a flat-screen television",
        "a photo of a widescreen TV display",
        "a photo of a wall-mounted television",
        "a photo of a living room television set",
        "a photo of a boxy vintage CRT television",
    ],
    "oven": [
        "a photo of a kitchen oven",
        "a photo of a gas range cooking stove",
        "a photo of a freestanding kitchen stove",
        "a photo of a stainless steel baking oven",
        "a photo of a built-in wall baking oven",
        "a photo of an electric range stove",
    ],
    "microwave": [
        "a photo of a microwave",
        "a photo of a countertop microwave",
        "a photo of a stainless steel microwave",
        "a photo of a white kitchen microwave",
        "a photo of a black digital microwave",
        "a photo of a compact built-in microwave",
    ],
    "toaster": [
        "a photo of a toaster",
        "a photo of a shiny chrome bread toaster",
        "a photo of a two-slice pop-up toaster",
        "a photo of a four-slice slot toaster",
        "a photo of a stainless steel bread toaster",
        "a photo of a countertop kitchen toaster",
    ],
    "sink": [
        "a photo of a sink",
        "a photo of a white porcelain bathroom sink",
        "a photo of a stainless steel kitchen sink",
        "a photo of a washbasin sink with chrome faucet",
        "a photo of a pedestal bathroom sink",
        "a photo of a vanity basin sink",
    ],
    "couch": [
        "a photo of a couch",
        "a photo of a living room sofa",
        "a photo of a fabric upholstered sofa",
        "a photo of a brown or black leather couch",
        "a photo of a sectional corner sofa",
        "a photo of a cushioned loveseat couch",
    ],
    "tie": [
        "a photo of a necktie",
        "a photo of a silk necktie",
        "a photo of a striped men's necktie",
        "a photo of a formal bow tie",
        "a photo of a solid-colored suit tie",
        "a photo of a patterned dress necktie",
    ],
    "scissors": [
        "a photo of scissors",
        "a photo of a pair of metal scissors",
        "a photo of stainless steel craft scissors",
        "a photo of sewing fabric shears",
        "a photo of kitchen cutting shears",
        "a photo of plastic-handled office scissors",
    ],
    "snowboard": [
        "a photo of a snowboard",
        "a photo of a colorful graphic snowboard",
        "a photo of a freestyle winter snowboard",
        "a photo of a snowboard with boot bindings",
        "a photo of a wide glossy snow board",
        "a photo of a mountain snowboard deck",
    ],
    "cake": [
        "a photo of a cake",
        "a photo of a frosted birthday cake",
        "a photo of a chocolate layer cake",
        "a photo of a decorated wedding cake",
        "a photo of a slice of frosted dessert cake",
        "a photo of a frosted cupcake dessert",
    ],
    "book": [
        "a photo of a book",
        "a photo of a hardcover printed book",
        "a photo of an open paperback book",
        "a photo of a stack of library books",
        "a photo of a row of vertical book spines",
        "a photo of a thick illustrated textbook",
    ],
}

# Channel C: Concrete, High-Correlation Visual Scene / Usage Context (4 per class, ALL 80 classes)
# STRICT RULE: Zero cross-class COCO category words! Only NON-COCO visual environment/surface/context words.
COCO_V4_CONTEXT: Dict[str, List[str]] = {
    "person": [
        "a photo of a person in everyday street clothing",
        "a photo of a person standing indoors or outdoors",
        "a close-up portrait photo of a human face and shoulders",
        "a candid photo of a person moving in natural light",
    ],
    "bicycle": [
        "a photo of a bicycle parked beside a city sidewalk",
        "a photo of a bicycle leaning against a brick wall or rack",
        "a photo of a bicycle riding along an asphalt road",
        "a photo of a bicycle parked on paved street",
    ],
    "car": [
        "a photo of a car driving along a paved asphalt road",
        "a photo of a car parked beside a city street curb",
        "a photo of a car moving in highway traffic",
        "a photo of a parked passenger car in a parking lot",
    ],
    "motorcycle": [
        "a photo of a motorcycle parked along a paved city curb",
        "a photo of a motorcycle cruising down an asphalt highway",
        "a photo of a parked motorbike on concrete pavement",
        "a photo of a street motorcycle leaning on its kickstand",
    ],
    "airplane": [
        "a photo of an airplane flying high against a blue sky",
        "a photo of an airplane taxiing on an airport tarmac runway",
        "a photo of a commercial airliner parked at an airport gate",
        "a photo of an aircraft soaring above white clouds",
    ],
    "bus": [
        "a photo of a city bus driving down an urban asphalt street",
        "a photo of a transit bus stopped beside a curbside shelter",
        "a photo of a passenger bus moving along a city lane",
        "a photo of a school or tour bus parked on a paved lot",
    ],
    "train": [
        "a photo of a train moving along parallel steel railway tracks",
        "a photo of a passenger train stopped at a station platform",
        "a photo of a locomotive pulling rail cars through countryside",
        "a photo of a commuter rail train under overhead power wires",
    ],
    "truck": [
        "a photo of a freight truck driving down an open highway",
        "a photo of a pickup truck parked along a paved roadway",
        "a photo of a commercial delivery lorry on a city street",
        "a photo of a heavy utility truck on gravel or asphalt",
    ],
    "boat": [
        "a photo of a boat floating on shimmering blue water",
        "a photo of a sailboat moored at a wooden marina dock",
        "a photo of a motorboat cruising across a calm lake",
        "a photo of a docked watercraft tied along a harbor pier",
    ],
    "traffic light": [
        "a photo of a traffic light hanging above a street intersection",
        "a photo of a glowing signal lamp mounted on a roadside pole",
        "a photo of a street traffic light silhouetted against sky",
        "a photo of an intersection stoplight beside street signs",
    ],
    "fire hydrant": [
        "a photo of a fire hydrant standing on a concrete sidewalk",
        "a photo of a painted metal hydrant beside an asphalt curb",
        "a photo of a weathered sidewalk fire hydrant near grass",
        "a photo of a street-corner cast-iron hydrant outdoors",
    ],
    "stop sign": [
        "a photo of a red octagonal stop sign at a street corner",
        "a photo of a stop sign mounted on a pole against blue sky",
        "a photo of a roadside red stop sign beside foliage",
        "a photo of an intersection stop sign along a paved road",
    ],
    "parking meter": [
        "a photo of a parking meter standing along a city sidewalk",
        "a photo of a curbside metal meter beside paved pavement",
        "a photo of a row of street parking meters at a curb",
        "a photo of a grey coin-operated meter outdoors",
    ],
    "bench": [
        "a photo of a wooden bench along a tree-lined park pathway",
        "a photo of a park bench sitting on green grass outdoors",
        "a photo of a public waiting bench on a concrete sidewalk",
        "a photo of a slatted garden bench beside foliage",
    ],
    "bird": [
        "a photo of a wild bird perched on a wooden tree branch",
        "a photo of a bird flying with spread wings against sky",
        "a photo of a seabird standing on wet sand or shallow water",
        "a photo of a feathered bird resting on a fence rail",
    ],
    "cat": [
        "a photo of a domestic cat curled up on a soft blanket",
        "a photo of a house cat sitting near a sunny windowsill",
        "a photo of a furry feline resting on indoor carpet",
        "a photo of an alert tabby cat lounging at home",
    ],
    "dog": [
        "a photo of a pet dog walking on green park grass",
        "a photo of a friendly dog sitting on a floor indoors",
        "a photo of a furry hound playing outdoors on lawn",
        "a photo of a domestic canine resting on a cozy rug",
    ],
    "horse": [
        "a photo of a horse grazing in a green grass pasture",
        "a photo of a horse standing beside a wooden farm fence",
        "a photo of a saddled horse trotting along a dirt trail",
        "a photo of a horse in an open rural meadow",
    ],
    "sheep": [
        "a photo of woolly sheep grazing on a green hillside pasture",
        "a photo of a flock of sheep standing in a grassy field",
        "a photo of a farm sheep on rural meadow grass",
        "a photo of a white fleece sheep behind pasture fencing",
    ],
    "cow": [
        "a photo of a dairy cow grazing in a green farm pasture",
        "a photo of cattle standing on grassy rural farmland",
        "a photo of a farm cow resting in a sunny meadow",
        "a photo of a spotted cow near a rustic farm fence",
    ],
    "elephant": [
        "a photo of an elephant walking across dusty savanna earth",
        "a photo of a grey elephant standing near dry grass and trees",
        "a photo of a wild elephant wading near a watering hole",
        "a photo of a massive elephant in a wildlife habitat",
    ],
    "bear": [
        "a photo of a wild bear walking across rocky forest ground",
        "a photo of a grizzly or black bear wading in a stream",
        "a photo of a furry bear roaming in woodland grass",
        "a photo of a polar bear standing on pale ice or rock",
    ],
    "zebra": [
        "a photo of a striped zebra grazing on dry savanna grass",
        "a photo of a wild zebra standing in an African grassland",
        "a photo of a herd of zebras on sunlit dusty plains",
        "a photo of a black-and-white zebra beside savanna bushes",
    ],
    "giraffe": [
        "a photo of a tall giraffe browsing leaves from treetops",
        "a photo of a spotted giraffe standing on grassy savanna",
        "a photo of a wild giraffe silhouetted against open sky",
        "a photo of a giraffe walking across dry dirt plains",
    ],
    "backpack": [
        "a photo of a backpack worn on shoulders along a sidewalk",
        "a photo of a hiking backpack carried on an outdoor trail",
        "a photo of a zippered school backpack resting on a floor",
        "a photo of a packed travel rucksack leaning against a wall",
    ],
    "umbrella": [
        "a photo of an open umbrella held overhead on a rainy street",
        "a photo of a wide patio umbrella shading an outdoor cafe",
        "a photo of a colorful beach umbrella planted in coastal sand",
        "a photo of a rain umbrella carried under overcast skies",
    ],
    "handbag": [
        "a photo of a leather handbag carried on a shoulder outdoors",
        "a photo of a women's purse held by its curved handles",
        "a photo of a tote handbag resting on a retail counter",
        "a photo of a shoulder purse worn along a city sidewalk",
    ],
    "tie": [
        "a photo of a silk necktie knotted cleanly at a shirt collar",
        "a photo of a striped dress tie centered over a suit jacket",
        "a photo of a formal necktie hanging down a collared shirt",
        "a photo of a patterned tie worn with a crisp blazer",
    ],
    "suitcase": [
        "a photo of a rolling suitcase standing on an airport floor",
        "a photo of a travel suitcase piled on a luggage cart",
        "a photo of a hard-shell suitcase resting on tiled pavement",
        "a photo of a wheeled carry-on suitcase beside a doorway",
    ],
    "frisbee": [
        "a photo of a bright plastic frisbee flying over green grass",
        "a photo of a frisbee disc held in hand on a sunny lawn",
        "a photo of a throwing frisbee gliding across a park field",
        "a photo of a round frisbee tossed at a sandy beach",
    ],
    "skis": [
        "a photo of snow skis gliding down a white snowy slope",
        "a photo of parallel alpine skis stuck upright in snow",
        "a photo of winter skis strapped beneath ski boots on snow",
        "a photo of twin snow skis resting on a mountain piste",
    ],
    "snowboard": [
        "a photo of a snowboard carving across a snowy mountain slope",
        "a photo of a colorful snowboard resting upright in white snow",
        "a photo of a wide snowboard strapped to winter boots on powder",
        "a photo of a freestyle snowboard airborne over a snow ramp",
    ],
    "sports ball": [
        "a photo of a sports ball rolling on green turf or court",
        "a photo of an athletic ball flying mid-air during a match",
        "a photo of a game ball held in hands on a playing field",
        "a photo of a round sports ball bouncing on a hardwood court",
    ],
    "kite": [
        "a photo of a colorful kite soaring high in a blue sky",
        "a photo of a flying kite fluttering above a windy beach",
        "a photo of a nylon kite floating aloft over a green park",
        "a photo of a tethered diamond kite with streaming tail in air",
    ],
    "baseball bat": [
        "a photo of a baseball bat swung over home plate on dirt",
        "a photo of a wooden bat gripped in hands at a ballfield",
        "a photo of an aluminum batting club resting near a dugout",
        "a photo of a tapered baseball bat held ready to swing",
    ],
    "baseball glove": [
        "a photo of a leather baseball glove worn on a fielder's hand",
        "a photo of a brown stitched mitt catching on green infield grass",
        "a photo of a catcher's leather mitt resting on dirt diamond",
        "a photo of an open laced baseball glove ready for a catch",
    ],
    "skateboard": [
        "a photo of a skateboard rolling along concrete pavement",
        "a photo of a street skateboard flipped mid-air at a skatepark",
        "a photo of a wooden skate deck riding down an asphalt ramp",
        "a photo of a four-wheeled skateboard under sneakers on concrete",
    ],
    "surfboard": [
        "a photo of a surfboard riding across foamy blue ocean waves",
        "a photo of a fiberglass surfboard lying on sandy beach shore",
        "a photo of a longboard surfboard carried under an arm near sea",
        "a photo of a colorful surfboard gliding over coastal surf",
    ],
    "tennis racket": [
        "a photo of a tennis racket swung on a green or clay court",
        "a photo of a stringed racquet gripped in hand during a rally",
        "a photo of an oval tennis racket resting on court surface",
        "a photo of an athletic tennis racquet held beside a court net",
    ],
    "bottle": [
        "a photo of a glass or plastic bottle standing on a wooden counter",
        "a photo of beverage bottles lined up on a bar or grocery shelf",
        "a photo of a water bottle held in hand or set on a desk",
        "a photo of a labeled liquid bottle beside a dinner plate",
    ],
    "wine glass": [
        "a photo of a stemmed wine glass set beside a dinner plate",
        "a photo of a clear wine glass filled with red or white liquid",
        "a photo of a crystal wine glass standing on a white tablecloth",
        "a photo of a stemmed goblet held by its slender stem at dinner",
    ],
    "cup": [
        "a photo of a coffee cup resting on a matching ceramic saucer",
        "a photo of a ceramic mug filled with hot coffee on a counter",
        "a photo of a paper coffee cup with lid held in hand",
        "a photo of a drinking cup sitting on a cafe counter or desk",
    ],
    "fork": [
        "a photo of a silver fork placed beside a white dinner plate",
        "a photo of a metal dinner fork resting on a folded cloth napkin",
        "a photo of a stainless steel fork next to a plated meal",
        "a photo of a table fork lying flat on a patterned tablecloth",
    ],
    "knife": [
        "a photo of a kitchen chef knife resting on a wooden cutting board",
        "a photo of a metal table knife placed beside a dinner plate",
        "a photo of a sharp knife slicing fresh food on a kitchen counter",
        "a photo of a butter knife lying neatly on a cloth napkin",
    ],
    "spoon": [
        "a photo of a silver soup spoon resting beside a dinner plate",
        "a photo of a wooden cooking spoon stirring food in a kitchen pan",
        "a photo of a metal teaspoon sitting on a coffee saucer",
        "a photo of a spoon lying on a folded napkin next to a meal",
    ],
    "bowl": [
        "a photo of a ceramic bowl filled with soup or salad on a counter",
        "a photo of a round food bowl resting on a woven placemat",
        "a photo of a mixing bowl sitting on a kitchen countertop",
        "a photo of a white porcelain bowl served at a restaurant",
    ],
    "banana": [
        "a photo of a yellow banana bunch stacked at a produce market",
        "a photo of ripe curved bananas resting on a kitchen countertop",
        "a photo of a peeled yellow banana held in hand",
        "a photo of fresh bananas displayed in a grocery produce bin",
    ],
    "apple": [
        "a photo of shiny fresh apples piled in a grocery produce crate",
        "a photo of a crisp red or green apple on a wooden counter",
        "a photo of a whole apple resting on a white plate",
        "a photo of ripe orchard apples displayed at a market stand",
    ],
    "sandwich": [
        "a photo of a layered sandwich served on a white ceramic plate",
        "a photo of a cut deli sandwich wrapped in parchment paper",
        "a photo of a toasted sandwich sitting on a wooden cutting board",
        "a photo of a fresh club sandwich resting on a lunch tray",
    ],
    "orange": [
        "a photo of bright citrus oranges piled in a produce market bin",
        "a photo of a whole dimpled orange fruit resting on a wooden counter",
        "a photo of halved juicy citrus oranges on a kitchen cutting board",
        "a photo of fresh navel oranges displayed in a fruit basket",
    ],
    "broccoli": [
        "a photo of steamed green broccoli served on a dinner plate",
        "a photo of fresh dark green broccoli bunches at a produce market",
        "a photo of raw broccoli florets chopped on a cutting board",
        "a photo of cooked green broccoli beside a plated meal",
    ],
    "carrot": [
        "a photo of fresh raw carrots laid on a wooden cutting board",
        "a photo of bunched garden carrots at a farmers market stall",
        "a photo of sliced bright root carrots served on a meal plate",
        "a photo of crisp peeled carrots resting on a kitchen counter",
    ],
    "hot dog": [
        "a photo of a hot dog in a bun served in a paper food tray",
        "a photo of a grilled hot dog with mustard held in hand",
        "a photo of a street-food hot dog resting on a diner plate",
        "a photo of a sausage bun hot dog wrapped in foil or paper",
    ],
    "pizza": [
        "a photo of a whole baked pizza resting in an open cardboard box",
        "a photo of a cheesy triangular pizza slice served on a paper plate",
        "a photo of a round wood-fired pizza on a wooden serving paddle",
        "a photo of a fresh pepperoni pizza sitting on a pizzeria counter",
    ],
    "donut": [
        "a photo of glazed ring donuts arranged inside a bakery box",
        "a photo of a frosted sprinkled donut resting on a paper napkin",
        "a photo of sweet fried doughnuts stacked on a bakery display rack",
        "a photo of a chocolate-iced donut served on a dessert plate",
    ],
    "cake": [
        "a photo of a birthday cake topped with glowing candles on a platter",
        "a photo of a frosted layer cake displayed on a pedestal cake stand",
        "a photo of a triangular cake slice served on a dessert plate",
        "a photo of a decorated celebration cake in a pastry shop display",
    ],
    "chair": [
        "a photo of an empty wooden chair standing on a hardwood floor",
        "a photo of an office swivel chair parked beside a workstation desk",
        "a photo of a cushioned armchair positioned on a living room rug",
        "a photo of patio or folding chairs arranged outdoors on a terrace",
    ],
    "couch": [
        "a photo of a plush couch with throw pillows in a living room",
        "a photo of a leather sofa positioned on a living room carpet",
        "a photo of a wide sectional couch against a painted wall",
        "a photo of a comfortable fabric sofa in a sunlit lounge",
    ],
    "potted plant": [
        "a photo of a leafy green potted plant sitting near a bright window",
        "a photo of an indoor houseplant in a terracotta pot on a floor",
        "a photo of a potted plant decorating a wooden shelf or patio",
        "a photo of a ceramic planter with lush foliage in a room corner",
    ],
    "bed": [
        "a photo of a neatly made bedroom bed with pillows and quilt",
        "a photo of a large hotel mattress bed flanked by nightstands",
        "a photo of an unmade bed with rumpled blankets in a bedroom",
        "a photo of a wooden-frame bed resting on bedroom flooring",
    ],
    "dining table": [
        "a photo of a wooden dining table set with plates and placemats",
        "a photo of a spacious kitchen table in a bright dining room",
        "a photo of a restaurant table draped with a white tablecloth",
        "a photo of a rectangular wooden eating surface in a home interior",
    ],
    "toilet": [
        "a photo of a white porcelain toilet on a tiled bathroom floor",
        "a photo of a bathroom flush toilet inside a restroom stall",
        "a photo of a clean ceramic commode next to a bathroom wall",
        "a photo of a public restroom porcelain toilet with chrome pipes",
    ],
    "tv": [
        "a photo of a flat-screen television mounted on a living room wall",
        "a photo of a glowing television resting on a wooden media stand",
        "a photo of a widescreen TV displaying a broadcast in a room",
        "a photo of a television set sitting inside an entertainment cabinet",
    ],
    "laptop": [
        "a photo of an open laptop computer resting on an office desk",
        "a photo of a glowing laptop screen used indoors in a cafe",
        "a photo of a silver notebook computer sitting on a lap or counter",
        "a photo of a portable clamshell laptop beside papers on a desk",
    ],
    "mouse": [
        "a photo of a computer mouse resting on a fabric mousepad",
        "a photo of a wireless computer mouse on a wooden office desk",
        "a photo of a black optical mouse sitting flat on a workstation",
        "a photo of a desktop computer mouse held beneath a hand",
    ],
    "remote": [
        "a photo of a television remote control held in a person's hand",
        "a photo of a black button remote lying on a wooden surface",
        "a photo of a handheld remote control resting on a fabric cushion",
        "a photo of a wireless controller held indoors in a living room",
    ],
    "keyboard": [
        "a photo of a computer keyboard resting flat on an office desk",
        "a photo of a typing keyboard sitting in front of a workstation screen",
        "a photo of a black desktop keyboard beside papers on a desk",
        "a photo of a wireless computer keyboard on a wooden tabletop",
    ],
    "cell phone": [
        "a photo of a touchscreen smartphone held in a hand",
        "a photo of a glowing cell phone resting flat on a wooden desk",
        "a photo of a mobile phone held up to an ear or viewed closely",
        "a photo of a sleek black smartphone lying on a counter",
    ],
    "microwave": [
        "a photo of a microwave sitting on a granite kitchen countertop",
        "a photo of a stainless microwave mounted beneath kitchen cabinets",
        "a photo of a white countertop microwave beside kitchen backsplash tile",
        "a photo of a compact digital microwave in a home kitchenette",
    ],
    "oven": [
        "a photo of a kitchen stove oven fitted between kitchen cabinets",
        "a photo of a gas range oven standing on a tiled kitchen floor",
        "a photo of a stainless baking oven under a kitchen range hood",
        "a photo of a built-in wall oven inside modern kitchen cabinetry",
    ],
    "toaster": [
        "a photo of a chrome bread toaster sitting on a kitchen countertop",
        "a photo of a two-slice toaster plugged in beside kitchen tiles",
        "a photo of a compact metal toaster on a breakfast counter",
        "a photo of a stainless slot toaster in a domestic kitchen",
    ],
    "sink": [
        "a photo of a porcelain bathroom sink beneath a wall mirror",
        "a photo of a stainless steel kitchen sink inset into a countertop",
        "a photo of a washbasin sink with chrome faucet and soap dispenser",
        "a photo of a clean bathroom vanity sink against ceramic tiles",
    ],
    "refrigerator": [
        "a photo of a tall stainless steel refrigerator in a home kitchen",
        "a photo of a white double-door fridge covered with magnets",
        "a photo of a standing kitchen refrigerator beside wooden cabinets",
        "a photo of a commercial glass-door cooler inside a store",
    ],
    "book": [
        "a photo of stacked hardcover books lined up on a wooden bookshelf",
        "a photo of an open printed book lying flat on a study desk",
        "a photo of colorful vertical book spines arranged in a library",
        "a photo of a paperback book held open in two hands",
    ],
    "clock": [
        "a photo of a round analog clock mounted high on a wall",
        "a photo of an ornate clock face atop a stone street tower",
        "a photo of a digital alarm clock sitting on a wooden nightstand",
        "a photo of a public station clock hanging above a concourse",
    ],
    "vase": [
        "a photo of a ceramic flower vase holding fresh blooms on a shelf",
        "a photo of a clear glass vase filled with stems on a wooden counter",
        "a photo of a decorative painted porcelain vase standing on a mantel",
        "a photo of a tall floral vessel displayed near a sunny window",
    ],
    "scissors": [
        "a photo of metal scissors resting flat on a wooden work desk",
        "a photo of open craft scissors cutting through paper or cloth",
        "a photo of stainless steel shears lying on a kitchen counter",
        "a photo of plastic-handled office scissors beside craft supplies",
    ],
    "teddy bear": [
        "a photo of a brown plush teddy bear sitting on a bedroom shelf",
        "a photo of a soft stuffed teddy bear propped against pillows",
        "a photo of fuzzy plush teddy bears displayed in a gift shop",
        "a photo of a cute stuffed toy sitting on a wooden floor",
    ],
    "hair drier": [
        "a photo of a handheld hair dryer resting on a bathroom vanity counter",
        "a photo of a black plastic blow dryer hanging on a salon hook",
        "a photo of a corded electric hair dryer lying on a towel",
        "a photo of a compact travel hair dryer next to a bathroom mirror",
    ],
    "toothbrush": [
        "a photo of a toothbrush standing upright inside a bathroom holder",
        "a photo of a colorful plastic toothbrush lying on a tiled vanity",
        "a photo of an electric toothbrush resting beside toothpaste",
        "a photo of a slim bristled toothbrush next to a bathroom mirror",
    ],
}

OPENAI_80_TEMPLATES = [
    'a bad photo of a {}.', 'a photo of many {}.', 'a sculpture of a {}.', 'a photo of the hard to see {}.',
    'a low resolution photo of the {}.', 'a rendering of a {}.', 'graffiti of a {}.', 'a bad photo of the {}.',
    'a cropped photo of the {}.', 'a tattoo of a {}.', 'the embroidered {}.', 'a photo of a hard to see {}.',
    'a bright photo of a {}.', 'a photo of a clean {}.', 'a photo of a dirty {}.', 'a dark photo of the {}.',
    'a drawing of a {}.', 'a photo of my {}.', 'the plastic {}.', 'a photo of the cool {}.',
    'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a painting of the {}.', 'a painting of a {}.',
    'a pixelated photo of the {}.', 'a sculpture of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.',
    'a plastic {}.', 'a photo of the dirty {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.',
    'a photo of the {}.', 'a good photo of the {}.', 'a rendering of the {}.', 'a {} in a video game.',
    'a photo of one {}.', 'a doodle of a {}.', 'a close-up photo of the {}.', 'a photo of a {}.',
    'the origami {}.', 'the {} in a video game.', 'a sketch of a {}.', 'a doodle of the {}.',
    'a origami {}.', 'a low resolution photo of a {}.', 'the toy {}.', 'a rendition of the {}.',
    'a photo of the clean {}.', 'a photo of a large {}.', 'a rendition of a {}.', 'a photo of a nice {}.',
    'a photo of a weird {}.', 'a blurry photo of a {}.', 'a cartoon {}.', 'art of a {}.',
    'a sketch of the {}.', 'a embroidered {}.', 'a pixelated photo of a {}.', 'itap of the {}.',
    'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a plushie {}.', 'a photo of the nice {}.',
    'a photo of the small {}.', 'a photo of the weird {}.', 'the cartoon {}.', 'art of the {}.',
    'a drawing of the {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'the plushie {}.',
    'a dark photo of a {}.', 'itap of a {}.', 'graffiti of the {}.', 'a toy {}.',
    'itap of my {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'a tattoo of the {}.',
]


def to_natural_attr(anchor: str, cue: str) -> str:
    """Convert 'which has X' -> 'a photo of <anchor> with X.' for natural CLIP caption alignment."""
    if cue.startswith("which has "):
        return f"a photo of {anchor} with {cue[len('which has '):]}."
    if cue.startswith("which is "):
        return f"a photo of {anchor}, {cue[len('which is '):]}."
    if cue.startswith("which are "):
        return f"a photo of {anchor}, {cue[len('which are '):]}."
    return f"a photo of {anchor} {cue}."


def get_v4_channels(cname: str) -> Dict[str, List[str]]:
    anchor = CANONICAL_ANCHOR[cname]
    sub_base = V4_SUBTYPE_OVERRIDES.get(cname, COCO_V3_SUBTYPES[cname])
    # Cross-product subtypes with 4 clean crop prefixes
    sub_expanded = []
    for s in sub_base:
        body = s[len("a photo of "):] if s.startswith("a photo of ") else s
        for pref in SUB_PREFIXES:
            sub_expanded.append(f"{pref}{body}.")
    attr_nat = [to_natural_attr(anchor, q) for q in COCO_V3_ATOMIC_CUES[cname]]
    attr_expanded = []
    for s in attr_nat:
        body = s[len("a photo of "):]
        attr_expanded.append(f"a photo of {body}")
        attr_expanded.append(f"a cropped photo of {body}")
    ctx_list = [f"{s}." if not s.endswith(".") else s for s in COCO_V4_CONTEXT[cname]]
    tmpl_list = [
        t.replace("a {}", anchor) if "a {}" in t else t.format(anchor)
        for t in CLEAN_CROP_TEMPLATES
    ]
    return {
        "anchor": [anchor],
        "templates": tmpl_list,
        "subtypes_raw": sub_base,
        "subtypes_exp": sub_expanded,
        "attrs_raw": attr_nat,
        "attrs_exp": attr_expanded,
        "context": ctx_list,
    }


def audit_all_collisions(all_names_80: List[str]) -> Tuple[int, List[str]]:
    warnings: List[str] = []
    for c in all_names_80:
        ch = get_v4_channels(c)
        phrases = ch["subtypes_raw"] + ch["attrs_raw"] + ch["context"]
        for ph in phrases:
            low = ph.lower()
            for other in all_names_80:
                if other == c:
                    continue
                if other in c.split() or other in c:
                    continue
                if re.search(rf"(?<![a-z]){re.escape(other)}(?![a-z])", low):
                    warnings.append(f"class={c!r} mentions {other!r} in {ph!r}")
    return len(warnings), warnings


def eval_score_matrix(scores: np.ndarray, y: np.ndarray, b_idx: List[int], n_idx: List[int]) -> dict:
    preds = scores.argmax(axis=1)
    top5 = np.argsort(-scores, axis=1)[:, :5]
    gt_scores = scores[np.arange(len(y)), y]
    masked = scores.copy()
    masked[np.arange(len(y)), y] = -np.inf
    margins = gt_scores - masked.max(axis=1)
    per_cls = {}
    for c in sorted(set(b_idx) | set(n_idx)):
        m = y == c
        if m.any():
            per_cls[c] = float((preds[m] == c).mean() * 100.0)

    def _agg(idxs: List[int]) -> dict:
        t1s, t5s, mgs = [], [], []
        for c in idxs:
            m = y == c
            if m.any():
                t1s.append((preds[m] == c).mean() * 100.0)
                t5s.append((top5[m] == c).any(axis=1).mean() * 100.0)
                mgs.append(margins[m].mean())
        return {
            "macro_top1": float(np.mean(t1s)) if t1s else 0.0,
            "macro_top5": float(np.mean(t5s)) if t5s else 0.0,
            "mean_margin": float(np.mean(mgs)) if mgs else 0.0,
        }

    return {
        "base": _agg(b_idx),
        "novel": _agg(n_idx),
        "all": _agg(b_idx + n_idx),
        "per_class_top1": per_cls,
    }


def main() -> None:
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    meta = json.loads((probe_dir / "ov_coco_meta.json").read_text(encoding="utf-8"))
    cats_65 = meta["categories_65"]
    names_65 = [c["name"] for c in cats_65]
    b_idx = meta["base_indices"]
    n_idx = meta["novel_indices"]

    ori_cats = sorted(
        json.loads(Path("/22liushoulong/datasets/coco_real/zero-shot/instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    names_80 = [c["name"] for c in ori_cats]

    n_col, col_list = audit_all_collisions(names_80)
    print(f"[Audit V4] Cross-class whole-word collisions across all 80 COCO classes: {n_col}")
    for w in col_list[:20]:
        print("  [COLLISION]", w)

    tr = np.load(probe_dir / "coco_train_base_crops.npz")
    va = np.load(probe_dir / "coco_val_65_crops.npz")
    tr_f, tr_y, tr_a = tr["feats"], tr["labels"], tr["areas"]
    va_f, va_y, va_a = va["feats"], va["labels"], va["areas"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(meta["clip_model"], device=device)
    model.eval()

    # Old baselines
    p_bare = encode_texts_clip(model, names_65, device)
    p_photo = encode_texts_clip(model, [f"a photo of a {c}" for c in names_65], device)
    p_o80_raw = np.stack([
        l2_normalize(encode_texts_clip(model, [t.format(c) for t in OPENAI_80_TEMPLATES], device).mean(0))
        for c in names_65
    ])
    p_v1 = np.load(probe_dir / "coco65_kspr_full.npy")
    p_v2 = np.load(probe_dir / "coco65_v2_fused.npy")
    p_v3 = np.load(probe_dir / "coco65_v3_equal_3ch.npy")

    # Encode V4 4 channels for all 65 classes
    p_T = np.zeros((65, 512), dtype=np.float32)
    p_A = np.zeros((65, 512), dtype=np.float32)
    p_B = np.zeros((65, 512), dtype=np.float32)
    p_C = np.zeros((65, 512), dtype=np.float32)
    per_class_aspects: List[np.ndarray] = []

    for i, cname in enumerate(names_65):
        ch = get_v4_channels(cname)
        e_T = encode_texts_clip(model, ch["templates"], device)
        e_A = encode_texts_clip(model, ch["subtypes_exp"], device)
        e_B = encode_texts_clip(model, ch["attrs_exp"], device)
        e_C = encode_texts_clip(model, ch["context"], device)

        p_T[i] = l2_normalize(e_T.mean(0))
        p_A[i] = l2_normalize(e_A.mean(0))
        p_B[i] = l2_normalize(e_B.mean(0))
        p_C[i] = l2_normalize(e_C.mean(0))

        # Compact multi-aspect set per class for symmetric Eq.(5) weighting & CFCR dynamic attention:
        # [T_centroid] + raw subtypes + raw natural attrs + context cues
        e_A_raw = encode_texts_clip(model, ch["subtypes_raw"], device)
        e_B_raw = encode_texts_clip(model, ch["attrs_raw"], device)
        aspects_i = np.vstack([p_T[i][None, :], e_A_raw, e_B_raw, e_C])
        per_class_aspects.append(aspects_i)

    # Symmetric Paper Eq.(5) Text-Space Semantic Distinctiveness Weighting (ZERO image asymmetry!)
    p_v4_eq = l2_normalize(0.25 * p_T + 0.25 * p_A + 0.25 * p_B + 0.25 * p_C, axis=1)
    sim_T = p_T @ p_T.T
    competitors = {i: np.argsort(-(np.where(np.arange(65) == i, -np.inf, sim_T[i])))[:5].tolist() for i in range(65)}

    def build_sym_eq5(gamma: float) -> np.ndarray:
        out = np.zeros((65, 512), dtype=np.float32)
        for i in range(65):
            embs = per_class_aspects[i]
            s_self = embs @ p_T[i]
            s_comp = np.max(embs @ p_T[competitors[i]].T, axis=1)
            score = s_self - s_comp
            z = gamma * (score - score.max())
            w = np.exp(z)
            w = w / w.sum()
            out[i] = l2_normalize((w[:, None] * embs).sum(axis=0))
        return out

    # Strict Base-only calibration on train2017 BASE crops (48 classes, 5,760 crops)
    best_w = (0.25, 0.25, 0.25, 0.25)
    best_tr_t1 = -1.0
    for wt in [0.1, 0.2, 0.3, 0.4]:
        for wa in [0.1, 0.2, 0.3, 0.4]:
            for wb in [0.1, 0.2, 0.3, 0.4]:
                wc = round(1.0 - wt - wa - wb, 2)
                if wc < 0.0 or wc > 0.5:
                    continue
                cand = l2_normalize(wt * p_T + wa * p_A + wb * p_B + wc * p_C, axis=1)
                t1 = eval_protos(tr_f, tr_y, cand, b_idx, [])["base"]["macro_top1"]
                if t1 > best_tr_t1:
                    best_tr_t1 = t1
                    best_w = (wt, wa, wb, wc)

    wt, wa, wb, wc = best_w
    p_v4_cal = l2_normalize(wt * p_T + wa * p_A + wb * p_B + wc * p_C, axis=1)

    best_gamma, best_g_t1 = 10.0, -1.0
    for g in [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]:
        cand = build_sym_eq5(g)
        t1 = eval_protos(tr_f, tr_y, cand, b_idx, [])["base"]["macro_top1"]
        if t1 > best_g_t1:
            best_g_t1, best_gamma = t1, g
    p_v4_sym_eq5 = build_sym_eq5(best_gamma)
    p_v4_best_static = l2_normalize(0.5 * p_v4_cal + 0.5 * p_v4_sym_eq5, axis=1)

    # Dynamic Multi-Aspect Softmax Attention (CFCR-style, tau calibrated on train_base!)
    def dynamic_attn_scores(feats: np.ndarray, tau: float) -> np.ndarray:
        N = feats.shape[0]
        out = np.zeros((N, 65), dtype=np.float32)
        for i in range(65):
            sim = feats @ per_class_aspects[i].T  # (N, M_i)
            z = tau * (sim - sim.max(axis=1, keepdims=True))
            w = np.exp(z)
            w = w / w.sum(axis=1, keepdims=True)
            out[:, i] = (w * sim).sum(axis=1)
        return out

    best_tau, best_tau_t1 = 15.0, -1.0
    for tau in [5.0, 10.0, 15.0, 20.0, 30.0]:
        sc_tr = dynamic_attn_scores(tr_f, tau)
        t1 = eval_score_matrix(sc_tr, tr_y, b_idx, [])["base"]["macro_top1"]
        if t1 > best_tau_t1:
            best_tau_t1, best_tau = t1, tau

    sc_va_dyn = dynamic_attn_scores(va_f, best_tau)
    sc_va_hyb = 0.5 * (va_f @ p_v4_best_static.T) + 0.5 * sc_va_dyn

    print(f"\n[Train2017 Base Calibration] best_w=(T={wt}, A={wa}, B={wb}, C={wc}) -> trBase={best_tr_t1:.2f}%")
    print(f"[Train2017 Base Calibration] best_sym_eq5_gamma={best_gamma:.1f} -> trBase={best_g_t1:.2f}%")
    print(f"[Train2017 Base Calibration] best_CFCR_attn_tau={best_tau:.1f} -> trBase={best_tau_t1:.2f}%")

    # Evaluate ALL old & new methods on held-out val2017 (11,629 crops)
    eval_list = [
        ("OLD-0: bare_cname ({c})", va_f @ p_bare.T),
        ("OLD-1: photo_baseline (a photo of a {c})", va_f @ p_photo.T),
        ("OLD-2: openai_80_templates (raw name)", va_f @ p_o80_raw.T),
        ("NEW-V1: kspr_long_ensemble", va_f @ p_v1.T),
        ("NEW-V2: concise_fused", va_f @ p_v2.T),
        ("NEW-V3: dual_channel_3ch", va_f @ p_v3.T),
        ("NEW-V4a: Ch.A Subtypes x 4tmpls", va_f @ p_A.T),
        ("NEW-V4b: Ch.B NatAttrs x 2tmpls", va_f @ p_B.T),
        ("NEW-V4c: Ch.C Visual Context", va_f @ p_C.T),
        ("NEW-V4d: 4ch Equal Static (.npy)", va_f @ p_v4_eq.T),
        (f"NEW-V4e: 4ch Base-Cal Static (.npy)", va_f @ p_v4_cal.T),
        (f"NEW-V4f: Sym-Eq5 Distinctiveness (.npy)", va_f @ p_v4_sym_eq5.T),
        ("NEW-V4g: V4 Best Static (.npy)", va_f @ p_v4_best_static.T),
        (f"NEW-V4h: V4 Dynamic CFCR-Attn (tau={best_tau:.0f})", sc_va_dyn),
        ("NEW-V4i: V4 Static + CFCR-Attn Hybrid", sc_va_hyb),
    ]

    print("\n=== HELD-OUT OV-COCO val2017 GT-CROP BENCHMARK (11,629 crops, 48 Base + 17 Novel) ===")
    print(f"{'Method':42s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'Nov Margin':>10s}")
    print("-" * 96)
    summary = {}
    for name, sc in eval_list:
        r = eval_score_matrix(sc, va_y, b_idx, n_idx)
        summary[name] = {k: v for k, v in r.items() if k != "per_class_top1"}
        print(
            f"{name:42s} | {r['base']['macro_top1']:7.2f} | {r['novel']['macro_top1']:8.2f} | "
            f"{r['all']['macro_top1']:7.2f} | {r['novel']['macro_top5']:7.2f} | {r['novel']['mean_margin']:+10.4f}"
        )

    # Scale breakdown on held-out val2017 Novel crops (OLD photo vs V4 Best Static vs V4 CFCR-Attn)
    print("\n=== HELD-OUT val2017 NOVEL ACCURACY BY OBJECT SCALE ===")
    nov_mask = np.isin(va_y, n_idx)
    sc_ph = va_f @ p_photo.T
    sc_st = va_f @ p_v4_best_static.T
    for lo, hi, tag in [(0, 64*64, "Small (<64^2)"), (64*64, 128*128, "Medium (64^2-128^2)"), (128*128, 1e12, "Large (>128^2)")]:
        m = nov_mask & (va_a >= lo) & (va_a < hi)
        a_ph = (sc_ph[m].argmax(1) == va_y[m]).mean() * 100
        a_st = (sc_st[m].argmax(1) == va_y[m]).mean() * 100
        a_dy = (sc_va_dyn[m].argmax(1) == va_y[m]).mean() * 100
        print(f"  {tag:20s} (n={m.sum():4d}): Photo={a_ph:5.2f}% | V4-Static={a_st:5.2f}% ({a_st-a_ph:+5.2f}) | V4-CFCR-Attn={a_dy:5.2f}% ({a_dy-a_ph:+5.2f})")

    # Per-class breakdown across all 17 Novel classes
    r_ph_pc = eval_score_matrix(sc_ph, va_y, b_idx, n_idx)["per_class_top1"]
    r_st_pc = eval_score_matrix(sc_st, va_y, b_idx, n_idx)["per_class_top1"]
    r_dy_pc = eval_score_matrix(sc_va_dyn, va_y, b_idx, n_idx)["per_class_top1"]
    print("\n=== PER-CLASS HELD-OUT NOVEL (17) COMPARISON (OLD Photo vs V4 Static vs V4 CFCR-Attn) ===")
    print(f"{'Novel Category':16s} | {'Photo':>7s} | {'V4-Static':>9s} | {'d(St)':>7s} | {'V4-CFCR':>8s} | {'d(CFCR)':>8s}")
    print("-" * 70)
    w_st, w_dy = 0, 0
    for idx in n_idx:
        nm = names_65[idx]
        d1, d2 = r_st_pc[idx] - r_ph_pc[idx], r_dy_pc[idx] - r_ph_pc[idx]
        if d1 >= 0: w_st += 1
        if d2 >= 0: w_dy += 1
        print(f"{nm:16s} | {r_ph_pc[idx]:7.2f} | {r_st_pc[idx]:9.2f} | {d1:+7.2f} | {r_dy_pc[idx]:8.2f} | {d2:+8.2f}")
    print(f"Wins/Ties vs Photo baseline: V4-Static={w_st}/17, V4-CFCR-Attn={w_dy}/17")

    # Export V4 65-class and 80-class oriorder .npy caches + CFCR multi-aspect .pkl!
    np.save(probe_dir / "coco65_v4_equal_4ch.npy", p_v4_eq)
    np.save(probe_dir / "coco65_v4_calibrated.npy", p_v4_cal)
    np.save(probe_dir / "coco65_v4_sym_eq5.npy", p_v4_sym_eq5)
    np.save(probe_dir / "coco65_v4_best_static.npy", p_v4_best_static)

    # Build 80-class oriorder caches
    p80_T = np.zeros((80, 512), dtype=np.float32)
    p80_A = np.zeros((80, 512), dtype=np.float32)
    p80_B = np.zeros((80, 512), dtype=np.float32)
    p80_C = np.zeros((80, 512), dtype=np.float32)
    aspects_80: List[np.ndarray] = []
    for i, cname in enumerate(names_80):
        ch = get_v4_channels(cname)
        p80_T[i] = l2_normalize(encode_texts_clip(model, ch["templates"], device).mean(0))
        p80_A[i] = l2_normalize(encode_texts_clip(model, ch["subtypes_exp"], device).mean(0))
        p80_B[i] = l2_normalize(encode_texts_clip(model, ch["attrs_exp"], device).mean(0))
        p80_C[i] = l2_normalize(encode_texts_clip(model, ch["context"], device).mean(0))
        e_Ar = encode_texts_clip(model, ch["subtypes_raw"], device)
        e_Br = encode_texts_clip(model, ch["attrs_raw"], device)
        e_Cr = encode_texts_clip(model, ch["context"], device)
        aspects_80.append(np.vstack([p80_T[i][None, :], e_Ar, e_Br, e_Cr]))

    p80_eq = l2_normalize(0.25 * p80_T + 0.25 * p80_A + 0.25 * p80_B + 0.25 * p80_C, axis=1)
    p80_cal = l2_normalize(wt * p80_T + wa * p80_A + wb * p80_B + wc * p80_C, axis=1)
    sim80_T = p80_T @ p80_T.T
    comp80 = {i: np.argsort(-(np.where(np.arange(80) == i, -np.inf, sim80_T[i])))[:5].tolist() for i in range(80)}
    p80_sym = np.zeros((80, 512), dtype=np.float32)
    for i in range(80):
        embs = aspects_80[i]
        score = (embs @ p80_T[i]) - np.max(embs @ p80_T[comp80[i]].T, axis=1)
        z = best_gamma * (score - score.max())
        w = np.exp(z); w /= w.sum()
        p80_sym[i] = l2_normalize((w[:, None] * embs).sum(axis=0))
    p80_best_static = l2_normalize(0.5 * p80_cal + 0.5 * p80_sym, axis=1)

    np.save(probe_dir / "coco80_v4_equal_4ch.npy", p80_eq)
    np.save(probe_dir / "coco80_v4_calibrated.npy", p80_cal)
    np.save(probe_dir / "coco80_v4_sym_eq5.npy", p80_sym)
    np.save(probe_dir / "coco80_v4_best_static.npy", p80_best_static)

    # Save JSON descriptions + results
    desc_out = {c: get_v4_channels(c) for c in names_80}
    (probe_dir / "coco_v4_descriptions.json").write_text(json.dumps(desc_out, indent=2), encoding="utf-8")
    (probe_dir / "coco_v4_results.json").write_text(
        json.dumps(
            {
                "collisions": n_col,
                "calibration_train_base": {"weights": {"T": wt, "A": wa, "B": wb, "C": wc}, "gamma": best_gamma, "tau": best_tau},
                "val_65_summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Exported] V4 65-class & 80-class .npy caches + JSON bank to {probe_dir}")


if __name__ == "__main__":
    main()
