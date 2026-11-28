#!/usr/bin/env python3
"""V5 Pure Object-Centric, 100% Name-Anchored Visual Description Bank for OV-COCO (All 80 Classes).

Synthesizes every positive finding from our strict train2017 Base iterative ablation
while removing every negative factor discovered in V1-V4:

  [+] 100% Universal Canonical-Name Anchoring: EVERY subtype AND EVERY attribute
      explicitly retains the disambiguated canonical class name (fixes V3/V4 Ch.A
      name-drop drift on cup/couch/chair/handbag/spoon/cake).
  [+] Menon-Vondrick Comma-Clause Atomic Visual Syntax (", which has ..." / ", which is ..."):
      Proven +1.2% stronger on Novel & higher Margin than flat "with ..." clauses because
      the clause boundary preserves crisp noun-token attention in CLIP ViT-B/32.
  [+] Multi-Crop Template Cross-Product on BOTH Subtypes & Atomic Attributes:
      Wraps visual cues with real detection-crop templates ("a photo of", "a cropped photo of",
      "a close-up photo of", "a blurry photo of") matching real bounding-box crops.
  [+] Expanded 10-Cue Object-Intrinsic Visual Attributes (5 orthogonal axes):
      (1) geometry/silhouette, (2) distinctive structural parts, (3) material/surface texture,
      (4) characteristic color/pattern, (5) partial/viewpoint appearance.
  [-] Removes noisy background/room context (Ch.C in V4), which caused cross-object
      room-cluster confusion among co-occurring indoor objects.
  [+] Zero Cross-Class Whole-Word Collisions across all 80 COCO classes (automated audit).
  [+] Exports both drop-in single-vector .npy caches AND CFCR-ready multi-aspect .pkl!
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
from kspr_offline.coco_descriptions_v3 import CANONICAL_ANCHOR, COCO_V3_SUBTYPES, COCO_V3_ATOMIC_CUES
from kspr_offline.coco_descriptions_v4 import CLEAN_CROP_TEMPLATES, OPENAI_80_TEMPLATES, eval_score_matrix

# Disambiguated core noun token that MUST appear in every Channel A subtype phrase
CORE_NOUN: Dict[str, str] = {
    c: (
        CANONICAL_ANCHOR[c]
        .replace("a pair of ", "")
        .replace("an ", "")
        .replace("a ", "")
    )
    for c in CANONICAL_ANCHOR
}
# Short core stem for checking presence (e.g., "tv" or "television", "hair dryer" or "hair drier")
CORE_ACCEPT: Dict[str, List[str]] = {c: [c, CORE_NOUN[c]] for c in CANONICAL_ANCHOR}
CORE_ACCEPT["orange"] = ["orange"]
CORE_ACCEPT["hair drier"] = ["hair dryer", "hair drier"]
CORE_ACCEPT["tv"] = ["television", "tv"]
CORE_ACCEPT["tie"] = ["necktie", "tie"]
CORE_ACCEPT["remote"] = ["remote"]
CORE_ACCEPT["mouse"] = ["computer mouse", "mouse"]
CORE_ACCEPT["keyboard"] = ["keyboard"]
CORE_ACCEPT["oven"] = ["oven"]
CORE_ACCEPT["skis"] = ["skis", "ski"]
CORE_ACCEPT["scissors"] = ["scissors"]

# Clean 100%-name-anchored Channel A subtypes for classes where V3 dropped the class name
V5_ANCHORED_SUBTYPES: Dict[str, List[str]] = {
    "person": [
        "a photo of a person",
        "a photo of a standing person",
        "a photo of a seated person",
        "a photo of a walking person",
        "a photo of a person seen from behind",
        "a photo of a person in motion",
    ],
    "car": [
        "a photo of a car",
        "a photo of a parked sedan car",
        "a photo of a hatchback car",
        "a photo of an SUV passenger car",
        "a photo of a compact street car",
        "a photo of a rear view of a car",
    ],
    "motorcycle": [
        "a photo of a motorcycle",
        "a photo of a sport motorcycle",
        "a photo of a cruiser motorcycle",
        "a photo of a parked street motorcycle",
        "a photo of a scooter motorcycle",
        "a photo of a touring motorcycle",
    ],
    "airplane": [
        "a photo of an airplane",
        "a photo of a commercial jet airplane",
        "a photo of a passenger airliner airplane",
        "a photo of a propeller airplane",
        "a photo of a parked runway airplane",
        "a photo of a flying airplane",
    ],
    "train": [
        "a photo of a train",
        "a photo of a passenger train",
        "a photo of a freight locomotive train",
        "a photo of a subway commuter train",
        "a photo of a high-speed bullet train",
        "a photo of a rail carriage train",
    ],
    "truck": [
        "a photo of a truck",
        "a photo of a pickup truck",
        "a photo of a delivery box truck",
        "a photo of a semi-trailer freight truck",
        "a photo of a utility work truck",
        "a photo of a heavy flatbed truck",
    ],
    "boat": [
        "a photo of a boat",
        "a photo of a sailboat boat",
        "a photo of a small motorboat",
        "a photo of a wooden rowboat",
        "a photo of a white yacht boat",
        "a photo of a docked fishing boat",
    ],
    "traffic light": [
        "a photo of a traffic light",
        "a photo of a street traffic light",
        "a photo of an overhead traffic light",
        "a photo of a vertical three-lamp traffic light",
        "a photo of a horizontal traffic light",
        "a photo of a glowing roadside traffic light",
    ],
    "fire hydrant": [
        "a photo of a fire hydrant",
        "a photo of a painted metal fire hydrant",
        "a photo of a red street fire hydrant",
        "a photo of a yellow sidewalk fire hydrant",
        "a photo of a cast-iron fire hydrant",
        "a photo of a weathered roadside fire hydrant",
    ],
    "bird": [
        "a photo of a bird",
        "a photo of a perched songbird bird",
        "a photo of a flying bird with spread wings",
        "a photo of a seabird gull bird",
        "a photo of a swimming waterfowl bird",
        "a photo of a standing wild bird",
    ],
    "cat": [
        "a photo of a cat",
        "a photo of a domestic house cat",
        "a photo of a striped tabby cat",
        "a photo of a fluffy kitten cat",
        "a photo of a curled-up sleeping cat",
        "a photo of a sitting indoor cat",
    ],
    "dog": [
        "a photo of a dog",
        "a photo of a pet dog",
        "a photo of a furry puppy dog",
        "a photo of a golden hound dog",
        "a photo of a small terrier dog",
        "a photo of a standing domestic dog",
    ],
    "horse": [
        "a photo of a horse",
        "a photo of a brown riding horse",
        "a photo of a white or black horse",
        "a photo of a grazing pasture horse",
        "a photo of a saddled pony horse",
        "a photo of a trotting horse",
    ],
    "sheep": [
        "a photo of a sheep",
        "a photo of a woolly farm sheep",
        "a photo of a white fleece lamb sheep",
        "a photo of a grazing pasture sheep",
        "a photo of a fluffy curly-wool sheep",
        "a photo of a standing herd sheep",
    ],
    "cow": [
        "a photo of a cow",
        "a photo of a black-and-white dairy cow",
        "a photo of a brown beef cow",
        "a photo of a grazing cattle cow",
        "a photo of a horned farm cow",
        "a photo of a standing pasture cow",
    ],
    "handbag": [
        "a photo of a handbag",
        "a photo of a leather handbag",
        "a photo of a shoulder purse handbag",
        "a photo of a structured tote handbag",
        "a photo of a women's clutch handbag",
        "a photo of a stitched fabric handbag",
    ],
    "suitcase": [
        "a photo of a suitcase",
        "a photo of a rolling travel suitcase",
        "a photo of a hard-shell luggage suitcase",
        "a photo of a fabric zippered suitcase",
        "a photo of a wheeled carry-on suitcase",
        "a photo of a standing rectangular suitcase",
    ],
    "sports ball": [
        "a photo of a sports ball",
        "a photo of a paneled soccer sports ball",
        "a photo of an athletic basketball sports ball",
        "a photo of a volleyball sports ball",
        "a photo of a fuzzy tennis sports ball",
        "a photo of a stitched baseball sports ball",
    ],
    "baseball bat": [
        "a photo of a baseball bat",
        "a photo of a wooden baseball bat",
        "a photo of a metal aluminum baseball bat",
        "a photo of a tapered black baseball bat",
        "a photo of a varnished slugger baseball bat",
        "a photo of a held athletic baseball bat",
    ],
    "baseball glove": [
        "a photo of a baseball glove",
        "a photo of a brown leather baseball glove",
        "a photo of a fielder's leather baseball glove",
        "a photo of a padded catcher's baseball glove",
        "a photo of a black leather baseball glove",
        "a photo of a laced webbing baseball glove",
    ],
    "tennis racket": [
        "a photo of a tennis racket",
        "a photo of a stringed oval tennis racket",
        "a photo of a graphite frame tennis racket",
        "a photo of a court athletic tennis racket",
        "a photo of a held metal tennis racket",
        "a photo of a nylon-mesh tennis racket",
    ],
    "wine glass": [
        "a photo of a wine glass",
        "a photo of a clear stemmed wine glass",
        "a photo of a filled red wine glass",
        "a photo of a crystal goblet wine glass",
        "a photo of a tall flute wine glass",
        "a photo of an empty stemmed wine glass",
    ],
    "cup": [
        "a photo of a cup",
        "a photo of a ceramic coffee mug cup",
        "a photo of a porcelain teacup cup",
        "a photo of a paper coffee cup",
        "a photo of a plastic drinking cup",
        "a photo of a clear glass drinking cup",
    ],
    "spoon": [
        "a photo of a spoon",
        "a photo of a metal table spoon",
        "a photo of a silver teaspoon spoon",
        "a photo of a deep soup spoon",
        "a photo of a wooden cooking spoon",
        "a photo of a serving ladle spoon",
    ],
    "couch": [
        "a photo of a couch",
        "a photo of a living room sofa couch",
        "a photo of a fabric upholstered couch",
        "a photo of a leather sofa couch",
        "a photo of a corner sectional couch",
        "a photo of a cushioned loveseat couch",
    ],
    "potted plant": [
        "a photo of a potted plant",
        "a photo of an indoor green potted plant",
        "a photo of a leafy houseplant potted plant",
        "a photo of a flowering potted plant",
        "a photo of a terracotta-pot potted plant",
        "a photo of a ceramic-planter potted plant",
    ],
    "dining table": [
        "a photo of a dining table",
        "a photo of a wooden dining table",
        "a photo of a rectangular kitchen dining table",
        "a photo of a round dining table",
        "a photo of a restaurant dining table",
        "a photo of a glass-top dining table",
    ],
    "oven": [
        "a photo of a kitchen oven",
        "a photo of a gas range stove oven",
        "a photo of a stainless steel kitchen oven",
        "a photo of a built-in wall baking oven",
        "a photo of an electric range kitchen oven",
        "a photo of a freestanding home kitchen oven",
    ],
    "refrigerator": [
        "a photo of a refrigerator",
        "a photo of a stainless steel refrigerator",
        "a photo of a white kitchen refrigerator",
        "a photo of a double-door refrigerator",
        "a photo of a glass-door cooler refrigerator",
        "a photo of a tall freezer refrigerator",
    ],
    "book": [
        "a photo of a book",
        "a photo of a hardcover printed book",
        "a photo of an open paperback book",
        "a photo of a stack of library books",
        "a photo of a row of book spines",
        "a photo of a thick textbook book",
    ],
    "scissors": [
        "a photo of scissors",
        "a photo of a pair of metal scissors",
        "a photo of office craft scissors",
        "a photo of stainless steel kitchen scissors",
        "a photo of plastic-handled scissors",
        "a photo of sewing cutting scissors",
    ],
    "teddy bear": [
        "a photo of a teddy bear",
        "a photo of a brown plush teddy bear",
        "a photo of a soft stuffed teddy bear",
        "a photo of a fuzzy beige teddy bear",
        "a photo of a sitting plush teddy bear",
        "a photo of a stitched cloth teddy bear",
    ],
    "hair drier": [
        "a photo of a hair dryer",
        "a photo of a handheld blow hair dryer",
        "a photo of a black plastic hair dryer",
        "a photo of a salon hair drier",
        "a photo of a compact travel hair dryer",
        "a photo of a corded electric hair dryer",
    ],
}

# 4 Additional ultra-concise object-intrinsic visual cues per class (expanding Channel B from 6 -> 10!)
# Focus: partial/close-up appearance, silhouette contrast, and material finish (0 COCO-class collisions!)
EXTRA_VISUAL_CUES: Dict[str, List[str]] = {
    "person": ["which has visible skin, clothing folds, and human proportions", "which has a distinct head-and-shoulders upper contour", "which may appear partially cropped or seen in profile", "which wears textured fabric sleeves, pants, or jacket"],
    "bicycle": ["which has open triangular gaps between slim metal tubes", "which has thin circular wheel rims and central hub axles", "which has a narrow slender profile compared to larger vehicles", "which has exposed spoked wire geometry"],
    "car": ["which has smooth curved sheet-metal fenders and doors", "which has reflective glass windows framing an interior cabin", "which has low sleek passenger-vehicle proportions", "which has rubber wheels flush beneath painted wheel wells"],
    "motorcycle": ["which has a narrow exposed mechanical frame between two wheels", "which has glossy painted fenders and metallic foot pegs", "which has compact agile two-wheel motorized geometry", "which has curved handlebar grips and side mirrors"],
    "airplane": ["which has smooth riveted metallic skin and painted livery", "which has symmetric angled wings extending from a long tube", "which has a tapered aerodynamic tail cone and horizontal stabilizers", "which has dark cockpit windshields at the rounded nose"],
    "bus": ["which has a very long straight rectangular roofline", "which has tall flat vertical paneled metal sides", "which has large panoramic passenger windows along its full length", "which has a flat blunt front face without a long protruding hood"],
    "train": ["which has heavy industrial steel carriage walls and corrugated roofs", "which has repeating identical rectangular passenger cars", "which has sturdy metal undercarriage wheels and rail axles", "which has a continuous horizontal multi-car silhouette"],
    "truck": ["which has a prominent tall squared front grille and heavy bumper", "which has a distinct separation between driver cab and rear cargo unit", "which has tall elevated ground clearance and large deep-tread tires", "which has rugged commercial metallic panels and mud flaps"],
    "boat": ["which has a smooth waterproof hull curving up at the bow", "which has crisp waterline reflections along its painted sides", "which has marine deck fittings, cleats, or windshield", "which has an elongated pointed watercraft contour"],
    "traffic light": ["which has circular colored illumination inside dark recessed hoods", "which has a compact dark matte rectangular housing box", "which has three evenly aligned circular signal openings", "which displays bright red, amber, or green glowing glass"],
    "fire hydrant": ["which has heavy thick painted iron flanges and bolt heads", "which has a stubby compact vertical barrel silhouette", "which has protruding circular threaded side outlet caps", "which has rugged weathered cast-iron surface texture"],
    "stop sign": ["which has sharp crisp eight-sided geometric edges", "which has high-contrast white block lettering on vivid red metal", "which has a flat planar octagonal aluminum plate face", "which has a thin reflective white perimeter margin"],
    "parking meter": ["which has a small compact rounded cast-iron head casing", "which has a clear small protective glass gauge window", "which sits vertically on a narrow cylindrical metal pipe", "which has utilitarian weathered metallic housing"],
    "bench": ["which has parallel narrow horizontal wood or metal planks", "which has open spacing between horizontal seat slats", "which has a wide elongated low seating frame", "which has rigid curved cast-iron or thick wood end supports"],
    "bird": ["which has fine overlapping feather barbs and smooth plumage", "which has a compact lightweight feathered body and sharp bill", "which has delicate thin scaled legs and curved toes", "which has crisp wingtip feather contours"],
    "cat": ["which has crisp pointed triangular ears rising from a round head", "which has fine white or dark sensory whiskers curving from cheeks", "which has sleek soft striped, patched, or solid feline fur", "which has bright slit-pupil almond eyes and a tiny nose"],
    "dog": ["which has a prominent protruding canine snout and textured nose leather", "which has soft furry ears that hang floppy or stand upright", "which has sturdy furry legs ending in cushioned paws", "which has expressive dark eyes and rich short or shaggy fur"],
    "horse": ["which has a sleek muscular chest, arched neck, and long head", "which has coarse cascading mane hair along the neck ridge", "which has long slender legs ending in dark hard hooves", "which has smooth glossy equine hide and flowing tail hair"],
    "sheep": ["which has thick bumpy off-white or dark curly wool tufts", "which has a compact rounded fleece body over skinny legs", "which has a slender wool-free face with horizontal side ears", "which has dense matte fibrous woolly surface texture"],
    "cow": ["which has a wide angular bony rump and broad flat back", "which has a wide moist blunt nose and thick sturdy neck", "which has patchy black-and-white or solid short smooth hide", "which has large flared side ears and solid hooved legs"],
    "elephant": ["which has coarse deeply creased leathery grey skin folds", "which has an unmistakable long hanging prehensile trunk", "which has huge flat fan-shaped ears framing a massive head", "which has thick tree-trunk cylindrical legs and wide feet"],
    "bear": ["which has dense coarse shaggy fur covering a heavy frame", "which has small rounded furry ears set high on a broad skull", "which has a blunt dark snout and heavy clawed forepaws", "which has a massive stocky humped-shoulder wild silhouette"],
    "zebra": ["which has unmistakable high-contrast monochrome striped hide", "which has crisp alternating black and white vertical bands", "which has a short bristly striped upright mane", "which has dark hooves and sharply patterned equine legs"],
    "giraffe": ["which has unmistakable geometric tan-brown patches on cream hide", "which has an extraordinarily tall elongated slim neck", "which has long thin spindly legs and a sloped back", "which has a tiny delicate head with twin knobby horns"],
    "backpack": ["which has rounded soft fabric contours and stitched seams", "which has curved padded shoulder harnesses and nylon buckles", "which has curved top zipper tracks and layered front pouches", "which has matte woven canvas or ripstop nylon texture"],
    "umbrella": ["which has taut triangular fabric panels stretched over thin wire spokes", "which has a crisp domed curved shade canopy outline", "which has pointed scalloped rib tips along its circular edge", "which has a slender rigid central rod and curved or straight grip"],
    "handbag": ["which has polished grained leather or stitched woven cloth panels", "which has arched twin carry handles or metallic ring clasps", "which has compact structured or softly folded pouch geometry", "which has subtle brass or silver zipper pulls and stitched trim"],
    "tie": ["which has a smooth sheen of woven silk or polyester fabric", "which has a neat triangular knot tapering into a narrow vertical blade", "which has diagonal stripes, polka dots, or rich solid fabric color", "which ends in a crisp symmetric pointed bottom tip"],
    "suitcase": ["which has crisp straight rectangular edges and rigid corners", "which has grooved hard polycarbonate or heavy ballistic nylon walls", "which has a retractable twin-rod handle and swivel base wheels", "which has wraparound perimeter zippers and side grip handles"],
    "frisbee": ["which has a thin flat symmetric circular molded plastic profile", "which has a smoothly rounded downward-curving outer lip", "which has bright solid matte or glossy polymer color", "which has fine concentric molding rings near its smooth rim"],
    "skis": ["which have ultra-slim parallel elongated flat plank geometry", "which have smooth curved upward-turned tips at the front", "which have centered mechanical heel-and-toe boot clamps", "which have glossy colorful graphic top sheets and thin steel edges"],
    "snowboard": ["which has a broad single flat laminated board profile", "which has wide rounded oval upturned nose and tail tips", "which has two prominent high-back buckled bindings mounted across width", "which has bold colorful glossy graphic artwork across its flat deck"],
    "sports ball": ["which has a symmetric smooth or pebbled spherical contour", "which has crisp stitched leather hexagons, ribs, or curved seams", "which has distinct athletic game markings and uniform roundness", "which has a firm inflated matte or semi-gloss playing surface"],
    "kite": ["which has taut vibrant ripstop nylon stretched over thin rods", "which has sharp angular diamond, delta, or cellular geometric panels", "which has lightweight fluttering fabric tails streaming behind it", "which appears crisp and bright silhouetted against open air"],
    "baseball bat": ["which has a continuous smooth tapered cylindrical barrel shape", "which has fine natural wood grain or glossy painted alloy finish", "which has a slim taped bottom handle ending in a round knob", "which widens gradually from thin grip to thick rounded hitting end"],
    "baseball glove": ["which has thick heavy creased tanned leather fingers and palm", "which has rawhide leather lacing threading through woven pocket webbing", "which has a deep curved cupped catching hollow", "which has bulky padded rounded leather thumb and finger stalls"],
    "skateboard": ["which has a short compact rounded-end laminated wooden deck", "which has gritty matte black grip tape across its flat top surface", "which has two metallic axle trucks holding four small solid wheels", "which has colorful scratched street-art graphics underneath"],
    "surfboard": ["which has an elongated smooth pointed fiberglass foam silhouette", "which has sleek curved rounded rails tapering to nose and tail", "which has glossy resin sheen and subtle white wax texture on top", "which has small curved trailing fins beneath its tapered tail"],
    "tennis racket": ["which has an open crisp criss-cross grid of thin taut strings", "which has a slim rigid oval outer graphite rim", "which has an open triangular Y-shaped throat joining head to handle", "which has a straight octagonal grip wrapped in athletic tape"],
    "bottle": ["which has a smooth upright cylindrical vessel tapering into a neck", "which has translucent clear, green, brown, or colored glass or plastic walls", "which has a sealed cap, cork, or narrow pouring mouth at top", "which has a rectangular printed wrapper label around its middle"],
    "wine glass": ["which has delicate paper-thin transparent curved crystal walls", "which has a very slender fragile vertical glass stem", "which has crisp bright specular highlights on clear glass", "which balances a rounded curved vessel over a flat circular disc base"],
    "cup": ["which has a small compact hand-sized cylindrical drinking shape", "which has smooth glazed ceramic, matte paper, or translucent walls", "which has a circular open rim and often a single curved side handle", "which is short and stout with a flat circular base"],
    "fork": ["which has three or four parallel sharp narrow metallic prongs", "which has crisp open vertical slits separating pointed tines", "which has a slim flat reflective stainless handle widening at the prongs", "which has an unmistakable pronged tip silhouette"],
    "knife": ["which has a flat straight metallic cutting blade tapering to a point", "which has a clean continuous sharp or finely serrated edge", "which joins a reflective steel blade cleanly to a solid grip handle", "which has an elongated flat narrow profile without prongs or scoop"],
    "spoon": ["which has a smooth rounded elliptical concave scooping head", "which has a continuous unbroken oval rim with zero sharp prongs", "which has a reflective curved metallic or carved wooden scoop", "which tapers smoothly from an oval hollow head into a slender handle"],
    "bowl": ["which has a wide open circular rim curving deep inward", "which has smooth concave hemispherical ceramic, glass, or steel walls", "which has a broad rounded dish profile deeper than a flat plate", "which rests cleanly on a smaller flat circular foot"],
    "banana": ["which has an unmistakable elongated curved crescent fruit contour", "which has matte smooth yellow or pale green skin with subtle lengthwise ridges", "which has dark brown fibrous stem tips at both ends", "which shows soft pale creamy flesh when partially peeled"],
    "apple": ["which has a plump round subtly tapered spherical fruit shape", "which has glossy smooth red, green, or speckled waxy peel", "which has a neat recessed top crown holding a short woody stem", "which has bright natural specular shine on crisp round skin"],
    "sandwich": ["which has stacked textured layers of bread crust and colorful fillings", "which has soft porous bread crumb edges framing crisp greens and cheese", "which has a neat rectangular or diagonally sliced triangular cross-section", "which combines golden baked bread with rich layered fillings"],
    "orange": ["which has a bright saturated tangerine-colored dimpled citrus rind", "which has fine porous pebbled oil-gland texture across a round sphere", "which shows translucent radial juicy segments when sliced", "which has white spongy inner pith surrounding glossy citrus pulp"],
    "broccoli": ["which has tightly packed bumpy deep forest-green flower buds", "which has thick fibrous pale-green branching stems underneath", "which has a grainy matte tree-crown vegetable silhouette", "which has rich dark green granular floret texture"],
    "carrot": ["which has a vivid bright reddish-amber elongated conical root body", "which has fine horizontal root striations along its tapered skin", "which narrows steadily from a thick shoulder to a slim rounded tip", "which has crisp dense solid root texture"],
    "hot dog": ["which has a smooth glossy browned cylindrical meat link", "which sits tucked cleanly inside a pale soft oblong split bun", "which often displays bright squiggly yellow mustard or red ketchup", "which has rounded browned sausage tips extending from soft bread"],
    "pizza": ["which has a flat thin baked dough base with blistered golden crust", "which has melted golden-white bubbly cheese over rich red tomato sauce", "which has scattered circular savory meat or vegetable slices", "which has crisp triangular wedge or whole circular pie geometry"],
    "donut": ["which has a plump puffy fried circular ring with an open center hole", "which has thick glossy sugar glaze, pink icing, or chocolate coating", "which has golden-brown fried dough along its soft curved sides", "which often has bright tiny sprinkles scattered over sweet icing"],
    "cake": ["which has smooth whipped frosting or glossy ganache covering tall sponge", "which has neat flat top and vertical iced sides or triangular wedge cut", "which shows alternating moist baked crumb and creamy filling layers", "which has decorative piped icing borders, berries, or festive trim"],
    "chair": ["which has a compact single-seat horizontal cushion or wooden slab", "which has an upright vertical backrest rising behind one seat", "which stands on four slender legs or a central swivel wheeled base", "which has crisp open negative space beneath its single-seat frame"],
    "couch": ["which has a long wide horizontal multi-person cushioned silhouette", "which has thick plush tufted seat cushions and soft padded back", "which has broad upholstered armrests enclosing both ends", "which has rich woven fabric or smooth creased leather upholstery"],
    "potted plant": ["which has dense natural green leaves branching upward from soil", "which sits anchored inside a rigid tapered terracotta or ceramic pot", "which contrasts soft organic leafy silhouettes against a solid container", "which has varied glossy green fronds, stems, or colorful petals"],
    "bed": ["which has a broad flat horizontal padded mattress rectangle", "which has layered soft wrinkled fabric sheets, duvet, and quilt", "which has plump rectangular cloth pillows lined along the headboard", "which has a large cozy textile-covered sleeping surface"],
    "dining table": ["which has a wide expansive flat horizontal wooden or glass top", "which has crisp straight planar edges supported by tall sturdy legs", "which has smooth polished wood grain or draped cloth surface", "which has open legroom space underneath a broad flat tabletop"],
    "toilet": ["which has smooth glossy bright-white sculpted vitreous porcelain", "which has a hinged oval ring seat and lid over a hollow ceramic basin", "which has an upright rectangular ceramic flush cistern behind the seat", "which has a small chrome flush handle and curved floor pedestal"],
    "tv": ["which has a large wide flat rectangular glass display panel", "which has a very thin uniform dark bezel framing a wide screen", "which displays bright vivid video colors or dark glossy reflections", "which stands upright on a low pedestal foot or hangs flat"],
    "laptop": ["which has two thin flat panels hinged cleanly at an open angle", "which has a bright flat rectangular display lid above a flat key deck", "which has sleek brushed aluminum or matte black slim computer casing", "which has a rectangular touch trackpad centered below compact keys"],
    "mouse": ["which has a small smooth rounded palm-sized plastic shell", "which has a central grooved scroll wheel between two front buttons", "which has a sleek compact low-profile curved teardrop contour", "which has matte or glossy black, grey, or white ergonomic plastic"],
    "remote": ["which has a long thin narrow rectangular plastic bar silhouette", "which has neat dense grids of tiny labeled rubber push-buttons", "which has colorful power, volume, and channel keys on a dark body", "which has a compact handheld matte black or silver electronic casing"],
    "keyboard": ["which has a wide flat slim rectangular board covered in crisp square keys", "which has neat staggered horizontal rows of matte keycaps", "which has a distinct wide horizontal spacebar along its front edge", "which has uniform high-contrast grid texture of tiny typing keys"],
    "cell phone": ["which has an ultra-thin pocket-sized flat glass rectangle with rounded corners", "which has a bright glowing touchscreen showing icons and clean edges", "which has sleek polished metal or matte glass front and back faces", "which has miniature circular lens rings tucked into one corner"],
    "microwave": ["which has a compact boxy rectangular metal kitchen cabinet", "which has a dark tinted rectangular front window with fine inner mesh", "which has a vertical strip of numeric buttons and glowing digital clock", "which has a smooth side-hinged front door and compact countertop size"],
    "oven": ["which has a wide heavy drop-down front baking door with glass window", "which has a broad horizontal tubular metallic bar handle across its door", "which has a row of chunky circular rotary temperature knobs", "which has heavy black metal burner grates on top of a large stove body"],
    "toaster": ["which has a miniature shiny rounded-corner stainless steel box body", "which has thin dark parallel open bread slots cut across its flat top", "which has a small sliding push-down lever and browning dial on its side", "which has bright chrome reflections on a very compact countertop block"],
    "sink": ["which has a deep smooth recessed porcelain or brushed-steel basin", "which has a shiny curved metallic water tap spout arching overhead", "which has hot-and-cold faucet handles and a round silver drain hole", "which forms a crisp concave washing basin set flush into a counter"],
    "refrigerator": ["which has towering tall upright flat white or brushed-steel doors", "which has long sleek vertical metallic pull handles down its front", "which has clean horizontal or vertical seam lines dividing cold doors", "which has a massive smooth boxy vertical cabinet silhouette"],
    "book": ["which has crisp flat rectangular covers binding thick white paper pages", "which has neat rows of printed typography along a flat vertical spine", "which opens into symmetric facing rectangular white printed pages", "which has sharp paper-stack edges and colorful matte or glossy covers"],
    "clock": ["which has a crisp circular or square face marked with twelve numerals", "which has slender pointed hour and minute hands anchored at center", "which has a clear glass dial cover framed by a neat solid bezel", "which shows unmistakable symmetric time-telling dial geometry"],
    "vase": ["which has a gracefully curved sculpted hollow ceramic or glass body", "which narrows into a slender neck with an open flared top mouth", "which has smooth glazed porcelain, painted pottery, or clear crystal walls", "which stands vertically as a symmetric decorative stem vessel"],
    "scissors": ["which has two sharp flat polished steel blades pivoting at a screw", "which has symmetric twin oval finger-ring loops at the handle end", "which forms a crisp X-shaped crossing silhouette when partially open", "which combines metallic shearing blades with plastic or steel loop rings"],
    "teddy bear": ["which has fuzzy soft brown or tan plush pile fabric texture", "which has tiny round stuffed ears, glossy dark bead eyes, and stitched nose", "which has chubby soft-edged rounded plush arms and legs", "which has a cozy huggable stuffed fabric silhouette"],
    "hair drier": ["which has a compact L-shaped or T-shaped molded plastic shell", "which has a round tubular air nozzle perpendicular to a straight grip", "which has a fine mesh rear air intake vent and small handle switches", "which has glossy black or colored molded plastic and a thick cord"],
    "toothbrush": ["which has a very slender slim contoured plastic handle stick", "which has a miniature rectangular tuft of dense short upright bristles", "which has bright two-tone plastic-and-rubber grip texture", "which has an ultra-narrow elongated wand profile ending in tiny bristles"],
}

SUB_PREFIXES = [
    "a photo of ",
    "a cropped photo of ",
    "a close-up photo of ",
    "a blurry photo of ",
]

ATTR_PREFIXES = [
    "a photo of ",
    "a cropped photo of ",
    "a close-up photo of ",
]


def get_v5_channels(cname: str) -> Dict[str, List[str]]:
    anchor = CANONICAL_ANCHOR[cname]
    sub_raw = V5_ANCHORED_SUBTYPES.get(cname, COCO_V3_SUBTYPES[cname])
    sub_exp = []
    for s in sub_raw:
        body = s[len("a photo of "):] if s.startswith("a photo of ") else s
        for pref in SUB_PREFIXES:
            sub_exp.append(f"{pref}{body}.")

    cues_10 = COCO_V3_ATOMIC_CUES[cname] + EXTRA_VISUAL_CUES[cname]
    attr_raw = [f"a photo of {anchor}, {q}." for q in cues_10]
    attr_exp = []
    for q in cues_10:
        for pref in ATTR_PREFIXES:
            attr_exp.append(f"{pref}{anchor}, {q}.")

    tmpl_list = [
        t.replace("a {}", anchor) if "a {}" in t else t.format(anchor)
        for t in CLEAN_CROP_TEMPLATES
    ]
    return {
        "anchor": [anchor],
        "templates": tmpl_list,
        "subtypes_raw": sub_raw,
        "subtypes_exp": sub_exp,
        "attrs_raw": attr_raw,
        "attrs_exp": attr_exp,
    }


def audit_v5(all_names_80: List[str]) -> Tuple[int, int]:
    col_hits = 0
    miss_anchor = 0
    for c in all_names_80:
        ch = get_v5_channels(c)
        # 1. Verify every subtype contains accepted canonical name
        for s in ch["subtypes_raw"]:
            low = s.lower()
            if not any(tok in low for tok in CORE_ACCEPT[c]):
                print(f"  [ANCHOR_MISS] class={c!r}: {s!r}")
                miss_anchor += 1
        # 2. Verify zero cross-class whole-word collisions across all raw phrases
        for ph in ch["subtypes_raw"] + ch["attrs_raw"]:
            low = ph.lower()
            for other in all_names_80:
                if other == c or other in c.split() or other in c:
                    continue
                if re.search(rf"(?<![a-z]){re.escape(other)}(?![a-z])", low):
                    print(f"  [COLLISION] class={c!r} mentions {other!r} in {ph!r}")
                    col_hits += 1
    return col_hits, miss_anchor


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

    n_col, n_miss = audit_v5(names_80)
    print(f"[Audit V5] 80-class cross-class collisions={n_col}, missing canonical anchors={n_miss}")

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
    p_o80 = np.stack([
        l2_normalize(encode_texts_clip(model, [t.format(c) for t in OPENAI_80_TEMPLATES], device).mean(0))
        for c in names_65
    ])
    p_v1 = np.load(probe_dir / "coco65_kspr_full.npy")
    p_v2 = np.load(probe_dir / "coco65_v2_fused.npy")
    p_v3 = np.load(probe_dir / "coco65_v3_equal_3ch.npy")
    p_v4 = np.load(probe_dir / "coco65_v4_equal_4ch.npy")

    # Encode V5 channels (65 classes)
    p_T = np.zeros((65, 512), dtype=np.float32)
    p_A = np.zeros((65, 512), dtype=np.float32)
    p_B = np.zeros((65, 512), dtype=np.float32)
    aspects_65: List[np.ndarray] = []

    for i, c in enumerate(names_65):
        ch = get_v5_channels(c)
        e_T = encode_texts_clip(model, ch["templates"], device)
        e_A = encode_texts_clip(model, ch["subtypes_exp"], device)
        e_B = encode_texts_clip(model, ch["attrs_exp"], device)
        p_T[i] = l2_normalize(e_T.mean(0))
        p_A[i] = l2_normalize(e_A.mean(0))
        p_B[i] = l2_normalize(e_B.mean(0))

        # Per-class CFCR multi-aspect bank: 1 template centroid + 6 subtypes + 10 atomic visual cues = 17 aspects
        e_Ar = encode_texts_clip(model, ch["subtypes_raw"], device)
        e_Br = encode_texts_clip(model, ch["attrs_raw"], device)
        aspects_65.append(np.vstack([p_T[i][None, :], e_Ar, e_Br]))

    p_v5_AB = l2_normalize(0.5 * p_A + 0.5 * p_B, axis=1)
    p_v5_eq = l2_normalize((p_T + p_A + p_B) / 3.0, axis=1)

    # Calibrate (w_T, w_A, w_B) strictly on train2017 BASE crops (48 classes, 5,760 crops)
    best_w, best_tr = (0.33, 0.33, 0.34), -1.0
    for wt in np.linspace(0.0, 0.6, 7):
        for wa in np.linspace(0.0, 1.0 - wt, 11):
            wb = max(0.0, 1.0 - wt - wa)
            cand = l2_normalize(wt * p_T + wa * p_A + wb * p_B, axis=1)
            r_tr = eval_score_matrix(tr_f @ cand.T, tr_y, b_idx, [])["base"]
            sc = r_tr["macro_top1"] + 50.0 * r_tr["mean_margin"]
            if sc > best_tr:
                best_tr, best_w = sc, (float(wt), float(wa), float(wb))
    wt, wa, wb = best_w
    p_v5_cal = l2_normalize(wt * p_T + wa * p_A + wb * p_B, axis=1)

    # Dynamic CFCR Multi-Aspect Softmax Attention (tau calibrated strictly on train2017 Base!)
    def dyn_scores(feats: np.ndarray, tau: float) -> np.ndarray:
        out = np.zeros((feats.shape[0], 65), dtype=np.float32)
        for i in range(65):
            sim = feats @ aspects_65[i].T
            z = tau * (sim - sim.max(axis=1, keepdims=True))
            w = np.exp(z); w /= w.sum(axis=1, keepdims=True)
            out[:, i] = (w * sim).sum(axis=1)
        return out

    best_tau, best_tt = 10.0, -1.0
    for tau in [5.0, 10.0, 15.0, 20.0, 30.0]:
        t1 = eval_score_matrix(dyn_scores(tr_f, tau), tr_y, b_idx, [])["base"]["macro_top1"]
        if t1 > best_tt:
            best_tt, best_tau = t1, tau
    sc_va_dyn10 = dyn_scores(va_f, 10.0)
    sc_va_dyn = dyn_scores(va_f, best_tau)
    sc_va_hyb = 0.5 * (va_f @ p_v5_eq.T) + 0.5 * sc_va_dyn

    print(f"\n[Train2017 Base Calibration] best_w=(T={wt:.2f}, A={wa:.2f}, B={wb:.2f}) | best_CFCR_tau={best_tau:.1f} (trBase={best_tt:.2f}%)")

    eval_rows = [
        ("OLD-0: bare_cname ({c})", va_f @ p_bare.T),
        ("OLD-1: photo_baseline (a photo of a {c})", va_f @ p_photo.T),
        ("OLD-2: openai_80_templates (raw name)", va_f @ p_o80.T),
        ("NEW-V1: kspr_long_ensemble", va_f @ p_v1.T),
        ("NEW-V2: concise_fused", va_f @ p_v2.T),
        ("NEW-V3: dual_channel_3ch", va_f @ p_v3.T),
        ("NEW-V4: 4ch_with_scene_context", va_f @ p_v4.T),
        ("NEW-V5a: Ch.A Anchored Subtypes x4", va_f @ p_A.T),
        ("NEW-V5b: Ch.B 10-Cue AtomicAttrs x3", va_f @ p_B.T),
        ("NEW-V5c: Pure Visual A+B (50/50)", va_f @ p_v5_AB.T),
        ("NEW-V5d: V5 Equal 3ch Static (.npy)", va_f @ p_v5_eq.T),
        (f"NEW-V5e: V5 Base-Cal Static (.npy)", va_f @ p_v5_cal.T),
        ("NEW-V5f: V5 Dynamic CFCR-Attn (tau=10)", sc_va_dyn10),
        (f"NEW-V5g: V5 Dynamic CFCR-Attn (tau={best_tau:.0f})", sc_va_dyn),
        ("NEW-V5h: V5 Static + CFCR-Attn Hybrid", sc_va_hyb),
    ]

    print("\n=== FULL HELD-OUT OV-COCO val2017 BENCHMARK (11,629 crops, 48 Base + 17 Novel) ===")
    print(f"{'Method':42s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'Nov Margin':>10s}")
    print("-" * 96)
    summary = {}
    for name, sc in eval_rows:
        r = eval_score_matrix(sc, va_y, b_idx, n_idx)
        summary[name] = {k: v for k, v in r.items() if k != "per_class_top1"}
        print(
            f"{name:42s} | {r['base']['macro_top1']:7.2f} | {r['novel']['macro_top1']:8.2f} | "
            f"{r['all']['macro_top1']:7.2f} | {r['novel']['macro_top5']:7.2f} | {r['novel']['mean_margin']:+10.4f}"
        )

    # Scale breakdown on held-out val2017 Novel crops
    print("\n=== HELD-OUT val2017 NOVEL ACCURACY BY OBJECT SCALE ===")
    nov_mask = np.isin(va_y, n_idx)
    sc_ph = va_f @ p_photo.T
    sc_eq = va_f @ p_v5_eq.T
    for lo, hi, tag in [(0, 64*64, "Small (<64^2)"), (64*64, 128*128, "Medium (64^2-128^2)"), (128*128, 1e12, "Large (>128^2)")]:
        m = nov_mask & (va_a >= lo) & (va_a < hi)
        a_ph = (sc_ph[m].argmax(1) == va_y[m]).mean() * 100
        a_st = (sc_eq[m].argmax(1) == va_y[m]).mean() * 100
        a_dy = (sc_va_dyn10[m].argmax(1) == va_y[m]).mean() * 100
        print(f"  {tag:20s} (n={m.sum():4d}): Photo={a_ph:5.2f}% | V5-Static={a_st:5.2f}% ({a_st-a_ph:+5.2f}) | V5-CFCR={a_dy:5.2f}% ({a_dy-a_ph:+5.2f})")

    # Per-class 17 Novel breakdown
    r_ph_pc = eval_score_matrix(sc_ph, va_y, b_idx, n_idx)["per_class_top1"]
    r_st_pc = eval_score_matrix(sc_eq, va_y, b_idx, n_idx)["per_class_top1"]
    r_dy_pc = eval_score_matrix(sc_va_dyn10, va_y, b_idx, n_idx)["per_class_top1"]
    print("\n=== PER-CLASS HELD-OUT NOVEL (17) COMPARISON (OLD Photo vs V5 Static vs V5 CFCR-Attn) ===")
    print(f"{'Novel Category':16s} | {'Photo':>7s} | {'V5-Static':>9s} | {'d(St)':>7s} | {'V5-CFCR':>8s} | {'d(CFCR)':>8s}")
    print("-" * 70)
    w_st, w_dy = 0, 0
    for idx in n_idx:
        nm = names_65[idx]
        d1, d2 = r_st_pc[idx] - r_ph_pc[idx], r_dy_pc[idx] - r_ph_pc[idx]
        if d1 >= 0: w_st += 1
        if d2 >= 0: w_dy += 1
        print(f"{nm:16s} | {r_ph_pc[idx]:7.2f} | {r_st_pc[idx]:9.2f} | {d1:+7.2f} | {r_dy_pc[idx]:8.2f} | {d2:+8.2f}")
    print(f"Wins/Ties vs Photo baseline: V5-Static={w_st}/17, V5-CFCR-Attn={w_dy}/17")

    # Export V5 65-class & 80-class .npy + CFCR multi-aspect .pkl (80 classes oriorder!)
    np.save(probe_dir / "coco65_v5_equal_3ch.npy", p_v5_eq)
    np.save(probe_dir / "coco65_v5_calibrated.npy", p_v5_cal)
    np.save(probe_dir / "coco65_v5_pure_visual_AB.npy", p_v5_AB)

    p80_T = np.zeros((80, 512), dtype=np.float32)
    p80_A = np.zeros((80, 512), dtype=np.float32)
    p80_B = np.zeros((80, 512), dtype=np.float32)
    cfcr_aspects_80: Dict[str, np.ndarray] = {}
    for i, c in enumerate(names_80):
        ch = get_v5_channels(c)
        p80_T[i] = l2_normalize(encode_texts_clip(model, ch["templates"], device).mean(0))
        p80_A[i] = l2_normalize(encode_texts_clip(model, ch["subtypes_exp"], device).mean(0))
        p80_B[i] = l2_normalize(encode_texts_clip(model, ch["attrs_exp"], device).mean(0))
        e_Ar = encode_texts_clip(model, ch["subtypes_raw"], device)
        e_Br = encode_texts_clip(model, ch["attrs_raw"], device)
        cfcr_aspects_80[c] = np.vstack([p80_T[i][None, :], e_Ar, e_Br]).astype(np.float32)

    p80_eq = l2_normalize((p80_T + p80_A + p80_B) / 3.0, axis=1)
    p80_cal = l2_normalize(wt * p80_T + wa * p80_A + wb * p80_B, axis=1)
    p80_AB = l2_normalize(0.5 * p80_A + 0.5 * p80_B, axis=1)

    np.save(probe_dir / "coco80_v5_equal_3ch.npy", p80_eq)
    np.save(probe_dir / "coco80_v5_calibrated.npy", p80_cal)
    np.save(probe_dir / "coco80_v5_pure_visual_AB.npy", p80_AB)

    # Save CFCR-ready multi-aspect bank (.pkl) for all 80 COCO classes
    with open(probe_dir / "coco80_v5_cfcr_aspects.pkl", "wb") as f:
        pickle.dump(
            {
                "category_names_oriorder": names_80,
                "aspect_embeddings_by_name": cfcr_aspects_80,
                "aspect_tensor_oriorder": np.stack([cfcr_aspects_80[c] for c in names_80], axis=0),  # (80, 17, 512)
                "clip_model": meta["clip_model"],
            },
            f,
        )

    (probe_dir / "coco_v5_descriptions.json").write_text(
        json.dumps({c: get_v5_channels(c) for c in names_80}, indent=2), encoding="utf-8"
    )
    (probe_dir / "coco_v5_results.json").write_text(
        json.dumps(
            {
                "collisions": n_col,
                "missing_anchors": n_miss,
                "calibration_train_base": {"weights": {"T": wt, "A": wa, "B": wb}, "cfcr_tau": best_tau},
                "val_65_summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Exported] V5 65/80-class .npy caches + CFCR (80, 17, 512) .pkl + JSON bank to {probe_dir}")


if __name__ == "__main__":
    main()
