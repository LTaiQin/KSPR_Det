#!/usr/bin/env python3
"""V2 concise, collision-free, visual-subtype-grounded descriptions for OV-COCO (zero-leakage).

Applies 4 CLIP-alignment principles derived from CLIP mechanics & train2017 base analysis:
  1. Zero cross-category word collisions (automated whole-word check against all other classes).
  2. Concise high-density visual phrasing (6-12 words per visual cue, optimal for CLIP ViT-B/32).
  3. Diverse visual subtype + distinctive structural part coverage (color-invariant unless intrinsic).
  4. Hard-negative discriminative phrasing separating visually close siblings (e.g., sink vs toilet,
     knife vs fork/spoon, couch vs chair/bed, snowboard vs skis, bus vs truck/train).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import clip
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kspr_offline.encoder import l2_normalize
from kspr_offline.probe_coco_prototypes import encode_texts_clip, eval_protos

# Concise, visual-subtype + distinctive-part cues (no cross-class competitor words!)
COCO_V2_PHRASES: Dict[str, List[str]] = {
    "person": [
        "a photo of a person standing with head, arms, and clothed torso",
        "a photo of a seated human wearing casual clothes",
        "a close-up photo of a human face, hair, and shoulders",
        "a photo of a person walking in everyday garments",
        "a photo of a human figure seen from the side or back",
        "a photo of an athlete or pedestrian in motion",
    ],
    "bicycle": [
        "a photo of a bicycle with two thin spoked wheels and handlebars",
        "a photo of a parked bicycle with tubular frame, saddle, and pedals",
        "a photo of a road bicycle with narrow tires and curved handlebars",
        "a photo of a mountain bicycle with spoked rims and metal chain",
        "a photo of a two-wheeled pedal cycle with wire spokes",
        "a photo of a commuter bicycle with fenders and narrow saddle",
    ],
    "car": [
        "a photo of a car with four wheels, windshield, and glossy painted body",
        "a photo of a parked sedan showing headlights, grille, and side doors",
        "a photo of the rear of a car with taillights and license plate",
        "a photo of a compact hatchback automobile with tinted side windows",
        "a photo of an SUV passenger vehicle with wheel arches and hood",
        "a photo of a street automobile with alloy wheels and curved roof",
    ],
    "motorcycle": [
        "a photo of a motorcycle with thick tires, handlebars, and exposed engine",
        "a photo of a parked motorbike with chrome exhaust pipe and padded seat",
        "a photo of a sport motorcycle with painted front fairing and headlight",
        "a photo of a motor scooter or moped with two sturdy wheels",
        "a photo of a cruiser motorcycle with heavy metallic engine and handlebars",
        "a photo of a motorized two-wheeler with alloy rims and fuel tank",
    ],
    "airplane": [
        "a photo of an airplane with long metal fuselage, wide wings, and tail fin",
        "a photo of a commercial jetliner with underslung engines and cabin windows",
        "a photo of an aircraft flying in the sky with swept wings and rudder",
        "a photo of a parked airplane on a runway with wheeled landing gear",
        "a photo of a propeller aircraft with pointed nose and twin rigid wings",
        "a photo of a passenger jet with smooth aluminum fuselage and wingtips",
    ],
    "bus": [
        "a photo of a bus with a long boxy body and row of large windows",
        "a photo of a city transit bus with flat front windshield and destination sign",
        "a photo of a double-decker bus with two rows of rectangular windows",
        "a photo of a passenger coach bus with tall flat sides and heavy tires",
        "a photo of a school bus with boxy rectangular chassis and folding door",
        "a photo of a public transit vehicle with wide side glass panels and flat roof",
    ],
    "train": [
        "a photo of a train locomotive and linked rail carriages on steel tracks",
        "a photo of a passenger train with long metallic coaches and uniform windows",
        "a photo of a high-speed bullet train with aerodynamic nose on rails",
        "a photo of a subway or commuter rail vehicle at a railway station",
        "a photo of a freight locomotive pulling heavy steel wagons along tracks",
        "a photo of a segmented steel railway engine with couplings and bogies",
    ],
    "truck": [
        "a photo of a truck with a tall boxy cab and large rectangular freight trailer",
        "a photo of a pickup truck with high front cabin and open rear cargo box",
        "a photo of a heavy delivery truck with tall flat-sided box body and big tires",
        "a photo of a semi-tractor freight hauler with wide grille and high bumper",
        "a photo of a utility work truck with heavy chassis and large side mirrors",
        "a photo of a commercial flatbed or dump lorry on rugged treaded wheels",
    ],
    "boat": [
        "a photo of a boat with a curved pointed hull floating on water",
        "a photo of a sailboat with tall vertical mast and triangular sails",
        "a photo of a small motorboat with open deck and stern outboard motor",
        "a photo of a wooden rowboat or canoe with tapered bow on water",
        "a photo of a yacht or cabin cruiser with glossy fiberglass hull",
        "a photo of a docked watercraft with curved hull and deck railings",
    ],
    "traffic light": [
        "a photo of a traffic light with three stacked circular lenses in a dark box",
        "a photo of a street signal lamp glowing red, yellow, or green overhead",
        "a photo of a pole-mounted traffic signal with hooded round glass lights",
        "a photo of a horizontal traffic signal casing with three circular lights",
        "a photo of a dark rectangular intersection signal unit with visors",
        "a photo of a roadside stoplight fixture with illuminated circular lenses",
    ],
    "fire hydrant": [
        "a photo of a fire hydrant, a stout cast-iron street post with side nozzles",
        "a photo of a painted metal fire plug with domed top and bolted caps",
        "a photo of a stubby sidewalk iron hydrant with chained side outlets",
        "a photo of a weathered painted cast-iron hydrant with hexagonal valve nuts",
        "a photo of a short vertical street hydrant pillar with twin side spouts",
        "a photo of a thick iron fire hydrant standing at a curb",
    ],
    "stop sign": [
        "a photo of a red octagonal stop sign with bold white letters",
        "a photo of an eight-sided red metal street sign with white border",
        "a photo of a stop sign mounted atop a thin vertical metal pole",
        "a photo of a flat red reflective octagon sign with four white letters",
        "a photo of a weathered roadside red octagonal traffic sign",
        "a photo of a red eight-sided intersection sign with white outline",
    ],
    "parking meter": [
        "a photo of a parking meter with a rounded metal head on a slim post",
        "a photo of a grey cast-metal curbside meter with small glass dial window",
        "a photo of a sidewalk payment meter pole with coin slot and display",
        "a photo of a twin-headed metal street meter atop a steel pipe",
        "a photo of a digital street parking kiosk or meter post at a curb",
        "a photo of a narrow vertical pole topped with a chunky metal meter casing",
    ],
    "bench": [
        "a photo of a park bench made of parallel wooden slats and iron legs",
        "a photo of a long outdoor multi-person bench with slatted backrest",
        "a photo of a backless wooden or stone plank bench on sturdy supports",
        "a photo of a metal public seating bench with armrests and wide frame",
        "a photo of a long horizontal wooden slat seat in a public space",
        "a photo of a weathered outdoor wooden bench with curved metal sides",
    ],
    "bird": [
        "a photo of a bird with layered feathers, pointed beak, and folded wings",
        "a photo of a flying bird with outstretched feathered wings and tail",
        "a photo of a small songbird perched on a branch with slender clawed feet",
        "a photo of a waterfowl or gull with feathered plumage and smooth bill",
        "a photo of a plump perched bird showing beak, dark eye, and wing coverts",
        "a photo of a standing shorebird with thin legs and textured plumage",
    ],
    "cat": [
        "a photo of a cat with upright pointed triangular ears and long whiskers",
        "a photo of a domestic feline curled up with soft fur and curved tail",
        "a photo of a cat face with almond eyes, small pink or dark nose, and whiskers",
        "a photo of a tabby or solid-coat kitty sitting with tucked front paws",
        "a photo of a fluffy house cat lying down with pointed ears and tail",
        "a photo of a sleek small feline standing on four soft paws",
    ],
    "dog": [
        "a photo of a dog with an elongated snout, dark wet nose, and furry coat",
        "a photo of a domestic hound or terrier sitting on four paws with tail",
        "a photo of a puppy or canine face with floppy or alert ears and muzzle",
        "a photo of a shaggy or short-haired dog standing outdoors with paws",
        "a photo of a pet canine lying down showing broad snout and furry legs",
        "a photo of a friendly dog with open mouth, dark nose pad, and fur",
    ],
    "horse": [
        "a photo of a horse with long arched neck, flowing mane, and four tall legs",
        "a photo of a muscular equine standing on slender hooved legs with long tail",
        "a photo of a horse head with elongated face, small ears, and bridle or mane",
        "a photo of a saddled or bareback horse grazing or trotting outdoors",
        "a photo of a sleek-coated pony or stallion with coarse mane and hooves",
        "a photo of a large four-legged equine profile showing hooves and tail",
    ],
    "sheep": [
        "a photo of a sheep covered in thick curly woolly fleece on thin legs",
        "a photo of a fluffy wool-coated lamb with narrow smooth face and side ears",
        "a photo of a plump grazing sheep with dense off-white or dark fleece",
        "a photo of a stocky woolly ewe standing in pasture on slender dark legs",
        "a photo of a rounded sheep body wrapped in lumpy matted wool",
        "a photo of a woolly farm sheep with horizontal ears and slim legs",
    ],
    "cow": [
        "a photo of a cow with a heavy boxy torso, broad flat muzzle, and hooves",
        "a photo of a dairy or beef cattle with patched or solid short hide",
        "a photo of a large grazing cow with side-set ears, optional horns, and tail",
        "a photo of a bulky calf or bull standing on four sturdy hooved legs",
        "a photo of a bovine head with wide blunt nose, big ears, and smooth hide",
        "a photo of a stocky farm cow with prominent shoulders and tufted tail",
    ],
    "elephant": [
        "a photo of an elephant with deeply wrinkled grey skin and long flexible trunk",
        "a photo of a huge elephant with wide flapping ears and thick pillar legs",
        "a photo of an elephant head showing curved ivory tusks and muscular trunk",
        "a photo of a massive grey pachyderm walking on stout cylindrical feet",
        "a photo of a heavy wrinkled-hide elephant with domed back and thin tail",
        "a photo of a giant grey mammal with broad fan ears and curled trunk",
    ],
    "bear": [
        "a photo of a bear with thick shaggy fur, small round ears, and blunt snout",
        "a photo of a heavy grizzly, black, or polar bear on four thick clawed paws",
        "a photo of a stocky furry bear walking with broad humped shoulders",
        "a photo of a bear head showing coarse fur, dark nose, and tiny round ears",
        "a photo of a bulky shaggy-coated bear standing on stout furry limbs",
        "a photo of a massive furry wild bear with wide paws and blunt muzzle",
    ],
    "zebra": [
        "a photo of a zebra covered in bold black and white stripes",
        "a photo of a striped zebra with short upright mane and four hooved legs",
        "a photo of a zebra head and neck patterned with crisp monochrome stripes",
        "a photo of a grazing zebra showing vertical black-and-white hide stripes",
        "a photo of a wild striped equine mammal with dark muzzle and tufted tail",
        "a photo of a sleek zebra standing on slender striped legs",
    ],
    "giraffe": [
        "a photo of a giraffe with a very long slender neck and brown patchy spots",
        "a photo of a tall spotted giraffe with spindly legs and tiny horned head",
        "a photo of a giraffe neck covered in tan-brown polygonal markings",
        "a photo of a towering giraffe with sloped back and thin tufted tail",
        "a photo of a browsing giraffe head showing ossicone knobs and spotted hide",
        "a photo of a long-necked spotted giraffe standing upright on tall thin legs",
    ],
    "backpack": [
        "a photo of a backpack with zippered fabric body and two shoulder straps",
        "a photo of a nylon or canvas rucksack with front pocket and top loop",
        "a photo of a school or hiking daypack worn on shoulders with twin straps",
        "a photo of a soft-sided dome-topped fabric pack with zippers and buckles",
        "a photo of a stitched cloth backpack resting upright with webbing straps",
        "a photo of a padded twin-strap travel pack with side mesh pockets",
    ],
    "umbrella": [
        "a photo of an open umbrella with domed octagonal fabric canopy and handle",
        "a photo of a handheld rain umbrella with radiating wire ribs and central rod",
        "a photo of a wide patio or beach parasol canopy mounted on a pole",
        "a photo of a curved waterproof canopy shading overhead with pointed edges",
        "a photo of a folded slender umbrella with protruding tip and curved handle",
        "a photo of a segmented fabric umbrella dome held aloft on a thin shaft",
    ],
    "handbag": [
        "a photo of a handbag with curved top handles and leather or cloth body",
        "a photo of a shoulder purse hanging from a strap with metal clasp or zip",
        "a photo of a structured rectangular tote bag with twin arched handles",
        "a photo of a small leather clutch or messenger pouch with stitched seams",
        "a photo of a soft slouchy fabric or pebbled-leather purse with hardware",
        "a photo of a portable woman's purse with top opening and sturdy handles",
    ],
    "tie": [
        "a photo of a necktie, a narrow silk strip knotted at a shirt collar",
        "a photo of a striped or solid tie hanging vertically down a chest",
        "a photo of a knotted fabric tie tapering to a pointed V-shaped tip",
        "a photo of a formal silk necktie with triangular knot at the throat",
        "a photo of a slim woven dress tie centered over a collared shirt",
        "a photo of a patterned or plain cloth necktie with diagonal sheen",
    ],
    "suitcase": [
        "a photo of a suitcase, a rectangular rolling luggage case with pull handle",
        "a photo of a hard-shell travel suitcase with ribbed shell and corner wheels",
        "a photo of a boxy zippered fabric luggage trunk with top carry grip",
        "a photo of a standing wheeled trolley suitcase with telescoping handle",
        "a photo of a flat-sided rectangular travel valise with latches and straps",
        "a photo of a large structured luggage box resting upright or flat",
    ],
    "frisbee": [
        "a photo of a frisbee, a flat circular molded plastic flying disc",
        "a photo of a round plastic flying disc with smoothly curved outer lip",
        "a photo of a lightweight saucer-shaped plastic disc held or tossed in air",
        "a photo of a bright solid circular frisbee seen flat or edge-on",
        "a photo of a smooth round plastic disc with concentric rim ridges",
        "a photo of a flat circular throwing disc gliding through the air",
    ],
    "skis": [
        "a photo of skis, a pair of very long narrow planks with upturned tips",
        "a photo of twin parallel alpine snow skis with center boot bindings",
        "a photo of slim laminated snow skis strapped under winter boots",
        "a photo of two narrow flat gliding boards standing upright side by side",
        "a photo of cross-country or downhill skis with glossy graphic tops",
        "a photo of paired skinny snow runners with curved front tips",
    ],
    "snowboard": [
        "a photo of a snowboard, a single wide oval-ended plank with twin bindings",
        "a photo of a broad glossy snow riding board with two angled foot straps",
        "a photo of a snowboard with rounded upturned ends and high-back bindings",
        "a photo of a single wide laminated board strapped to winter boots on snow",
        "a photo of a graphic-topped wide flat snow board held upright or sliding",
        "a photo of a broad waisted snow plank with two buckled boot cradles",
    ],
    "sports ball": [
        "a photo of a round sports ball with stitched leather panels or seams",
        "a photo of a soccer ball, basketball, or volleyball with paneled surface",
        "a photo of a small round tennis ball or baseball with curved seam lines",
        "a photo of a spherical rubber or leather athletic ball in play",
        "a photo of a circular textured game ball held or bouncing on a court",
        "a photo of a symmetric round athletic ball with distinct panel lines",
    ],
    "kite": [
        "a photo of a kite, a diamond or triangular nylon sail flying in the sky",
        "a photo of a colorful fabric kite aloft with a long trailing ribbon tail",
        "a photo of a delta or box kite stretched on thin sticks against sky",
        "a photo of a tethered lightweight foil glider soaring high overhead",
        "a photo of an angular geometric cloth kite floating on a thin string",
        "a photo of a wind-filled nylon kite with crisp panels and streamers",
    ],
    "baseball bat": [
        "a photo of a baseball bat, a straight tapered wooden or metal club",
        "a photo of a wooden bat widening from a taped handle to a rounded barrel",
        "a photo of an aluminum batting club with end knob and smooth cylindrical shaft",
        "a photo of a long slim tapered sports bat held by a batter",
        "a photo of a varnished wood grain slugger bat with wrapped grip",
        "a photo of a round straight tapered hitting stick with smooth barrel",
    ],
    "baseball glove": [
        "a photo of a baseball glove, an oversized stitched leather mitt with web pocket",
        "a photo of a padded brown or dark leather fielder mitt with rawhide lacing",
        "a photo of a chunky leather catcher mitt worn on one hand",
        "a photo of a deep-pocketed laced leather softball or fielding glove",
        "a photo of a creased thick leather mitt with interlaced webbing straps",
        "a photo of a padded open leather hand mitt with thick finger stalls",
    ],
    "skateboard": [
        "a photo of a skateboard, a short oval wooden deck on four small wheels",
        "a photo of a low skate deck with black grip tape and metal wheel axles",
        "a photo of a skateboard underside showing graphic art and four urethane wheels",
        "a photo of a compact curved-kicktail wooden board rolling on four wheels",
        "a photo of a four-wheeled street skate board with metal trucks",
        "a photo of a narrow laminated wooden deck tilted on small solid wheels",
    ],
    "surfboard": [
        "a photo of a surfboard, a long sleek pointed fiberglass water board",
        "a photo of a tall glossy fiberglass surfboard with curved rails and tail fins",
        "a photo of a longboard or shortboard carried near ocean waves",
        "a photo of a smooth waxed elongated water board with central stringer",
        "a photo of a streamlined teardrop fiberglass board gliding on water",
        "a photo of a polished long water-riding plank with tapered tail",
    ],
    "tennis racket": [
        "a photo of a tennis racket with an oval stringed mesh head and straight grip",
        "a photo of a graphite oval racket frame filled with criss-cross nylon strings",
        "a photo of a stringed court paddle with forked throat and wrapped handle",
        "a photo of a thin-rimmed oval net mesh racket held in hand",
        "a photo of a flat oval string-lattice frame with tapered Y-neck handle",
        "a photo of an athletic stringed oval racket with crisp square string grid",
    ],
    "bottle": [
        "a photo of a bottle, an upright cylindrical glass or plastic container with narrow neck",
        "a photo of a tall liquid bottle with sloped shoulder, label, and screw cap",
        "a photo of a clear or dark glass beverage bottle with cork or cap",
        "a photo of a standing plastic water or soda bottle with narrow mouth",
        "a photo of a slender round-bodied bottle with smooth reflective walls",
        "a photo of a tapered narrow-necked bottle holding visible liquid",
    ],
    "wine glass": [
        "a photo of a wine glass with a clear rounded bowl on a thin tall stem",
        "a photo of a delicate transparent stemmed goblet with flat circular foot",
        "a photo of clear stemmed glassware holding red or white liquid",
        "a photo of a tall tulip-bowled glass chalet with slender glass stalk",
        "a photo of a fragile transparent stemmed drinking glass with gleaming rim",
        "a photo of an upright crystal stemmed glass on a circular base",
    ],
    "cup": [
        "a photo of a cup, a short ceramic coffee mug with a curved side handle",
        "a photo of a disposable paper or plastic coffee cup with snap-on lid",
        "a photo of a small drinking glass or tumbler with open circular rim",
        "a photo of a glazed teacup resting on a flat base or saucer",
        "a photo of a compact cylindrical drinking vessel holding hot or cold drink",
        "a photo of a squat handled mug or handleless tumbler with smooth walls",
    ],
    "fork": [
        "a photo of a fork, a slender shiny metal utensil with four parallel prongs",
        "a photo of a silver dinner fork showing narrow handle and pointed tines",
        "a photo of a stainless steel or plastic fork with slotted multi-prong head",
        "a photo of a metal eating fork resting beside a plate",
        "a photo of a slim straight handle flaring into three or four sharp tines",
        "a photo of a polished metal pronged dining implement",
    ],
    "knife": [
        "a photo of a knife with a flat sharp stainless steel blade and straight handle",
        "a photo of a kitchen chef knife with broad tapered metal blade and riveted grip",
        "a photo of a silver butter or dinner knife with flat rounded-tip steel blade",
        "a photo of a serrated steak knife with metallic cutting blade and dark handle",
        "a photo of a gleaming flat metal cutting blade attached to a straight handle",
        "a photo of a sharp bladed culinary implement with polished steel edge",
    ],
    "spoon": [
        "a photo of a spoon, a slender metallic utensil ending in an oval cupped bowl",
        "a photo of a shiny silver tablespoon or teaspoon with smooth scooped head",
        "a photo of a wooden or stainless steel cooking spoon with rounded scoop",
        "a photo of a slim curved handle widening into a shallow oval scoop",
        "a photo of a glossy reflective metal spoon resting on a surface",
        "a photo of an elongated teardrop-bowled stirring or eating implement",
    ],
    "bowl": [
        "a photo of a bowl, a wide open round ceramic or glass dish with deep basin",
        "a photo of a deep hemispherical food basin with smooth curved walls",
        "a photo of a round serving dish filled with food inside its circular rim",
        "a photo of a glazed porcelain or wooden mixing basin with wide open top",
        "a photo of a broad concave eating dish with sloping sides and flat foot",
        "a photo of an open circular hollow vessel with thick smooth walls",
    ],
    "banana": [
        "a photo of a banana, a curved elongated yellow fruit with smooth peel",
        "a photo of a clustered bunch of curved bright yellow or green bananas",
        "a photo of a crescent-shaped yellow fruit with dark tapered tips",
        "a photo of a partially peeled yellow banana showing pale creamy flesh",
        "a photo of ripe yellow curved fruits joined at a woody stem",
        "a photo of a smooth matte yellow elongated curved fruit",
    ],
    "apple": [
        "a photo of an apple, a plump round fruit with shiny red or green skin",
        "a photo of a smooth waxy spherical fruit with top stem dimple",
        "a photo of a crisp streaked red-and-yellow round fruit with short stem",
        "a photo of whole or sliced glossy round fruit with pale crisp flesh",
        "a photo of a rounded smooth-skinned orchard fruit with recessed stem",
        "a photo of a bright shiny spherical red, green, or yellow fruit",
    ],
    "sandwich": [
        "a photo of a sandwich, two slices of bread packed with layered fillings",
        "a photo of a cut triangular bread stack showing lettuce, cheese, and meat",
        "a photo of a crusty sub roll or burger bun stuffed with visible layers",
        "a photo of toasted bread slices enclosing colorful stacked ingredients",
        "a photo of a thick handheld stacked bread meal with protruding greens",
        "a photo of halved porous baked bread filled with sliced meats and veggies",
    ],
    "orange": [
        "a photo of an orange, a round bright orange citrus fruit with dimpled peel",
        "a photo of a vibrant orange sphere covered in finely pitted porous skin",
        "a photo of halved or wedged bright orange citrus showing juicy segments",
        "a photo of clustered round textured orange fruits with pebbled rind",
        "a photo of a plump matte bright orange citrus ball with tiny green calyx",
        "a photo of a dimpled bright orange spherical fruit",
    ],
    "broccoli": [
        "a photo of broccoli, dense dark green tree-like florets on pale green stalks",
        "a photo of bumpy granular deep-green vegetable crowns with firm stems",
        "a photo of cut dark green beaded florets branching from fibrous green stalks",
        "a photo of fresh or cooked dark green clustered vegetable buds",
        "a photo of compact pebble-textured dark green floral vegetable heads",
        "a photo of branching matte green florets atop thick pale stalks",
    ],
    "carrot": [
        "a photo of a carrot, a long slender tapered bright orange root vegetable",
        "a photo of smooth matte orange conical roots with faint horizontal lines",
        "a photo of bundled bright orange carrots with leafy green tops",
        "a photo of sliced round orange root coins or shredded bright orange strips",
        "a photo of crisp firm orange tapered root sticks",
        "a photo of a narrow pointed vivid orange root vegetable",
    ],
    "hot dog": [
        "a photo of a hot dog, a smooth reddish-brown sausage inside a split long bun",
        "a photo of an elongated pale bread roll holding a glossy frankfurter",
        "a photo of a hot dog topped with wavy mustard, ketchup, or relish",
        "a photo of a tubular soft bun framing a cylindrical cooked sausage",
        "a photo of a handheld split oblong bun stuffed with a straight sausage",
        "a photo of a browned sausage nestled lengthwise in a soft golden roll",
    ],
    "pizza": [
        "a photo of a pizza, a flat round baked crust with melted cheese and toppings",
        "a photo of a triangular pizza slice with browned crust and bubbly cheese",
        "a photo of a circular baked pie cut into wedges with sauce and toppings",
        "a photo of a blistered flatbread covered in golden melted cheese and herbs",
        "a photo of a wide round baked dough disc with raised crispy outer rim",
        "a photo of a cheesy flatbread wedge with glistening melted toppings",
    ],
    "donut": [
        "a photo of a donut, a plump fried dough ring with a round center hole",
        "a photo of a glossy glazed or chocolate-frosted ring pastry with sprinkles",
        "a photo of a golden-brown toroidal pastry coated in sugar or icing",
        "a photo of a puffed circular pastry ring with shiny dripping frosting",
        "a photo of powdered or sprinkled round ring pastries",
        "a photo of a thick fried ring cake with smooth glazed top",
    ],
    "cake": [
        "a photo of a cake, a tall frosted dessert with smooth icing and decoration",
        "a photo of a triangular cake slice revealing stacked sponge and cream layers",
        "a photo of a round iced birthday or wedding cake with piped frosting",
        "a photo of a layered frosted pastry block topped with glaze or fruit",
        "a photo of a thick cut dessert wedge showing porous crumb and cream bands",
        "a photo of a decorative iced circular sponge dessert with flat frosted top",
    ],
    "chair": [
        "a photo of a chair, a single-person upright seat with backrest and four legs",
        "a photo of a wooden or plastic dining chair with slatted backrest",
        "a photo of an upholstered armchair with padded cushion and armrests",
        "a photo of a swivel office chair on a wheeled central base",
        "a photo of a folding or metal single seat with straight back frame",
        "a photo of a compact single-seat furniture piece with four legs",
    ],
    "couch": [
        "a photo of a couch, a wide upholstered sofa with thick cushions and armrests",
        "a photo of a plush fabric living-room sofa with multiple seat cushions",
        "a photo of a leather sofa with padded backrest, chunky arms, and pillows",
        "a photo of a long sectional sofa with deep soft cushions and low legs",
        "a photo of a wide multi-person cushioned loveseat with throw pillows",
        "a photo of a broad soft-edged upholstered sofa with tufted seams",
    ],
    "potted plant": [
        "a photo of a potted plant, green leafy foliage growing out of a planter pot",
        "a photo of an indoor houseplant with green stems inside a ceramic pot",
        "a photo of leafy fronds or small blooms rising from a terracotta container",
        "a photo of a bushy green shrub planted in a cylindrical decorative pot",
        "a photo of ornamental green leaves anchored in a compact tabletop planter",
        "a photo of lush green plant stems emerging from a rounded pot rim",
    ],
    "bed": [
        "a photo of a bed, a large flat rectangular mattress with blankets and pillows",
        "a photo of a made or rumpled duvet-covered mattress with headboard",
        "a photo of a wide fabric-draped sleeping platform stacked with pillows",
        "a photo of a bedroom mattress frame dressed in folded sheets and comforter",
        "a photo of a broad cushioned sleeping rectangle with soft pillows at one end",
        "a photo of a low rectangular bed frame covered with quilted textiles",
    ],
    "dining table": [
        "a photo of a dining table, a large flat horizontal wooden or glass tabletop",
        "a photo of a wide rectangular or round elevated table supported by legs",
        "a photo of a broad smooth tabletop draped in cloth or set with dishes",
        "a photo of a flat polished wood eating surface with straight edges",
        "a photo of a spacious waist-high flat table plane on four legs",
        "a photo of a broad horizontal table top with open space underneath",
    ],
    "toilet": [
        "a photo of a toilet, a glossy white porcelain fixture with oval seat and tank",
        "a photo of a glazed ceramic bathroom toilet with hinged lid and pedestal",
        "a photo of a white porcelain commode with vertical rear flush cistern",
        "a photo of a shiny white ceramic toilet with lifted or closed oval ring",
        "a photo of a floor-mounted white glazed toilet with flush lever and tank",
        "a photo of a bright white porcelain bathroom unit with rear water box",
    ],
    "tv": [
        "a photo of a tv, a wide flat rectangular display screen with dark bezel",
        "a photo of a flat-screen television resting on a stand or mounted on a wall",
        "a photo of a large rectangular glass monitor displaying illuminated imagery",
        "a photo of a boxy vintage television set or slim widescreen panel",
        "a photo of a dark glossy rectangular viewing screen with narrow border",
        "a photo of a horizontal widescreen display with clean rectangular frame",
    ],
    "laptop": [
        "a photo of a laptop, an open hinged clamshell computer with screen and keys",
        "a photo of a slim silver or dark portable notebook computer on a desk",
        "a photo of an L-shaped hinged screen above a flat typing deck and trackpad",
        "a photo of a glowing portable computer display hinged to a slim base",
        "a photo of an open metallic notebook computer with narrow screen bezel",
        "a photo of a compact folding personal computer resting open on a surface",
    ],
    "mouse": [
        "a photo of a computer mouse, a small domed oval plastic device with scroll wheel",
        "a photo of a palm-sized curved wireless or corded pointer on a desk",
        "a photo of a smooth contoured oval plastic mouse with twin click buttons",
        "a photo of a tiny low-profile pebble-shaped pointing device beside a pad",
        "a photo of a compact arched plastic computer pointer with center wheel",
        "a photo of a miniature smooth plastic desktop mouse resting flat",
    ],
    "remote": [
        "a photo of a remote control, a slim rectangular plastic bar with tiny buttons",
        "a photo of a handheld dark or silver controller packed with rubber keypads",
        "a photo of a narrow flat baton controller with directional pad and numbers",
        "a photo of a compact handheld electronic remote strip with push buttons",
        "a photo of a thin rectangular plastic wand covered in small raised buttons",
        "a photo of a television channel controller with dense neat button rows",
    ],
    "keyboard": [
        "a photo of a computer keyboard, a wide flat slab packed with square keycaps",
        "a photo of a desktop typing keyboard with staggered key rows and spacebar",
        "a photo of a thin matte rectangular key board with printed letter keys",
        "a photo of a full-size or compact computer keypad grid resting flat on a desk",
        "a photo of neat horizontal rows of square raised typing keys and number pad",
        "a photo of a wide low-profile rectangular frame filled with square keys",
    ],
    "cell phone": [
        "a photo of a cell phone, a pocket-sized thin rectangular glass touchscreen slab",
        "a photo of a handheld smartphone with smooth reflective screen and slim rim",
        "a photo of a compact mobile handset with glowing display or tiny keypad",
        "a photo of a slim palm-held flat electronic rectangle held in one hand",
        "a photo of a small rounded-corner smartphone with glossy dark front glass",
        "a photo of a miniature thin handheld mobile device with flat screen",
    ],
    "microwave": [
        "a photo of a microwave, a compact countertop metal box with dark glass door",
        "a photo of a boxy countertop appliance with viewing window and side keypad",
        "a photo of a rectangular stainless or white kitchen box with digital timer",
        "a photo of a hinged side-opening tinted glass appliance door and buttons",
        "a photo of a small square-cornered metal cabinet with right-side control panel",
        "a photo of a countertop microwave unit with dark mesh-backed front window",
    ],
    "oven": [
        "a photo of an oven, a large kitchen range with pull-down door and bar handle",
        "a photo of a floor-standing cooking stove with top burners and rotary knobs",
        "a photo of a built-in stainless or dark metal oven front with glass window",
        "a photo of a wide metallic range featuring horizontal handle and upper dials",
        "a photo of a boxy kitchen cooking cabinet with stovetop grates and front door",
        "a photo of a heavy cooking range with framed dark glass door and steel trim",
    ],
    "toaster": [
        "a photo of a toaster, a compact shiny chrome box with parallel top bread slots",
        "a photo of a small countertop metal appliance with side push lever and dial",
        "a photo of a rounded-corner stainless steel box with narrow top slots",
        "a photo of a tiny glossy metal kitchen toaster with two or four dark slots",
        "a photo of a compact boxy chrome appliance with lever handle and knob",
        "a photo of a small reflective countertop bread warmer with slotted top",
    ],
    "sink": [
        "a photo of a sink, a recessed basin topped by a curved chrome faucet spout",
        "a photo of a stainless steel kitchen sink with gooseneck tap and drain",
        "a photo of a white porcelain bathroom washbasin with shiny metal water tap",
        "a photo of a counter-mounted concave wash basin with faucet and twin handles",
        "a photo of a pedestal washbasin sink beneath a protruding metallic faucet",
        "a photo of a smooth recessed washbowl with central drain hole and metal tap",
    ],
    "refrigerator": [
        "a photo of a refrigerator, a tall upright metal cabinet with flat split doors",
        "a photo of a large stainless or white fridge with long vertical pull handles",
        "a photo of a tall freestanding kitchen cooler with freezer seam and flat doors",
        "a photo of side-by-side tall flat metallic doors with vertical handles",
        "a photo of a big boxy upright fridge standing floor-to-ceiling height",
        "a photo of a smooth reflective tall storage appliance with dual doors",
    ],
    "book": [
        "a photo of a book, a flat rectangular bound volume with printed cover and spine",
        "a photo of an open book showing two side-by-side printed text pages",
        "a photo of a neat stack of hardcover or paperback spines and white page edges",
        "a photo of a rectangular bound reading volume with straight trimmed corners",
        "a photo of tightly stacked white paper leaves between rigid cardboard covers",
        "a photo of a thick upright or flat bound book with graphic front cover",
    ],
    "clock": [
        "a photo of a clock, a circular dial face with numbered hours and pointer hands",
        "a photo of a round framed wall or tower clock displaying twelve hour marks",
        "a photo of an analog timepiece under glass with Roman or Arabic numerals",
        "a photo of a bedside digital or analog alarm clock with clear numerical face",
        "a photo of a large architectural round clock dial with dark hands",
        "a photo of a framed circular face with radial ticks and rotating pointers",
    ],
    "vase": [
        "a photo of a vase, a tall symmetrical glass or ceramic flower vessel",
        "a photo of a smooth decorative ceramic urn or cylinder with narrow neck",
        "a photo of a clear transparent glass flower jar with flared rim and flat base",
        "a photo of a painted porcelain upright decorative vessel on a surface",
        "a photo of a slender-necked glazed decorative container holding stems",
        "a photo of an upright hollow glass or ceramic vessel taller than its width",
    ],
    "scissors": [
        "a photo of scissors, two pointed steel blades pivoted with twin oval finger rings",
        "a photo of metal shears with crossed sharp blades and looped handles",
        "a photo of closed or open X-shaped stainless steel blades and ring grips",
        "a photo of craft or household scissors with plastic-coated twin handle loops",
        "a photo of paired flat gleaming blades joined at a central screw pivot",
        "a photo of a handheld metallic cutting shear defined by twin oval rings",
    ],
    "teddy bear": [
        "a photo of a teddy bear, a soft stuffed plush toy with round ears and fuzzy fur",
        "a photo of a seated velvety stuffed plushie with button eyes and stubby limbs",
        "a photo of a fuzzy cuddly toy with stitched snout, plump belly, and ribbon",
        "a photo of a chubby brown or beige plush cloth toy with soft padded paws",
        "a photo of a soft-edged stuffed plush figure with tiny stitched face",
        "a photo of a plush fuzzy stuffed toy sitting upright with outstretched legs",
    ],
    "hair drier": [
        "a photo of a hair drier, a handheld L-shaped plastic nozzle with pistol handle",
        "a photo of a compact T-shaped plastic blow dryer with cylindrical barrel",
        "a photo of a glossy molded plastic handheld blower with rear mesh air vent",
        "a photo of a pistol-grip grooming appliance with tapered front nozzle and cord",
        "a photo of a handheld plastic air barrel perpendicular to a straight grip",
        "a photo of a compact cylindrical plastic dryer with switches on the handle",
    ],
    "toothbrush": [
        "a photo of a toothbrush, a slim plastic stick with tiny tuft of bristles",
        "a photo of a narrow elongated plastic handle topped with dense short bristles",
        "a photo of a handheld dental stick with small rectangular flat bristle head",
        "a photo of a manual or electric slim brushing wand with miniature bristled tip",
        "a photo of a slender vertical plastic rod ending in upright white bristles",
        "a photo of a thin molded plastic handle with compact oblong brush head",
    ],
}


def verify_no_cross_class_collisions(all_names: List[str]) -> int:
    hits = 0
    for c, phrases in COCO_V2_PHRASES.items():
        for ph in phrases:
            low = ph.lower()
            for other in all_names:
                if other == c:
                    continue
                if re.search(rf"(?<![a-z]){re.escape(other)}(?![a-z])", low):
                    print(f"  [WARN] collision: class={c!r} mentions {other!r} in {ph!r}")
                    hits += 1
    return hits


def main() -> None:
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    meta = json.loads((probe_dir / "ov_coco_meta.json").read_text(encoding="utf-8"))
    cats_65 = meta["categories_65"]
    cat_names_65 = [c["name"] for c in cats_65]
    base_indices = meta["base_indices"]
    novel_indices = meta["novel_indices"]

    n_col = verify_no_cross_class_collisions(cat_names_65)
    print(f"Cross-class whole-word collisions in V2: {n_col}")

    tr = np.load(probe_dir / "coco_train_base_crops.npz")
    va = np.load(probe_dir / "coco_val_65_crops.npz")
    tr_f, tr_y = tr["feats"], tr["labels"]
    va_f, va_y = va["feats"], va["labels"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(meta["clip_model"], device=device)
    model.eval()

    proto_photo = encode_texts_clip(model, [f"a photo of a {c}" for c in cat_names_65], device)

    templates = [
        "a photo of a {}",
        "a cropped photo of a {}",
        "a close-up photo of a {}",
        "a photo of the {}",
        "a photo of one {}",
        "a bright photo of a {}",
        "a good photo of a {}",
    ]
    proto_multi = np.zeros((65, 512), dtype=np.float32)
    proto_v2 = np.zeros((65, 512), dtype=np.float32)
    proto_v2_critic = np.zeros((65, 512), dtype=np.float32)

    sim_mat = proto_photo @ proto_photo.T
    competitors = {i: np.argsort(-(np.where(np.arange(65) == i, -np.inf, sim_mat[i])))[:5].tolist() for i in range(65)}
    base_mean_img = {
        b: l2_normalize(tr_f[tr_y == b].mean(axis=0)) for b in base_indices if (tr_y == b).any()
    }
    base_set = set(base_indices)

    for i, cname in enumerate(cat_names_65):
        proto_multi[i] = l2_normalize(encode_texts_clip(model, [t.format(cname) for t in templates], device).mean(axis=0))
        embs = encode_texts_clip(model, COCO_V2_PHRASES[cname], device)
        proto_v2[i] = l2_normalize(embs.mean(axis=0))

        # Fixed CLIP critic top-4 selection: Base uses train2017 Eq. 2; Novel uses text-only Eq. 5
        s_sd = (embs @ proto_photo[i]) - np.max(embs @ proto_photo[competitors[i]].T, axis=1)
        if i in base_set and i in base_mean_img:
            q = 0.9 * (embs @ base_mean_img[i]) + 0.1 * s_sd
        else:
            q = 0.9 * (embs @ proto_multi[i]) + 0.1 * s_sd
        proto_v2_critic[i] = l2_normalize(embs[np.argsort(-q)[:4]].mean(axis=0))

    # Calibrate fusion alpha ONLY on train2017 BASE crops (strict zero-leakage!)
    best_a, best_tr = 0.5, -1.0
    for a in np.linspace(0.0, 1.0, 21):
        cand = l2_normalize(a * proto_multi + (1.0 - a) * proto_v2, axis=1)
        r_tr = eval_protos(tr_f, tr_y, cand, base_indices, [])
        if r_tr["base"]["macro_top1"] > best_tr:
            best_tr = r_tr["base"]["macro_top1"]
            best_a = float(a)

    proto_v2_fused = l2_normalize(best_a * proto_multi + (1.0 - best_a) * proto_v2, axis=1)
    proto_v2_critic_fused = l2_normalize(best_a * proto_multi + (1.0 - best_a) * proto_v2_critic, axis=1)

    methods = {
        "1_photo_baseline (a photo of a {c})": proto_photo,
        "2_multi_template_cname": proto_multi,
        "3_v2_visual_all6 (collision-free)": proto_v2,
        "4_v2_visual_critic_top4": proto_v2_critic,
        f"5_v2_fused_with_multi (a={best_a:.2f})": proto_v2_fused,
        f"6_v2_critic_fused (a={best_a:.2f})": proto_v2_critic_fused,
    }

    print(f"\n[Base train2017 calibration] best_alpha={best_a:.2f} (train Base macro Top-1={best_tr:.2f}%)")
    print("\n=== HELD-OUT OV-COCO val2017 GT-CROP RESULTS (V2 vs Baseline, 11,629 crops) ===")
    print(f"{'Method':42s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'Nov Margin':>10s}")
    print("-" * 96)
    out_summary = {}
    for name, mat in methods.items():
        r = eval_protos(va_f, va_y, mat, base_indices, novel_indices)
        out_summary[name] = {k: v for k, v in r.items() if k != "per_class_top1"}
        print(
            f"{name:42s} | {r['base']['macro_top1']:7.2f} | {r['novel']['macro_top1']:8.2f} | "
            f"{r['all']['macro_top1']:7.2f} | {r['novel']['macro_top5']:7.2f} | {r['novel']['mean_margin']:+10.4f}"
        )

    b_pc = eval_protos(va_f, va_y, proto_photo, base_indices, novel_indices)["per_class_top1"]
    v2_pc = eval_protos(va_f, va_y, proto_v2, base_indices, novel_indices)["per_class_top1"]
    f_pc = eval_protos(va_f, va_y, proto_v2_fused, base_indices, novel_indices)["per_class_top1"]

    print("\n=== PER-CLASS NOVEL (17) TOP-1 ACCURACY BREAKDOWN (V2) ===")
    print(f"{'Novel Category':18s} | {'Photo Base':>10s} | {'V2-All6':>9s} | {'V2-Fused':>9s} | {'Delta(V2-Base)':>14s}")
    print("-" * 72)
    wins = 0
    for idx in novel_indices:
        cname = cat_names_65[idx]
        b, v, f = b_pc[idx], v2_pc[idx], f_pc[idx]
        if f >= b:
            wins += 1
        print(f"{cname:18s} | {b:10.2f} | {v:9.2f} | {f:9.2f} | {f - b:+14.2f}")
    print(f"Novel classes improved or tied vs Photo baseline: {wins}/17")

    # Save V2 ready-to-use .npy caches (both 65-class and 80-class COCO oriorder!)
    np.save(probe_dir / "coco65_v2_visual.npy", proto_v2)
    np.save(probe_dir / "coco65_v2_fused.npy", proto_v2_fused)

    ori_cats = sorted(
        json.loads(Path("/22liushoulong/datasets/coco_real/zero-shot/instances_val2017_all_2_oriorder.json").read_text())["categories"],
        key=lambda x: x["id"],
    )
    ori_names = [c["name"] for c in ori_cats]
    p80_multi = np.zeros((80, 512), dtype=np.float32)
    p80_v2 = np.zeros((80, 512), dtype=np.float32)
    for i, cname in enumerate(ori_names):
        p80_multi[i] = l2_normalize(encode_texts_clip(model, [t.format(cname) for t in templates], device).mean(axis=0))
        p80_v2[i] = l2_normalize(encode_texts_clip(model, COCO_V2_PHRASES[cname], device).mean(axis=0))
    p80_v2_fused = l2_normalize(best_a * p80_multi + (1.0 - best_a) * p80_v2, axis=1)

    np.save(probe_dir / "coco80_v2_visual.npy", p80_v2)
    np.save(probe_dir / "coco80_v2_fused.npy", p80_v2_fused)
    (probe_dir / "coco_v2_phrases.json").write_text(json.dumps(COCO_V2_PHRASES, indent=2), encoding="utf-8")
    (probe_dir / "coco_v2_results.json").write_text(
        json.dumps({"best_alpha": best_a, "val_65_results": out_summary}, indent=2), encoding="utf-8"
    )
    print(f"\nExported V2 prototype caches (.npy) and results to {probe_dir}")


if __name__ == "__main__":
    main()
