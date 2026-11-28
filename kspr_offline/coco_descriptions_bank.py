"""Curated visual appearance description bank for all 80 COCO categories (covering 48 Base + 17 Novel OV-COCO).

Strictly zero-shot for novel categories: authored purely from general visual/physical knowledge
(no benchmark val2017 image inspection), emphasizing color-invariant geometry, key structural
parts, material reflectance, and intra-class visual subtype diversity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

# Each class has:
#   - "record": concise 4-slot general physical summary (for Eq. 5 S_RF scoring)
#   - "visual_cues": 6 diverse, concise, category-name-free visual descriptions (10-22 words)
COCO_VISUAL_BANK: Dict[str, Dict[str, object]] = {
    "person": {
        "record": "material: skin, hair, woven clothing; parts: head, torso, arms, hands, legs; surface: draped fabric folds; silhouette: upright or seated human figure",
        "visual_cues": [
            "an upright human figure with head, shoulders, arms, and clothed torso",
            "a seated human silhouette wearing fabric garments with visible face and hands",
            "a human head and upper torso with hair, facial features, and collared or casual clothing",
            "a full-body standing human form with two legs, swinging arms, and footwear",
            "a partial human figure seen from behind or side showing hair, shoulders, and draped cloth",
            "a person in motion with bent limbs, athletic or everyday garments, and visible skin",
        ],
    },
    "bicycle": {
        "record": "material: tubular metal frame, rubber tires; parts: two spoked wheels, handlebars, saddle, pedals, chain; surface: painted metal tubes; silhouette: open diamond frame on two thin wheels",
        "visual_cues": [
            "two thin spoked rubber wheels linked by an open triangular tubular metal frame",
            "a two-wheeled cycle with curved handlebars, narrow saddle seat, and foot pedals",
            "slender metal tubing forming a diamond frame with exposed chain, gears, and spoke wheels",
            "a parked two-wheeled frame with wire spokes, hand brakes, and slim dark rubber tires",
            "a side-profile light tubular metal cycle with front fork, handlebars, and two equal wheels",
            "an open metal frame with two spoked wheels, crankset pedals, and a rear rack or fender",
        ],
    },
    "car": {
        "record": "material: painted sheet metal, glass, rubber; parts: four wheels, windshield, hood, doors, headlights, taillights; surface: glossy painted body panels; silhouette: low four-wheeled enclosed passenger vehicle",
        "visual_cues": [
            "a low four-wheeled enclosed metal vehicle with sloped windshield, front hood, and side windows",
            "glossy painted body panels with two headlights, front grille, bumper, and dark rubber tires",
            "a compact sedan or hatchback silhouette with four doors, side mirrors, and tinted glass windows",
            "the rear end of a four-wheeled passenger vehicle showing red taillights, trunk lid, and license plate",
            "a streamlined metallic passenger vehicle with wheel arches, windshield glass, and curved roof",
            "a parked four-wheeled road vehicle with reflective body panels, front bumper, and alloy wheels",
        ],
    },
    "motorcycle": {
        "record": "material: metal engine block, painted fairing, rubber, leather; parts: two thick wheels, handlebars, exposed engine, exhaust pipe, padded seat; surface: chrome and glossy panels; silhouette: compact heavy two-wheeled motorized vehicle",
        "visual_cues": [
            "a heavy two-wheeled motorized vehicle with thick rubber tires, handlebars, and exposed metal engine",
            "a dark padded saddle over a metallic engine block, chrome exhaust pipe, and two wide wheels",
            "a sleek painted front fairing with round headlight, front fork shocks, and wide handlebars",
            "a parked two-wheeled motor vehicle with sturdy alloy rims, muffler pipe, and fuel tank",
            "a compact motorized two-wheeler with rear fender, license plate, twin mirrors, and thick tires",
            "a sporty or cruiser two-wheeled frame with visible mechanical cylinders, chain, and bulky wheels",
        ],
    },
    "airplane": {
        "record": "material: painted aluminum alloy fuselage, glass cockpit; parts: cylindrical fuselage, two swept wings, tail fin, jet engines, landing gear; surface: smooth matte or glossy metal skin with windows; silhouette: elongated winged aircraft body",
        "visual_cues": [
            "a long cylindrical metal fuselage with two wide swept wings and a tall vertical tail fin",
            "a winged aircraft body with underslung round jet engine nacelles and a row of tiny cabin windows",
            "a pointed nose cone with dark cockpit windows, wide rigid wings, and rear horizontal stabilizers",
            "a sleek metallic aircraft silhouette with broad flat wings, vertical rudder tail, and wheeled landing gear",
            "a propeller or jet aircraft with slender tubular body, twin wings, and tail assembly",
            "a large commercial fuselage with smooth painted metal skin, wingtips, and mounted turbofan engines",
        ],
    },
    "bus": {
        "record": "material: painted metal body, large glass panes, rubber tires; parts: long boxy chassis, row of rectangular passenger windows, large flat windshield, heavy wheels, folding doors; surface: painted transit livery; silhouette: tall elongated rectangular transit vehicle",
        "visual_cues": [
            "a tall elongated boxy passenger vehicle with a continuous row of large rectangular side windows",
            "a flat vertical front windshield with large side mirrors, destination display sign, and heavy bumper",
            "a long rectangular transit body on heavy rubber tires with wide entry doors along one side",
            "a double-decker or single-deck tall boxy road vehicle with rows of framed glass windows",
            "a large flat-sided painted metal coach with wheel wells, rooftop vents, and long window strip",
            "a bulky square-cornered passenger coach with tall glass front, headlights, and long flat roof",
        ],
    },
    "train": {
        "record": "material: heavy steel body, glass windows; parts: linked rail cars, steel wheels on metal tracks, blunt or aerodynamic nose, rectangular windows; surface: painted industrial metal panels; silhouette: very long segmented rail vehicle",
        "visual_cues": [
            "a long heavy metal rail engine or linked passenger cars resting on parallel steel tracks",
            "a blunt or streamlined steel locomotive front with headlights, windshield, and heavy undercarriage",
            "multiple connected rectangular metal rail carriages with uniform rows of side windows",
            "a rugged industrial steel rail vehicle with couplings, bogie wheels, and overhead pantograph or tracks",
            "a sleek aerodynamic rail nose with curved glass cab and continuous metallic body panels",
            "long boxy metal passenger cars lined up in sequence along metal rails",
        ],
    },
    "truck": {
        "record": "material: heavy painted steel, rubber tires; parts: tall boxy cab, open cargo bed or large rectangular box trailer, high grille, large wheels; surface: rugged painted metal; silhouette: tall utility cargo vehicle",
        "visual_cues": [
            "a heavy cargo vehicle with a tall boxy front cab and a large rectangular enclosed trailer or container",
            "a pickup utility vehicle with a raised front cabin, open rear cargo bed, and large rugged tires",
            "a tall flat-nosed metal truck front with wide radiator grille, high bumper, and large side mirrors",
            "a bulky multi-wheel commercial transport vehicle with tall square cargo box and metal chassis",
            "a heavy-duty utility vehicle with elevated cab, mud flaps, exhaust stacks, and deep treaded tires",
            "a long freight carrier featuring a tractor cab linked to a tall flat-sided cargo body",
        ],
    },
    "boat": {
        "record": "material: fiberglass, painted wood, metal; parts: pointed curved hull, open deck or cabin, mast or outboard motor; surface: smooth glossy waterproof hull; silhouette: tapered floating watercraft",
        "visual_cues": [
            "a tapered curved fiberglass or wooden hull floating on water with an open seating deck",
            "a narrow pointed watercraft with raised bow, deck railings, and small enclosed cabin or windshield",
            "a sailing hull with a tall vertical mast, rigging lines, and triangular fabric sails",
            "a small open motorized craft with smooth curved sides, bench seats, and stern outboard motor",
            "a floating vessel with sloped bow, flat waterline hull, and deck cabin structure",
            "a compact rowboat or motorboat silhouette resting on water or moored along a dock",
        ],
    },
    "traffic light": {
        "record": "material: dark metal or plastic housing, glass lenses; parts: vertical or horizontal rectangular box, three circular glowing lenses with visors; surface: matte dark casing; silhouette: compact rectangular pole-mounted signal box",
        "visual_cues": [
            "a vertical dark rectangular housing holding three stacked circular signal lenses under curved hoods",
            "a suspended metal signal box with glowing red, yellow, or green circular lights",
            "a pole-mounted dark traffic signal casing with hooded round glass lenses",
            "a horizontal row of three round shielded signal lamps inside a compact rectangular box",
            "a dark weathered rectangular signal fixture mounted overhead with illuminated colored circles",
            "a compact boxy street signal unit featuring circular recessed light lenses and sun visors",
        ],
    },
    "fire hydrant": {
        "record": "material: heavy cast iron; parts: short cylindrical pillar, domed bolted cap, side hose nozzles with hex nuts; surface: thick glossy painted iron; silhouette: stout stubby street-side metal post",
        "visual_cues": [
            "a short stout cast-iron cylindrical post with a domed top nut and protruding side nozzle caps",
            "a thick painted metal street pillar featuring chained round side outlets and bolted flange rings",
            "a chunky vertical iron column with a rounded top bonnet and two symmetrical side spouts",
            "a weathered painted cast-iron hydrant body with hexagonal valve caps and heavy base",
            "a stubby metal sidewalk fixture with central cylinder, side pipe caps, and dome crown",
            "a painted heavy iron fire plug with protruding threaded outlets and ridged top cap",
        ],
    },
    "stop sign": {
        "record": "material: reflective coated sheet metal; parts: flat octagonal plate, white border, bold white block letters on red face, metal post; surface: flat matte reflective metal; silhouette: eight-sided flat sign",
        "visual_cues": [
            "a flat red octagonal metal sign with a thin white border and bold white capital letters",
            "an eight-sided red reflective street sign mounted atop a thin vertical metal pole",
            "a bright red octagonal plate displaying four centered white block letters in the middle",
            "a sharp-edged flat red octagon sign with white trim standing at a roadside corner",
            "a weathered red eight-sided traffic sign with crisp white lettering and white outline",
            "a mounted octagonal red metal plate with high-contrast white text across its center",
        ],
    },
    "parking meter": {
        "record": "material: cast metal, small glass window; parts: rounded rectangular head on slender metal post, coin slot, small display window; surface: matte metallic grey housing; silhouette: lollipop-shaped street post",
        "visual_cues": [
            "a rounded metallic meter head with a small glass dial window mounted atop a narrow vertical pole",
            "a grey cast-metal street post topped with a domed housing, coin slot, and small indicator gauge",
            "a tall slim curbside pole supporting a compact rectangular metal payment head with buttons or screen",
            "a single or twin rounded metal meter casing mounted on a sturdy steel street pipe",
            "a rugged grey metal sidewalk meter head with tiny rectangular display and metallic finish",
            "a narrow vertical post ending in a chunky rounded metal cap with coin slots",
        ],
    },
    "bench": {
        "record": "material: wooden slats, cast iron or metal frame; parts: long horizontal seat, slatted backrest, armrests, side legs; surface: weathered wood grain and painted metal; silhouette: elongated low multi-person seat",
        "visual_cues": [
            "a long horizontal seat made of parallel wooden slats supported by curved dark metal legs",
            "an outdoor slatted wood and iron multi-person seat with a wide backrest and side armrests",
            "a backless long flat plank seat resting on sturdy stone, concrete, or metal leg supports",
            "an elongated wooden or metal park seat with evenly spaced horizontal planks and iron frame",
            "a sturdy wide bench with parallel wooden boards, dark metal side frames, and open legs",
            "a long public seating structure with slatted seat and back supported on four corner legs",
        ],
    },
    "bird": {
        "record": "material: layered feathers, keratin beak and claws; parts: pointed beak, rounded head, feathered wings, tail feathers, two thin legs; surface: soft overlapping plumage; silhouette: compact winged avian body",
        "visual_cues": [
            "a feathered avian body with a pointed beak, small dark eye, folded wings, and slender legs",
            "a winged creature in flight with outstretched feathered wings, tapered tail, and narrow beak",
            "a compact perched animal covered in overlapping plumage with thin clawed toes and pointed bill",
            "a waterfowl or shorebird with curved neck, smooth feathered body, and flat or pointed bill",
            "a small plump feathered body with layered wing feathers, tail tip, and delicate perched feet",
            "a feathered bird profile showing beak, rounded crown, textured wing coverts, and tail feathers",
        ],
    },
    "cat": {
        "record": "material: soft fine fur; parts: triangular pointed ears, short muzzle with long whiskers, slit eyes, agile four-legged body, long flexible tail; surface: smooth or fluffy patterned coat; silhouette: compact crouched or seated feline",
        "visual_cues": [
            "a small furry four-legged animal with triangular upright pointed ears, short nose, and long whiskers",
            "a sleek or fluffy feline body curled up or sitting with tucked paws and a long curved tail",
            "a rounded furry head with alert pointed triangular ears, bright almond eyes, and delicate snout",
            "a compact four-legged furry pet with striped, spotted, or solid soft coat and slender tail",
            "a crouched small mammal with sharp triangular ears, soft fur coat, and tucked front paws",
            "a domestic feline silhouette with upright pointed ears, slender supple body, and long tail",
        ],
    },
    "dog": {
        "record": "material: short, wiry, or fluffy fur; parts: elongated snout with dark wet nose, floppy or upright ears, four sturdy legs, wagging tail; surface: textured fur coat; silhouette: medium-to-large four-legged canine",
        "visual_cues": [
            "a four-legged furry mammal with a distinct protruding muzzle, dark nose pad, and floppy or alert ears",
            "a furry canine sitting or standing on four paws with an elongated snout and curving tail",
            "a dog head showing wet dark nose, expressive eyes, open mouth or tongue, and hanging or pointed ears",
            "a short-haired or shaggy four-legged pet with sturdy chest, straight legs, and furry tail",
            "a compact or tall four-legged animal with textured fur coat, prominent snout, and padded paws",
            "a canine profile with broad muzzle, drooping or erect ears, muscular body, and wagging tail",
        ],
    },
    "horse": {
        "record": "material: short sleek coat, long coarse mane and tail hair; parts: long arched neck, elongated face, four tall slender legs with hooves, flowing tail; surface: smooth glossy short hair; silhouette: tall muscular four-legged equine",
        "visual_cues": [
            "a tall muscular four-legged animal with a long arched neck, elongated head, and flowing mane",
            "a large sleek-coated quadruped standing on four slender straight legs ending in hard hooves",
            "a long equine head with small pointed ears, broad nostrils, and hair mane along the neck",
            "a tall strong-bodied animal with smooth short coat, long hanging tail, and slender lower legs",
            "a large grazing or running four-legged mammal with muscular hindquarters and long flowing tail",
            "a tall saddled or bareback quadruped with long neck, hooves, and coarse mane hair",
        ],
    },
    "sheep": {
        "record": "material: thick curly woolly fleece; parts: plump rounded woolly torso, narrow smooth face, side-pointing ears, four thin short legs; surface: dense lumpy off-white or dark fleece; silhouette: bulky oval woolly quadruped",
        "visual_cues": [
            "a plump oval animal covered in thick curly woolly fleece with four short slender legs",
            "a fluffy dense fleece-covered body with a narrow hairless face and small horizontal ears",
            "a stout rounded woolly mammal grazing on four thin dark legs with lumpy textured wool",
            "a stocky cream or dark-faced quadruped wrapped in thick matted curly wool",
            "a bulky soft-edged fleece body with small narrow head, side ears, and short stubby tail",
            "a woolly grazing quadruped with dense puffy fleece coat and slim darker legs",
        ],
    },
    "cow": {
        "record": "material: short coarse hide; parts: heavy boxy barrel torso, broad flat muzzle, side ears or short horns, four sturdy hooved legs, long tufted tail; surface: smooth solid or patched hide; silhouette: large heavy-set bovine",
        "visual_cues": [
            "a large heavy-bodied four-legged mammal with a broad blocky torso, wide snout, and sturdy hooved legs",
            "a bulky bovine with smooth short hide, often solid or patched, side-set ears, and long thin tail",
            "a heavy grazing quadruped with a wide flat muzzle, prominent shoulders, and thick bony frame",
            "a large short-haired farm mammal with broad head, horizontal ears, optional curved horns, and udder",
            "a stocky rectangular-bodied quadruped standing on four hooved legs with a dangling tufted tail",
            "a heavy-set smooth-coated bovine head and torso with wide blunt nose and large ears",
        ],
    },
    "elephant": {
        "record": "material: thick grey-brown deeply wrinkled skin; parts: long flexible trunk, huge flat flapping ears, massive barrel body, four thick pillar-like legs, ivory tusks; surface: rough creased leathery hide; silhouette: colossal heavy quadruped with trunk",
        "visual_cues": [
            "a massive grey-brown quadruped with deeply wrinkled thick skin, huge flat ears, and a long dangling trunk",
            "a colossal heavy-bodied mammal standing on four thick pillar-like legs with a curved flexible trunk",
            "a large wrinkled grey head featuring broad fan-shaped ears, long muscular trunk, and curved pale tusks",
            "a giant leathery-skinned animal with rounded domed back, massive columnar legs, and thin tail",
            "a bulky grey mammal with rough creased hide, long curled trunk, and wide flapping ears",
            "an enormous thick-skinned quadruped with heavy trunk, broad ears, and stout cylindrical feet",
        ],
    },
    "bear": {
        "record": "material: thick shaggy fur; parts: heavy muscular body, broad head with small rounded ears, blunt snout, four thick clawed paws; surface: dense coarse dark, brown, or white fur; silhouette: stocky heavy-limbed quadruped",
        "visual_cues": [
            "a large stocky mammal covered in thick shaggy fur with small rounded ears and a blunt snout",
            "a heavy-bodied furry quadruped with broad humped shoulders, stout legs, and wide clawed paws",
            "a dense furry animal head with small round ears, dark nose, and thick coarse coat",
            "a bulky dark brown, black, or white shaggy quadruped walking heavily on four thick limbs",
            "a massive furry silhouette with rounded back, short invisible tail, and heavy furred legs",
            "a stout shaggy-coated mammal with broad muzzle, tiny round ears, and thick furry limbs",
        ],
    },
    "zebra": {
        "record": "material: short smooth coat; parts: equine body, upright stiff mane, four hooved legs, tufted tail; surface: bold high-contrast black and white stripes; silhouette: striped horse-like quadruped",
        "visual_cues": [
            "a horse-like four-legged mammal covered in bold alternating black and white vertical stripes",
            "a sleek quadruped with high-contrast black-and-white striped hide, short upright mane, and hooves",
            "an equine head and neck patterned with sharp dark and white stripes and rounded ears",
            "a grazing four-legged animal with striking black-and-white linear stripes over torso and legs",
            "a muscular hooved quadruped with crisp monochrome striped coat and dark muzzle",
            "a striped equine body standing on four slender striped legs with a dark-tipped tail",
        ],
    },
    "giraffe": {
        "record": "material: short spotted coat; parts: extraordinarily long slender neck, small horned head, sloped back, four very tall thin legs; surface: tan-brown polygonal patches over pale cream hide; silhouette: towering long-necked quadruped",
        "visual_cues": [
            "a towering quadruped with an extraordinarily long slender neck, tall thin legs, and brown polygonal spots",
            "a tan-and-cream patched animal with a tiny head, two short ossicone horns, and steeply sloped back",
            "an elongated neck covered in reticulated brown blotches rising above tall spindly legs",
            "a tall slender browsing mammal with dark brown patchwork markings on pale beige fur",
            "a distinctive long-necked silhouette with small ears, bony head knobs, and very long straight legs",
            "a spotted long-legged quadruped with a thin tufted tail and towering upright neck",
        ],
    },
    "backpack": {
        "record": "material: durable nylon, canvas, or leather fabric; parts: rounded rectangular pouch body, zippered compartments, two padded shoulder straps, top loop handle; surface: stitched matte textile with zippers; silhouette: compact soft-sided twin-strap bag",
        "visual_cues": [
            "a soft-sided fabric bag with a rounded rectangular body, zippered pockets, and two shoulder straps",
            "a stitched canvas or nylon pack with front zip compartment, curved top handle, and buckled straps",
            "a bulky wearable cloth rucksack resting upright or worn on a back with twin padded straps",
            "a compact dome-topped fabric bag featuring exposed zipper seams, side mesh pockets, and webbing straps",
            "a structured or slouchy textile pack with adjustable straps, buckles, and front utility pocket",
            "a rounded rectangular carry pack made of matte woven fabric with zippers and dual straps",
        ],
    },
    "umbrella": {
        "record": "material: taut waterproof fabric canopy, thin metal ribs, wood or plastic handle; parts: domed octagonal fabric canopy, radiating wire ribs, central shaft, curved or straight handle; surface: smooth stretched fabric panels; silhouette: wide dome or folded slender cone",
        "visual_cues": [
            "a wide domed octagonal fabric canopy stretched over radiating thin metal ribs on a central rod",
            "an open curved waterproof cloth dome with pointed scalloped edges and a slender handle shaft",
            "a large round or multi-panel canopy overhead supported by thin metal spokes and a central pole",
            "a folded slender conical fabric wrap with a protruding tip and curved J-shaped handle",
            "a taut stitched canopy showing segmented triangular fabric panels radiating from a pointed center",
            "a handheld open dome of smooth fabric on thin ribs shading from above with a thin shaft",
        ],
    },
    "handbag": {
        "record": "material: leather, synthetic leather, or woven fabric; parts: structured or slouchy pouch body, curved top handles or long shoulder strap, clasp or zipper; surface: smooth, pebbled, or quilted leather/cloth; silhouette: compact carry bag with handles",
        "visual_cues": [
            "a compact leather or fabric carry bag with curved top handles and metallic clasp or zipper trim",
            "a structured rectangular or trapezoidal purse with twin arched handles and stitched seams",
            "a soft slouchy shoulder bag hanging from a thin strap with buckles or metal hardware",
            "a small rectangular tote or clutch made of smooth or textured leather with top opening",
            "a handheld fabric or leather pouch featuring stitched panels, strap rings, and flat base",
            "a portable carry purse with curved twin handles, front flap or zip closure, and matte or glossy leather",
        ],
    },
    "tie": {
        "record": "material: woven silk, polyester, or cotton fabric; parts: knotted top loop, long narrow tapered fabric strip ending in a pointed V-tip; surface: smooth, striped, dotted, or solid woven sheen; silhouette: long narrow vertical fabric strip on chest",
        "visual_cues": [
            "a long narrow tapered strip of smooth woven fabric knotted at the top with a pointed bottom tip",
            "a vertical silk or cloth strip hanging down from a small triangular collar knot",
            "a narrow patterned or solid fabric strip widening slightly toward a pointed triangular end",
            "a knotted cloth necktie with diagonal stripes, dots, or subtle sheen resting vertically on a shirt",
            "a slender flat textile strip with a neat triangular knot at the throat and sharp V-shaped tip",
            "a narrow vertical woven garment accessory centered down the front of a collared torso",
        ],
    },
    "suitcase": {
        "record": "material: rigid molded plastic, aluminum, or heavy canvas; parts: large boxy rectangular case, zippered perimeter, top/side carry handles, telescoping pull handle, corner caster wheels; surface: ridged hard shell or stitched fabric; silhouette: sturdy rectangular travel box",
        "visual_cues": [
            "a large rectangular rigid or fabric travel case with top carry handle, zippers, and small corner wheels",
            "a boxy hard-shell luggage case with parallel ribbed surface grooves and an extended telescoping handle",
            "a sturdy rectangular travel trunk with zippered front pockets, reinforced corners, and side grip",
            "a standing rectangular rolling case made of textured plastic or heavy nylon with top pull bar",
            "a flat-sided rectangular carry case with latches, straps, and structured boxy edges",
            "a large wheeled luggage box with smooth or ridged shell and compact handle on top",
        ],
    },
    "frisbee": {
        "record": "material: smooth molded plastic; parts: thin circular flat disc with slightly curved lipped rim; surface: glossy or matte solid plastic; silhouette: flat circular flying disc",
        "visual_cues": [
            "a thin flat circular plastic disc with a smoothly curved thickened outer rim",
            "a lightweight round molded plastic saucer held in hand or gliding flat through the air",
            "a shallow circular plastic disc with smooth flat top face and rolled lip edge",
            "a bright or solid molded circular disc seen edge-on as a thin oval or flat circle",
            "a smooth round plastic flying disc with concentric edge ridges and clean circular outline",
            "a flat round plastic disc with slightly recessed underside and glossy rim",
        ],
    },
    "skis": {
        "record": "material: laminated fiberglass, metal edges, plastic bindings; parts: pair of very long narrow flat boards with upturned front tips and center foot bindings; surface: smooth glossy printed top sheet; silhouette: twin elongated narrow planks",
        "visual_cues": [
            "a pair of very long narrow flat laminated boards with curved upturned front tips and center bindings",
            "two parallel skinny elongated planks with metallic edges and bulky mechanical boot clips in the middle",
            "long slim glossy boards strapped under boots or standing upright side by side",
            "twin narrow flat snow runners with pointed upturned tips and printed graphic surfaces",
            "elongated slender boards angled parallel with mounted center bindings and crisp straight edges",
            "two thin long gliding planks with curved tips resting flat on snow or propped vertically",
        ],
    },
    "snowboard": {
        "record": "material: laminated wood-fiberglass composite, metal edge, molded plastic bindings; parts: single wide elongated oval-ended board with twin strap bindings angled across center; surface: glossy graphic top sheet; silhouette: single wide rounded-tip plank",
        "visual_cues": [
            "a single wide flat elongated board with symmetrically rounded upturned ends and two angled strap bindings",
            "a broad glossy laminated plank with curved nose and tail and two buckled foot bindings mounted across it",
            "a wide oval-tipped flat board with graphic top surface, metallic perimeter edge, and twin center straps",
            "a single wide snow riding board seen flat or angled with high-back plastic boot bindings",
            "a sturdy broad plank with waist curve, rounded tips, and two strap-in foot cradles",
            "a single wide laminated board thicker and broader than narrow skis, featuring dual angled bindings",
        ],
    },
    "sports ball": {
        "record": "material: stitched leather, rubber, or felt; parts: round spherical ball with paneled seams or dimpled texture; surface: stitched panels, pebbled rubber, or fuzzy felt; silhouette: compact sphere",
        "visual_cues": [
            "a round spherical ball with stitched leather panels, curved seam lines, or textured rubber grip",
            "a compact circular sphere showing hexagonal patches, ribbed channels, or fuzzy felt surface",
            "a small or medium round athletic ball in flight or resting on a surface with clear seam patterns",
            "a smooth or dimpled spherical ball with contrasting panel markings and clean circular outline",
            "a round stitched or rubberized ball gripped in hand or bouncing near players",
            "a symmetric spherical object with patterned geometric panels or prominent curved stitches",
        ],
    },
    "kite": {
        "record": "material: lightweight ripstop nylon or paper, thin wooden or fiberglass spars; parts: diamond, delta, or cellular fabric sail, internal cross frame, trailing ribbon tail and string; surface: translucent taut fabric; silhouette: angular geometric shape aloft",
        "visual_cues": [
            "a lightweight angular diamond or triangular fabric sail stretched on thin sticks floating in the sky",
            "a taut translucent nylon wing with geometric panels and a long trailing ribbon tail",
            "a soaring flat or arched fabric glider tethered by a thin line against open sky",
            "a geometric diamond, delta, or box-shaped cloth frame with crisp edges and dangling streamers",
            "a colorful lightweight fabric canopy suspended aloft with internal spar lines visible",
            "an angled triangular or curved inflatable fabric foil flying high on thin tether strings",
        ],
    },
    "baseball bat": {
        "record": "material: turned solid wood or smooth painted aluminum alloy; parts: long slender cylindrical shaft tapering from thick rounded barrel to narrow taped handle with end knob; surface: smooth varnished wood or metallic finish; silhouette: tapered straight club",
        "visual_cues": [
            "a long straight tapered cylindrical club widening smoothly from a narrow gripped handle to a thick rounded barrel",
            "a smooth wooden or metallic sports stick with a flared end knob and wrapped grip handle",
            "a slender cylindrical rod thickening gradually into a rounded striking barrel with smooth finish",
            "a straight wooden grain or glossy metal tapered shaft held in hands or resting at an angle",
            "a slim round bat silhouette with narrow knobbed grip and thicker smooth cylindrical top half",
            "a smooth elongated tapered stick with uniform circular cross-section and wrapped lower handle",
        ],
    },
    "baseball glove": {
        "record": "material: thick stitched brown or dark leather; parts: wide padded curved palm, webbed pocket between thumb and fingers, laced leather edges; surface: creased matte stitched leather; silhouette: oversized cupped leather mitt",
        "visual_cues": [
            "an oversized thick stitched leather mitt with a wide cupped palm and laced webbed pocket",
            "a padded curved leather hand guard with rawhide lacing woven between heavy finger stalls",
            "a rugged creased leather glove with deep rounded pocket, thick wrist strap, and stitched seams",
            "a chunky cupped leather catcher or fielder mitt worn on one hand with woven web lattice",
            "a heavily padded matte leather glove showing thick fingers, laced edges, and curved catching pocket",
            "a wide open leather mitt with interlaced leather straps bridging the thumb and index finger",
        ],
    },
    "skateboard": {
        "record": "material: laminated maple wood deck, gritty black grip tape, metal trucks, urethane wheels; parts: flat oval-ended wooden board, curved kicktails, four small wide wheels on two metal axles; surface: matte gritty top or graphic bottom; silhouette: compact low four-wheeled board",
        "visual_cues": [
            "a short flat oval-ended wooden board with upturned kicktails and four small wheels on metal axles underneath",
            "a compact low deck topped with dark matte grip tape resting on two metal trucks and four small solid wheels",
            "the underside of a flat curved-tip wooden deck showing metal T-shaped wheel axles and four small wheels",
            "a low four-wheeled riding board with rounded nose and tail, thin laminated edges, and sturdy small wheels",
            "a narrow wooden deck with gritty dark top surface and paired small cylindrical wheels below",
            "a compact oblong board tilted or rolling on four small thick wheels mounted to metal brackets",
        ],
    },
    "surfboard": {
        "record": "material: glossy fiberglass-coated foam; parts: very long pointed teardrop or rounded-nose flat board with curved rails and rear fins; surface: smooth waxed glossy shell; silhouette: elongated tapered surfboard",
        "visual_cues": [
            "a long sleek fiberglass board with a pointed or rounded nose, smooth curved rails, and glossy finish",
            "an elongated flat tapered foam-and-fiberglass plank with wax texture on top or small tail fins underneath",
            "a tall streamlined oval-tapered board carried under an arm or gliding across water",
            "a smooth glossy elongated water board much wider and longer than a skateboard, with a central stringer line",
            "a slender pointed-tip water riding board with curved outline and polished fiberglass skin",
            "a long surfboard silhouette with tapered tail, smooth rounded edges, and decorative stripes or solid coat",
        ],
    },
    "tennis racket": {
        "record": "material: graphite or aluminum frame, woven nylon strings, wrapped grip; parts: large oval rim filled with criss-cross string mesh, forked throat, straight wrapped handle; surface: matte painted composite frame; silhouette: oval netted head on straight handle",
        "visual_cues": [
            "a large oval composite frame filled with a tight criss-cross grid of thin strings attached to a straight handle",
            "an oval stringed head with a triangular open throat tapering into a wrapped cylindrical grip",
            "a lightweight thin-rimmed oval mesh paddle with fine square string lattice and straight handle",
            "a flat oval frame showing taut translucent woven strings, Y-shaped neck, and taped grip",
            "a long-handled oval stringed racket held in hand with crisp grid pattern inside the rim",
            "a slender rimmed oval head with fine orthogonal string mesh and narrow wrapped handle",
        ],
    },
    "bottle": {
        "record": "material: clear or tinted glass, molded plastic, metal; parts: cylindrical body, tapered shoulder, narrow neck, screw cap or cork; surface: smooth glossy reflective or translucent walls with label; silhouette: upright narrow-necked container",
        "visual_cues": [
            "an upright cylindrical glass or plastic container with sloped shoulders, narrow neck, and small top cap",
            "a tall translucent or dark glossy vessel with a wrapped paper label and narrow mouth opening",
            "a slender round-bodied liquid container tapering into a thin neck sealed with a screw cap",
            "a smooth reflective glass or molded plastic cylinder with narrow bottleneck and flat base",
            "a standing narrow-necked container holding visible liquid with glossy specular highlights",
            "a tall tapered cylinder with distinct neck, cap, and smooth transparent or opaque walls",
        ],
    },
    "wine glass": {
        "record": "material: thin clear transparent glass; parts: rounded tulip-shaped bowl, very thin tall stem, flat circular foot base; surface: smooth crystal-clear reflective glass; silhouette: stemmed goblet",
        "visual_cues": [
            "a delicate transparent glass goblet with a rounded bowl perched atop a very thin tall stem and flat round base",
            "clear thin-walled glassware featuring a cupped tulip bowl, slender glass stalk, and circular foot",
            "a tall stemmed clear glass showing sharp specular reflections and optional liquid inside the bowl",
            "a slender stemmed transparent vessel with wide curved rim, narrow stem, and wide flat circular base",
            "a fragile clear glass chalice with curved hollow bowl elevated on a thin vertical glass rod",
            "an upright stemmed drinking glass with transparent smooth contours and gleaming edge highlights",
        ],
    },
    "cup": {
        "record": "material: glazed ceramic, paper, plastic, glass, or metal; parts: short cylindrical or slightly tapered vessel, open circular rim, optional curved C-shaped side handle or lid; surface: smooth glazed, matte paper, or translucent walls; silhouette: compact short open drinking vessel",
        "visual_cues": [
            "a short cylindrical ceramic or glass drinking vessel with a curved loop handle on one side and open round top",
            "a compact slightly tapered paper or plastic drinking container with a rolled circular rim or snap-on lid",
            "a small squat mug with thick smooth glazed walls, hollow circular top opening, and C-shaped side handle",
            "a short handleless tumbler or glass cup with straight or tapered sides and circular rim",
            "a compact upright drinking vessel resting on a flat base or saucer with smooth ceramic or matte paper exterior",
            "a small hollow cylindrical vessel holding dark or pale liquid visible at its open circular top",
        ],
    },
    "fork": {
        "record": "material: polished stainless steel or molded plastic; parts: narrow elongated handle flaring into three or four parallel pointed prongs; surface: shiny reflective metal or smooth plastic; silhouette: slender pronged eating utensil",
        "visual_cues": [
            "a slender shiny metal eating utensil with a slim flat handle ending in four parallel pointed tines",
            "a narrow silver utensil with a curved neck branching into evenly spaced parallel prongs",
            "a small elongated metallic or plastic implement featuring thin parallel fork tines and smooth handle",
            "a reflective stainless steel flatware piece with narrow handle and slotted multi-prong head",
            "a slim utensil resting beside a plate showing distinct parallel pointed prongs at one end",
            "a narrow straight metallic handle widening slightly into three or four sharp parallel teeth",
        ],
    },
    "knife": {
        "record": "material: polished stainless steel blade, metal, wood, or plastic handle; parts: flat elongated straight or tapered metal blade with sharp edge, riveted or smooth handle; surface: gleaming flat metallic blade; silhouette: slender elongated bladed implement",
        "visual_cues": [
            "a flat gleaming metallic blade with a straight or slightly curved cutting edge joined to a straight handle",
            "a slender silver table utensil with a narrow smooth handle and rounded-tip flat metal blade",
            "a sharp kitchen implement featuring a broad tapered stainless steel blade and dark riveted handle",
            "an elongated flat shiny metal blade with pointed tip and distinct rectangular grip handle",
            "a slim metallic flatware piece with unpronged flat cutting blade and polished silver sheen",
            "a straight bladed cutting tool showing reflective flat steel surface and ergonomic handle",
        ],
    },
    "spoon": {
        "record": "material: polished stainless steel, wood, or plastic; parts: narrow elongated handle connected to a smooth shallow oval cupped bowl; surface: smooth glossy reflective metal or wood; silhouette: slender oval-bowled utensil",
        "visual_cues": [
            "a slender metallic utensil with a thin smooth handle ending in a shallow concave oval bowl",
            "a shiny reflective silver spoon showing a smooth rounded scoop head and slim curved handle",
            "an elongated smooth metal, wooden, or plastic implement with a teardrop-shaped cupped tip",
            "a slim flatware piece with an unbroken oval scooped bowl and narrow straight stem",
            "a small or large scooped utensil resting on a table or inside a bowl with glossy curved metal head",
            "a narrow handle widening smoothly into a concave rounded oval scoop",
        ],
    },
    "bowl": {
        "record": "material: glazed ceramic, glass, metal, wood, or plastic; parts: wide open circular rim, deep curved hemispherical basin, flat narrow foot; surface: smooth glazed or matte concave walls; silhouette: wide rounded open dish",
        "visual_cues": [
            "a wide open round concave vessel with curved sloping walls and a deep hollow interior",
            "a smooth ceramic, glass, or metal hemispherical basin with a clean circular top rim",
            "a deep round dish resting on a flat base, empty or filled with food inside its curved rim",
            "a broad circular container with smoothly rounded outer sides and wide open top",
            "a shallow or deep rounded eating dish with glossy glazed ceramic or translucent glass walls",
            "an open circular basin wider than a cup with sloping curved walls and no side handle",
        ],
    },
    "banana": {
        "record": "material: smooth firm fruit peel; parts: elongated gently curved crescent cylinder, tapered stem end, blunt dark tip; surface: matte yellow or greenish-yellow smooth peel with subtle ridges; silhouette: curved crescent fruit or cluster",
        "visual_cues": [
            "an elongated curved crescent-shaped yellow fruit with smooth matte peel and dark tapered ends",
            "a clustered bunch of curved bright yellow or greenish-yellow elongated fruits joined at a woody stem",
            "a gently arched cylindrical yellow peel showing subtle lengthwise ridges and occasional small brown speckles",
            "a curved yellow fruit with peeled-back skin strips revealing pale creamy flesh inside",
            "several curved elongated yellow crescents arranged together in a hanging or resting bunch",
            "a smooth matte yellow curved fruit tapering at both tips with a stubby dark stem",
        ],
    },
    "apple": {
        "record": "material: thin crisp fruit skin; parts: compact rounded spherical fruit with slight top and bottom indentations and thin stem; surface: smooth glossy or lightly speckled red, green, or yellow skin; silhouette: plump round dimpled sphere",
        "visual_cues": [
            "a compact plump spherical fruit with smooth shiny red, green, or yellow skin and a top indentation",
            "a rounded fruit with a tiny recessed stem cavity, smooth waxy skin, and subtle speckled color",
            "a smooth glossy round fruit slightly narrower at the base with natural streaked red-yellow skin",
            "a crisp rounded spherical pome fruit with short brown stem and bright reflective skin",
            "a sliced or whole rounded fruit showing smooth colored peel and firm pale cream inner flesh",
            "a plump round waxy-skinned fruit with characteristic top dimple and smooth convex contour",
        ],
    },
    "sandwich": {
        "record": "material: sliced bread or bun, layered fillings; parts: two flat or cut bread slices enclosing visible stacked layers of greens, sliced meat, cheese, or tomato; surface: porous baked crust and soft crumb; silhouette: layered stacked bread block or triangle",
        "visual_cues": [
            "two slices of baked bread or a split roll enclosing stacked visible layers of leafy greens, cheese, and meat",
            "a diagonally cut triangular bread stack showing distinct horizontal layers of colorful fillings along the cut edge",
            "a crusty bun or toasted bread slices pressed around protruding lettuce, sliced tomato, and filling layers",
            "a thick handheld stack of porous bread crumb and golden crust packed with layered ingredients",
            "halved crusty sub or flatbread stuffed with visible sliced meat, vegetables, and spread layers",
            "layered bread slices with toasted surface and rich cross-sectional filling stacked in between",
        ],
    },
    "orange": {
        "record": "material: thick dimpled citrus peel; parts: round spherical citrus fruit or wedge slices showing radial segments; surface: bright orange finely pitted porous peel; silhouette: round textured sphere",
        "visual_cues": [
            "a round spherical bright orange fruit with finely dimpled porous leathery peel",
            "a vibrant orange citrus sphere covered in tiny textured pores and a small green calyx button",
            "halved or wedged bright orange citrus fruit revealing translucent juicy radial segments and white pith",
            "a plump round textured orange ball with slightly matte pebbled skin",
            "clustered bright orange spherical fruits with distinctive dimpled citrus rind texture",
            "a round bright orange fruit with pitted waxy peel and crisp circular silhouette",
        ],
    },
    "broccoli": {
        "record": "material: dense fibrous plant stem and tightly packed flower buds; parts: thick pale green stalk branching into clustered dark green bumpy florets; surface: finely beaded granular dark green tops; silhouette: miniature tree-like green vegetable cluster",
        "visual_cues": [
            "dense dark green tree-like clusters of tiny tightly packed beaded florets atop thick pale green stalks",
            "bumpy granular deep-green vegetable crowns branching from firm smooth light-green stems",
            "compact florets with fine pebble-like dark green buds and cut fibrous green stalks",
            "branching green vegetable heads showing matte dark green bumpy tops and paler stems",
            "clustered dark green floral buds with rough grainy top texture and sturdy pale stalks",
            "small cut tree-shaped green vegetable pieces with tightly beaded dark florets",
        ],
    },
    "carrot": {
        "record": "material: firm crisp root flesh; parts: long slender tapered cone root, faint horizontal ridges, optional feathery green leaf top; surface: smooth matte bright orange skin; silhouette: elongated tapered orange cylinder or round coin slices",
        "visual_cues": [
            "an elongated slender tapered bright orange root with faint horizontal surface creases and pointed tip",
            "smooth bright orange cylindrical or conical vegetable sticks, whole roots, or thin circular slices",
            "tapered orange roots bundled together with matte textured skin and leafy green tops",
            "crisp bright orange shredded strips, diced cubes, or thick tapered conical roots",
            "a long narrow conical bright orange vegetable tapering cleanly from a blunt crown to a fine point",
            "firm matte orange root pieces showing subtle horizontal rings and uniform vivid orange flesh",
        ],
    },
    "hot dog": {
        "record": "material: elongated soft split bun, smooth cylindrical sausage; parts: glossy reddish-brown sausage nestled inside a long pale baked bun, optional wavy sauce lines; surface: smooth taut sausage skin and soft bun crust; silhouette: elongated tubular bun-and-sausage roll",
        "visual_cues": [
            "a smooth cylindrical brownish-red sausage nestled lengthwise inside a split elongated pale baked bun",
            "a long soft bread roll holding a glossy rounded-end frankfurter topped with wavy sauce or chopped garnish",
            "an elongated tubular bun cradle with a protruding smooth cylindrical sausage down its center",
            "a golden-tan split oblong bun framing a taut cylindrical cooked sausage link",
            "a handheld long bread roll filled with a single smooth straight sausage and drizzled condiments",
            "a cylindrical browned sausage tucked neatly inside a lengthwise-slit soft oblong bun",
        ],
    },
    "pizza": {
        "record": "material: baked flatbread dough, melted cheese, sauce, scattered toppings; parts: flat circular pie or triangular wedges, raised golden browned outer crust ring, bubbling cheese and toppings; surface: blistered crust, melted glossy cheese; silhouette: flat round disc or triangular slice",
        "visual_cues": [
            "a flat round baked dough disc with a raised golden-brown outer crust ring covered in melted cheese and toppings",
            "a triangular flatbread wedge with a thick browned back crust and melted bubbly cheese across the flat face",
            "a circular baked pie cut into radial slices showing tomato sauce, stretchy melted cheese, and scattered slices on top",
            "a flat blistered crust topped with mottled browned melted cheese, herbs, and sliced round toppings",
            "a wide flat circular baked bread base with raised rim and textured multi-colored topping layer",
            "a pointed triangular slice with puffy baked edge crust and glistening melted cheese surface",
        ],
    },
    "donut": {
        "record": "material: fried ring dough, sugar glaze or frosting; parts: plump circular ring with a distinct center hole or round filled pastry; surface: glossy icing glaze, powdered sugar, or colorful sprinkles; silhouette: thick toroidal ring",
        "visual_cues": [
            "a plump circular fried dough ring with a round hole in the center and glossy glaze or frosted topping",
            "a thick toroidal pastry coated in smooth shiny icing, powdered sugar, or scattered tiny sprinkles",
            "a golden-brown puffed ring-shaped pastry with matte fried dough sides and smooth top frosting",
            "a round ring-shaped baked or fried cake with central hole and dripping chocolate or pale glaze",
            "a soft puffed circular pastry ring showing crisp golden edge and colorful sprinkled icing",
            "a thick round ring pastry with uniform golden exterior or shiny glazed top surface",
        ],
    },
    "cake": {
        "record": "material: baked sponge layers, whipped frosting or fondant; parts: tall cylindrical, rectangular, or triangular sliced block with smooth frosted exterior and visible horizontal sponge-and-cream layers; surface: smooth piped icing, glaze, or fruit garnish; silhouette: thick frosted layered dessert block or wedge",
        "visual_cues": [
            "a tall round or square baked dessert coated in smooth whipped frosting with piped decorative ridges along the edge",
            "a thick triangular cut wedge revealing stacked horizontal sponge layers separated by smooth cream filling",
            "a multi-tiered frosted cylinder decorated with icing swirls, smooth glaze, fruit slices, or candles on top",
            "a structured rectangular or circular frosted block with matte or glossy icing covering soft baked layers",
            "a slice of layered sponge pastry showing porous golden or dark crumb bands alternating with creamy frosting",
            "a richly iced circular dessert with clean flat top, smooth vertical frosted sides, and decorative toppings",
        ],
    },
    "chair": {
        "record": "material: wood, metal, plastic, or upholstered fabric; parts: single-person flat seat, upright backrest, four legs or central swivel base, optional armrests; surface: smooth wood grain, molded plastic, or padded cloth; silhouette: upright single-seat furniture",
        "visual_cues": [
            "a single-person upright seat with a flat horizontal seating panel, vertical backrest, and four legs",
            "a wooden, metal, or molded plastic single seat featuring slatted or solid backrest and slim legs",
            "an upholstered armchair or office swivel seat with padded cushion, armrests, and wheeled or four-legged base",
            "a compact folding or dining seat with straight backrest frame and four vertical legs",
            "a single seated furniture frame with curved backrest, flat seat pan, and open leg structure",
            "a padded single seat with tufted or smooth fabric backrest and wooden or metal legs",
        ],
    },
    "couch": {
        "record": "material: upholstered fabric, leather, wood frame; parts: wide multi-person cushioned seat, padded backrest, bulky side armrests, throw cushions, low short legs; surface: soft matte woven cloth or creased leather cushions; silhouette: wide low plush multi-seat furniture",
        "visual_cues": [
            "a wide low multi-person upholstered seat with thick soft seat cushions, padded backrest, and chunky side armrests",
            "a long plush fabric or leather sofa spanning multiple seat cushions with tufted seams and low short legs",
            "an L-shaped sectional or straight wide cushioned seating piece with soft padded arms and back pillows",
            "a broad upholstered living-room seat covered in creased matte cloth or smooth leather with deep cushions",
            "a wide padded seating unit featuring divided rectangular seat cushions, bulky armrests, and soft back cushions",
            "a long soft-edged cushioned bench-like sofa with deep upholstered body and thick padded back",
        ],
    },
    "potted plant": {
        "record": "material: green foliage, soil, ceramic or plastic pot; parts: leafy green stems, branches, or flowers growing out of a cylindrical or tapered container pot; surface: matte or glossy leaves over ceramic/terracotta pot; silhouette: foliage crown rising above compact vessel",
        "visual_cues": [
            "clustered green leaves, stems, or small blooms growing upright out of a round ceramic or terracotta pot",
            "an indoor leafy foliage crown spilling from a cylindrical or tapered container resting on a surface",
            "broad or feathery green plant fronds rising above a compact clay, plastic, or decorative planter pot",
            "a small bushy green shrub or succulent planted in a structured pot with visible soil rim",
            "lush green stems and layered leaves anchored inside a rounded upright planter vessel",
            "a leafy ornamental plant with branching green foliage emerging from a short wide pot",
        ],
    },
    "bed": {
        "record": "material: quilted fabric bedding, soft pillows, wooden or metal frame; parts: wide flat rectangular mattress, draped blankets or duvet, stacked rectangular pillows, headboard; surface: rumpled or smooth folded textiles; silhouette: large low flat rectangular sleeping platform",
        "visual_cues": [
            "a large wide flat rectangular mattress covered with folded or rumpled blankets, sheets, and stacked pillows",
            "a low rectangular fabric-draped sleeping platform backed by a flat wooden or upholstered headboard",
            "a broad cushioned rectangle dressed in a thick duvet, layered bedsheets, and soft rectangular pillows at one end",
            "a wide textile-covered sleeping frame with puffed comforter folds and four low corner posts",
            "a large horizontal mattress structure with smooth or wrinkled cloth bedding and pillow cluster",
            "a spacious flat fabric-covered bed frame with headboard, folded bedspread, and rectangular pillows",
        ],
    },
    "dining table": {
        "record": "material: polished wood, glass, metal, or cloth tablecloth; parts: large wide flat horizontal tabletop supported by legs or central pedestal; surface: smooth flat wood grain, reflective glass, or draped cloth; silhouette: wide elevated flat horizontal surface",
        "visual_cues": [
            "a large flat horizontal wooden, glass, or cloth-covered tabletop supported by sturdy legs underneath",
            "a wide rectangular or circular elevated dining surface surrounded by chairs or topped with dishes",
            "a broad smooth flat tabletop showing wood grain, reflective glass, or draped fabric edges",
            "a large flat table plane elevated at waist height on four straight legs or a center pedestal",
            "a wide flat eating surface with crisp straight or rounded edges and open space below",
            "a broad horizontal table top covered with plates, glassware, or bare polished wood",
        ],
    },
    "toilet": {
        "record": "material: glossy white glazed porcelain ceramic; parts: rounded oval ceramic bowl with hinged seat and lid, vertical rectangular rear water tank, curved pedestal base; surface: smooth bright reflective glazed porcelain; silhouette: compact white ceramic bathroom fixture",
        "visual_cues": [
            "a glossy white porcelain fixture with a rounded oval bowl, hinged seat lid, and rectangular rear tank",
            "a smooth glazed ceramic bathroom bowl resting on a curved pedestal with a flat flush tank behind",
            "a white reflective ceramic toilet with lifted or closed oval lid and vertical boxy cistern",
            "a compact shiny porcelain seat fixture featuring a circular rim, tank lid, and small metal flush lever",
            "a curved white glazed ceramic basin mounted to the floor with an oval hinged seat on top",
            "a bright glossy white porcelain unit combining a tall flat-topped rear tank and rounded front bowl",
        ],
    },
    "tv": {
        "record": "material: dark glass display panel, slim plastic or metal bezel; parts: large flat rectangular screen, thin frame border, center stand or wall mount; surface: smooth reflective or illuminated rectangular display; silhouette: wide flat rectangular screen",
        "visual_cues": [
            "a wide flat rectangular display screen framed by a thin dark bezel on a central stand or wall",
            "a large rectangular glass television panel showing illuminated imagery or dark glossy reflections",
            "a flat thin rectangular monitor or bulky boxy CRT screen enclosed in a dark plastic frame",
            "a wide horizontal flat-panel display resting on a table stand with crisp rectangular borders",
            "a rectangular glossy or matte screen displaying video content inside a narrow dark outer rim",
            "a large wall-mounted or stand-supported rectangular viewing screen with uniform dark frame",
        ],
    },
    "laptop": {
        "record": "material: matte aluminum or dark plastic, glass screen; parts: hinged clamshell with flat rectangular upper display and lower flat keyboard deck with trackpad; surface: smooth metallic or matte plastic shell; silhouette: L-shaped open hinged clamshell",
        "visual_cues": [
            "an open hinged clamshell computer with a thin rectangular upper screen and a flat lower keyboard base",
            "a slim metallic or dark plastic portable computer showing glowing display, key grid, and flat touchpad",
            "an L-shaped folded screen-and-keyboard device resting flat on a desk or lap",
            "a thin rectangular angled display panel hinged along the bottom edge to a flat base with keys",
            "a compact portable hinged screen with narrow bezel above a recessed keyboard deck",
            "a closed or open slim flat metal clamshell computer with crisp rectangular edges",
        ],
    },
    "mouse": {
        "record": "material: smooth molded plastic; parts: small palm-sized domed oval casing, split top click buttons, tiny central scroll wheel, optional thin cord; surface: smooth matte or glossy contoured plastic; silhouette: compact low curved pebble",
        "visual_cues": [
            "a small palm-sized domed oval plastic device with a thin central seam and tiny scroll wheel at the front",
            "a compact curved pebble-shaped computer pointer resting flat beside a keyboard or on a pad",
            "a smooth contoured plastic dome with two front button panels and optional slender trailing cable",
            "a tiny low-profile oval plastic pointing device with matte or glossy rounded top shell",
            "a small asymmetric curved plastic shell fitting under one hand with visible center wheel notch",
            "a miniature smooth arched plastic body resting flat on a desk surface",
        ],
    },
    "remote": {
        "record": "material: matte dark or silver molded plastic, soft rubber keys; parts: long narrow rectangular handheld bar packed with dense rows of tiny round and rectangular buttons; surface: matte plastic body with printed button icons; silhouette: slim elongated handheld button bar",
        "visual_cues": [
            "a slim elongated rectangular plastic bar covered in dense neat rows of small rubber buttons",
            "a handheld narrow dark or silver control wand with circular directional pad and numbered keypad grid",
            "a thin flat rectangular controller packed with tiny raised colored and dark push buttons",
            "a compact baton-shaped plastic device featuring rows of small oval and square rubber keys",
            "a narrow handheld electronic bar with clustered push buttons along its flat top face",
            "a slim rectangular plastic remote strip showing tiny patterned keypad buttons and smooth edges",
        ],
    },
    "keyboard": {
        "record": "material: matte plastic or anodized metal frame; parts: flat wide rectangular board filled with dense staggered rows of square sculpted keycaps and a long bottom spacebar; surface: crisp uniform grid of matte keycaps; silhouette: low wide rectangular keyed slab",
        "visual_cues": [
            "a wide flat rectangular board packed with neat staggered rows of square plastic keycaps and a long spacebar",
            "a low thin rectangular typing slab showing a dense uniform grid of printed square keys",
            "a flat desktop input panel with rows of sculpted alphanumeric keys, function row, and side number pad",
            "a wide slim matte plastic or aluminum frame filled edge to edge with tiny uniform square keys",
            "a horizontal rectangular grid of distinct square raised keycaps resting flat on a desk",
            "a compact or full-size flat rectangular key deck with tightly spaced square buttons and long lower bar",
        ],
    },
    "cell phone": {
        "record": "material: smooth glass front, slim metal or plastic rim; parts: pocket-sized flat rectangular slab, dark glossy touchscreen or small screen with tiny keypad; surface: reflective flat glass and thin bezel; silhouette: tiny thin handheld rectangle",
        "visual_cues": [
            "a small pocket-sized thin rectangular slab with a smooth glossy glass touchscreen face",
            "a compact handheld flat rectangle with rounded corners, reflective screen, and slim metal edge",
            "a tiny handheld mobile device showing an illuminated rectangular screen or compact physical keypad",
            "a slim palm-held flat glass-and-metal rectangle held near a face or in one hand",
            "a miniature thin rectangular electronic slate with smooth reflective front panel",
            "a small narrow handheld phone body with glossy display and minimal thin border",
        ],
    },
    "microwave": {
        "record": "material: painted sheet metal, dark tinted glass window, plastic trim; parts: compact horizontal boxy appliance, hinged side-opening door with dark rectangular window, vertical control panel with digital clock and buttons; surface: glossy metal or stainless steel; silhouette: countertop rectangular appliance box",
        "visual_cues": [
            "a compact countertop rectangular metal box with a dark framed glass door and right-side button panel",
            "a boxy kitchen appliance featuring a tinted rectangular viewing window, door handle, and small digital keypad",
            "a horizontal rectangular stainless or painted metal cabinet with a dark screen door and side timer display",
            "a small boxy appliance with hinged front window, vertical row of control buttons, and flat top",
            "a rectangular metallic box showing a dark mesh-backed glass front panel and side push buttons",
            "a compact square-cornered countertop oven box with side-opening dark glass door and digital display",
        ],
    },
    "oven": {
        "record": "material: enameled sheet metal, stainless steel, heavy glass door; parts: large boxy floor-standing kitchen range, wide pull-down front door with large window and long horizontal bar handle, row of round control knobs, top burners; surface: reflective metal and dark glass; silhouette: large square kitchen range cabinet",
        "visual_cues": [
            "a large boxy kitchen range with a wide drop-down front door, long horizontal bar handle, and dark glass window",
            "a floor-standing metal cooking cabinet topped with circular stovetop burners and a row of round control knobs",
            "a built-in or freestanding square metallic front panel featuring a wide horizontal handle and viewing window",
            "a heavy kitchen stove front with dark rectangular oven glass, steel trim, and upper dial knobs",
            "a wide metallic cooking appliance with flat top grates, row of rotary knobs, and large front door",
            "a boxy stainless or enameled range displaying a big framed front door with horizontal grip bar",
        ],
    },
    "toaster": {
        "record": "material: shiny chrome stainless steel or painted metal; parts: compact rounded rectangular box, two or four narrow parallel top bread slots, side push-down lever and dial; surface: highly reflective metallic or glossy shell; silhouette: small compact countertop box with top slots",
        "visual_cues": [
            "a small compact shiny chrome or painted metal countertop box with two narrow parallel slots across the top",
            "a boxy rounded-corner metallic kitchen appliance with a side sliding lever and small round dial",
            "a tiny reflective stainless steel box featuring elongated top bread slots and flat vertical sides",
            "a compact countertop metal housing with two or four dark narrow top openings and push-down handle",
            "a small rectangular glossy metal kitchen gadget with narrow top slots and front control knob",
            "a chunky mini rounded-top chrome box resting on a counter with slotted top face",
        ],
    },
    "sink": {
        "record": "material: glossy glazed white porcelain or brushed stainless steel; parts: recessed concave rectangular or oval basin, central drain hole, raised curved chrome faucet spout and twin handles; surface: smooth reflective ceramic or brushed metal; silhouette: recessed wash basin with arched metal faucet",
        "visual_cues": [
            "a recessed white ceramic or stainless steel concave basin topped by a curved shiny metallic faucet spout",
            "an oval or rectangular built-in wash basin with central round drain and chrome water tap fixtures",
            "a glossy porcelain pedestal or counter-mounted hollow basin with arched metal faucet and dual handles",
            "a deep brushed stainless steel rectangular kitchen basin with gooseneck metallic faucet and drain",
            "a smooth concave washbowl embedded in a flat counter beneath a protruding shiny metal tap",
            "a shiny white glazed or metallic recessed basin featuring raised faucet spout and control knobs",
        ],
    },
    "refrigerator": {
        "record": "material: smooth painted metal or brushed stainless steel; parts: very tall upright rectangular cabinet, split upper and lower or side-by-side flat doors, long vertical handles; surface: large smooth reflective metal panels; silhouette: tall boxy upright tower cabinet",
        "visual_cues": [
            "a tall upright rectangular metallic or painted cabinet with flat split doors and vertical pull handles",
            "a large freestanding vertical kitchen tower with smooth reflective flat doors and horizontal freezer seam",
            "tall side-by-side or top-and-bottom flat metal appliance doors with long straight vertical handles",
            "a big boxy stainless steel or white enameled upright cabinet with magnetic notes or clean flat panels",
            "a tall rectangular storage appliance featuring dual flat front doors and occasional water dispenser recess",
            "a massive upright flat-fronted smooth metal cabinet standing floor-to-ceiling height",
        ],
    },
    "book": {
        "record": "material: printed paper pages, rigid cardboard or glossy paper cover; parts: flat rectangular bound block, flat spine, stacked white page edges, printed front cover; surface: matte or glossy paper cover and finely lined page edges; silhouette: thin flat rectangular bound block",
        "visual_cues": [
            "a flat rectangular bound volume with rigid printed cover, squared spine, and finely layered white page edges",
            "an open paper volume showing two flat side-by-side printed text pages curving at a central crease",
            "a neat vertical or horizontal stack of rectangular bound spines and flat thin paper page edges",
            "a thin rectangular paperback or hardcover block with graphic front cover and straight trimmed corners",
            "bound white paper leaves sandwiched between flat cardboard covers resting flat or upright on a shelf",
            "a rectangular printed cover and thick edge of tightly stacked paper sheets",
        ],
    },
    "clock": {
        "record": "material: metal, wood, plastic frame, clear glass face; parts: circular or rectangular dial face marked with 12 numerals or tick marks and two or three radiating pointer hands, or glowing digital digits; surface: clean flat dial under glass; silhouette: round or framed time dial",
        "visual_cues": [
            "a circular dial face with numbered hour markings around the rim and pointed hands radiating from the center",
            "a round or square framed wall or tower face displaying evenly spaced tick marks and two clock hands",
            "a flat circular analog dial under glass showing Roman or Arabic numerals and slender rotating pointers",
            "a compact tabletop or bedside digital or analog timepiece with clear numerical display or ringed face",
            "a large architectural round dial embedded in a tower or wall with high-contrast hands and markers",
            "a framed circular face featuring twelve radial hour ticks and angled central pointer hands",
        ],
    },
    "vase": {
        "record": "material: glazed ceramic, clear or colored glass, porcelain; parts: tall upright symmetrical hollow vessel with narrow neck or flared rim and curved rounded or cylindrical body; surface: smooth glossy ceramic, painted pattern, or clear glass; silhouette: upright decorative flower vessel",
        "visual_cues": [
            "an upright tall symmetrical glass or glazed ceramic vessel with curved sides and narrow open top rim",
            "a smooth decorative cylindrical or bulbous container holding flower stems or standing empty on a table",
            "a clear transparent glass or patterned porcelain decorative vessel with flared lip and flat base",
            "a sleek slender-necked upright ceramic container with glossy reflective glaze and tapered body",
            "a tall rounded-belly decorative urn or cylindrical glass jar designed to hold cut flowers",
            "a symmetrical upright hollow ceramic or glass vessel taller than its width with smooth rim",
        ],
    },
    "scissors": {
        "record": "material: polished stainless steel blades, molded plastic or metal handle loops; parts: two straight pointed metal blades pivoted at a central screw, extending into two symmetric oval finger rings; surface: gleaming flat steel blades and smooth handle loops; silhouette: crossed X-shaped twin-ring cutting tool",
        "visual_cues": [
            "two straight pointed shiny stainless steel blades joined at a central pivot screw with twin oval finger rings",
            "a handheld metal cutting tool with narrow pointed crossed blades and two symmetrical looped handles",
            "closed or open X-shaped metallic shear blades tapering to sharp tips opposite two rounded handle loops",
            "a slender silver steel cutting implement featuring a flat pivot rivet and plastic-coated twin ring grips",
            "paired flat metallic blades meeting along straight cutting edges with two oval thumb-and-finger holes",
            "a compact gleaming steel cutting tool defined by twin oval ring handles and sharp overlapping blades",
        ],
    },
    "teddy bear": {
        "record": "material: soft plush fuzzy fabric; parts: rounded stuffed bear head with small round ears, button eyes, stitched snout, plump stuffed torso, stubby soft arms and legs; surface: fuzzy velvety plush fur; silhouette: soft chubby seated stuffed bear",
        "visual_cues": [
            "a soft stuffed plush bear toy with fuzzy fabric fur, small round ears, button eyes, and chubby limbs",
            "a seated velvety stuffed animal with stitched nose, plump rounded belly, and stubby plush paws",
            "a fuzzy cuddly toy bear featuring rounded head, soft fabric muzzle, optional ribbon bow, and soft limbs",
            "a chubby plush cloth bear with textured fuzzy pile, tiny stitched face, and floppy rounded arms",
            "a soft-edged stuffed bear figure made of matted or fluffy brown, beige, or pale plush fabric",
            "a small or large stuffed fabric bear sitting upright with outstretched padded legs and round ears",
        ],
    },
    "hair drier": {
        "record": "material: glossy or matte molded plastic; parts: compact cylindrical horizontal nozzle barrel joined at a right angle to a vertical pistol-grip handle, rear mesh air vent, power cord; surface: smooth molded plastic casing; silhouette: L-shaped or T-shaped handheld nozzle",
        "visual_cues": [
            "a handheld L-shaped molded plastic device with a short cylindrical front barrel and vertical pistol handle",
            "a compact T-shaped plastic blower featuring a hollow circular front nozzle, rear mesh vent, and side switches",
            "a smooth glossy plastic handheld dryer with cylindrical air tube, angled grip handle, and trailing cord",
            "a small pistol-shaped grooming appliance with tapered front concentrator nozzle and switch buttons on the grip",
            "a molded plastic cylindrical air barrel perpendicular to a straight handle with rear intake grille",
            "a handheld T-shaped plastic nozzle tool with open round front mouth and straight grip",
        ],
    },
    "toothbrush": {
        "record": "material: slender molded plastic handle, tiny nylon bristle tufts; parts: very thin elongated slightly curved handle ending in a small rectangular head of dense short upright bristles; surface: smooth glossy plastic and fine bristles; silhouette: ultra-slim straight stick with tiny brush head",
        "visual_cues": [
            "a very slender straight or gently curved plastic stick topped with a tiny rectangular tuft of short bristles",
            "a narrow elongated plastic handle with rubber grip accents and a small dense flat brush head at one tip",
            "a thin handheld dental stick featuring tiny clustered upright white or colored bristles at one end",
            "an ultra-slim molded plastic wand ending in a compact oblong head of fine short bristles",
            "a sleek slim manual or thicker cylindrical electric handle topped with a miniature bristled head",
            "a thin vertical plastic rod resting in a cup or hand with a tiny flat row of bristles at its tip",
        ],
    },
}


def export_bank(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(COCO_VISUAL_BANK, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = export_bank(Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe/coco_visual_descriptions.json"))
    print(f"Exported {len(COCO_VISUAL_BANK)} COCO classes to {p}")
