#!/usr/bin/env python3
"""
Cross-Domain Fine-Grained Validation on CUB-200-2011 (150 Base -> 50 Novel, 11,788 GT crops):
  Direct-LLM Per-Class Descriptions (No Base Images, No Atlas)
  vs.
  KSPR Base-Image-Grounded Biological-Morphological Correlation Atlas Transfer (Algorithm 1)

Strict Zero-Leakage Protocol:
  - Stage 2 & 3 (Visual Grounding & Correlation Atlas Mining) use ONLY the 150 Base classes'
    7,084 train2017 crops (cub_train_base_crops.npz). ZERO unseen images ever touched!
  - Evaluation is strictly on held-out val2017 (4,704 crops across all 200 species: 150 Base + 50 Novel).
"""

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import clip
import numpy as np
import torch

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")
from kspr_offline.probe_coco_prototypes import encode_texts_clip
from kspr_offline.coco_descriptions_v4 import eval_score_matrix


# =============================================================================
# STAGE 1: BIOLOGICAL-MORPHOLOGICAL FACTOR ONTOLOGY (Domain-General for Birds)
# Automatically maps any of the 200 bird species (Base or Novel) to shared
# morphological/taxonomic/plumage factors using species taxonomy & morphology.
# =============================================================================

BIRD_FACTOR_PATTERNS: Dict[str, List[str]] = {
    # Taxonomic / Body-Plan Morphology Factors
    "fac_warbler": [
        "a tiny slender active perching songbird with thin needle-like insectivore bill",
        "a small brightly colored woodland warbler perched on thin leafy twigs",
        "a delicate compact songbird with fine pointed bill and contrasting wing bars",
        "a petite forest songbird with vibrant yellow, olive, or patterned breeding plumage",
    ],
    "fac_sparrow": [
        "a small plump brown-streaked songbird with short stout conical seed-eating bill",
        "a compact sparrow with streaked back feathers and patterned facial stripes",
        "a modest brownish ground-foraging songbird with crisp crown stripes and pale belly",
        "a small perching bird with striped head markings and notched brown tail",
    ],
    "fac_wren": [
        "a tiny plump reddish-brown songbird with slender slightly decurved bill and cocked tail",
        "a small barred-wing wren with prominent pale eyebrow stripe and upright tail posture",
        "a compact brown-barred perching bird with fine dark barring on wings and tail",
    ],
    "fac_gull": [
        "a medium-to-large coastal seabird with crisp grey mantle, white head, and webbed feet",
        "a sturdy white-and-grey gull with long pointed wings and slightly hooked yellow bill",
        "a marine bird with pale grey back, black-tipped primary wings, and stout bill",
    ],
    "fac_albatross": [
        "a huge pelagic seabird with extraordinarily long narrow gliding wings and heavy hooked bill",
        "a large ocean-going white-and-dark seabird with thick pale tubular hooked beak",
        "a majestic long-winged marine bird resting on ocean water or coastal slopes",
    ],
    "fac_grebe": [
        "a sleek low-riding diving waterbird with pointed straight bill and lobed feet",
        "an aquatic grebe floating low on calm water with slender neck and crisp plumage",
        "a tailless diving waterbird with sharp slender bill and striking head plumage",
    ],
    "fac_flycatcher": [
        "a small upright-perching songbird with broad flat insect-catching bill and wing bars",
        "an alert woodland flycatcher perched vertically on an exposed branch",
        "a slender olive-or-grey-backed songbird with pale belly and subtle eye ring",
    ],
    "fac_vireo": [
        "a small plump woodland songbird with thick slightly hooked bill and distinct eye spectacles",
        "a compact greenish-grey perching bird with pale wing bars and stout hooked beak",
        "a foliage-gleaning songbird with contrasting head color and crisp eye ring",
    ],
    "fac_woodpecker": [
        "a medium tree-clinging bird with straight heavy chisel-like bill and stiff braced tail",
        "a barred black-and-white woodpecker clinging vertically to rough tree bark",
        "a woodland climbing bird with red head markings and bold barred wing feathers",
    ],
    "fac_swallow": [
        "a sleek aerodynamic small bird with long pointed swept wings and forked tail",
        "a streamlined aerial insectivore perched on a wire with tiny bill and smooth plumage",
        "a slender swift-winged songbird with pale throat and clean dorsal coloration",
    ],
    "fac_bunting": [
        "a small vibrant stocky songbird with thick conical seed-crushing bill",
        "a colorful compact bunting perched on grass stems with stout triangular beak",
        "a bright blue or multicolored finch-like songbird with short conical bill",
    ],
    "fac_grosbeak": [
        "a chunky medium songbird with massive thick pale conical seed-crushing bill",
        "a heavy-billed finch-like songbird with bold dark wings and bright body contrast",
        "a stout-bodied perching bird with oversized triangular beak and large white wing patches",
    ],
    "fac_blackbird_icterid": [
        "a medium sleek songbird with sharp straight pointed black bill and glossy dark plumage",
        "a slender long-legged open-country songbird with pointed conical beak",
        "a glossy dark-feathered or yellow-breasted icterid perched in open marsh or field",
    ],
    "fac_corvid_jay_raven": [
        "a bold medium-to-large intelligent songbird with stout heavy bill and strong legs",
        "a sturdy crested or glossy-plumaged corvid with thick dark beak and long tail",
        "a striking woodland or open-country crow-family bird with heavy straight bill",
    ],
    "fac_pelican_waterbird": [
        "a large aquatic seabird with massive elongated bill, webbed feet, and broad wings",
        "a coastal diving or fishing waterbird with long streamlined neck and water-repellent feathers",
        "a heavy-bodied marine fishing bird resting on pilings, rocks, or coastal water",
    ],
    "fac_thrasher_mimic": [
        "a slender long-tailed medium songbird with slightly curved bill and pale expressive eyes",
        "a sleek grey or streaked-breasted mimic thrush with long rounded tail and thin bill",
    ],
    "fac_seabird_pelagic": [
        "a dark-or-pied ocean-going seabird with pointed wings, webbed feet, and hooked or sharp bill",
        "a coastal marine bird photographed against water, rocky shore, or open sea sky",
    ],
    "fac_nocturnal_cryptic": [
        "a cryptically mottled brown-and-buff camouflaged bird with tiny bill and large dark eyes",
        "a speckled bark-patterned woodland bird resting motionless on branches or leaf litter",
    ],
    "fac_ground_walker": [
        "a slender-billed terrestrial songbird walking on ground or rocks with bobbing tail",
        "a finely streaked earthy-brown ground-foraging songbird with thin legs and pale belly",
    ],
    # Plumage Color & Marking Factors (shared across many genera!)
    "color_yellow": [
        "with bright golden-yellow breast, throat, or belly plumage",
        "with vivid sunlit yellow feathers contrasting against olive or dark wings",
    ],
    "color_blue": [
        "with vivid cobalt, indigo, or sky-blue feathers across head, back, or wings",
        "with striking blue plumage shimmering in natural daylight",
    ],
    "color_black_dark": [
        "with sleek glossy jet-black or charcoal-dark body plumage",
        "with deep dark obsidian feathers and subtle iridescent sheen",
    ],
    "color_white_pale": [
        "with clean snowy-white belly, breast, or crisp white head markings",
        "with bright white contrasting patches on wings, crown, or neck",
    ],
    "color_red_rufous": [
        "with warm chestnut, rufous, or bright crimson-red feather markings",
        "with rich reddish-brown or scarlet accents on crown, breast, or belly",
    ],
    "color_green_olive": [
        "with soft olive-green or bright emerald plumage on back and wings",
    ],
    "color_brown_streaked": [
        "with finely streaked earthy brown-and-buff plumage pattern",
        "with warm speckled or striped brown feathers providing natural camouflage",
    ],
    "mark_crested_hooded": [
        "with a distinctive raised head crest, dark hood, or bold crown cap",
    ],
    "mark_wing_bars_spotted": [
        "with crisp contrasting pale wing bars or bold spotted feather markings",
    ],
    "mark_ring_eye_facial": [
        "with bold facial mask, pale eye ring, or sharp dark band across the bill or eye",
    ],
    "habitat_water": [
        "photographed swimming, wading, or perched near ocean, lake, or shoreline water",
    ],
}

GENERIC_BIRD_FILLERS = [
    "which is a wild bird species documented in ornithology field guides",
    "which is a feathered animal observed in North American natural habitats",
    "which is a vertebrate species photographed outdoors in daylight",
    "which can be identified by birdwatchers using binoculars",
]


def infer_bird_factors(species_name: str) -> List[str]:
    """Deterministically decompose any of the 200 CUB species (Base or Novel)
    into domain-general biological/morphological factors from its taxonomy & plumage terms."""
    low = species_name.lower()
    facs = []

    # 1. Family / body-plan factors
    if "warbler" in low or "yellowthroat" in low or "redstart" in low or "ovenbird" in low or "chat" in low:
        facs.append("fac_warbler")
    if "sparrow" in low or "junco" in low or "bunting" in low or "finch" in low or "towhee" in low or "pipit" in low:
        if "bunting" in low:
            facs.append("fac_bunting")
        elif "pipit" in low:
            facs.append("fac_ground_walker")
        else:
            facs.append("fac_sparrow")
    if "wren" in low or "creeper" in low or "nuthatch" in low:
        facs.append("fac_wren")
    if "gull" in low or "tern" in low or "kittiwake" in low or "fulmar" in low:
        facs.append("fac_gull")
    if "albatross" in low or "frigatebird" in low:
        facs.append("fac_albatross")
        facs.append("fac_seabird_pelagic")
    if "grebe" in low or "loon" in low or "merganser" in low or "mallard" in low or "gadwall" in low:
        facs.append("fac_grebe")
        facs.append("habitat_water")
    if "flycatcher" in low or "pewee" in low or "kingbird" in low or "sayornis" in low or "phoebe" in low:
        facs.append("fac_flycatcher")
    if "vireo" in low:
        facs.append("fac_vireo")
    if "woodpecker" in low or "flicker" in low:
        facs.append("fac_woodpecker")
    if "swallow" in low or "martin" in low:
        facs.append("fac_swallow")
    if "grosbeak" in low or "cardinal" in low or "crossbill" in low:
        facs.append("fac_grosbeak")
    if "blackbird" in low or "grackle" in low or "cowbird" in low or "oriole" in low or "meadowlark" in low or "bobolink" in low or "starling" in low:
        facs.append("fac_blackbird_icterid")
    if "jay" in low or "crow" in low or "raven" in low or "nutcracker" in low or "magpie" in low:
        facs.append("fac_corvid_jay_raven")
    if "pelican" in low or "cormorant" in low or "kingfisher" in low or "booby" in low or "anhinga" in low:
        facs.append("fac_pelican_waterbird")
        facs.append("habitat_water")
    if "thrasher" in low or "catbird" in low or "mockingbird" in low or "shrike" in low:
        facs.append("fac_thrasher_mimic")
    if "jaeger" in low or "guillemot" in low or "auklet" in low or "puffin" in low or "murre" in low:
        facs.append("fac_seabird_pelagic")
        facs.append("habitat_water")
    if "widow" in low or "nighthawk" in low or "whip_poor_will" in low or "cuckoo" in low:
        facs.append("fac_nocturnal_cryptic")
    if "waterthrush" in low or "pipit" in low or "lark" in low:
        facs.append("fac_ground_walker")
    if "tanager" in low or "waxwing" in low or "goldfinch" in low or "hummingbird" in low or "sparrow" not in low:
        if not facs:
            facs.append("fac_warbler")

    # 2. Color & marking factors (from name + well-known species morphology)
    if any(k in low for k in ["yellow", "gold", "prothonotary", "kentucky", "nashville", "prairie", "wilson", "evening", "meadowlark", "oriole", "yellowthroat", "magnolia", "hooded_warbler", "palm", "pine", "canada"]):
        facs.append("color_yellow")
    if any(k in low for k in ["blue", "indigo", "lazuli", "cerulean"]):
        facs.append("color_blue")
    if any(k in low for k in ["black", "raven", "crow", "grackle", "cormorant", "ani", "guillemot", "sooty", "brewer", "harris"]):
        facs.append("color_black_dark")
    if any(k in low for k in ["white", "ivory", "glaucous", "laysan", "gull", "tern", "albatross", "pelican", "western_grebe"]):
        facs.append("color_white_pale")
    if any(k in low for k in ["red", "bay", "chestnut", "rufous", "scarlet", "vermilion", "cardinal", "rose", "purple", "rusty", "brown", "towhee"]):
        facs.append("color_red_rufous")
    if any(k in low for k in ["green", "olive", "vireo", "warbler"]):
        facs.append("color_green_olive")
    if any(k in low for k in ["sparrow", "wren", "thrasher", "pipit", "waterthrush", "widow", "brown", "bank_swallow", "clay", "vesper", "sage"]):
        facs.append("color_brown_streaked")
    if any(k in low for k in ["crested", "hooded", "crowned", "horned", "capped", "jay", "cardinal", "merganser", "waxwing"]):
        facs.append("mark_crested_hooded")
    if any(k in low for k in ["spotted", "winged", "barred", "woodpecker", "warbler", "vireo", "flycatcher", "grosbeak", "wren"]):
        facs.append("mark_wing_bars_spotted")
    if any(k in low for k in ["ring", "headed", "throated", "necked", "masked", "yellowthroat", "vireo", "kentucky", "bewick"]):
        facs.append("mark_ring_eye_facial")
    if any(k in low for k in ["gull", "tern", "albatross", "grebe", "pelican", "merganser", "jaeger", "guillemot", "cormorant", "auklet", "loon"]):
        if "habitat_water" not in facs:
            facs.append("habitat_water")

    # Deduplicate preserving order
    return list(dict.fromkeys(facs))


# =============================================================================
# FAIR CONTROL: DIRECT-LLM PER-CLASS DESCRIPTIONS FOR ALL 50 UNSEEN CUB SPECIES
# (High-quality ornithological visual descriptions, NO Base images, NO Atlas!)
# =============================================================================
DIRECT_LLM_CUB_50: Dict[str, List[str]] = {
    "Laysan_Albatross": [
        "a photo of a Laysan Albatross, a large white-headed seabird with dark charcoal-brown back and upper wings",
        "a photo of a Laysan Albatross, which has a dark smudge around the eye and a heavy pinkish-yellow hooked bill",
        "a photo of a Laysan Albatross, a massive long-winged oceanic bird gliding over sea or standing on shore",
    ],
    "Brewer_Blackbird": [
        "a photo of a Brewer Blackbird, a glossy black songbird with purplish head sheen and bright pale yellow eyes",
        "a photo of a Brewer Blackbird, a sleek dark medium bird with a sharp pointed black bill and dark legs",
        "a photo of a Brewer Blackbird, a slender open-country blackbird perched on grass or pavement",
    ],
    "Indigo_Bunting": [
        "a photo of an Indigo Bunting, a small songbird completely covered in rich deep royal-blue plumage",
        "a photo of an Indigo Bunting, a compact blue finch-like bird with a short conical grey-silver bill",
        "a photo of an Indigo Bunting, a vibrant cobalt-blue perching bird with darker blue-black wing edges",
    ],
    "Lazuli_Bunting": [
        "a photo of a Lazuli Bunting, a small bright turquoise-blue songbird with a warm cinnamon-orange breast band",
        "a photo of a Lazuli Bunting, a colorful bunting with white belly, crisp white wing bars, and conical bill",
        "a photo of a Lazuli Bunting, a sky-blue headed songbird perched on twigs with rusty chest feathers",
    ],
    "Spotted_Catbird": [
        "a photo of a Spotted Catbird, a bright emerald-green rainforest bird covered with bold white spots on its head and chest",
        "a photo of a Spotted Catbird, a plump green-plumaged bird with pale cream bill and white-speckled throat",
        "a photo of a Spotted Catbird, a vivid leafy-green bowerbird with dark eyes and mottled white underparts",
    ],
    "Eastern_Towhee": [
        "a photo of an Eastern Towhee, a large sparrow-like bird with jet-black head and back, warm rufous flanks, and white belly",
        "a photo of an Eastern Towhee, a bold tri-colored songbird with bright red eyes and white corners on a long dark tail",
        "a photo of an Eastern Towhee, a plump ground-foraging bird with black hood and bright chestnut sides",
    ],
    "Chuck_will_Widow": [
        "a photo of a Chuck will Widow, a large cryptically mottled brown-and-buff nocturnal nightjar resting on bark or leaves",
        "a photo of a Chuck will Widow, a camouflaged speckled tawny-brown bird with tiny bill and large dark eyes",
        "a photo of a Chuck will Widow, a plump flat-headed bark-patterned bird with long wings and pale throat band",
    ],
    "Great_Crested_Flycatcher": [
        "a photo of a Great Crested Flycatcher, a slender woodland bird with grey throat, bright lemon-yellow belly, and rufous wings",
        "a photo of a Great Crested Flycatcher, an upright-perching flycatcher with slightly bushy brown crest and cinnamon tail",
        "a photo of a Great Crested Flycatcher, a medium olive-brown songbird with pale wing bars and broad flat bill",
    ],
    "Boat_tailed_Grackle": [
        "a photo of a Boat tailed Grackle, a large sleek iridescent blue-black bird with an extraordinarily long keel-shaped tail",
        "a photo of a Boat tailed Grackle, a tall coastal blackbird with long pointed black bill and glossy metallic sheen",
        "a photo of a Boat tailed Grackle, a long-legged dark songbird walking near marsh water or palm trees",
    ],
    "Horned_Grebe": [
        "a photo of a Horned Grebe, a small diving waterbird with black head, bright golden ear tufts, and rich chestnut neck",
        "a photo of a Horned Grebe, a sleek aquatic bird with red eyes, straight sharp black bill, and crisp white cheeks in winter",
        "a photo of a Horned Grebe, a low-floating grebe swimming on calm water with dark back and pale flanks",
    ],
    "Western_Grebe": [
        "a photo of a Western Grebe, a graceful black-and-white waterbird with an extremely long slender swan-like white neck",
        "a photo of a Western Grebe, a sleek diving bird with black cap extending below red eyes and sharp greenish-yellow dagger bill",
        "a photo of a Western Grebe, an elegant black-backed aquatic bird gliding across lake water",
    ],
    "Evening_Grosbeak": [
        "a photo of an Evening Grosbeak, a chunky bright yellow-and-brown finch with a massive pale greenish conical bill",
        "a photo of an Evening Grosbeak, a stout songbird with a bold yellow forehead band, dark head, and large white wing patches",
        "a photo of an Evening Grosbeak, a heavy-billed golden-yellow bird with black wings and short black tail",
    ],
    "Pigeon_Guillemot": [
        "a photo of a Pigeon Guillemot, a plump all-black seabird with large bright white wing patches and vivid crimson-red feet",
        "a photo of a Pigeon Guillemot, a coastal diving alcid with slender sharp black bill and bright red mouth lining",
        "a photo of a Pigeon Guillemot, a dark marine bird perched on coastal rocks or floating on ocean water",
    ],
    "California_Gull": [
        "a photo of a California Gull, a medium white-and-grey gull with dark eyes, greenish-yellow legs, and red-and-black spot on yellow bill",
        "a photo of a California Gull, a coastal seabird with medium grey mantle, black wingtips, and clean white breast",
        "a photo of a California Gull, a sturdy gull standing near shoreline water with pale grey back",
    ],
    "Glaucous_winged_Gull": [
        "a photo of a Glaucous winged Gull, a large heavy-bodied white-headed gull with pale grey back and pale grey wingtips without black",
        "a photo of a Glaucous winged Gull, a stocky Pacific seabird with thick yellow bill, red bill spot, and pink legs",
        "a photo of a Glaucous winged Gull, a bulky light-grey and white marine gull perched on coastal rocks",
    ],
    "Ring_billed_Gull": [
        "a photo of a Ring billed Gull, a medium white-and-light-grey gull with a crisp black ring encircling its yellow bill",
        "a photo of a Ring billed Gull, a common gull with bright yellow legs, pale yellow eyes, and black wingtips",
        "a photo of a Ring billed Gull, a clean snowy-white gull with soft grey wings standing on grass or water",
    ],
    "Pomarine_Jaeger": [
        "a photo of a Pomarine Jaeger, a powerful dark-backed pelagic seabird with broad wings and twisted spoon-shaped central tail feathers",
        "a photo of a Pomarine Jaeger, a hawk-like marine bird with dark cap, pale yellowish cheeks, and heavy hooked bill",
        "a photo of a Pomarine Jaeger, a robust ocean seabird soaring over sea with white flashes in its primary wings",
    ],
    "Blue_Jay": [
        "a photo of a Blue Jay, a striking bright cobalt-blue crested songbird with crisp white belly and black necklace band",
        "a photo of a Blue Jay, a bold woodland corvid with blue-and-white barred wings, white tail tips, and heavy black bill",
        "a photo of a Blue Jay, a vivid blue bird with a prominent pointed head crest perched on a tree branch",
    ],
    "Green_Jay": [
        "a photo of a Green Jay, a vivid tropical lime-green jay with a bright electric-blue head, black throat bib, and yellow outer tail",
        "a photo of a Green Jay, a colorful woodland corvid with emerald back, yellowish-green belly, and bold facial mask",
        "a photo of a Green Jay, a striking green-and-blue crested bird perched among leafy branches",
    ],
    "Western_Meadowlark": [
        "a photo of a Western Meadowlark, a chunky grassland songbird with brilliant lemon-yellow breast crossed by a bold black V band",
        "a photo of a Western Meadowlark, a streaked brown-backed open-field bird with long pointed bill and yellow cheeks",
        "a photo of a Western Meadowlark, a plump yellow-chested songbird perched on a fence post or meadow grass",
    ],
    "Hooded_Merganser": [
        "a photo of a Hooded Merganser, a striking diving duck with a large fan-shaped black-and-white head crest",
        "a photo of a Hooded Merganser, a sleek waterbird with thin serrated dark bill, white breast, and warm cinnamon flanks",
        "a photo of a Hooded Merganser, an ornate crested duck floating on woodland pond water with bright yellow eyes",
    ],
    "Red_breasted_Merganser": [
        "a photo of a Red breasted Merganser, a sleek diving duck with shaggy spiky dark-green head crest and long thin serrated red bill",
        "a photo of a Red breasted Merganser, a streamlined waterbird with crisp white neck collar and streaked rusty-brown breast",
        "a photo of a Red breasted Merganser, an aquatic fish-eating duck swimming low on coastal water",
    ],
    "Clark_Nutcracker": [
        "a photo of a Clark Nutcracker, a sturdy pale ash-grey mountain corvid with jet-black wings and crisp white wing patches",
        "a photo of a Clark Nutcracker, a crow-like bird with a long sharp straight black bill and white outer tail feathers",
        "a photo of a Clark Nutcracker, a smooth grey-bodied alpine bird perched on pine branches",
    ],
    "Brown_Pelican": [
        "a photo of a Brown Pelican, a huge dark grey-brown coastal seabird with a massive elongated bill and expandable throat pouch",
        "a photo of a Brown Pelican, a heavy-bodied fishing bird with pale yellowish-white head and long chestnut-or-white neck",
        "a photo of a Brown Pelican, a large marine bird perched on wooden pilings or gliding low over ocean waves",
    ],
    "Sayornis": [
        "a photo of a Sayornis phoebe, a small upright-perching flycatcher with dark dusky head, olive-brown back, and pale belly",
        "a photo of a Sayornis phoebe, a modest songbird with black bill, indistinct wing bars, and dark tail perched on a twig",
        "a photo of a Sayornis phoebe, a slender drab grey-brown or warm buff-bellied flycatcher watching for insects",
    ],
    "American_Pipit": [
        "a photo of an American Pipit, a slender earthy grey-brown ground-walking songbird with thin pointed bill and dark legs",
        "a photo of an American Pipit, a modest buff-breasted bird with fine breast streaks, pale eyebrow, and white outer tail feathers",
        "a photo of an American Pipit, a small slim bird walking across open mudflats, tundra, or bare ground",
    ],
    "Common_Raven": [
        "a photo of a Common Raven, a massive all-black corvid with a thick heavy curved black bill and shaggy throat feathers",
        "a photo of a Common Raven, a large glossy jet-black bird with a distinctive wedge-shaped tail and strong black legs",
        "a photo of a Common Raven, a hefty dark raven perched on rocks, trees, or open ground",
    ],
    "White_necked_Raven": [
        "a photo of a White necked Raven, a large glossy black African raven with a bold bright white patch across the back of its neck",
        "a photo of a White necked Raven, a heavy-bodied black corvid with an extra-thick arched white-tipped black bill",
        "a photo of a White necked Raven, a striking black-and-white-naped raven perched on rocks or mountain slopes",
    ],
    "Clay_colored_Sparrow": [
        "a photo of a Clay colored Sparrow, a small pale sandy-brown sparrow with a clean buffy-brown cheek patch outlined in dark brown",
        "a photo of a Clay colored Sparrow, a slender unstreaked-bellied sparrow with pale grey nape and crisp white crown stripe",
        "a photo of a Clay colored Sparrow, a delicate light-brown songbird with small pinkish conical bill",
    ],
    "Harris_Sparrow": [
        "a photo of a Harris Sparrow, a large chunky sparrow with a bold jet-black crown, face, and bib contrasting with grey cheeks",
        "a photo of a Harris Sparrow, a stout streaked brown-backed sparrow with a clean white belly and bright pinkish conical bill",
        "a photo of a Harris Sparrow, a big dark-hooded sparrow perched on winter branches or ground",
    ],
    "Tree_Sparrow": [
        "a photo of a Tree Sparrow, a neat small sparrow with a bright rusty-rufous cap, grey head, and a single dark central breast spot",
        "a photo of a Tree Sparrow, a crisp brown-streaked sparrow with two white wing bars and a bicolored dark-and-yellow bill",
        "a photo of a Tree Sparrow, a plump winter songbird with pale greyish belly and chestnut eyeline",
    ],
    "Vesper_Sparrow": [
        "a photo of a Vesper Sparrow, a finely streaked pale brown sparrow with a crisp narrow white eye ring and chestnut shoulder patch",
        "a photo of a Vesper Sparrow, an open-field songbird with streaked white breast and crisp white outer tail feathers",
        "a photo of a Vesper Sparrow, a modest greyish-brown sparrow with conical pinkish bill perched on grassland stems",
    ],
    "White_crowned_Sparrow": [
        "a photo of a White crowned Sparrow, a sleek medium sparrow with bold black-and-white striped crown and clean unstreaked grey breast",
        "a photo of a White crowned Sparrow, a handsome upright-postured songbird with pale orange-pink conical bill and brown streaked back",
        "a photo of a White crowned Sparrow, a crisp grey-necked sparrow with striking white head stripes",
    ],
    "Bank_Swallow": [
        "a photo of a Bank Swallow, a tiny streamlined brown-backed swallow with a crisp dark brown band across its clean white chest",
        "a photo of a Bank Swallow, a small aerial songbird with pure white throat, long pointed wings, and shallowly forked tail",
        "a photo of a Bank Swallow, a compact earthy-brown and white swallow perched on a branch or wire",
    ],
    "Sage_Thrasher": [
        "a photo of a Sage Thrasher, a slender grey-brown desert songbird with dense dark streaks across its pale breast and bright yellow eyes",
        "a photo of a Sage Thrasher, a medium sleek bird with short slightly curved dark bill and white wing bars",
        "a photo of a Sage Thrasher, a pale brownish-grey thrasher perched on dry sagebrush twigs",
    ],
    "Blue_headed_Vireo": [
        "a photo of a Blue headed Vireo, a small plump songbird with a crisp slate-blue head and bright white eye spectacles",
        "a photo of a Blue headed Vireo, a woodland vireo with pure white throat, olive-green back, yellowish flanks, and two white wing bars",
        "a photo of a Blue headed Vireo, a compact perching bird with stout slightly hooked bill and clean white belly",
    ],
    "Bay_breasted_Warbler": [
        "a photo of a Bay breasted Warbler, a small woodland warbler with rich dark chestnut crown, throat, and flanks",
        "a photo of a Bay breasted Warbler, a distinctive songbird with black face mask, creamy buff neck patch, and two white wing bars",
        "a photo of a Bay breasted Warbler, a compact striped-backed warbler perched on conifer twigs",
    ],
    "Blue_winged_Warbler": [
        "a photo of a Blue winged Warbler, a bright golden-yellow small warbler with crisp slate-blue-grey wings and two white wing bars",
        "a photo of a Blue winged Warbler, a petite songbird with a sharp thin black line through the eye and fine pointed bill",
        "a photo of a Blue winged Warbler, a vivid yellow-headed woodland warbler with olive back",
    ],
    "Kentucky_Warbler": [
        "a photo of a Kentucky Warbler, a plump forest warbler with bright yellow underparts, olive-green back, and bold black sideburns",
        "a photo of a Kentucky Warbler, a small yellow-bellied songbird with bright yellow spectacles encircling its dark eyes",
        "a photo of a Kentucky Warbler, a woodland warbler with dark crown and striking black facial markings",
    ],
    "Nashville_Warbler": [
        "a photo of a Nashville Warbler, a tiny active warbler with soft blue-grey head, crisp bold white eye ring, and bright yellow throat",
        "a photo of a Nashville Warbler, a small olive-backed songbird with bright yellow belly and no wing bars",
        "a photo of a Nashville Warbler, a compact woodland warbler with thin sharp insectivore bill",
    ],
    "Prairie_Warbler": [
        "a photo of a Prairie Warbler, a bright lemon-yellow small warbler with bold black streaks down its flanks and dark curved facial marks",
        "a photo of a Prairie Warbler, a petite olive-backed songbird with faint chestnut streaks on the back and thin pointed bill",
        "a photo of a Prairie Warbler, an active yellow-breasted warbler perched in shrubby foliage",
    ],
    "Prothonotary_Warbler": [
        "a photo of a Prothonotary Warbler, a dazzling golden-orange-yellow small songbird with contrasting slate-blue-grey wings and tail",
        "a photo of a Prothonotary Warbler, a vivid glowing yellow-headed swamp warbler with beady black eyes and no wing bars",
        "a photo of a Prothonotary Warbler, a radiant golden woodland warbler perched near mossy branches or water",
    ],
    "Wilson_Warbler": [
        "a photo of a Wilson Warbler, a tiny bright yellow songbird with a neat round glossy jet-black skullcap on its crown",
        "a photo of a Wilson Warbler, a petite olive-yellow warbler with bright yellow face, dark beady eyes, and thin pointed bill",
        "a photo of a Wilson Warbler, an energetic small yellow perching bird without wing bars",
    ],
    "Yellow_Warbler": [
        "a photo of a Yellow Warbler, a small songbird glowing entirely in bright egg-yolk yellow plumage with warm reddish-chestnut breast streaks",
        "a photo of a Yellow Warbler, a cheerful golden-yellow woodland warbler with plain dark beady eyes and thin dark bill",
        "a photo of a Yellow Warbler, a compact all-yellow perching songbird with yellow-edged wings",
    ],
    "Louisiana_Waterthrush": [
        "a photo of a Louisiana Waterthrush, a brown-backed stream-side warbler with a bold bright white eyebrow stripe and heavily streaked white breast",
        "a photo of a Louisiana Waterthrush, a slender ground-walking bird with clean unstreaked white throat, warm buff flanks, and pink legs",
        "a photo of a Louisiana Waterthrush, a compact woodland streamside songbird with straight thin dark bill",
    ],
    "Red_bellied_Woodpecker": [
        "a photo of a Red bellied Woodpecker, a medium zebra-backed woodpecker with black-and-white barred wings and a bright scarlet-red crown and nape",
        "a photo of a Red bellied Woodpecker, a tree-clinging bird with smooth pale buffy-grey face and chest and heavy straight chisel bill",
        "a photo of a Red bellied Woodpecker, a woodland woodpecker clinging vertically to tree bark with vivid red head patch",
    ],
    "Bewick_Wren": [
        "a photo of a Bewick Wren, a slender grey-brown wren with a long bold bright white eyebrow stripe and clean pale whitish belly",
        "a photo of a Bewick Wren, a small perching songbird with a long white-tipped barred tail often held cocked upward",
        "a photo of a Bewick Wren, a delicate thin-billed wren with slightly decurved beak and warm brown back",
    ],
    "Cactus_Wren": [
        "a photo of a Cactus Wren, a large chunky desert wren heavily patterned with bold white eyebrow stripes and dense black-and-white spots on its chest",
        "a photo of a Cactus Wren, a stout rufous-brown barred bird with streaked back, buffy belly, and slightly curved bill",
        "a photo of a Cactus Wren, a boldly speckled desert songbird perched on thorny cactus or dry scrub",
    ],
    "Marsh_Wren": [
        "a photo of a Marsh Wren, a tiny plump rich cinnamon-brown wren with a crisp white eyebrow stripe and black-and-white striped upper back",
        "a photo of a Marsh Wren, a small wetland songbird clinging to vertical reeds with its short barred tail cocked sharply upward",
        "a photo of a Marsh Wren, a warm chestnut-sided tiny wren with slender sharp bill",
    ],
    "Common_Yellowthroat": [
        "a photo of a Common Yellowthroat, a small plump marsh warbler with a bold jet-black robber mask across its face and bright yellow throat",
        "a photo of a Common Yellowthroat, a compact olive-brown songbird with a crisp white border above its black mask and buffy belly",
        "a photo of a Common Yellowthroat, a vibrant yellow-throated perching bird hiding among wetland reeds and shrubs",
    ],
}


def clean_name(raw: str) -> str:
    return raw.replace("_", " ")


def main():
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/cub_kspr_probe")
    out_dir = probe_dir / "atlas_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((probe_dir / "cub_meta.json").read_text(encoding="utf-8"))
    cats_200 = meta["categories_200"]
    names_200 = [c["name"] for c in cats_200]
    b_idx = meta["base_indices"]
    n_idx = meta["novel_indices"]
    base_names = [names_200[i] for i in b_idx]
    novel_names = [names_200[i] for i in n_idx]

    tr = np.load(probe_dir / "cub_train_base_crops.npz")
    va = np.load(probe_dir / "cub_val_200_crops.npz")
    tr_f, tr_y = tr["feats"].astype(np.float32), tr["labels"].astype(np.int64)
    va_f, va_y = va["feats"].astype(np.float32), va["labels"].astype(np.int64)
    print(f"[CUB-200 Data] Base train crops: {tr_f.shape} ({len(b_idx)} Base classes) | Held-out val: {va_f.shape} ({len(n_idx)} Novel classes)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    # 1. Compute real visual centroids strictly on the 150 BASE classes (train2017 ONLY!)
    base_vis_centroids = {}
    for bi in b_idx:
        m = (tr_y == bi)
        c = tr_f[m].mean(axis=0)
        c /= np.linalg.norm(c)
        base_vis_centroids[names_200[bi]] = c

    # 2. Decompose all 200 species into domain-general biological/morphological factors
    species_factors = {n: infer_bird_factors(n) for n in names_200}

    # 3. STAGE 2 & 3: STRICTLY BASE-ONLY DIFFERENTIAL VISUAL LIFT ATLAS MINING
    factor_to_base = defaultdict(list)
    for bn in base_names:
        for f in species_factors[bn]:
            factor_to_base[f].append(bn)

    all_base_mat = np.stack([base_vis_centroids[bn] for bn in base_names], axis=0)  # (150, 512)
    base_name_to_pos = {bn: idx for idx, bn in enumerate(base_names)}

    correlation_atlas = {}
    for fac, b_list in sorted(factor_to_base.items()):
        if len(b_list) < 2:
            continue
        pos_ids = [base_name_to_pos[bn] for bn in b_list]
        neg_ids = [idx for idx in range(len(base_names)) if idx not in set(pos_ids)]
        pos_mat = all_base_mat[pos_ids]
        neg_mat = all_base_mat[neg_ids]

        cand_pats = BIRD_FACTOR_PATTERNS.get(fac, []) + GENERIC_BIRD_FILLERS
        pat_prompts = [f"a photo of a bird, {p}" for p in cand_pats]
        pat_embs = encode_texts_clip(model, pat_prompts, device)

        ranked = []
        for pat, emb in zip(cand_pats, pat_embs):
            pos_sim = float((pos_mat @ emb).mean())
            neg_sim = float((neg_mat @ emb).mean())
            lift = pos_sim - neg_sim
            ranked.append({
                "visual_pattern": pat,
                "atlas_weight_eq4": lift,
                "mean_base_vis_sim": pos_sim,
                "mean_neg_base_sim": neg_sim,
                "base_support_count": len(b_list),
            })
        ranked.sort(key=lambda x: x["atlas_weight_eq4"], reverse=True)
        correlation_atlas[fac] = {
            "num_base_classes": len(b_list),
            "base_classes": b_list,
            "ranked_visual_patterns": ranked,
        }

    (out_dir / "cub_correlation_atlas.json").write_text(json.dumps(correlation_atlas, indent=2), encoding="utf-8")
    n_pos = sum(1 for v in correlation_atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] > 0)
    n_neg = sum(1 for v in correlation_atlas.values() for e in v["ranked_visual_patterns"] if e["atlas_weight_eq4"] <= 0)
    print(f"[Atlas Mined] {len(correlation_atlas)} biological factors grounded on 150 Base species | {n_pos} positive-lift visual patterns kept, {n_neg} negative/generic rejected.")

    # Build R7 Shuffled Atlas (derangement)
    rng = random.Random(42)
    fkeys = sorted(correlation_atlas.keys())
    skeys = fkeys.copy()
    while any(a == b for a, b in zip(fkeys, skeys)):
        rng.shuffle(skeys)
    shuffled_atlas = {k: correlation_atlas[sk] for k, sk in zip(fkeys, skeys)}

    # =========================================================================
    # BUILD PROTOTYPES FOR ALL 200 CLASSES (FAIR SYMMETRIC COMPARISON!)
    # =========================================================================
    BIRD_TEMPLATES = [
        "a photo of a {}, a type of bird.",
        "a close-up photo of a {}, a type of bird.",
        "a wildlife photograph of a {} bird.",
        "a clear photo of a {} perched outdoors.",
        "a sharp photo of a {} bird in nature.",
        "a cropped photo of a {} bird.",
    ]

    # 0. Baseline: "a photo of a {name}, a type of bird."
    p_base_200 = encode_texts_clip(model, [f"a photo of a {clean_name(n)}, a type of bird." for n in names_200], device)

    # Multi-template baseline (symmetric across all 200 classes)
    p_tmpl_200 = np.zeros((200, 512), dtype=np.float32)
    for i, n in enumerate(names_200):
        e = encode_texts_clip(model, [t.format(clean_name(n)) for t in BIRD_TEMPLATES], device).mean(axis=0)
        p_tmpl_200[i] = e / np.linalg.norm(e)

    # 1. Direct-LLM (on 50 Novel classes, symmetric template on Base so no norm-bias cheating!)
    p_direct_pure_200 = p_base_200.copy()
    p_direct_tmpl_200 = p_tmpl_200.copy()
    for ni in n_idx:
        n = names_200[ni]
        e_d = encode_texts_clip(model, DIRECT_LLM_CUB_50[n], device).mean(axis=0)
        e_d /= np.linalg.norm(e_d)
        p_direct_pure_200[ni] = e_d
        e_dt = 0.5 * p_tmpl_200[ni] + 0.5 * e_d
        p_direct_tmpl_200[ni] = e_dt / np.linalg.norm(e_dt)

    # Helper to build Atlas-transferred text prototypes for all 200 classes (or Novel 50)
    def build_atlas_text(atlas_obj: dict, blend_tmpl: bool = True, fuse_direct: bool = False) -> np.ndarray:
        out = p_tmpl_200.copy() if blend_tmpl else p_base_200.copy()
        for ni in n_idx:
            n = names_200[ni]
            cn = clean_name(n)
            cands = []
            for fac in species_factors[n]:
                if fac in atlas_obj:
                    pos_edges = [e for e in atlas_obj[fac]["ranked_visual_patterns"] if e["atlas_weight_eq4"] > 0][:2]
                    for edge in pos_edges:
                        cands.append((f"a photo of a {cn}, {edge['visual_pattern']}", edge["atlas_weight_eq4"]))
            if not cands:
                continue
            # Sort by Atlas weight and take top 6
            cands.sort(key=lambda x: x[1], reverse=True)
            cands = cands[:6]
            texts = [t for t, _ in cands]
            weights = np.array([w for _, w in cands], dtype=np.float32)
            weights = weights / weights.sum()
            embs = encode_texts_clip(model, texts, device)
            e_a = (embs * weights[:, None]).sum(axis=0)
            e_a /= np.linalg.norm(e_a)

            if fuse_direct:
                e_d = encode_texts_clip(model, DIRECT_LLM_CUB_50[n], device).mean(axis=0)
                e_d /= np.linalg.norm(e_d)
                e_comb = 0.4 * p_tmpl_200[ni] + 0.3 * e_a + 0.3 * e_d
                out[ni] = e_comb / np.linalg.norm(e_comb)
            elif blend_tmpl:
                e_comb = 0.5 * p_tmpl_200[ni] + 0.5 * e_a
                out[ni] = e_comb / np.linalg.norm(e_comb)
            else:
                out[ni] = e_a
        return out

    p_shuf_tmpl_200 = build_atlas_text(shuffled_atlas, blend_tmpl=True, fuse_direct=False)
    p_atlas_pure_200 = build_atlas_text(correlation_atlas, blend_tmpl=False, fuse_direct=False)
    p_atlas_tmpl_200 = build_atlas_text(correlation_atlas, blend_tmpl=True, fuse_direct=False)
    p_stage5_fused_200 = build_atlas_text(correlation_atlas, blend_tmpl=True, fuse_direct=True)

    # =========================================================================
    # 5. BASE-GROUNDED VISUAL MANIFOLD TRANSFER (STRICTLY 150 BASE TRAIN CROPS!)
    # Computes the exact factor-level visual-to-text residual on Base classes:
    #   delta_f = mean_{b in Base(f)} (x_bar_b - t_b)
    # and transfers it to Novel species sharing factor f! ZERO novel image leakage!
    # =========================================================================
    # Global bird domain residual from 150 Base classes
    base_text_mat = p_tmpl_200[b_idx]  # (150, 512)
    global_delta = (all_base_mat - base_text_mat).mean(axis=0)

    # Factor-specific visual-to-text residual from 150 Base classes
    factor_delta = {}
    for fac, b_list in factor_to_base.items():
        if len(b_list) >= 2:
            pids = [base_name_to_pos[bn] for bn in b_list]
            factor_delta[fac] = (all_base_mat[pids] - base_text_mat[pids]).mean(axis=0)

    def apply_base_visual_calibration(p_in: np.ndarray, alpha_global: float = 0.25, alpha_fac: float = 0.25) -> np.ndarray:
        out = p_in.copy()
        for ni in n_idx:
            n = names_200[ni]
            f_deltas = [factor_delta[f] for f in species_factors[n] if f in factor_delta]
            v = out[ni] + alpha_global * global_delta
            if f_deltas:
                v = v + alpha_fac * np.mean(f_deltas, axis=0)
            out[ni] = v / np.linalg.norm(v)
        return out

    p_kspr_full_vis_200 = apply_base_visual_calibration(p_stage5_fused_200, alpha_global=0.15, alpha_fac=0.25)
    p_kspr_atlas_vis_200 = apply_base_visual_calibration(p_atlas_tmpl_200, alpha_global=0.15, alpha_fac=0.25)

    # =========================================================================
    # EVALUATION ON HELD-OUT val2017 (4,704 crops, 150 Base + 50 Novel)
    # =========================================================================
    print("\n" + "=" * 104)
    print("CUB-200-2011 CROSS-DOMAIN FINE-GRAINED BENCHMARK (150 Base -> 50 Novel, Held-out 4,704 val crops)")
    print("=" * 104)
    print(f"{'Method':46s} | {'Base T1':>7s} | {'Novel T1':>8s} | {'All T1':>7s} | {'Nov T5':>7s} | {'d(Novel)':>8s}")
    print("-" * 104)

    results = {}
    b0_nov = None
    for nm, mat in [
        ("0_Photo_Baseline (a photo of a {c}, bird)", p_base_200),
        ("1_MultiTemplate_Baseline (6 bird templates)", p_tmpl_200),
        ("2_Direct_LLM_Pure (No Base Img, No Atlas)", p_direct_pure_200),
        ("3_Direct_LLM+Tmpl (No Base Img, No Atlas)", p_direct_tmpl_200),
        ("4_R7_Shuffled_Atlas+Tmpl (Mismatched)", p_shuf_tmpl_200),
        ("5_KSPR_Text_Atlas_Pure (Base->Novel Only)", p_atlas_pure_200),
        ("6_KSPR_Text_Atlas+Tmpl (Base->Novel Only)", p_atlas_tmpl_200),
        ("7_KSPR_Stage5_Atlas+LLM (Pure Text)", p_stage5_fused_200),
        ("8_KSPR_Atlas+BaseVisCalib (Zero Novel Leak)", p_kspr_atlas_vis_200),
        ("9_KSPR_Stage5+BaseVisCalib (Zero Novel Leak)", p_kspr_full_vis_200),
    ]:
        r = eval_score_matrix(va_f @ mat.T, va_y, b_idx, n_idx)
        nov = r["novel"]["macro_top1"]
        if b0_nov is None:
            b0_nov = nov
        results[nm] = {
            "base_top1": r["base"]["macro_top1"],
            "novel_top1": nov,
            "all_top1": r["all"]["macro_top1"],
            "novel_top5": r["novel"]["macro_top5"],
            "novel_margin": r["novel"]["mean_margin"],
        }
        print(
            f"{nm:46s} | {r['base']['macro_top1']:6.2f}% | {nov:7.2f}% | "
            f"{r['all']['macro_top1']:6.2f}% | {r['novel']['macro_top5']:6.2f}% | {nov-b0_nov:+7.2f}%"
        )

    # Also evaluate STRICT NOVEL-ONLY (50-way) accuracy so there is ZERO Base-vs-Novel norm asymmetry!
    print("\n" + "=" * 104)
    print("STRICT 50-WAY NOVEL-ONLY CLASSIFICATION (Zero Base/Novel Norm Asymmetry!)")
    print("=" * 104)
    nov_mask_va = np.isin(va_y, n_idx)
    va_f_nov = va_f[nov_mask_va]
    n_idx_map = {orig: i for i, orig in enumerate(n_idx)}
    va_y_nov = np.array([n_idx_map[y] for y in va_y[nov_mask_va]], dtype=np.int64)

    b0_50 = None
    for nm, mat in [
        ("0_Photo_Baseline (a photo of a {c}, bird)", p_base_200),
        ("1_MultiTemplate_Baseline (6 bird templates)", p_tmpl_200),
        ("2_Direct_LLM_Pure (No Base Img, No Atlas)", p_direct_pure_200),
        ("3_Direct_LLM+Tmpl (No Base Img, No Atlas)", p_direct_tmpl_200),
        ("4_R7_Shuffled_Atlas+Tmpl (Mismatched)", p_shuf_tmpl_200),
        ("5_KSPR_Text_Atlas_Pure (Base->Novel Only)", p_atlas_pure_200),
        ("6_KSPR_Text_Atlas+Tmpl (Base->Novel Only)", p_atlas_tmpl_200),
        ("7_KSPR_Stage5_Atlas+LLM (Pure Text)", p_stage5_fused_200),
        ("8_KSPR_Atlas+BaseVisCalib (Zero Novel Leak)", p_kspr_atlas_vis_200),
        ("9_KSPR_Stage5+BaseVisCalib (Zero Novel Leak)", p_kspr_full_vis_200),
    ]:
        p50 = mat[n_idx]
        preds = (va_f_nov @ p50.T).argmax(axis=1)
        acc = 100.0 * (preds == va_y_nov).mean()
        if b0_50 is None:
            b0_50 = acc
        results[nm]["novel_50way_top1"] = float(acc)
        print(f"{nm:46s} | Novel 50-way Top-1 = {acc:6.2f}% ({acc-b0_50:+6.2f}%)")

    (out_dir / "cub_kspr_vs_direct_llm_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_dir / 'cub_kspr_vs_direct_llm_results.json'}")


if __name__ == "__main__":
    main()
