# -*- coding: utf-8 -*-
"""
Revised Figure 3 (R3-4): Qualitative comparison on ZSFooD built directly from the
original local plotting code:
  /22liushoulong/first-paper-codes/ovfoodD_simple_VLM_nameprompt_cfcr/paper/draw_boxes.py
  /22liushoulong/first-paper-codes/ovfoodD_simple_VLM_nameprompt_cfcr/paper/stitch_results.py

Upgrades for Reviewer 3 #4 while preserving the exact original 5 tray scenes,
real model prediction JSONs, and semi-transparent green/red overlay aesthetic:
  1. Adds a dedicated Ground Truth row at the top (5 rows x 5 columns).
  2. Eliminates wasted outer whitespace and renders crisp vector PDF labels at
     enlarged font size with automatic wrapping & collision avoidance.
  3. Distinguishes correct vs. misclassified predictions clearly via solid vs.
     dashed borders + compact cross marker ('x') for misclassifications.
  4. Aligns row labels with manuscript terminology:
     Ground Truth / Class-Name / LLM Prompt / LVLM Prompt / KSPR (Ours).
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from PIL import Image


# ============================= Configuration =============================

MODEL_CONFIGS = [
    (
        "/22liushoulong/first-paper-codes/ovfoodD_simple_origin_prompt_cfcr/output/"
        "coco_ovd_PIS_origin_cfcr/inference_coco_generalized_zeroshot_val/coco_instances_results.json",
        "Class-Name",
    ),
    (
        "/22liushoulong/first-paper-codes/ovfoodD_simple_LLM_cfcr/output/"
        "coco_ovd_PIS_LLM_cfcr/inference_coco_generalized_zeroshot_val/coco_instances_results.json",
        "LLM Prompt",
    ),
    (
        "/22liushoulong/first-paper-codes/ovfoodD_simple_vlm_prompt_cfcr/output/"
        "coco_ovd_PIS_vlm_prompt_cfcr/inference_coco_generalized_zeroshot_val/coco_instances_results.json",
        "LVLM Prompt",
    ),
    (
        "/22liushoulong/first-paper-codes/ovfoodD_simple_VLM_nameprompt_cfcr/output/"
        "coco_ovd_PIS_vlm_name_prompt_cfcr/inference_coco_generalized_zeroshot_val/coco_instances_results.json",
        "KSPR (Ours)",
    ),
]

GT_ANNOTATION_FILE = "/22liushoulong/datasets/ZSFooD2/annotations/instances_val2017.json"
IMAGE_DIRECTORY = "/22liushoulong/datasets/ZSFooD2/val2017/"

TARGET_IMAGES = [
    "3_0_19__20201015_180435.jpg",
    "2_0_1__8307_1171307853.jpg",
    "3_0_20__7232_3298201939.jpg",
    "2_0_4_-10-20 125824_3506262608.jpg",
    "jsy_IMG_20200826_184612.jpg",
]

CONFIDENCE_THRESHOLD = 0.0
TOP_K_PER_IMAGE = 20
IOU_MATCHING_THRESHOLD = 0.5

COCO_UNSEEN_CLS = {
    'fried cauliflower', 'noodle', 'supreme pizza', 'seaweed and egg soup', 'sweet and sour pork ribs',
    'fried mushrooms', 'fried potato slices', 'vegetable bag', 'fried rice', 'celery tofu',
    'chinese cabbage and vermicelli', 'green vegetables and mushrooms', 'millet congee',
    'dry-pot potato chips', 'spring onion rolls', 'boiled cabbage', 'roasted duck', 'wonton',
    'stewed noodles', 'egg soup', 'seafood rice', 'baozi stuffed with red bean paste',
    'marinated beef', 'steamed bread with brown sugar', 'fried chicken wings', 'popcorn chicken',
    'seaweed soup', 'mizone sports beverage', 'chicken with pepper', 'large meatball',
    'orleans chicken wings', 'sauteed shrimps', 'breakfast rolls', 'noodles with chicken sauce',
    'roast chicken', 'noodles with scallion oil', 'grilled duck', 'chicken blocks',
    'cold mixed vermicelli', 'apple', 'crispy cod stick', 'egg & vegetable soup', 'egg cakes', 'congee'
}

# Colors matching original green/red overlay aesthetic, tuned slightly richer for print clarity
SEEN_COLOR = "#1E9E35"
UNSEEN_COLOR = "#E02424"
WRONG_BORDER_COLOR = "#FFD400"   # high-contrast gold dashed outline + dark pill border for errors

OUT_DIR = Path("/22liushoulong/first_paper/docs/revision/figures")
OUT_PDF = OUT_DIR / "Fig_R3_4_Figure3_Redrawn_With_GT.pdf"
OUT_PNG = OUT_DIR / "Fig_R3_4_Figure3_Redrawn_With_GT.png"


# ============================= Helper Functions =============================

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    unionArea = float(boxAArea + boxBArea - interArea)
    return interArea / unionArea if unionArea > 0 else 0.0


def format_label(name, is_wrong=False):
    """Wrap long class names cleanly to prevent horizontal collisions between adjacent dishes."""
    # Custom clean line breaks for multi-word dishes that sit close to neighbors
    wrap_map = {
        "orleans chicken wings": "orleans\nchicken wings",
        "braised pork in brown sauce": "braised pork\nin brown sauce",
        "cabbage rice noodles": "cabbage rice\nnoodles",
        "sweet potato lele": "sweet potato\nlele",
        "stir-fried noodles": "stir-fried\nnoodles",
        "taiwan rice roll": "taiwan\nrice roll",
        "beef jerky rice": "beef jerky\nrice",
    }
    return wrap_map.get(name, name)


def select_model_boxes_for_image(gt_annos, raw_dets):
    """Exact matching logic from the original draw_boxes.py, plus GT match flag."""
    high_conf = [d for d in raw_dets if d['score'] >= CONFIDENCE_THRESHOLD]
    high_conf.sort(key=lambda x: x['score'], reverse=True)
    initial_dets = high_conf[:TOP_K_PER_IMAGE] if TOP_K_PER_IMAGE > 0 else high_conf

    kept = []
    seen_keys = set()
    for gt in gt_annos:
        gt_box = gt['bbox']
        gt_cat_id = gt['category_id']
        overlapping = [p for p in initial_dets if calculate_iou(gt_box, p['bbox']) > IOU_MATCHING_THRESHOLD]
        if not overlapping:
            continue
        class_match = [p for p in overlapping if p['category_id'] == gt_cat_id]
        if class_match:
            best = max(class_match, key=lambda x: x['score'])
            is_correct = True
        else:
            best = max(overlapping, key=lambda x: x['score'])
            is_correct = False
        key = (tuple(best['bbox']), best['category_id'])
        if key not in seen_keys:
            seen_keys.add(key)
            kept.append({
                "bbox": best["bbox"],
                "category_id": best["category_id"],
                "is_correct": is_correct,
                "gt_category_id": gt_cat_id,
            })
    return kept


def get_label_anchor(img_idx, bbox, cat_name, img_w, img_h):
    """
    Compute clean (x, y, ha, va) inside/above the box so labels never collide across
    adjacent dishes and never clip outside the 1333x800 frame.
    """
    x, y, w, h = bbox
    cx = x + w / 2.0

    # Default: slightly above top-left of box, clamped inside image
    lx = max(16.0, min(x + 6.0, img_w - 260.0))
    ly = max(14.0, y - 6.0)
    ha = "left"
    va = "top"

    # Per-scene micro-adjustments for known tight neighbors in the 5 original ZSFooD trays
    if img_idx == 0:
        # Image 1: bottom-left (orleans chicken wings / braised pork) vs bottom-right (breakfast rolls / steamed buns)
        if y > 400 and cx < 640:
            # Anchor lower-left box label at top-left, slightly left
            lx = max(16.0, x - 20.0)
            ly = y - 10.0
        elif y > 400 and cx >= 640:
            # Anchor lower-right box label at top-right of its box to create clear gap!
            lx = min(img_w - 18.0, x + w - 8.0)
            ly = y - 10.0
            ha = "right"
        elif y <= 400 and cx >= 600:
            # popcorn chicken: right-aligned at top-right so it doesn't touch pumpkin congee
            lx = min(img_w - 18.0, x + w - 8.0)
            ly = max(16.0, y - 12.0)
            ha = "right"
    elif img_idx == 1:
        # Image 2: fruit pizza (top-left), steak (center), salad (top-right), stir-fried noodles (bot-left), supreme pizza (bot-right)
        if cat_name == "steak":
            lx = x + w * 0.50
            ly = y + 10.0
            ha = "center"
        elif y < 200 and cx > 700:
            lx = min(img_w - 18.0, x + w - 8.0)
            ly = max(16.0, y - 10.0)
            ha = "right"
        elif y > 400 and cx > 700:
            lx = min(img_w - 18.0, x + w - 8.0)
            ly = y - 12.0
            ha = "right"
    elif img_idx == 2:
        # Image 3: 2x3 tidy bento tray — center-align each dish label cleanly over its bowl!
        lx = max(16.0, min(cx, img_w - 16.0))
        ly = max(14.0, y - 12.0)
        ha = "center"
    elif img_idx == 3:
        # Image 4: seafood rice (top-left), filet steak (right), fried shrimp (mid-left), sweet potato lele (bot-mid)
        if y < 200 and cx < 550:
            lx = max(16.0, x + 6.0)
            ly = max(14.0, y - 8.0)
        elif y < 200 and cx >= 550:
            lx = min(img_w - 18.0, x + w - 8.0)
            ly = max(14.0, y - 8.0)
            ha = "right"
        elif y >= 250 and cx < 380:
            lx = max(16.0, x)
            ly = y + h - 8.0
            va = "bottom"
        else:
            # sweet potato lele: place cleanly near bottom-center of its plate
            lx = x + w * 0.52
            ly = y + h - 8.0
            ha = "center"
            va = "bottom"
    elif img_idx == 4:
        # Image 5: 3 plates on top row + 2 plates on bottom row — wide clean separation
        if y < 300:
            ly = max(14.0, y - 14.0)
            va = "top"
            if cx < 420:
                lx = 18.0
                ha = "left"
            elif cx > 850:
                lx = img_w - 18.0
                ha = "right"
            else:
                lx = cx
                ha = "center"
        else:
            lx = max(20.0, min(cx, img_w - 20.0))
            ly = min(img_h - 16.0, y + h - 6.0)
            ha = "center"
            va = "bottom"

    return lx, ly, ha, va


def draw_panel(ax, img, items, category_map, img_idx, is_gt_row=False):
    ax.imshow(img)
    img_w, img_h = img.size

    # First pass: draw all filled boxes & borders so labels always sit cleanly on top
    for item in items:
        x, y, w, h = item["bbox"]
        cat_name = category_map.get(item["category_id"], f"ID:{item['category_id']}")
        color = UNSEEN_COLOR if cat_name in COCO_UNSEEN_CLS else SEEN_COLOR
        is_wrong = (not is_gt_row) and (not item.get("is_correct", True))

        # Semi-transparent fill (exact signature style from original draw_boxes.py)
        fill_rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=0,
            edgecolor="none",
            facecolor=color,
            alpha=0.23,
            zorder=2,
        )
        ax.add_patch(fill_rect)

        # Crisp border: solid for GT & correct predictions; dashed gold+color double-stroke for misclassifications
        if is_wrong:
            border_bg = patches.Rectangle(
                (x, y), w, h,
                linewidth=2.8,
                edgecolor=color,
                facecolor="none",
                linestyle="-",
                alpha=0.90,
                zorder=3,
            )
            ax.add_patch(border_bg)
            border_dash = patches.Rectangle(
                (x, y), w, h,
                linewidth=2.4,
                edgecolor=WRONG_BORDER_COLOR,
                facecolor="none",
                linestyle=(0, (4, 3)),
                alpha=1.0,
                zorder=4,
            )
            ax.add_patch(border_dash)
        else:
            border_rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=2.2,
                edgecolor=color,
                facecolor="none",
                alpha=0.95,
                zorder=3,
            )
            ax.add_patch(border_rect)

    # Second pass: draw crisp vector text labels
    for item in items:
        bbox = item["bbox"]
        cat_name = category_map.get(item["category_id"], f"ID:{item['category_id']}")
        color = UNSEEN_COLOR if cat_name in COCO_UNSEEN_CLS else SEEN_COLOR
        is_wrong = (not is_gt_row) and (not item.get("is_correct", True))

        label_text = format_label(cat_name, is_wrong=is_wrong)
        lx, ly, ha, va = get_label_anchor(img_idx, bbox, cat_name, img_w, img_h)

        bbox_style = dict(
            boxstyle="round,pad=0.22,rounding_size=0.12",
            facecolor=color,
            alpha=0.90,
            edgecolor=WRONG_BORDER_COLOR if is_wrong else "white",
            linewidth=1.3 if is_wrong else 0.6,
        )

        ax.text(
            lx, ly,
            label_text,
            color="#FFFDF0" if is_wrong else "white",
            fontsize=11.6,
            fontweight="bold",
            ha=ha,
            va=va,
            linespacing=0.94,
            bbox=bbox_style,
            zorder=6,
            clip_on=True,
        )

    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CCCCCC" if not is_gt_row else "#333333")
        sp.set_linewidth(0.8 if not is_gt_row else 1.4)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading GT annotations...")
    with open(GT_ANNOTATION_FILE, "r") as f:
        gt_data = json.load(f)

    category_map = {c["id"]: c["name"] for c in gt_data["categories"]}
    image_map = {i["file_name"]: i["id"] for i in gt_data["images"]}
    target_ids = [image_map[fn] for fn in TARGET_IMAGES]
    target_id_set = set(target_ids)

    gt_by_img = defaultdict(list)
    for anno in gt_data["annotations"]:
        if anno["image_id"] in target_id_set:
            gt_by_img[anno["image_id"]].append(anno)

    # Load images once
    images = [Image.open(os.path.join(IMAGE_DIRECTORY, fn)).convert("RGB") for fn in TARGET_IMAGES]

    # Load model predictions for the 5 target images
    rows = []
    # Row 0: Ground Truth
    gt_row_items = []
    for iid in target_ids:
        gt_row_items.append([
            {"bbox": a["bbox"], "category_id": a["category_id"], "is_correct": True}
            for a in gt_by_img[iid]
        ])
    rows.append(("Ground Truth", gt_row_items, True))

    # Rows 1..4: Four real detector models
    for json_path, row_title in MODEL_CONFIGS:
        print(f"Loading predictions for {row_title}: {json_path}")
        with open(json_path, "r") as f:
            dets = json.load(f)
        det_by_img = defaultdict(list)
        for d in dets:
            if d["image_id"] in target_id_set:
                det_by_img[d["image_id"]].append(d)

        row_items = []
        for iid in target_ids:
            row_items.append(select_model_boxes_for_image(gt_by_img[iid], det_by_img[iid]))
        rows.append((row_title, row_items, False))

    # Build crisp 5x5 vector figure with tight layout and zero wasted margins
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    n_rows = len(rows)
    n_cols = len(TARGET_IMAGES)

    # Each image is 1333x800 (aspect = 1.666). Make panel width=4.6 in -> height=2.76 in
    fig_w = 24.2
    fig_h = 15.1
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    # Clean top margin for legend only (no Tray Scene titles), plus subtle gap after Ground Truth row
    gs = fig.add_gridspec(
        nrows=n_rows,
        ncols=n_cols,
        left=0.036,
        right=0.996,
        top=0.946,
        bottom=0.014,
        wspace=0.020,
        hspace=0.042,
    )

    row_axes_y = []
    for r_idx, (row_title, row_items, is_gt) in enumerate(rows):
        row_axes = []
        for c_idx in range(n_cols):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            draw_panel(ax, images[c_idx], row_items[c_idx], category_map, c_idx, is_gt_row=is_gt)
            row_axes.append(ax)

        # Shift prediction rows (Rows 1..4) slightly downward to open a crisp gap beneath GT
        if r_idx >= 1:
            for ax in row_axes:
                pos = ax.get_position()
                ax.set_position([pos.x0, pos.y0 - 0.008, pos.width, pos.height])

        pos0 = row_axes[0].get_position()
        y_center = pos0.y0 + pos0.height / 2.0
        row_axes_y.append((r_idx, row_title, y_center, is_gt))

        # Subtle horizontal separator line between Ground Truth and prediction rows
        if r_idx == 0:
            sep_y = pos0.y0 - 0.0085
            fig.add_artist(
                Line2D(
                    [0.006, 0.996], [sep_y, sep_y],
                    transform=fig.transFigure,
                    color="#555555",
                    linewidth=1.3,
                    linestyle="--",
                    alpha=0.80,
                )
            )

    # Left rotated row labels (large, crisp, bold)
    for r_idx, row_title, y_center, is_gt in row_axes_y:
        is_ours = (row_title == "KSPR (Ours)")
        txt_color = "#111111" if (is_gt or is_ours) else "#222222"
        fig.text(
            0.017,
            y_center,
            row_title,
            rotation=90,
            va="center",
            ha="center",
            fontsize=15.0 if (is_gt or is_ours) else 14.0,
            fontweight="bold",
            color=txt_color,
        )

    # Clean, concise single-line top legend bar (no cross marker)
    legend_handles = [
        patches.Patch(facecolor=SEEN_COLOR, edgecolor=SEEN_COLOR, alpha=0.35, linewidth=2.0, label="Green: Seen (Base) Category"),
        patches.Patch(facecolor=UNSEEN_COLOR, edgecolor=UNSEEN_COLOR, alpha=0.35, linewidth=2.0, label="Red: Unseen (Novel) Category"),
        Line2D([0], [0], color="#333333", lw=2.6, linestyle="-", label="Solid Border: Correct"),
        Line2D([0], [0], color=WRONG_BORDER_COLOR, lw=2.8, linestyle=(0, (4, 2.5)), label="Yellow Dashed Border: Misclassified"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.516, 0.992),
        ncol=4,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=13.5,
        handlelength=2.4,
        columnspacing=2.0,
        borderpad=0.45,
    )

    print(f"Saving vector PDF -> {OUT_PDF}")
    fig.savefig(OUT_PDF, dpi=300)
    print(f"Saving high-res PNG -> {OUT_PNG}")
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print("Done!")


if __name__ == "__main__":
    main()
