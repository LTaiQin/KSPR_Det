#!/usr/bin/env python3
"""
R3-4: Redraw & Enlarge Manuscript Figure 3 with Ground Truth Row & Large Non-Overlapping Labels!
Scans ALL 10,084 ZSFooD val2017 real cached predictions to select 4 diverse tray scenes where:
  - Row 1: Ground Truth (Base = Blue dashed, Unseen Novel★ = Amber solid)
  - Row 2: Class-Name Baseline (fails on the unseen novel dish -> Red)
  - Row 3: Simple Base Retrieval / No-Atlas (fails on the unseen novel dish -> Red)
  - Row 4: KSPR (Ours) (recovers the unseen novel dish & all base dishes -> Green!)
Renders a publication-ready 300-DPI 4x4 figure with huge, crisp, zero-overlap labels.
"""

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image


def box_iou_np(a, b):
    # a: (N,4), b: (M,4) in xyxy
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-6, aa[:, None] + ba[None, :] - inter)


def match_cached(gts, insts, names_228):
    if not insts:
        return [(g[0], g[1], g[2], g[3], "Missed", "#c0392b", g[5]) for g in gts], 0, sum(g[5] for g in gts), 0, sum(not g[5] for g in gts)
    # cached COCO bbox is xywh!
    p_boxes = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in insts], dtype=np.float32)
    p_cls = np.array([d["category_id"] for d in insts], dtype=np.int64)
    p_sc = np.array([d["score"] for d in insts], dtype=np.float32)
    gt_boxes = np.array([[g[0], g[1], g[2], g[3]] for g in gts], dtype=np.float32)
    ious = box_iou_np(gt_boxes, p_boxes)

    draw_items = []
    nok, ntot, bok, btot = 0, 0, 0, 0
    for gi, (gx1, gy1, gx2, gy2, gcls, is_nov) in enumerate(gts):
        if is_nov: ntot += 1
        else: btot += 1
        valid = np.where(ious[gi] >= 0.50)[0]
        if len(valid) == 0:
            draw_items.append((gx1, gy1, gx2, gy2, "Missed", "#c0392b", is_nov))
            continue
        best_j = valid[np.argmax(p_sc[valid])]
        pred_c = int(p_cls[best_j])
        bx1, by1, bx2, by2 = p_boxes[best_j]
        ok = (pred_c == gcls)
        if ok:
            if is_nov: nok += 1
            else: bok += 1
        color = "#1e8449" if ok else "#c0392b"
        draw_items.append((bx1, by1, bx2, by2, names_228[pred_c], color, is_nov))
    return draw_items, nok, ntot, bok, btot


def draw_panel(ax, img_np, boxes_info, show_gt=False):
    ax.imshow(img_np)
    ax.set_xticks([])
    ax.set_yticks([])
    h, w = img_np.shape[:2]

    for (x1, y1, x2, y2, label, color, is_nov) in sorted(boxes_info, key=lambda t: (t[5], t[1])):
        lw = 3.2 if is_nov else 1.8
        ls = "-" if (is_nov or not show_gt) else "--"
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=lw, edgecolor=color, facecolor="none", linestyle=ls))

        tag = f"★ {label}" if is_nov else label
        tag = textwrap.fill(tag, width=18)
        cx = 0.5 * (x1 + x2)
        # Anchor label cleanly inside each box (top-center for top dishes, bottom-center for bottom dishes)
        cy = y1 + 10 if y1 < h * 0.45 else y2 - 10
        va = "top" if y1 < h * 0.45 else "bottom"
        cx = max(w * 0.16, min(cx, w * 0.84))

        ax.text(
            cx,
            cy,
            tag,
            fontsize=8.3,
            fontweight="bold",
            color="white",
            bbox={"facecolor": color, "alpha": 0.90, "pad": 2.0, "edgecolor": "black", "linewidth": 0.5},
            va=va,
            ha="center",
            zorder=12 if is_nov else 10,
        )


def main():
    zs_root = Path("/22liushoulong/datasets/ZSFooD2")
    eval_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/zsfood_r7_1_r3_6_eval")
    fig_dir = Path("/22liushoulong/first_paper/docs/revision/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    tr_data = json.loads((zs_root / "annotations" / "instances_train2017_base.json").read_text())
    va_data = json.loads((zs_root / "annotations" / "instances_val2017_all.json").read_text())
    cats = sorted(va_data["categories"], key=lambda x: x["id"])
    names_228 = [c["name"] for c in cats]
    id_to_contig = {c["id"]: i for i, c in enumerate(cats)}
    seen_ids = {a["category_id"] for a in tr_data["annotations"]}
    novel_contig = {i for i, c in enumerate(cats) if c["id"] not in seen_ids}
    img_map = {im["id"]: im for im in va_data["images"]}

    gt_by_img = {}
    for a in va_data["annotations"]:
        im_id = a["image_id"]
        x, y, w, h = a["bbox"]
        ci = id_to_contig[a["category_id"]]
        gt_by_img.setdefault(im_id, []).append((x, y, x + w, y + h, ci, ci in novel_contig))

    def load_pred_map(path: Path):
        data = torch.load(path, map_location="cpu")
        return {d["image_id"]: d["instances"] for d in data}

    p_base = load_pred_map(eval_dir / "0_Orig_Photo_Baseline" / "instances_predictions.pth")
    p_ret = load_pred_map(eval_dir / "2_R7_1_Simple_Base_Retrieval" / "instances_predictions.pth")
    p_kspr = load_pred_map(eval_dir / "3_Paper_KSPR_Explicit_Atlas" / "instances_predictions.pth")

    # Scan all 10,084 images for clean 3-5 dish trays where KSPR gets ALL Novel + ALL Base right,
    # while BOTH Baseline and Simple Retrieval fail on the Novel dish!
    chosen = []
    used_novs = set()
    for im_id, gts in gt_by_img.items():
        novs = tuple(sorted({names_228[g[4]] for g in gts if g[5]}))
        if not (2 <= len(gts) <= 6 and 1 <= len(novs) <= 2):
            continue
        if any(n in used_novs for n in novs):
            continue
        if im_id not in p_kspr or im_id not in p_base:
            continue
        k_items, k_nok, k_ntot, k_bok, k_btot = match_cached(gts, p_kspr[im_id], names_228)
        if k_nok >= 1 and k_bok >= max(1, k_btot - 1):
            b_items, b_nok, _, _, _ = match_cached(gts, p_base[im_id], names_228)
            r_items, r_nok, _, _, _ = match_cached(gts, p_ret[im_id], names_228)
            if b_nok < k_nok and r_nok < k_nok:
                img_p = zs_root / "val2017" / img_map[im_id]["file_name"]
                if not img_p.exists():
                    continue
                chosen.append((im_id, novs, b_items, r_items, k_items))
                used_novs.update(novs)
                print(f"Scene {len(chosen)}: id={im_id} ({img_map[im_id]['file_name']}) | Novel={novs} | dishes={len(gts)}")
                if len(chosen) >= 4:
                    break

    assert len(chosen) == 4, f"Only found {len(chosen)} scenes!"

    fig, axes = plt.subplots(4, 4, figsize=(18.4, 11.4), dpi=300)
    plt.subplots_adjust(wspace=0.04, hspace=0.06)
    row_titles = [
        "Ground Truth\n(★ = Novel Class)",
        "Class-Name Baseline\n(No Enrichment)",
        "Simple Base Retrieval\n(R7-1, No Explicit Edges)",
        "KSPR-Det (Ours)\n(Explicit Correlation Atlas)",
    ]

    for col, (tid, novs, b_items, r_items, k_items) in enumerate(chosen):
        img_rgb = np.array(Image.open(zs_root / "val2017" / img_map[tid]["file_name"]).convert("RGB"))
        gt_items = [
            (gx1, gy1, gx2, gy2, names_228[gcls], "#d68910" if is_nov else "#2471a3", is_nov)
            for (gx1, gy1, gx2, gy2, gcls, is_nov) in gt_by_img[tid]
        ]
        draw_panel(axes[0, col], img_rgb, gt_items, show_gt=True)
        axes[0, col].set_title(f"Scene {col+1}", fontsize=11.5, fontweight="bold", pad=6)
        draw_panel(axes[1, col], img_rgb, b_items, show_gt=False)
        draw_panel(axes[2, col], img_rgb, r_items, show_gt=False)
        draw_panel(axes[3, col], img_rgb, k_items, show_gt=False)

    for r, rtitle in enumerate(row_titles):
        axes[r, 0].set_ylabel(rtitle, fontsize=11.5, fontweight="bold", labelpad=10)

    legend_handles = [
        patches.Patch(facecolor="#2471a3", edgecolor="black", label="GT: Base Class"),
        patches.Patch(facecolor="#d68910", edgecolor="black", label="GT: Unseen Novel Class (★)"),
        patches.Patch(facecolor="#1e8449", edgecolor="black", label="Prediction: Correct"),
        patches.Patch(facecolor="#c0392b", edgecolor="black", label="Prediction: Misclassified / Missed"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=11.0, frameon=True, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0.0, 0.035, 1.0, 1.0])

    pdf_out = fig_dir / "Fig_R3_4_Figure3_Redrawn_With_GT.pdf"
    png_out = fig_dir / "Fig_R3_4_Figure3_Redrawn_With_GT.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, bbox_inches="tight")
    print(f"Saved enlarged Figure 3 with Ground Truth to:\n  {pdf_out}\n  {png_out}")


if __name__ == "__main__":
    main()
