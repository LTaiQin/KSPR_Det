#!/usr/bin/env python3
"""
Redesigned Publication-Quality Figure 6 (R3-5: Direct Evaluation of Unseen Prototype Quality)
Nature / CVPR / Pattern Recognition Editorial Aesthetic:
  - Panel (a): Raincloud-hybrid distribution (jittered class points + refined shaded
    boxplots + subtle highlight column behind KSPR + smooth mean trajectory with pill callouts)
    with ZERO internal reviewer IDs in labels.
  - Panel (b): Sleek alternating-stripe dumbbell arrow gain chart (Class-Name -> KSPR)
    with crisp full dish names (zero truncation) and emerald delta pills.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np


def pretty_dish_name(raw: str) -> str:
    special = {
        "boned, sliced Hainan-style chicken with marinated rice": "Hainan Chicken Rice",
        "hot and sour, fish and vegetable ragout": "Fish & Veg Ragout",
        "salt & pepper fried shrimp with shell": "Salt & Pepper Shrimp",
        "seasoned beef with potatoes": "Seasoned Beef & Potato",
        "goya chanpuru": "Goya Chanpuru",
        "hambarg steak": "Hamburg Steak",
        "tensin noodle": "Tenshin Noodle",
        "pork loin cutlet": "Pork Loin Cutlet",
        "eels on rice": "Eels on Rice",
    }
    if raw in special:
        return special[raw]
    return raw.title()


def main():
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/uecfood_kspr_probe")
    atlas_dir = probe_dir / "atlas_results"
    fig_dir = Path("/22liushoulong/first_paper/docs/revision/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((probe_dir / "meta.json").read_text())
    names = [c["name"] for c in meta["categories"]]
    n_idx = meta["novel_indices"]
    va = np.load(probe_dir / "val_all_crops.npz")
    va_f, va_y = va["feats"].astype(np.float32), va["labels"].astype(np.int64)

    valid_n_idx = []
    oracle_list = []
    for ni in n_idx:
        m = (va_y == ni)
        if m.sum() > 0:
            c = va_f[m].mean(axis=0)
            c /= np.linalg.norm(c)
            valid_n_idx.append(ni)
            oracle_list.append(c)
    oracle_mat = np.stack(oracle_list, axis=0)
    valid_names = [names[i] for i in valid_n_idx]

    # Curated, harmonious editorial palette (NO reviewer tags!)
    methods = [
        ("Class-Name\nBaseline", atlas_dir / "uec256_photo_baseline.npy", "#64748B", "#CBD5E1"),
        ("Shuffled\nAtlas", atlas_dir / "uec256_r7_shuffled_atlas.npy", "#C2414B", "#F5B7BC"),
        ("Simple Base\nRetrieval", atlas_dir / "uec256_r7_1_simple_retrieval.npy", "#D97706", "#FDE0A6"),
        ("Direct-LLM\n(No Atlas)", atlas_dir / "uec256_direct_llm.npy", "#2563EB", "#BFDBFE"),
        ("KSPR\n(Ours)", atlas_dir / "uec256_kspr_stage5_final.npy", "#059669", "#A7F3D0"),
    ]

    cos_distributions = {}
    for label, npy_p, _, _ in methods:
        mat = np.load(npy_p).astype(np.float32)[valid_n_idx]
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        sim_mat = mat @ oracle_mat.T
        cos_distributions[label] = np.diag(sim_mat)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.2), facecolor="white",
        gridspec_kw={"width_ratios": [1.05, 1.12], "wspace": 0.34},
    )

    SLATE_DARK = "#1E293B"
    SLATE_MID = "#475569"
    GRID_COLOR = "#E2E8F0"

    # -------------------------------------------------------------------------
    # Panel (a): Raincloud-Style Box + Jittered Strip + Mean Trajectory
    # -------------------------------------------------------------------------
    labels = [m[0] for m in methods]
    stroke_cols = [m[2] for m in methods]
    fill_cols = [m[3] for m in methods]
    data = [cos_distributions[l] for l in labels]
    x_positions = np.arange(1, len(labels) + 1)

    # Subtle vertical highlight behind KSPR (Ours)
    ax1.axvspan(4.56, 5.44, color="#ECFDF5", alpha=0.85, zorder=0)

    # Jittered individual novel-class observations (51 valid novel classes)
    rng = np.random.default_rng(42)
    for xi, d, sc in zip(x_positions, data, stroke_cols):
        jitter = rng.uniform(-0.18, 0.18, size=len(d))
        ax1.scatter(
            xi + jitter, d,
            s=16, color=sc, alpha=0.30, edgecolors="none", zorder=2,
        )

    # Refined boxplots on top
    bp = ax1.boxplot(
        data,
        positions=x_positions,
        patch_artist=True,
        widths=0.46,
        showfliers=False,
        medianprops={"color": SLATE_DARK, "linewidth": 1.8},
        whiskerprops={"color": SLATE_MID, "linewidth": 1.15},
        capprops={"color": SLATE_MID, "linewidth": 1.15},
        zorder=3,
    )
    for patch, fc, sc in zip(bp["boxes"], fill_cols, stroke_cols):
        patch.set_facecolor(fc)
        patch.set_alpha(0.72)
        patch.set_edgecolor(sc)
        patch.set_linewidth(1.6)

    # Mean trajectory + crisp floating callout badges
    means = [float(d.mean()) for d in data]
    ax1.plot(x_positions, means, color=SLATE_DARK, linestyle="--", linewidth=1.2, alpha=0.75, zorder=4)
    for i, (mval, sc, fc) in enumerate(zip(means, stroke_cols, fill_cols), 1):
        is_ours = (i == len(means))
        ax1.scatter(
            [i], [mval],
            color=sc, edgecolor="white", s=90 if is_ours else 64,
            marker="D", linewidth=1.3, zorder=5,
        )
        # Place clean floating mean pill above the 75th percentile or above whisker nicely
        q75 = float(np.percentile(data[i - 1], 75))
        y_txt = max(q75 + 0.008, mval + 0.015)
        ax1.text(
            i, y_txt, f"{mval:.4f}",
            ha="center", va="bottom",
            fontsize=8.6 if is_ours else 8.2,
            fontweight="bold",
            color="white" if is_ours else SLATE_DARK,
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.18",
                facecolor=sc if is_ours else "white",
                edgecolor=sc,
                linewidth=1.1 if is_ours else 0.9,
                alpha=0.96,
            ),
            zorder=6,
        )

    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(labels, fontsize=9.0, fontweight="medium", color=SLATE_DARK)
    # Bold the KSPR tick label
    ax1.get_xticklabels()[-1].set_fontweight("bold")
    ax1.get_xticklabels()[-1].set_color("#065F46")
    ax1.set_ylabel("Cosine Similarity to Oracle Visual Centroid", fontsize=10.2, fontweight="bold", color=SLATE_DARK)
    ax1.set_title("(a) Prototype-to-Oracle Visual Alignment (52 Novel Classes)", fontsize=11.0, fontweight="bold", color=SLATE_DARK, pad=12)
    ax1.set_ylim(0.285, 0.448)
    ax1.set_xlim(0.45, 5.55)
    ax1.grid(axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.8, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(colors=SLATE_MID)

    # -------------------------------------------------------------------------
    # Panel (b): Sleek Dumbbell Arrow Gain Chart (Baseline -> KSPR)
    # -------------------------------------------------------------------------
    cos_base = cos_distributions["Class-Name\nBaseline"]
    cos_kspr = cos_distributions["KSPR\n(Ours)"]
    gains = cos_kspr - cos_base
    sel = np.argsort(-gains)[:12][::-1]  # largest at top
    y_pos = np.arange(len(sel))

    # Subtle alternating zebra background rows for easy horizontal scanning
    for idx_y in range(len(sel)):
        if idx_y % 2 == 0:
            ax2.axhspan(idx_y - 0.44, idx_y + 0.44, color="#F8FAFC", zorder=0)

    for idx_y, ci in enumerate(sel):
        cb, ck = float(cos_base[ci]), float(cos_kspr[ci])
        gain = ck - cb
        # Clean directional arrow from Baseline to KSPR
        ax2.annotate(
            "",
            xy=(ck - 0.0022, idx_y),
            xytext=(cb + 0.0022, idx_y),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#10B981", lw=2.0),
            zorder=3,
        )
        # Baseline hollow slate circle
        ax2.scatter([cb], [idx_y], s=58, facecolor="white", edgecolor="#64748B", linewidth=1.8, zorder=4)
        # KSPR filled emerald circle
        ax2.scatter([ck], [idx_y], s=66, facecolor="#059669", edgecolor="white", linewidth=1.1, zorder=5)
        # Crisp delta pill badge
        ax2.text(
            ck + 0.0045, idx_y, f"+{gain:.3f}",
            va="center", ha="left", fontsize=8.1, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.16", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.8),
            zorder=5,
        )

    clean_names = [pretty_dish_name(valid_names[i]) for i in sel]
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(clean_names, fontsize=8.8, color=SLATE_DARK, fontweight="medium")
    ax2.set_xlabel("Cosine Similarity to Oracle Seen Visual Centroid", fontsize=10.2, fontweight="bold", color=SLATE_DARK)
    ax2.set_title("(b) Per-Class Alignment Gain Toward Oracle Centroids", fontsize=11.0, fontweight="bold", color=SLATE_DARK, pad=12)
    ax2.set_xlim(0.305, 0.468)
    ax2.set_ylim(-0.7, len(sel) - 0.3)
    ax2.grid(axis="x", color=GRID_COLOR, linestyle="-", linewidth=0.8, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(colors=SLATE_MID)

    # Clean floating legend at bottom-right (plenty of open space!)
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#64748B",
               markeredgewidth=1.8, markersize=7.5, label="Class-Name Baseline"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#059669", markeredgecolor="white",
               markeredgewidth=1.0, markersize=8.5, label="KSPR (Ours)"),
    ]
    ax2.legend(
        handles=leg_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        borderpad=0.45,
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.895, bottom=0.145)
    pdf_path = fig_dir / "Fig_R3_5_Prototype_Quality_Alignment.pdf"
    png_path = fig_dir / "Fig_R3_5_Prototype_Quality_Alignment.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=240)
    plt.close(fig)
    print(f"Saved redesigned Figure 6 -> {png_path}")


if __name__ == "__main__":
    main()
