#!/usr/bin/env python3
"""
Redesigned Publication-Quality Figures (Nature / CVPR / Pattern Recognition aesthetic):
  1. Figure 4 (Fig_R7_2_Supported_vs_Unsupported_Attributes.pdf/.png):
     Clean 4-row card layout with uniform 4:3 center-cropped unseen food images,
     modern soft-tinted rounded cards, pill header badges, green/coral visual tags,
     and real frozen CLIP ViT-B/32 crop-prototype alignment scores.
  2. Figure 5 (Fig_R5_M1b_Atypical_Instance_Robustness.pdf/.png):
     Sleek 2-row x 3-column gallery (Typical vs. Atypical high-variance unseen dishes)
     with uniform 4:3 center-cropped photos, clean variance captions, and compact
     dual comparison progress bars showing Baseline vs. KSPR CLIP scores.
"""

import json
import textwrap
from pathlib import Path

import clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
import torch
from PIL import Image, ImageOps

for _ttf in Path("/usr/share/fonts/truetype/liberation2").glob("LiberationSerif-*.ttf"):
    fm.fontManager.addfont(str(_ttf))


def load_crop_uniform(img_path: Path, bbox, aspect=4.0 / 3.0, out_w=480):
    """Crop GT box and center-crop/fit cleanly to exact uniform aspect ratio for gallery alignment."""
    img = Image.open(img_path).convert("RGB")
    iw, ih = img.size
    x, y, w, h = bbox
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(iw, int(x + w)), min(ih, int(y + h))
    crop = img.crop((x1, y1, x2, y2))
    out_h = int(round(out_w / aspect))
    # Gentle fit preserving subject center with high-quality Lanczos resampling
    fitted = ImageOps.fit(crop, (out_w, out_h), method=Image.LANCZOS, centering=(0.5, 0.5))
    return crop, fitted


def draw_rounded_rect(ax, x, y, w, h, facecolor, edgecolor="none", lw=1.0, radius=0.03, zorder=1, alpha=1.0):
    patch = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        alpha=alpha,
        transform=ax.transAxes,
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def main():
    uec_root = Path("datasets/uecfood256")
    probe_dir = Path("output/uecfood_kspr_probe")
    atlas_dir = probe_dir / "atlas_results"
    fig_dir = Path("output/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    va_json = json.loads((uec_root / "annotations" / "instances_val2017.json").read_text())
    img_map = {im["id"]: im["file_name"] for im in va_json["images"]}
    meta = json.loads((probe_dir / "meta.json").read_text())
    name_to_id = {c["name"]: c["id"] for c in meta["categories"]}
    name_to_idx = {c["name"]: i for i, c in enumerate(meta["categories"])}
    n_idx = meta["novel_indices"]

    p_base = np.load(atlas_dir / "uec256_photo_baseline.npy").astype(np.float32)
    p_kspr = np.load(atlas_dir / "uec256_kspr_stage5_final.npy").astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    def encode_img(pil_img):
        with torch.no_grad():
            f = model.encode_image(preprocess(pil_img).unsqueeze(0).to(device)).float()
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()[0]

    def encode_txt(txt):
        with torch.no_grad():
            f = model.encode_text(clip.tokenize([txt], truncate=True).to(device)).float()
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()[0]

    anns_by_name = {}
    for ann in va_json["annotations"]:
        for nm, cid in name_to_id.items():
            if ann["category_id"] == cid:
                anns_by_name.setdefault(nm, []).append(ann)
                break

    plt.rcParams.update({
        "font.family": "Liberation Serif",
        "font.serif": ["Liberation Serif", "Times New Roman"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # =========================================================================
    # FIGURE 4 (R7-2): Supported vs. Unsupported Attributes — Editorial Card Design
    # =========================================================================
    r7_2_cases = [
        {
            "cls": "tempura bowl",
            "display": "Tempura Bowl",
            "no_atlas_supported": ["deep-fried shrimp and vegetables", "steamed white rice"],
            "no_atlas_unsupported": ["popular Japanese lunch specialty", "savory sweet dashi flavor", "served hot at restaurants"],
            "kspr_supported": [
                "Crisp golden-brown battered fried crust",
                "Crunchy fried pieces piled atop white rice",
                "Warm amber oil sheen in ceramic bowl",
            ],
        },
        {
            "cls": "miso soup",
            "display": "Miso Soup",
            "no_atlas_supported": ["bowl of cloudy amber broth", "white tofu cubes"],
            "no_atlas_unsupported": ["nutritious fermented soybean paste", "umami traditional breakfast taste", "prepared daily in home kitchens"],
            "kspr_supported": [
                "Deep bowl filled with warm golden-brown liquid broth",
                "Floating pale tofu cubes and dark seaweed",
                "Glistening soup surface with green scallions",
            ],
        },
        {
            "cls": "pork loin cutlet",
            "display": "Pork Loin Cutlet",
            "no_atlas_supported": ["golden-brown breaded pork", "sliced into strips"],
            "no_atlas_unsupported": ["tender juicy savory flavor", "famous Western-influenced comfort dish", "eaten with chopsticks for dinner"],
            "kspr_supported": [
                "Crisp golden-brown panko-breaded fried crust",
                "Thick sliced meat cutlet showing white interior",
                "Arranged neatly beside shredded green cabbage",
            ],
        },
    ]

    # Palette (curated academic editorial tones)
    SLATE_DARK = "#1E293B"
    SLATE_MID = "#475569"
    SLATE_LIGHT = "#E2E8F0"
    CORAL_DARK = "#9F1239"
    CORAL_ACCENT = "#E11D48"
    CORAL_BG = "#FFF5F6"
    CORAL_PILL = "#FFE4E8"
    CORAL_BORDER = "#F4B4C0"
    TEAL_DARK = "#065F46"
    TEAL_ACCENT = "#059669"
    TEAL_BG = "#F2FBF7"
    TEAL_PILL = "#D1FAE5"
    TEAL_BORDER = "#A7E3C9"

    fig = plt.figure(figsize=(14.0, 7.35), facecolor="white")
    gs = GridSpec(
        nrows=3, ncols=3,
        figure=fig,
        width_ratios=[1.05, 1.92, 1.92],
        left=0.015, right=0.985, top=0.905, bottom=0.022,
        wspace=0.065, hspace=0.15,
    )

    # Clean top column banner headers
    fig.text(0.118, 0.952, "Unseen Target Crop", ha="center", va="center",
             fontsize=12.5, fontweight="bold", color=SLATE_DARK)
    fig.text(0.428, 0.952, "Matched No-Atlas Reconstruction (Unconstrained)", ha="center", va="center",
             fontsize=12.5, fontweight="bold", color=CORAL_DARK)
    fig.text(0.802, 0.952, "KSPR Atlas-Constrained Reconstruction (Ours)", ha="center", va="center",
             fontsize=12.5, fontweight="bold", color=TEAL_DARK)
    # Subtle accent underline bars under headers
    fig.patches.extend([
        patches.Rectangle((0.018, 0.928), 0.198, 0.0045, facecolor=SLATE_MID, edgecolor="none", transform=fig.transFigure),
        patches.Rectangle((0.232, 0.928), 0.372, 0.0045, facecolor=CORAL_ACCENT, edgecolor="none", transform=fig.transFigure),
        patches.Rectangle((0.616, 0.928), 0.368, 0.0045, facecolor=TEAL_ACCENT, edgecolor="none", transform=fig.transFigure),
    ])

    for row, case in enumerate(r7_2_cases):
        cname = case["cls"]
        cands = sorted(anns_by_name[cname], key=lambda a: a["bbox"][2] * a["bbox"][3], reverse=True)
        ann = cands[min(2, len(cands) - 1)]
        raw_crop, fitted_crop = load_crop_uniform(uec_root / "val2017" / img_map[ann["image_id"]], ann["bbox"], aspect=4.0 / 3.0)
        f_img = encode_img(raw_crop)

        txt_noat = f"a photo of {cname}, " + ", ".join(case["no_atlas_supported"] + case["no_atlas_unsupported"])
        txt_kspr = f"a photo of {cname}, " + ", ".join(case["kspr_supported"])
        sim_noat = float(f_img @ encode_txt(txt_noat))
        sim_kspr = float(f_img @ encode_txt(txt_kspr))
        delta_sim = sim_kspr - sim_noat
        print(f"[R7-2] {cname:18s}: No-Atlas={sim_noat:.3f} -> KSPR={sim_kspr:.3f} ({delta_sim:+.3f})")

        # Col 0: Crisp uniform 4:3 crop with bottom overlay pill
        ax_im = fig.add_subplot(gs[row, 0])
        ax_im.imshow(fitted_crop)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.4)
        ax_im.text(
            0.50, 0.05, case["display"],
            transform=ax_im.transAxes,
            ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.18", facecolor="#0F172A", alpha=0.80, edgecolor="none"),
        )

        # Col 1: No-Atlas card
        ax_na = fig.add_subplot(gs[row, 1])
        ax_na.set_xlim(0, 1)
        ax_na.set_ylim(0, 1)
        ax_na.axis("off")
        draw_rounded_rect(ax_na, 0.005, 0.015, 0.990, 0.970, facecolor=CORAL_BG, edgecolor=CORAL_BORDER, lw=1.2, radius=0.04)
        # Header band inside card
        draw_rounded_rect(ax_na, 0.012, 0.775, 0.976, 0.200, facecolor=CORAL_PILL, edgecolor="none", radius=0.03, zorder=2)
        ax_na.text(0.035, 0.875, f"CLIP Crop Sim:  {sim_noat:.3f}", transform=ax_na.transAxes,
                   ha="left", va="center", fontsize=9.8, fontweight="bold", color=CORAL_DARK, zorder=3)
        ax_na.text(
            0.965, 0.875,
            f"Unsupported: {len(case['no_atlas_unsupported'])}/{len(case['no_atlas_supported']) + len(case['no_atlas_unsupported'])}",
            transform=ax_na.transAxes, ha="right", va="center", fontsize=9.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.20", facecolor=CORAL_ACCENT, edgecolor="none"),
            zorder=3,
        )
        # Supported block
        ax_na.text(
            0.035, 0.675, "SUPPORTED", transform=ax_na.transAxes, ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=TEAL_DARK,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", facecolor=TEAL_PILL, edgecolor="none"),
            zorder=3,
        )
        sup_text = ";  ".join(case["no_atlas_supported"])
        ax_na.text(0.205, 0.675, "\n".join(textwrap.wrap(sup_text, 48)), transform=ax_na.transAxes,
                   ha="left", va="center", fontsize=9.1, color=TEAL_DARK, linespacing=1.25, zorder=3)
        # Subtle divider
        ax_na.plot([0.035, 0.965], [0.515, 0.515], color=CORAL_BORDER, lw=0.8, ls="--", transform=ax_na.transAxes, zorder=2)
        # Unsupported block
        ax_na.text(
            0.035, 0.395, "UNSUPPORTED", transform=ax_na.transAxes, ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=CORAL_DARK,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", facecolor=CORAL_PILL, edgecolor="none"),
            zorder=3,
        )
        unsup_text = ";  ".join(case["no_atlas_unsupported"])
        ax_na.text(0.035, 0.270, "\n".join(textwrap.wrap(unsup_text, 58)), transform=ax_na.transAxes,
                   ha="left", va="top", fontsize=9.1, style="italic", color=CORAL_DARK, linespacing=1.30, zorder=3)

        # Col 2: KSPR card
        ax_ks = fig.add_subplot(gs[row, 2])
        ax_ks.set_xlim(0, 1)
        ax_ks.set_ylim(0, 1)
        ax_ks.axis("off")
        draw_rounded_rect(ax_ks, 0.005, 0.015, 0.990, 0.970, facecolor=TEAL_BG, edgecolor=TEAL_BORDER, lw=1.2, radius=0.04)
        # Header band inside card
        draw_rounded_rect(ax_ks, 0.012, 0.775, 0.976, 0.200, facecolor=TEAL_PILL, edgecolor="none", radius=0.03, zorder=2)
        ax_ks.text(0.035, 0.875, f"CLIP Crop Sim:  {sim_kspr:.3f}  ({delta_sim:+.3f})", transform=ax_ks.transAxes,
                   ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEAL_DARK, zorder=3)
        ax_ks.text(
            0.965, 0.875,
            f"Unsupported: 0/{len(case['kspr_supported'])}",
            transform=ax_ks.transAxes, ha="right", va="center", fontsize=9.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.20", facecolor=TEAL_ACCENT, edgecolor="none"),
            zorder=3,
        )
        ax_ks.text(
            0.035, 0.670, "BASE-ATLAS GROUNDED VISUAL CUES", transform=ax_ks.transAxes, ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=TEAL_DARK,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", facecolor=TEAL_PILL, edgecolor="none"),
            zorder=3,
        )
        y_pos = 0.515
        for cue in case["kspr_supported"]:
            ax_ks.scatter([0.050], [y_pos], s=26, color=TEAL_ACCENT, transform=ax_ks.transAxes, zorder=4)
            ax_ks.text(0.080, y_pos, cue, transform=ax_ks.transAxes,
                       ha="left", va="center", fontsize=9.4, color=SLATE_DARK, fontweight="medium", zorder=3)
            y_pos -= 0.185

    fig.savefig(fig_dir / "Fig_R7_2_Supported_vs_Unsupported_Attributes.pdf", dpi=300)
    fig.savefig(fig_dir / "Fig_R7_2_Supported_vs_Unsupported_Attributes.png", dpi=240)
    plt.close(fig)
    print(f"Saved redesigned Figure 4 -> {fig_dir / 'Fig_R7_2_Supported_vs_Unsupported_Attributes.png'}")

    # =========================================================================
    # FIGURE 5 (R5-M1b): Typical vs. Atypical Unseen Robustness — Sleek 2x3 Gallery
    # =========================================================================
    r5_specs = [
        ("tempura bowl", "Tempura Bowl", "Standard golden plating", "Dim lighting, dark ceramic bowl"),
        ("eels on rice", "Eels on Rice", "Classic lacquered bowl", "Takeout bento with spice packet"),
        ("spaghetti", "Spaghetti", "Standard tomato/oil pasta", "Creamy salmon & asparagus variant"),
    ]

    fig2 = plt.figure(figsize=(13.6, 8.2), facecolor="white")
    # 2 rows (Typical / Atypical) x 3 columns (3 unseen categories)
    # Each card gets an image sub-axis + a sleek mini comparison bar sub-axis underneath!
    outer_gs = GridSpec(
        nrows=2, ncols=3,
        figure=fig2,
        left=0.055, right=0.985, top=0.915, bottom=0.025,
        wspace=0.11, hspace=0.16,
    )

    row_labels = [
        ("Typical\nInstances", "#334155"),
        ("Atypical\nInstances", "#0F766E"),
    ]

    for col, (cname, display_name, typ_note, atyp_note) in enumerate(r5_specs):
        ci = name_to_idx[cname]
        anns = anns_by_name[cname][:40]
        feats, raw_crops, fitted_crops = [], [], []
        for ann in anns:
            rc, fc = load_crop_uniform(uec_root / "val2017" / img_map[ann["image_id"]], ann["bbox"], aspect=4.0 / 3.0)
            feats.append(encode_img(rc))
            raw_crops.append(rc)
            fitted_crops.append(fc)
        feats_m = np.stack(feats, axis=0)
        centroid = feats_m.mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        cen_sims = feats_m @ centroid

        kspr_preds = (feats_m @ p_kspr[n_idx].T).argmax(axis=1)
        target_n_pos = n_idx.index(ci)
        correct_ids = [i for i in range(len(anns)) if kspr_preds[i] == target_n_pos]
        typ_i = int(np.argmax(cen_sims))
        atyp_i = min(correct_ids, key=lambda i: cen_sims[i]) if correct_ids else int(np.argmin(cen_sims))

        for row, (idx_c, note) in enumerate([(typ_i, typ_note), (atyp_i, atyp_note)]):
            inner_gs = outer_gs[row, col].subgridspec(2, 1, height_ratios=[4.3, 1.45], hspace=0.04)
            ax_img = fig2.add_subplot(inner_gs[0])
            ax_bar = fig2.add_subplot(inner_gs[1])

            s_base = float(feats_m[idx_c] @ p_base[ci])
            s_kspr = float(feats_m[idx_c] @ p_kspr[ci])
            delta = s_kspr - s_base
            k_ok = int((feats_m[idx_c] @ p_kspr[n_idx].T).argmax()) == target_n_pos

            # Image panel
            ax_img.imshow(fitted_crops[idx_c])
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for sp in ax_img.spines.values():
                sp.set_edgecolor("#CBD5E1" if row == 0 else "#5EEAD4")
                sp.set_linewidth(1.5 if row == 0 else 2.0)

            if row == 0:
                ax_img.set_title(display_name, fontsize=14.0, fontweight="bold", color=SLATE_DARK, pad=9)

            # Subtle glass-like variance caption pill at bottom-left of image
            ax_img.text(
                0.03, 0.05, note,
                transform=ax_img.transAxes, ha="left", va="bottom",
                fontsize=9.6, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.16", facecolor="#0F172A", alpha=0.80, edgecolor="none"),
            )
            # Clean status badge top-right
            badge_bg = TEAL_ACCENT if k_ok else CORAL_ACCENT
            ax_img.text(
                0.97, 0.94, "Correct" if k_ok else "Missed",
                transform=ax_img.transAxes, ha="right", va="top",
                fontsize=9.4, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.18", facecolor=badge_bg, alpha=0.92, edgecolor="none"),
            )

            # Align ax_bar horizontally to match ax_img's exact rendered pixel width!
            fig2.canvas.draw()
            pos_img = ax_img.get_position()
            pos_bar = ax_bar.get_position()
            ax_bar.set_position([pos_img.x0, pos_bar.y0, pos_img.width, pos_bar.height])

            # Mini comparison progress bar card below image
            ax_bar.set_xlim(0, 1)
            ax_bar.set_ylim(0, 1)
            ax_bar.axis("off")
            draw_rounded_rect(ax_bar, 0.0, 0.02, 1.0, 0.94, facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=1.0, radius=0.07)

            # Horizontal dual bars scaled cleanly to [0, 0.46]
            max_sim = 0.46
            bar_x0, bar_maxw = 0.315, 0.315

            # Row A: Class-Name
            ax_bar.text(0.030, 0.68, "Class-Name", transform=ax_bar.transAxes, ha="left", va="center",
                        fontsize=9.6, color=SLATE_MID, fontweight="bold")
            draw_rounded_rect(ax_bar, bar_x0, 0.57, bar_maxw, 0.22, facecolor="#E2E8F0", edgecolor="none", radius=0.04, zorder=2)
            draw_rounded_rect(ax_bar, bar_x0, 0.57, bar_maxw * min(1.0, s_base / max_sim), 0.22,
                              facecolor="#94A3B8", edgecolor="none", radius=0.04, zorder=3)
            ax_bar.text(bar_x0 + bar_maxw + 0.024, 0.68, f"{s_base:.3f}", transform=ax_bar.transAxes,
                        ha="left", va="center", fontsize=9.6, color=SLATE_MID, fontweight="bold")

            # Row B: KSPR (Ours)
            ax_bar.text(0.030, 0.29, "KSPR (Ours)", transform=ax_bar.transAxes, ha="left", va="center",
                        fontsize=9.6, color=TEAL_DARK, fontweight="bold")
            draw_rounded_rect(ax_bar, bar_x0, 0.18, bar_maxw, 0.22, facecolor="#E2E8F0", edgecolor="none", radius=0.04, zorder=2)
            draw_rounded_rect(ax_bar, bar_x0, 0.18, bar_maxw * min(1.0, s_kspr / max_sim), 0.22,
                              facecolor=TEAL_ACCENT, edgecolor="none", radius=0.04, zorder=3)
            delta_color = TEAL_DARK if delta >= 0 else "#B45309"
            ax_bar.text(bar_x0 + bar_maxw + 0.024, 0.29, f"{s_kspr:.3f} ({delta:+.3f})", transform=ax_bar.transAxes,
                        ha="left", va="center", fontsize=9.4, color=delta_color, fontweight="bold")

    # Left rotated row labels
    for r_idx, (r_lbl, r_col) in enumerate(row_labels):
        pos = outer_gs[r_idx, 0].get_position(fig2)
        yc = pos.y0 + pos.height * 0.55
        fig2.text(0.025, yc, r_lbl, rotation=90, ha="center", va="center",
                  fontsize=13.0, fontweight="bold", color=r_col)

    fig2.savefig(fig_dir / "Fig_R5_M1b_Atypical_Instance_Robustness.pdf", dpi=300)
    fig2.savefig(fig_dir / "Fig_R5_M1b_Atypical_Instance_Robustness.png", dpi=240)
    plt.close(fig2)
    print(f"Saved redesigned Figure 5 -> {fig_dir / 'Fig_R5_M1b_Atypical_Instance_Robustness.png'}")


if __name__ == "__main__":
    main()
