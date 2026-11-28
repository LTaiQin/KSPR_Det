#!/usr/bin/env python3
"""
Figure 4 (R7-2): Publication-Grade Journal Editorial Comparison
(Booktabs Prose Highlighting + Aligned Quantitative CLIP Crop Similarity Bars)
- Keeps the classic CVPR/TPAMI/PR inline colored serif prose comparison (zero AI cards,
  zero stacked spreadsheet strips, zero harsh black wireframe boxes).
- Replaces raw black boxes with clean Elsevier/IEEE booktabs horizontal rules and a
  barely-there sage tint on the KSPR band.
- Adds an aligned right-hand minimal horizontal bar column showing exact CLIP crop-prototype
  similarity (No-Atlas vs. KSPR) on a shared scale across all three dishes.
"""

import json
from pathlib import Path

import clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import torch
from PIL import Image, ImageOps

for _ttf in Path("/usr/share/fonts/truetype/liberation2").glob("LiberationSerif-*.ttf"):
    fm.fontManager.addfont(str(_ttf))


def draw_styled_paragraph(ax, x_start, y_top, max_w, segments, line_h=0.145, fontsize=9.8):
    """
    Render word-wrapped multi-style serif prose in axes coordinates with exact kerning.
    segments: list of (text, style) where style in {'norm', 'sup', 'unsup'}.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()

    style_map = {
        "norm":  dict(color="#2D3748", fontweight="normal", fontstyle="normal"),
        "sup":   dict(color="#196137", fontweight="bold",   fontstyle="normal"),
        "unsup": dict(color="#A32626", fontweight="bold",   fontstyle="italic"),
    }

    # Measure space width once in axes units
    t_sp = ax.text(0, 0, " ", fontsize=fontsize, fontfamily="Liberation Serif", alpha=0.0, transform=ax.transAxes)
    bb_sp = t_sp.get_window_extent(renderer=renderer)
    t_sp.remove()
    sp_w = inv.transform((bb_sp.x1, bb_sp.y1))[0] - inv.transform((bb_sp.x0, bb_sp.y0))[0]

    def measure(word, st):
        t = ax.text(0, 0, word, fontsize=fontsize, fontfamily="Liberation Serif", alpha=0.0,
                    transform=ax.transAxes, **style_map[st])
        bb = t.get_window_extent(renderer=renderer)
        t.remove()
        return inv.transform((bb.x1, bb.y1))[0] - inv.transform((bb.x0, bb.y0))[0]

    # Tokenize segments into words while preserving attached punctuation
    tokens = []
    for txt, st in segments:
        parts = txt.split(" ")
        for idx, p in enumerate(parts):
            if p == "":
                continue
            need_space_before = (idx > 0)
            tokens.append((p, st, need_space_before))

    # Build wrapped lines
    lines = []
    cur_line = []
    cur_w = 0.0
    for idx, (word, st, space_before) in enumerate(tokens):
        w = measure(word, st)
        # Attach leading space if not start of line and token is not pure punctuation
        add_sp = (len(cur_line) > 0) and (not word.startswith((",", ".", ";", ":")))
        needed = (sp_w if add_sp else 0.0) + w
        if cur_line and (cur_w + needed > max_w):
            lines.append(cur_line)
            cur_line = [(word, st, False, w)]
            cur_w = w
        else:
            cur_line.append((word, st, add_sp, w))
            cur_w += needed
    if cur_line:
        lines.append(cur_line)
    assert len(lines) <= 2, f"Paragraph wrapped to {len(lines)} lines (max 2): {lines}"

    # Render lines cleanly from y_top downward
    for li, line in enumerate(lines):
        y = y_top - li * line_h
        x = x_start
        for word, st, add_sp, w in line:
            if add_sp:
                x += sp_w
            ax.text(
                x, y, word,
                fontsize=fontsize, fontfamily="Liberation Serif",
                ha="left", va="baseline",
                transform=ax.transAxes, zorder=4,
                **style_map[st],
            )
            x += w


def main():
    uec_root = Path("datasets/uecfood256")
    probe_dir = Path("output/uecfood_kspr_probe")
    fig_dir = Path("output/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    va_json = json.loads((uec_root / "annotations" / "instances_val2017.json").read_text())
    img_map = {im["id"]: im["file_name"] for im in va_json["images"]}
    meta = json.loads((probe_dir / "meta.json").read_text())
    name_to_id = {c["name"]: c["id"] for c in meta["categories"]}

    anns_by_name = {}
    for ann in va_json["annotations"]:
        for nm in ["tempura bowl", "miso soup", "pork loin cutlet"]:
            if ann["category_id"] == name_to_id[nm]:
                anns_by_name.setdefault(nm, []).append(ann)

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

    cases = [
        {
            "cls": "tempura bowl",
            "title": "(a) Tempura Bowl",
            "no_atlas_sup": ["deep-fried shrimp and vegetables", "steamed white rice"],
            "no_atlas_unsup": ["popular Japanese lunch specialty", "savory sweet dashi flavor", "served hot at restaurants"],
            "kspr_cues": [
                "crisp golden-brown battered fried crust",
                "crunchy fried pieces piled atop white rice",
                "warm amber oil sheen on battered surface",
            ],
            "no_atlas_seg": [
                ("A ", "norm"),
                ("popular Japanese lunch specialty", "unsup"),
                (" with ", "norm"),
                ("deep-fried shrimp and vegetables", "sup"),
                (" over ", "norm"),
                ("steamed white rice", "sup"),
                (", known for its ", "norm"),
                ("savory sweet dashi flavor", "unsup"),
                (" and ", "norm"),
                ("served hot at restaurants.", "unsup"),
            ],
            "kspr_seg": [
                ("Tempura bowl featuring ", "norm"),
                ("crisp golden-brown battered fried crust,", "sup"),
                (" ", "norm"),
                ("crunchy fried pieces piled atop white rice,", "sup"),
                (" and a ", "norm"),
                ("warm amber oil sheen on the battered surface.", "sup"),
            ],
        },
        {
            "cls": "miso soup",
            "title": "(b) Miso Soup",
            "no_atlas_sup": ["cloudy amber broth", "white tofu cubes"],
            "no_atlas_unsup": ["nutritious fermented soybean paste", "umami traditional breakfast taste", "prepared daily in home kitchens"],
            "kspr_cues": [
                "warm cloudy amber broth",
                "floating dark seaweed and pale garnish",
                "glistening soup surface with green scallions",
            ],
            "no_atlas_seg": [
                ("Warm ", "norm"),
                ("cloudy amber broth", "sup"),
                (" and ", "norm"),
                ("white tofu cubes", "sup"),
                (" made from ", "norm"),
                ("nutritious fermented soybean paste,", "unsup"),
                (" offering an ", "norm"),
                ("umami traditional breakfast taste", "unsup"),
                (" and ", "norm"),
                ("prepared daily in home kitchens.", "unsup"),
            ],
            "kspr_seg": [
                ("Miso soup showing ", "norm"),
                ("warm cloudy amber broth,", "sup"),
                (" ", "norm"),
                ("floating dark seaweed and pale garnish,", "sup"),
                (" and a ", "norm"),
                ("glistening soup surface with green scallions.", "sup"),
            ],
        },
        {
            "cls": "pork loin cutlet",
            "title": "(c) Pork Loin Cutlet",
            "no_atlas_sup": ["golden-brown breaded pork", "sliced into strips"],
            "no_atlas_unsup": ["tender juicy savory flavor", "famous Western-influenced comfort dish", "eaten with chopsticks for dinner"],
            "kspr_cues": [
                "crisp golden-brown panko-breaded crust",
                "thick sliced cutlet showing pale interior",
                "arranged beside shredded green cabbage",
            ],
            "no_atlas_seg": [
                ("A ", "norm"),
                ("famous Western-influenced comfort dish", "unsup"),
                (" of ", "norm"),
                ("golden-brown breaded pork sliced into strips,", "sup"),
                (" prized for ", "norm"),
                ("tender juicy savory flavor", "unsup"),
                (" and ", "norm"),
                ("eaten with chopsticks for dinner.", "unsup"),
            ],
            "kspr_seg": [
                ("Pork loin cutlet with ", "norm"),
                ("crisp golden-brown panko-breaded crust,", "sup"),
                (" ", "norm"),
                ("thick sliced cutlet showing pale interior,", "sup"),
                (" arranged beside ", "norm"),
                ("shredded green cabbage.", "sup"),
            ],
        },
    ]

    plt.rcParams.update({
        "font.family": "Liberation Serif",
        "font.serif": ["Liberation Serif", "Times New Roman"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    INK = "#1E293B"
    SLATE = "#334155"
    MUTED = "#64748B"
    RULE_DARK = "#475569"
    RULE_LIGHT = "#CBD5E1"
    GREEN_TXT = "#196137"
    RED_TXT = "#A32626"
    BAR_NA = "#C98989"
    BAR_NA_EDGE = "#995757"
    BAR_KS = "#2F7D50"
    BAR_KS_EDGE = "#1C5A37"
    KS_TINT = "#F4FAF6"

    fig_w, fig_h = 13.8, 6.35
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    # 3 equal-height rows filling [0.062 .. 0.982] cleanly (no top headers, no bottom legend)
    row_h = 0.268
    row_gap = 0.058
    row_ys = [0.982 - row_h - r * (row_h + row_gap) for r in range(3)]

    # Exact physical 4:3 width for Col 0 so food photos have ZERO vertical compression!
    row_phys_h = row_h * fig_h
    col0_w = (row_phys_h * (4.0 / 3.0)) / fig_w   # ~0.1644
    # Col 0: [0.014 .. 0.178], Col 1: [0.204 .. 0.744] (w=0.540), Col 2: [0.802 .. 0.986] (w=0.184)
    col_x = [(0.014, col0_w), (0.014 + col0_w + 0.026, 0.540), (0.802, 0.184)]
    phys_aspect = (col0_w * fig_w) / row_phys_h   # exact 4/3

    for row, case in enumerate(cases):
        cname = case["cls"]
        cands = sorted(anns_by_name[cname], key=lambda a: a["bbox"][2] * a["bbox"][3], reverse=True)
        ann = cands[min(2, len(cands) - 1)]
        im = Image.open(uec_root / "val2017" / img_map[ann["image_id"]]).convert("RGB")
        x, y, w, h = ann["bbox"]
        raw_crop = im.crop((max(0, int(x)), max(0, int(y)), min(im.width, int(x + w)), min(im.height, int(y + h))))
        fit_crop = ImageOps.fit(raw_crop, (int(round(450 * phys_aspect)), 450),
                                method=Image.LANCZOS, centering=(0.5, 0.5))

        f_img = encode_img(raw_crop)
        txt_noat = f"a photo of {cname}, " + ", ".join(case["no_atlas_sup"] + case["no_atlas_unsup"])
        txt_kspr = f"a photo of {cname}, " + ", ".join(case["kspr_cues"])
        sim_noat = float(f_img @ encode_txt(txt_noat))
        sim_kspr = float(f_img @ encode_txt(txt_kspr))
        delta = sim_kspr - sim_noat
        print(f"[Fig4 Journal] {cname:18s}: No-Atlas={sim_noat:.3f} -> KSPR={sim_kspr:.3f} ({delta:+.3f})")

        ry = row_ys[row]

        # ── Col 0: Food Crop (exact 1:1 natural pixel aspect ratio, zero squishing) ──
        ax_im = fig.add_axes([col_x[0][0], ry, col_x[0][1], row_h])
        ax_im.imshow(fit_crop, aspect="equal")
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.85)
        ax_im.set_xlabel(case["title"], fontsize=10.6, fontweight="bold", color=INK, labelpad=5)

        # ── Col 1: Clean Booktabs Two-Band Prose Panel ──
        ax_tx = fig.add_axes([col_x[1][0], ry, col_x[1][1], row_h])
        ax_tx.set_xlim(0, 1)
        ax_tx.set_ylim(0, 1)
        ax_tx.axis("off")

        # Subtle right arrow from crop to text panel
        ax_tx.annotate(
            "", xy=(-0.010, 0.50), xytext=(-0.048, 0.50),
            xycoords=ax_tx.transAxes, textcoords=ax_tx.transAxes,
            arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.20", color="#64748B", lw=1.0),
            clip_on=False,
        )

        # Very subtle sage background ONLY for the lower KSPR band (0.00 .. 0.485)
        ax_tx.add_patch(
            patches.Rectangle((0.0, 0.00), 1.0, 0.485, facecolor=KS_TINT, edgecolor="none",
                              transform=ax_tx.transAxes, zorder=0)
        )
        # Clean booktabs top, mid (dashed), and bottom horizontal rules — NO harsh black box!
        ax_tx.plot([0.0, 1.0], [1.00, 1.00], color=RULE_DARK, lw=1.05, transform=ax_tx.transAxes, clip_on=False)
        ax_tx.plot([0.0, 1.0], [0.485, 0.485], color=RULE_LIGHT, lw=0.85, ls="--", transform=ax_tx.transAxes, clip_on=False)
        ax_tx.plot([0.0, 1.0], [0.00, 0.00], color=RULE_DARK, lw=1.05, transform=ax_tx.transAxes, clip_on=False)

        # Top band: Matched No-Atlas
        ax_tx.text(0.018, 0.875, "Matched No-Atlas (Unconstrained)", transform=ax_tx.transAxes,
                   ha="left", va="baseline", fontsize=9.8, fontweight="bold", color=INK)
        ax_tx.text(0.982, 0.875, "Unsupported: 3 / 5", transform=ax_tx.transAxes,
                   ha="right", va="baseline", fontsize=9.4, fontweight="bold", color=RED_TXT)
        draw_styled_paragraph(ax_tx, x_start=0.016, y_top=0.725, max_w=0.968,
                              segments=case["no_atlas_seg"], line_h=0.148, fontsize=9.45)

        # Bottom band: KSPR (Ours)
        ax_tx.text(0.016, 0.365, "KSPR (Ours, Atlas-Constrained)", transform=ax_tx.transAxes,
                   ha="left", va="baseline", fontsize=9.8, fontweight="bold", color=GREEN_TXT)
        ax_tx.text(0.984, 0.365, "Unsupported: 0 / 3", transform=ax_tx.transAxes,
                   ha="right", va="baseline", fontsize=9.4, fontweight="bold", color=GREEN_TXT)
        draw_styled_paragraph(ax_tx, x_start=0.016, y_top=0.215, max_w=0.968,
                              segments=case["kspr_seg"], line_h=0.148, fontsize=9.45)

        # ── Col 2: Aligned Minimal Horizontal Bar Chart ──
        ax_b = fig.add_axes([col_x[2][0], ry, col_x[2][1], row_h])
        # Vertical positions match the two text bands directly (top ~ 0.74, bottom ~ 0.24)
        ax_b.set_ylim(0.0, 1.0)
        ax_b.set_xlim(0.0, 0.495)

        # Light vertical gridlines
        for gx in [0.1, 0.2, 0.3, 0.4]:
            ax_b.axvline(gx, color="#E2E8F0", lw=0.7, ls=":", zorder=0)

        # Subtle horizontal divider aligned with the text band dashed divider
        ax_b.axhline(0.485, color=RULE_LIGHT, lw=0.75, ls="--", zorder=0)

        bar_h = 0.215
        y_na, y_ks = 0.742, 0.242
        ax_b.barh(y_na, sim_noat, height=bar_h, color=BAR_NA, edgecolor=BAR_NA_EDGE, linewidth=0.75, zorder=2)
        ax_b.barh(y_ks, sim_kspr, height=bar_h, color=BAR_KS, edgecolor=BAR_KS_EDGE, linewidth=0.75, zorder=2)

        # Clean numeric labels right of bars
        ax_b.text(sim_noat + 0.014, y_na, f"{sim_noat:.3f}",
                  ha="left", va="center", fontsize=9.5, fontweight="bold", color="#7F1D1D", zorder=3)
        ax_b.text(sim_kspr + 0.014, y_ks + 0.058, f"{sim_kspr:.3f}",
                  ha="left", va="center", fontsize=9.6, fontweight="bold", color=GREEN_TXT, zorder=3)
        ax_b.text(sim_kspr + 0.014, y_ks - 0.072, f"({delta:+.3f})",
                  ha="left", va="center", fontsize=8.8, fontweight="bold", color=GREEN_TXT, zorder=3)

        # Minimal bar labels on left
        ax_b.set_yticks([y_ks, y_na])
        ax_b.set_yticklabels(["KSPR", "No-Atlas"], fontsize=9.0, fontweight="bold", color=SLATE)
        ax_b.tick_params(axis="y", length=0, pad=5)

        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.spines["left"].set_color("#94A3B8")
        ax_b.spines["left"].set_linewidth(0.85)
        ax_b.spines["bottom"].set_color("#94A3B8")
        ax_b.spines["bottom"].set_linewidth(0.85)

        ax_b.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
        if row == 2:
            ax_b.set_xticklabels(["0.0", "0.1", "0.2", "0.3", "0.4"], fontsize=9.0, color=SLATE)
        else:
            ax_b.set_xticklabels([])
            ax_b.tick_params(axis="x", length=2.5, color="#CBD5E1")

    out_pdf = fig_dir / "Fig_R7_2_Supported_vs_Unsupported_Attributes.pdf"
    out_png = fig_dir / "Fig_R7_2_Supported_vs_Unsupported_Attributes.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=240)
    plt.close(fig)
    print(f"Saved Journal Editorial Figure 4 -> {out_png}")


if __name__ == "__main__":
    main()
