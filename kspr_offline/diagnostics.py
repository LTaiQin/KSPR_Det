"""Diagnostics, leakage auditing, prototype margin metrics, and qualitative comparison reports."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .encoder import FixedCLIPCritic
from .text_utils import build_forbidden_terms, find_forbidden_term_hits, has_nonvisual_cue


def build_audit_and_diagnostics(
    *,
    all_categories: Sequence[Dict[str, Any]],
    base_categories: Sequence[Dict[str, Any]],
    novel_categories: Sequence[Dict[str, Any]],
    structured_records: Dict[str, Dict[str, Any]],
    base_evidence: Dict[str, Dict[str, Any]],
    atlas_entries: Sequence[Dict[str, Any]],
    novel_results: Dict[str, Dict[str, Any]],
    critic: FixedCLIPCritic,
    prototype_npy_path: Path,
    out_json_path: Path,
    out_md_path: Path,
    mode: str,
) -> Dict[str, Any]:
    """Generate machine-readable JSON & Markdown audit covering zero-shot boundary, Atlas stats, and margins."""
    base_ids = {str(c["id"]) for c in base_categories}
    novel_ids = {str(c["id"]) for c in novel_categories}

    # 1. Zero-shot boundary & leakage audit
    leaked_base_ev = sorted(set(base_evidence.keys()) & novel_ids)
    leaked_atlas = sorted({e["source_category_id"] for e in atlas_entries} & novel_ids)
    forbidden_violations: List[Dict[str, Any]] = []
    nonvisual_violations: List[Dict[str, Any]] = []

    for cid, ev in base_evidence.items():
        cname = ev["category_name"]
        forb = build_forbidden_terms(cname)
        for d in ev.get("elite_descriptions", []):
            hits = find_forbidden_term_hits(d["description"], forb)
            if hits:
                forbidden_violations.append({"scope": "base_elite", "category_id": cid, "hits": hits})
            if has_nonvisual_cue(d["description"]):
                nonvisual_violations.append({"scope": "base_elite", "category_id": cid, "text": d["description"]})

    for cid, res in novel_results.items():
        cname = res["category_name"]
        forb = build_forbidden_terms(cname)
        for d in res.get("elite_descriptions", []):
            hits = find_forbidden_term_hits(d["text"], forb)
            if hits:
                forbidden_violations.append({"scope": f"novel_{mode}", "category_id": cid, "hits": hits})
            if has_nonvisual_cue(d["text"]):
                nonvisual_violations.append({"scope": f"novel_{mode}", "category_id": cid, "text": d["text"]})

    # 2. Correlation Atlas statistics
    slot_counts = Counter(e["structured_slot"] for e in atlas_entries)
    assoc_scores = [float(e["association_score"]) for e in atlas_entries]
    vis_supports = [float(e.get("visual_support", 0.0)) for e in atlas_entries]
    covered_base = len({e["source_category_id"] for e in atlas_entries})

    # 3. Novel retrieval coverage & fallback stats
    fallback_counts = Counter()
    cue_coverages: List[float] = []
    novel_rf_scores: List[float] = []
    novel_sd_scores: List[float] = []
    for res in novel_results.values():
        diag = res.get("retrieval_diagnostics", {})
        fallback_counts[diag.get("fallback_level", "unknown")] += 1
        nq = int(diag.get("num_query_cues", 0))
        if nq > 0 and "matched_cues" in diag:
            cue_coverages.append(len(diag["matched_cues"]) / float(nq))
        for e in res.get("elite_descriptions", []):
            sc = e.get("scores", {})
            if "record_fidelity" in sc:
                novel_rf_scores.append(float(sc["record_fidelity"]))
            if "semantic_discriminability" in sc:
                novel_sd_scores.append(float(sc["semantic_discriminability"]))

    # 4. Prototype discriminability margin vs K_comp nearest competitors
    proto_arr = np.load(prototype_npy_path)
    ordered = sorted(all_categories, key=lambda x: x["id"])
    base_margins: List[float] = []
    novel_margins: List[float] = []
    for row_idx, cat in enumerate(ordered):
        cid = str(cat["id"])
        emb = proto_arr[row_idx : row_idx + 1]
        margin = float(critic.semantic_discriminability(emb, cat["name"])[0])
        if cid in base_ids:
            base_margins.append(margin)
        elif cid in novel_ids:
            novel_margins.append(margin)

    report = {
        "mode": mode,
        "split": {
            "total_categories": len(all_categories),
            "base_categories": len(base_categories),
            "novel_categories": len(novel_categories),
            "base_with_crops": sum(1 for v in base_evidence.values() if v.get("elite_descriptions")),
        },
        "zero_shot_audit": {
            "novel_in_base_evidence": leaked_base_ev,
            "novel_in_atlas": leaked_atlas,
            "forbidden_term_violations": len(forbidden_violations),
            "nonvisual_violations": len(nonvisual_violations),
            "passed": (len(leaked_base_ev) == 0 and len(leaked_atlas) == 0 and len(forbidden_violations) == 0),
        },
        "atlas_stats": {
            "total_entries": len(atlas_entries),
            "base_categories_represented": covered_base,
            "entries_per_slot": dict(slot_counts),
            "association_score_mean": float(np.mean(assoc_scores)) if assoc_scores else 0.0,
            "association_score_std": float(np.std(assoc_scores)) if assoc_scores else 0.0,
            "visual_support_mean": float(np.mean(vis_supports)) if vis_supports else 0.0,
        },
        "novel_reconstruction_stats": {
            "reconstructed_categories": len(novel_results),
            "fallback_level_counts": dict(fallback_counts),
            "mean_cue_coverage": float(np.mean(cue_coverages)) if cue_coverages else 0.0,
            "elite_record_fidelity_mean": float(np.mean(novel_rf_scores)) if novel_rf_scores else 0.0,
            "elite_semantic_discriminability_mean": float(np.mean(novel_sd_scores)) if novel_sd_scores else 0.0,
        },
        "prototype_margin_stats": {
            "base_mean_sd_margin": float(np.mean(base_margins)) if base_margins else 0.0,
            "novel_mean_sd_margin": float(np.mean(novel_margins)) if novel_margins else 0.0,
        },
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary
    md_lines = [
        f"# KSPR Offline Audit & Diagnostics (`mode={mode}`)",
        "",
        "## 1. Zero-Shot Information Boundary Audit",
        f"- Audit status: **{'PASSED' if report['zero_shot_audit']['passed'] else 'FAILED'}**",
        f"- Split: `{len(all_categories)}` total (`{len(base_categories)}` base, `{len(novel_categories)}` novel)",
        f"- Novel categories leaked into base crops/Atlas: `{len(leaked_base_ev)}` / `{len(leaked_atlas)}`",
        f"- Forbidden category-name hits in retained descriptions: `{len(forbidden_violations)}`",
        f"- Non-visual filter hits in retained descriptions: `{len(nonvisual_violations)}`",
        "",
        "## 2. Correlation Atlas Statistics",
        f"- Total retained visual entries: `{len(atlas_entries)}` across `{covered_base}` base categories",
        f"- Mean association score $s_{{\\mathrm{{assoc}}}}$: `{report['atlas_stats']['association_score_mean']:.4f}` (SD `{report['atlas_stats']['association_score_std']:.4f}`)",
        f"- Entries by slot: `{dict(slot_counts)}`",
        "",
        "## 3. Novel Reconstruction & Prototype Margins",
        f"- Fallback breakdown: `{dict(fallback_counts)}`",
        f"- Mean elite record fidelity $\\mathcal{{S}}_{{\\mathrm{{RF}}}}$: `{report['novel_reconstruction_stats']['elite_record_fidelity_mean']:.4f}`",
        f"- Mean elite semantic discriminability $\\mathcal{{S}}_{{\\mathrm{{SD}}}}$: `{report['novel_reconstruction_stats']['elite_semantic_discriminability_mean']:.4f}`",
        f"- Final prototype SD margin (Base / Novel): `{report['prototype_margin_stats']['base_mean_sd_margin']:.4f}` / `{report['prototype_margin_stats']['novel_mean_sd_margin']:.4f}`",
        "",
        "## 4. Sample Reconstructed Novel Prototypes (Top-5 Categories)",
    ]
    for cid in sorted(novel_results.keys(), key=lambda x: int(x) if x.isdigit() else x)[:5]:
        res = novel_results[cid]
        md_lines.append(f"\n### `{res['category_name']}` (id={cid})")
        rec = structured_records.get(cid, {})
        slot_summary = "; ".join(
            f"{s}: {', '.join(c['text'] for c in rec.get('slots', {}).get(s, [])[:3])}"
            for s in rec.get("slot_order", [])
        )
        md_lines.append(f"- **Structured record**: {slot_summary}")
        top_ev = res.get("retrieved_atlas_evidence", [])[:3]
        if top_ev:
            ev_txt = "; ".join(f"{e['retrieval_key']} -> {e['visible_cue']} (w={e['retrieval_weight']:.3f})" for e in top_ev)
            md_lines.append(f"- **Top retrieved Atlas cues**: {ev_txt}")
        for rank, el in enumerate(res.get("elite_descriptions", [])[:3], start=1):
            sc = el.get("scores", {})
            md_lines.append(
                f"  {rank}. {el['text']} *(Q={sc.get('total', 0.0):.3f}, RF={sc.get('record_fidelity', 0.0):.3f}, SD={sc.get('semantic_discriminability', 0.0):.3f})*"
            )

    out_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def export_mode_comparison_markdown(out_dir: Path, modes: Sequence[str], out_md_path: Path, max_categories: int = 20) -> Optional[Path]:
    """Generate side-by-side qualitative comparison across available modes (for R7 Point 2 / Appendix)."""
    loaded: Dict[str, Dict[str, Any]] = {}
    for m in modes:
        p = out_dir / f"novel_reconstructed_{m}.json"
        if p.exists():
            loaded[m] = json.loads(p.read_text(encoding="utf-8"))
    if len(loaded) < 2:
        return None

    common_ids = sorted(
        set.intersection(*(set(d.keys()) for d in loaded.values())),
        key=lambda x: int(x) if x.isdigit() else x,
    )[:max_categories]

    lines = [
        "# Side-by-Side Prototype Comparison Across Controlled Modes",
        "",
        f"Compared modes: `{', '.join(loaded.keys())}`",
        "",
    ]
    for cid in common_ids:
        cname = next(iter(loaded.values()))[cid]["category_name"]
        lines.append(f"## {cname} (id={cid})")
        lines.append("")
        lines.append("| Mode | Top-1 Elite Description | Q_target | S_RF | S_SD | Evidence Count |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for m, data in loaded.items():
            res = data[cid]
            elites = res.get("elite_descriptions", [])
            if elites:
                top = elites[0]
                sc = top.get("scores", {})
                txt = top["text"].replace("|", "\\|")
                lines.append(
                    f"| `{m}` | {txt} | {sc.get('total', 0.0):.4f} | "
                    f"{sc.get('record_fidelity', 0.0):.4f} | {sc.get('semantic_discriminability', 0.0):.4f} | "
                    f"{res.get('num_retrieved_evidence', 0)} |"
                )
        lines.append("")

    out_md_path.write_text("\n".join(lines), encoding="utf-8")
    return out_md_path
