#!/usr/bin/env python3
"""End-to-end CLI for KSPR Correlation Atlas construction, prototype reconstruction, auditing, and CFCR extraction.

Strictly follows the KSPR-Det manuscript (Sections 3.2-3.3, Eqs. 2-6, Algorithm 1) and
Supplementary Material (6 canonical prompts, 4 JSON schemas, Table S1 hyperparameters).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kspr_offline.atlas import (
    build_base_visual_evidence,
    build_correlation_atlas,
    build_structured_records,
    load_coco_categories_and_split,
    sample_base_crops,
)
from kspr_offline.cfcr_extractor import extract_cfcr_narratives
from kspr_offline.config import DOMAIN_SLOT_PRESETS, KSPRConfig
from kspr_offline.diagnostics import build_audit_and_diagnostics, export_mode_comparison_markdown
from kspr_offline.encoder import FixedCLIPCritic, build_encoder
from kspr_offline.llm_client import LVLMClient
from kspr_offline.reconstructor import (
    export_classname_baseline_npy,
    export_prototype_cache_npy,
    reconstruct_novel_prototypes,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KSPR-Det Offline Atlas & Prototype Reconstruction Pipeline")
    p.add_argument(
        "--stage",
        choices=["records", "base-evidence", "atlas", "reconstruct", "cfcr", "all"],
        default="all",
        help="Pipeline stage to run (default: all, runs Stages 1-5 + .npy export + audit).",
    )
    p.add_argument("--all-ann", type=Path, required=True, help="COCO JSON containing full category list in evaluator order.")
    p.add_argument("--base-ann", type=Path, help="COCO training JSON containing base-category boxes ONLY.")
    p.add_argument("--seen-cats-json", type=Path, default=None, help="Optional JSON declaring the exact base-category subset.")
    p.add_argument("--train-images", type=Path, help="Directory of base training images (for Stage 2 crops).")
    p.add_argument("--cfcr-ann", type=Path, help="COCO JSON of images for Stage 6 CFCR extraction.")
    p.add_argument("--cfcr-images", type=Path, help="Image directory for Stage 6 CFCR extraction.")
    p.add_argument("--cfcr-limit", type=int, default=None, help="Optional cap on number of images for CFCR.")
    p.add_argument("--aliases-json", type=Path, default=None, help="Optional JSON mapping category id/name -> list of aliases.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for artifacts, cache, and .npy prototypes.")

    # Domain & slots
    p.add_argument("--domain", default="food", help=f"Domain name (presets: {', '.join(DOMAIN_SLOT_PRESETS)}).")
    p.add_argument("--slots", type=str, default=None, help="Comma-separated custom ordered slots (overrides domain preset).")

    # Model & API (defaults to Aliyun DashScope + qwen2.5-vl-72b-instruct; overridable via flags or env vars)
    p.add_argument("--env-file", type=Path, default=None, help="Optional .env file (e.g. containing DASHSCOPE_API_KEY).")
    p.add_argument("--base-url", default="", help="OpenAI-compatible endpoint URL (default: Aliyun DashScope, or KSPR_BASE_URL / OPENAI_BASE_URL).")
    p.add_argument("--model", default="", help="Frozen LVLM model identifier (default: qwen2.5-vl-72b-instruct, or KSPR_MODEL / OPENAI_MODEL).")
    p.add_argument("--vision-model", default="", help="Optional separate vision model for Stages 2 & 6 (defaults to --model).")
    p.add_argument("--no-json-mode", action="store_true", help="Disable OpenAI response_format={'type': 'json_object'}.")
    p.add_argument("--enable-thinking", action="store_true", help="Allow hidden thinking/CoT tokens (disabled by default to save 50-70% tokens).")
    p.add_argument("--allow-markdown-fence", action="store_true", help="Allow ```json ... ``` fenced responses.")
    p.add_argument("--max-cues-per-slot", type=int, default=6, help="Max atomic cues per slot in Stage 1 (0=unlimited; default 6 saves ~65% Stage 3 tokens).")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens per API call (auto-escalates up to 8192 on truncation).")
    p.add_argument("--max-workers", type=int, default=10, help="Parallel API workers (Table S1 default: 10).")
    p.add_argument("--clip-model", default="ViT-B/32", help="Frozen OpenAI CLIP backbone (Table S1 default: ViT-B/32).")
    p.add_argument("--device", default=None, help="Torch device for CLIP (default: auto cuda/cpu).")

    # KSPR hyperparameters (Table S1 defaults)
    p.add_argument("--m-base", type=int, default=10, help="Annotated crops sampled per base class.")
    p.add_argument("--p-base", type=int, default=5, help="Elite crop descriptions kept per base class.")
    p.add_argument("--crop-seed", type=int, default=42, help="Fixed seed for base crop sampling.")
    p.add_argument("--crop-max-side", type=int, default=0, help="Optional max image side for Stage 2 crops (0 = keep original resolution).")
    p.add_argument("--cfcr-max-side", type=int, default=0, help="Optional max image side for Stage 6 CFCR images (0 = keep original resolution).")
    p.add_argument("--k-comp", type=int, default=5, help="Nearest competitor classes K_comp.")
    p.add_argument("--k-ret", type=int, default=10, help="Top-K Atlas entries per query cue K_ret.")
    p.add_argument("--max-atlas-evidence", type=int, default=15, help="Max top-weighted Atlas entries included in Stage 5 prompt (0=unlimited).")
    p.add_argument("--no-compact-output", action="store_true", help="Disable compact single-line JSON & concise wording hints.")
    p.add_argument("--estimate-budget", action="store_true", help="Print estimated API call & token budget without calling any API.")
    p.add_argument("--lambda-base", type=float, default=0.9, help="Base critic weight lambda_base.")
    p.add_argument("--lambda-novel", type=float, default=0.9, help="Target critic weight lambda_novel.")
    p.add_argument("--refinement-rounds", type=int, default=4, help="Refinement rounds T (default: 4, total 50 candidates).")
    p.add_argument("--candidates-per-call", type=int, default=10, help="Candidates per generation call m (default: 10).")
    p.add_argument("--p-target", type=int, default=5, help="Elite descriptions kept per novel class P_target (default: 5).")
    p.add_argument("--low-match-threshold", type=float, default=0.0, help="Minimum retrieval weight w_A to retain an Atlas entry.")
    p.add_argument(
        "--fallback-strategy",
        choices=["relaxed_atlas", "record_only"],
        default="relaxed_atlas",
        help="Low-match Atlas fallback strategy when no atomic cue exceeds --low-match-threshold.",
    )
    p.add_argument(
        "--no-reconstruct-empty-base",
        action="store_true",
        help="Do not reconstruct declared base classes that have 0 training boxes (keep class-name fallback).",
    )

    # Controlled modes (Main KSPR + Paper/Revision ablations)
    p.add_argument(
        "--mode",
        choices=["kspr", "no_atlas", "shuffled_atlas", "direct_retrieval"],
        default="kspr",
        help="Reconstruction mode: full KSPR, matched no-Atlas, shuffled Atlas, or R7 direct base-description retrieval.",
    )
    p.add_argument("--shuffle-seed", type=int, default=0, help="Permutation seed when --mode shuffled_atlas.")
    p.add_argument("--direct-retrieval-k", type=int, default=10, help="Top-K base descriptions when --mode direct_retrieval.")
    p.add_argument("--mock", action="store_true", help="Run end-to-end with deterministic mock LVLM and mock CLIP encoder.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.env_file is not None and args.env_file.exists():
        for line in args.env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))

    ordered_slots = (
        [s.strip() for s in args.slots.split(",") if s.strip()]
        if args.slots
        else list(DOMAIN_SLOT_PRESETS.get(args.domain, DOMAIN_SLOT_PRESETS["general"]))
    )

    cfg = KSPRConfig(
        base_url=args.base_url or os.environ.get("KSPR_BASE_URL", "") or os.environ.get("OPENAI_BASE_URL", "") or KSPRConfig.base_url,
        model=args.model or os.environ.get("KSPR_MODEL", "") or os.environ.get("OPENAI_MODEL", "") or KSPRConfig.model,
        vision_model=args.vision_model,
        json_mode=not args.no_json_mode,
        disable_thinking=not args.enable_thinking,
        allow_markdown_fence=args.allow_markdown_fence,
        max_tokens=args.max_tokens,
        max_workers=args.max_workers,
        domain=args.domain,
        ordered_slots=ordered_slots,
        max_cues_per_slot=args.max_cues_per_slot,
        m_base=args.m_base,
        p_base=args.p_base,
        crop_sample_seed=args.crop_seed,
        crop_max_side=args.crop_max_side,
        cfcr_max_side=args.cfcr_max_side,
        clip_model_name=args.clip_model,
        k_comp=args.k_comp,
        k_ret=args.k_ret,
        max_atlas_evidence_in_prompt=args.max_atlas_evidence,
        compact_prompt_output=not args.no_compact_output,
        lambda_base=args.lambda_base,
        lambda_novel=args.lambda_novel,
        refinement_rounds=args.refinement_rounds,
        candidates_per_call=args.candidates_per_call,
        p_target=args.p_target,
        low_match_threshold=args.low_match_threshold,
        fallback_strategy=args.fallback_strategy,
        reconstruct_empty_base=not args.no_reconstruct_empty_base,
        mode=args.mode,
        shuffle_seed=args.shuffle_seed,
        direct_retrieval_k=args.direct_retrieval_k,
        mock=args.mock,
        device=args.device,
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "api_cache"

    if args.estimate_budget:
        if args.base_ann is None:
            raise ValueError("--base-ann is required for --estimate-budget.")
        all_cats, base_cats, novel_cats = load_coco_categories_and_split(
            all_ann_path=args.all_ann,
            base_ann_path=args.base_ann,
            seen_cats_json=args.seen_cats_json,
        )
        sampled = sample_base_crops(
            base_ann_path=args.base_ann,
            train_image_dir=args.train_images or Path("."),
            base_categories=base_cats,
            m_base=cfg.m_base,
            seed=cfg.crop_sample_seed,
            min_crop_size=cfg.min_crop_size,
        )
        n_crops = sum(len(v) for v in sampled.values())
        n_base_with_crops = sum(1 for v in sampled.values() if v)
        n_empty_base = len(base_cats) - n_base_with_crops
        n_recon_targets = len(novel_cats) + (n_empty_base if cfg.reconstruct_empty_base else 0)
        # Empirically calibrated compact non-thinking token averages per call
        est = {
            "stage1_records": {"calls": len(all_cats), "est_tokens_per_call": 380},
            "stage2_base_crops": {"calls": n_crops, "est_tokens_per_call": 380},
            "stage3_atlas": {"calls": n_base_with_crops, "est_tokens_per_call": 950},
            "stage4_5_reconstruct": {
                "calls": n_recon_targets * (1 + cfg.refinement_rounds),
                "est_tokens_per_call": 1150,
            },
        }
        total_calls = sum(v["calls"] for v in est.values())
        total_toks = sum(v["calls"] * v["est_tokens_per_call"] for v in est.values())
        print(
            json.dumps(
                {
                    "split": {
                        "total": len(all_cats),
                        "base": len(base_cats),
                        "base_with_crops": n_base_with_crops,
                        "novel": len(novel_cats),
                    },
                    "settings": {
                        "disable_thinking": cfg.disable_thinking,
                        "compact_prompt_output": cfg.compact_prompt_output,
                        "max_cues_per_slot": cfg.max_cues_per_slot,
                        "crop_max_side": cfg.crop_max_side,
                        "max_atlas_evidence_in_prompt": cfg.max_atlas_evidence_in_prompt,
                        "m_base": cfg.m_base,
                        "refinement_rounds": cfg.refinement_rounds,
                    },
                    "per_stage": {k: {**v, "est_total_tokens": v["calls"] * v["est_tokens_per_call"]} for k, v in est.items()},
                    "total_calls": total_calls,
                    "est_total_tokens": total_toks,
                },
                indent=2,
            )
        )
        return

    aliases_map: Optional[Dict[str, List[str]]] = None
    if args.aliases_json and args.aliases_json.exists():
        aliases_map = json.loads(args.aliases_json.read_text(encoding="utf-8"))

    client = LVLMClient(cfg=cfg, cache_dir=cache_dir)
    encoder = build_encoder(clip_model_name=cfg.clip_model_name, device=cfg.device, mock=cfg.mock)

    if args.stage == "cfcr":
        cfcr_ann = args.cfcr_ann or args.all_ann
        cfcr_images = args.cfcr_images or args.train_images
        if cfcr_images is None:
            raise ValueError("--cfcr-images is required for --stage cfcr.")
        flat_aliases = [a for vals in (aliases_map or {}).values() for a in vals]
        extract_cfcr_narratives(
            cfg=cfg,
            client=client,
            encoder=encoder,
            coco_ann_path=cfcr_ann,
            image_dir=cfcr_images,
            out_jsonl_path=out_dir / "cfcr_narratives.jsonl",
            out_pkl_dir=out_dir / "cfcr_features_pkl",
            aliases=flat_aliases,
            limit=args.cfcr_limit,
        )
        client.save_usage_summary(out_dir / "api_usage_stats_cfcr.json")
        print(f"[Done] CFCR narratives written to {out_dir / 'cfcr_narratives.jsonl'}")
        return

    if args.base_ann is None:
        raise ValueError("--base-ann is required to enforce the base/novel information boundary.")

    all_cats, base_cats, novel_cats = load_coco_categories_and_split(
        all_ann_path=args.all_ann,
        base_ann_path=args.base_ann,
        seen_cats_json=args.seen_cats_json,
    )
    print(f"[Split] total={len(all_cats)}, base={len(base_cats)}, novel={len(novel_cats)}, domain={cfg.domain}")

    critic = FixedCLIPCritic(
        encoder=encoder,
        all_categories=[c["name"] for c in all_cats],
        class_template=cfg.class_template,
        k_comp=cfg.k_comp,
        lambda_base=cfg.lambda_base,
        lambda_novel=cfg.lambda_novel,
    )

    # Always export matched class-name baseline .npy for direct apples-to-apples comparison
    export_classname_baseline_npy(all_cats, critic, out_dir / "class_name_baseline.npy")

    records_path = out_dir / "structured_records.json"
    base_ev_path = out_dir / "base_visual_evidence.json"
    atlas_path = out_dir / "correlation_atlas.json"

    # Stage 1
    if args.stage in ("records", "all") or not records_path.exists():
        records = build_structured_records(cfg, client, all_cats, records_path, aliases_map=aliases_map)
        if args.stage == "records":
            client.save_usage_summary(out_dir / "api_usage_stats_records.json")
            print(f"[Done] Saved structured records to {records_path}")
            return
    else:
        records = json.loads(records_path.read_text(encoding="utf-8"))

    # Stage 2
    if args.stage in ("base-evidence", "all") or not base_ev_path.exists():
        if args.train_images is None and not cfg.mock:
            raise ValueError("--train-images is required for Stage 2 base crop sampling.")
        sampled_crops = sample_base_crops(
            base_ann_path=args.base_ann,
            train_image_dir=args.train_images or Path("."),
            base_categories=base_cats,
            m_base=cfg.m_base,
            seed=cfg.crop_sample_seed,
            min_crop_size=cfg.min_crop_size,
        )
        (out_dir / "sampled_base_crops.json").write_text(
            json.dumps(sampled_crops, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        all_cat_names = [c["name"] for c in all_cats]
        base_evidence = build_base_visual_evidence(
            cfg=cfg,
            client=client,
            critic=critic,
            base_categories=base_cats,
            sampled_crops=sampled_crops,
            out_path=base_ev_path,
            all_forbidden_terms=all_cat_names,
        )
        if args.stage == "base-evidence":
            client.save_usage_summary(out_dir / "api_usage_stats_base_evidence.json")
            print(f"[Done] Saved base visual evidence to {base_ev_path}")
            return
    else:
        base_evidence = json.loads(base_ev_path.read_text(encoding="utf-8"))

    # Stage 3
    if args.stage in ("atlas", "all") or not atlas_path.exists():
        atlas_entries = build_correlation_atlas(
            cfg=cfg,
            client=client,
            critic=critic,
            base_categories=base_cats,
            structured_records=records,
            base_evidence=base_evidence,
            out_path=atlas_path,
            aliases_map=aliases_map,
        )
        if args.stage == "atlas":
            client.save_usage_summary(out_dir / "api_usage_stats_atlas.json")
            print(f"[Done] Saved {len(atlas_entries)} Correlation Atlas entries to {atlas_path}")
            return
    else:
        atlas_entries = json.loads(atlas_path.read_text(encoding="utf-8"))

    # Targets to reconstruct: all novel categories (+ optional empty-box declared base classes)
    target_cats = list(novel_cats)
    if cfg.reconstruct_empty_base:
        empty_base = [c for c in base_cats if not base_evidence.get(str(c["id"]), {}).get("elite_descriptions")]
        if empty_base:
            print(f"[Info] Including {len(empty_base)} empty-box declared base classes in text-only reconstruction.")
            target_cats.extend(empty_base)

    # Stages 4-5 + Eq. (6) .npy export
    novel_results, traces = reconstruct_novel_prototypes(
        cfg=cfg,
        client=client,
        critic=critic,
        novel_categories=target_cats,
        structured_records=records,
        atlas_entries=atlas_entries,
        base_categories=base_cats,
        base_evidence=base_evidence,
        out_dir=out_dir,
        aliases_map=aliases_map,
    )

    suffix = f"{cfg.mode}_s{cfg.shuffle_seed}" if cfg.mode == "shuffled_atlas" else cfg.mode
    out_npy = out_dir / f"kspr_prototypes_{suffix}.npy"
    out_manifest = out_dir / f"kspr_prototypes_{suffix}_manifest.json"
    arr = export_prototype_cache_npy(
        all_categories=all_cats,
        base_evidence=base_evidence,
        novel_results=novel_results,
        critic=critic,
        out_npy_path=out_npy,
        manifest_path=out_manifest,
    )

    # Audit, diagnostics, comparison report, and API telemetry
    audit = build_audit_and_diagnostics(
        all_categories=all_cats,
        base_categories=base_cats,
        novel_categories=novel_cats,
        structured_records=records,
        base_evidence=base_evidence,
        atlas_entries=atlas_entries,
        novel_results={str(c["id"]): novel_results[str(c["id"])] for c in novel_cats if str(c["id"]) in novel_results},
        critic=critic,
        prototype_npy_path=out_npy,
        out_json_path=out_dir / f"audit_report_{suffix}.json",
        out_md_path=out_dir / f"audit_report_{suffix}.md",
        mode=suffix,
    )
    export_mode_comparison_markdown(
        out_dir=out_dir,
        modes=["kspr", "direct_retrieval", "no_atlas", f"shuffled_atlas_s{cfg.shuffle_seed}"],
        out_md_path=out_dir / "comparison_report.md",
    )
    client.save_usage_summary(out_dir / f"api_usage_stats_{suffix}.json")

    print(
        f"[Done] Mode={suffix} | audit_passed={audit['zero_shot_audit']['passed']} | "
        f"atlas_entries={len(atlas_entries)} | traces={len(traces)} | "
        f"prototype_cache={out_npy} shape={arr.shape}"
    )


if __name__ == "__main__":
    main()
