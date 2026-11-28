"""Stages 4-5: Algorithm 1 iterative novel prototype reconstruction, critic tracing, and .npy cache export."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from .atlas import AtlasRetriever, DirectBaseDescriptionRetriever
from .config import KSPRConfig
from .encoder import FixedCLIPCritic
from .llm_client import LVLMClient
from .text_utils import (
    build_forbidden_terms,
    deduplicate_texts,
    find_forbidden_term_hits,
    has_nonvisual_cue,
    load_prompt_template,
    normalize_for_match,
    normalize_text,
    serialize_structured_record,
    sha256_text,
    validate_candidate_response,
)


def _format_initial_user_prompt(
    user_tmpl: str,
    cname: str,
    clean_record: Dict[str, Any],
    forbidden_terms: Sequence[str],
    num_candidates: int,
    compact_output: bool = True,
) -> str:
    msg = (
        user_tmpl.replace("<NORMALIZED_TARGET_CATEGORY_NAME>", cname)
        .replace("<STRUCTURED_RECORD_JSON>", json.dumps(clean_record, ensure_ascii=False, separators=(",", ":")))
        .replace("<NORMALIZED_CATEGORY_AND_ALIAS_LIST>", json.dumps(list(forbidden_terms), ensure_ascii=False, separators=(",", ":")))
        .replace("number_of_candidates: 10", f"number_of_candidates: {num_candidates}")
    )
    if compact_output:
        msg += (
            "\nKeep each candidate sentence concise (15-25 words), cite 1-3 exact cues from structured_record, "
            "and return compact single-line JSON."
        )
    return msg


def _format_atlas_refinement_user_prompt(
    user_tmpl: str,
    cname: str,
    clean_record: Dict[str, Any],
    numbered_evidence: Sequence[Dict[str, Any]],
    current_elites: Sequence[str],
    forbidden_terms: Sequence[str],
    num_candidates: int,
    compact_output: bool = True,
) -> str:
    msg = (
        user_tmpl.replace("<NORMALIZED_TARGET_CATEGORY_NAME>", cname)
        .replace("<STRUCTURED_RECORD_JSON>", json.dumps(clean_record, ensure_ascii=False, separators=(",", ":")))
        .replace("<CURRENT_ELITE_DESCRIPTION_ARRAY>", json.dumps(list(current_elites), ensure_ascii=False, separators=(",", ":")))
        .replace("<NORMALIZED_CATEGORY_AND_ALIAS_LIST>", json.dumps(list(forbidden_terms), ensure_ascii=False, separators=(",", ":")))
        .replace("number_of_new_candidates: 10", f"number_of_new_candidates: {num_candidates}")
    )
    ev_start = msg.find("retrieved_atlas_evidence:")
    el_start = msg.find("current_elite_descriptions:")
    if ev_start != -1 and el_start != -1:
        msg = (
            msg[:ev_start]
            + "retrieved_atlas_evidence: "
            + json.dumps(list(numbered_evidence), ensure_ascii=False, separators=(",", ":"))
            + "\n"
            + msg[el_start:]
        )
    if compact_output:
        msg += (
            "\nKeep each candidate sentence concise (15-25 words), cite 1-3 exact cues from structured_record "
            "(not the visible_cue text), and return compact single-line JSON."
        )
    return msg


def _format_no_atlas_refinement_user_prompt(
    user_tmpl: str,
    cname: str,
    clean_record: Dict[str, Any],
    current_elites: Sequence[str],
    forbidden_terms: Sequence[str],
    num_candidates: int,
    compact_output: bool = True,
) -> str:
    msg = (
        user_tmpl.replace("<NORMALIZED_TARGET_CATEGORY_NAME>", cname)
        .replace("<STRUCTURED_RECORD_JSON>", json.dumps(clean_record, ensure_ascii=False, separators=(",", ":")))
        .replace("<CURRENT_ELITE_DESCRIPTION_ARRAY>", json.dumps(list(current_elites), ensure_ascii=False, separators=(",", ":")))
        .replace("<NORMALIZED_CATEGORY_AND_ALIAS_LIST>", json.dumps(list(forbidden_terms), ensure_ascii=False, separators=(",", ":")))
        .replace("number_of_new_candidates: 10", f"number_of_new_candidates: {num_candidates}")
    )
    if compact_output:
        msg += (
            "\nKeep each candidate sentence concise (15-25 words), cite 1-3 exact cues from structured_record, "
            "and return compact single-line JSON."
        )
    return msg


def _format_direct_retrieval_user_prompt(
    user_tmpl: str,
    cname: str,
    clean_record: Dict[str, Any],
    numbered_base_descs: Sequence[Dict[str, Any]],
    current_elites: Sequence[str],
    forbidden_terms: Sequence[str],
    num_candidates: int,
    compact_output: bool = True,
) -> str:
    msg = (
        user_tmpl.replace("<NORMALIZED_TARGET_CATEGORY_NAME>", cname)
        .replace("<STRUCTURED_RECORD_JSON>", json.dumps(clean_record, ensure_ascii=False, separators=(",", ":")))
        .replace("<CURRENT_ELITE_DESCRIPTION_ARRAY>", json.dumps(list(current_elites), ensure_ascii=False, separators=(",", ":")))
        .replace("<NORMALIZED_CATEGORY_AND_ALIAS_LIST>", json.dumps(list(forbidden_terms), ensure_ascii=False, separators=(",", ":")))
        .replace("number_of_new_candidates: 10", f"number_of_new_candidates: {num_candidates}")
    )
    ev_start = msg.find("retrieved_base_descriptions:")
    el_start = msg.find("current_elite_descriptions:")
    if ev_start != -1 and el_start != -1:
        msg = (
            msg[:ev_start]
            + "retrieved_base_descriptions: "
            + json.dumps(list(numbered_base_descs), ensure_ascii=False, separators=(",", ":"))
            + "\n"
            + msg[el_start:]
        )
    if compact_output:
        msg += (
            "\nKeep each candidate sentence concise (15-25 words), cite 1-3 exact cues from structured_record, "
            "and return compact single-line JSON."
        )
    return msg


def _map_structured_cues_to_ids(
    supporting_cues: Sequence[Dict[str, str]],
    record: Dict[str, Any],
) -> List[str]:
    lookup: Dict[Tuple[str, str], str] = {}
    for slot in record["slot_order"]:
        for c in record["slots"].get(slot, []):
            lookup[(normalize_for_match(slot), normalize_for_match(c["text"]))] = c["cue_id"]

    ids: List[str] = []
    seen = set()
    for sc in supporting_cues:
        key = (normalize_for_match(sc["slot"]), normalize_for_match(sc["cue"]))
        cid = lookup.get(key)
        if cid and cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return ids


def reconstruct_novel_prototypes(
    cfg: KSPRConfig,
    client: LVLMClient,
    critic: FixedCLIPCritic,
    novel_categories: Sequence[Dict[str, Any]],
    structured_records: Dict[str, Dict[str, Any]],
    atlas_entries: Sequence[Dict[str, Any]],
    base_categories: Sequence[Dict[str, Any]],
    base_evidence: Dict[str, Dict[str, Any]],
    out_dir: Path,
    aliases_map: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Run Algorithm 1 for every novel category under mode in {kspr, no_atlas, shuffled_atlas, direct_retrieval}."""
    if cfg.mode not in ("kspr", "no_atlas", "shuffled_atlas", "direct_retrieval"):
        raise ValueError(f"Unsupported reconstruction mode: {cfg.mode!r}")

    init_sys, init_user, _ = load_prompt_template("04_initial_candidate_generation_prompt.txt")
    atlas_sys, atlas_user, _ = load_prompt_template("05_atlas_refinement_prompt.txt")
    no_atlas_sys, no_atlas_user, _ = load_prompt_template("05b_no_atlas_refinement_prompt.txt")
    direct_sys, direct_user, _ = load_prompt_template("05c_direct_retrieval_refinement_prompt.txt")

    atlas_retriever: Optional[AtlasRetriever] = None
    direct_retriever: Optional[DirectBaseDescriptionRetriever] = None
    if cfg.mode in ("kspr", "shuffled_atlas"):
        atlas_retriever = AtlasRetriever(
            atlas_entries=atlas_entries,
            critic=critic,
            k_ret=cfg.k_ret,
            low_match_threshold=cfg.low_match_threshold,
            shuffled=(cfg.mode == "shuffled_atlas"),
            shuffle_seed=cfg.shuffle_seed,
        )
    elif cfg.mode == "direct_retrieval":
        direct_retriever = DirectBaseDescriptionRetriever(
            base_categories=base_categories,
            structured_records=structured_records,
            base_evidence=base_evidence,
            critic=critic,
            top_k=cfg.direct_retrieval_k,
        )

    def _reconstruct_one(cat: Dict[str, Any]) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
        cid = str(cat["id"])
        cname = normalize_text(cat["name"])
        rec = structured_records[cid]
        serialized_rec = serialize_structured_record(rec) or cname
        aliases = (aliases_map or {}).get(cid, []) or (aliases_map or {}).get(cname, [])
        forbidden = build_forbidden_terms(cname, aliases)

        clean_rec = {
            "domain": rec["domain"],
            "slots": {s: [c["text"] for c in rec["slots"].get(s, [])] for s in rec["slot_order"]},
        }

        # Step 1 (Algorithm 1, Line 4-5): Initial generation B_0 (Round 0)
        init_msg = _format_initial_user_prompt(
            init_user, cname, clean_rec, forbidden, cfg.candidates_per_call, compact_output=cfg.compact_prompt_output
        )
        init_resp = client.request_json(
            stage="initial_candidates",
            cache_key=f"init::{cid}::{sha256_text(init_msg)}",
            system_msg=init_sys,
            user_msg=init_msg,
            temperature=cfg.initial_candidate_temperature,
            top_p=cfg.initial_candidate_top_p,
            validator=lambda obj: validate_candidate_response(
                obj, expected_count=cfg.candidates_per_call, forbidden_terms=forbidden
            ),
            mock_context={
                "structured_record": rec,
                "num_candidates": cfg.candidates_per_call,
                "round_idx": 0,
            },
        )

        # Retrieve evidence once before refinement loop (Algorithm 1, Line 6)
        retrieved_atlas: List[Dict[str, Any]] = []
        retrieved_base_descs: List[Dict[str, Any]] = []
        retrieval_diag: Dict[str, Any] = {
            "num_query_cues": 0,
            "matched_cues": [],
            "unmatched_cues": [],
            "fallback_level": "no_atlas" if cfg.mode == "no_atlas" else "primary",
            "mean_retrieval_weight": 0.0,
            "max_retrieval_weight": 0.0,
        }
        if atlas_retriever is not None:
            retrieved_atlas, retrieval_diag = atlas_retriever.retrieve_with_diagnostics(
                rec, fallback_strategy=cfg.fallback_strategy
            )
        elif direct_retriever is not None:
            retrieved_base_descs = direct_retriever.retrieve(rec)
            ws = [d["retrieval_weight"] for d in retrieved_base_descs]
            retrieval_diag = {
                "num_query_cues": sum(len(rec["slots"].get(s, [])) for s in rec["slot_order"]),
                "matched_cues": [],
                "unmatched_cues": [],
                "fallback_level": "direct_retrieval" if retrieved_base_descs else "record_only",
                "mean_retrieval_weight": float(np.mean(ws)) if ws else 0.0,
                "max_retrieval_weight": float(np.max(ws)) if ws else 0.0,
            }

        traces: List[Dict[str, Any]] = []
        pool_items: List[Dict[str, Any]] = []

        def _evaluate_and_select(round_idx: int, batch_cands: Sequence[Dict[str, Any]], ev_id_map: Dict[int, str]) -> None:
            nonlocal pool_items
            new_entries: List[Dict[str, Any]] = []
            for idx, cand in enumerate(batch_cands, start=1):
                txt = cand["text"]
                if has_nonvisual_cue(txt):
                    continue
                hits = find_forbidden_term_hits(txt, forbidden)
                if hits:
                    continue
                supp_atlas_ids = []
                if "supporting_atlas_evidence_numbers" in cand:
                    supp_atlas_ids = [ev_id_map[n] for n in cand["supporting_atlas_evidence_numbers"] if n in ev_id_map]
                elif "supporting_base_description_numbers" in cand:
                    supp_atlas_ids = [ev_id_map[n] for n in cand["supporting_base_description_numbers"] if n in ev_id_map]
                new_entries.append(
                    {
                        "candidate_id": f"cand_{cid}_r{round_idx}_{idx:02d}",
                        "round": round_idx,
                        "text": txt,
                        "supporting_structured_cues": _map_structured_cues_to_ids(
                            cand["supporting_structured_cues"], rec
                        ),
                        "supporting_atlas_entry_ids": supp_atlas_ids,
                        "excluded_nonvisual_cues": cand["excluded_nonvisual_cues"],
                    }
                )

            merged = pool_items + new_entries
            deduped = deduplicate_texts(
                merged,
                text_key="text",
                encode_fn=critic.encoder.encode_texts,
                cosine_threshold=cfg.dedup_cosine_threshold,
            )
            scores = critic.score_target_candidates(
                [x["text"] for x in deduped],
                serialized_record=serialized_rec,
                category=cat["name"],
            )
            for item, sc in zip(deduped, scores):
                item["scores"] = sc

            deduped.sort(key=lambda x: x["scores"]["total"], reverse=True)
            kept = deduped[: cfg.p_target]
            kept_ids = {x["candidate_id"] for x in kept}
            pool_items = kept

            # Emit candidate_trace.schema.json entries for candidates evaluated in this round
            dedup_map = {x["candidate_id"]: x for x in deduped}
            for item in new_entries:
                scored_item = dedup_map.get(item["candidate_id"])
                if scored_item is None:
                    # Deduplicated against an existing higher-priority candidate; score for trace completeness
                    sc = critic.score_target_candidates([item["text"]], serialized_rec, cat["name"])[0]
                    decision = "discard"
                else:
                    sc = scored_item["scores"]
                    decision = "keep" if item["candidate_id"] in kept_ids else "discard"
                traces.append(
                    {
                        "category_id": cid,
                        "round": round_idx,
                        "candidate_id": item["candidate_id"],
                        "text": item["text"],
                        "supporting_structured_cues": item["supporting_structured_cues"],
                        "supporting_atlas_entry_ids": item["supporting_atlas_entry_ids"],
                        "excluded_nonvisual_cues": item["excluded_nonvisual_cues"],
                        "scores": sc,
                        "decision": decision,
                        "forbidden_term_hits": [],
                    }
                )

        # Round 0 selection
        _evaluate_and_select(0, init_resp["candidates"], {})

        # Steps t = 1 .. T (Algorithm 1, Lines 7-15)
        for t in range(1, cfg.refinement_rounds + 1):
            current_elite_texts = [x["text"] for x in pool_items]
            mode_tag = f"{cfg.mode}_s{cfg.shuffle_seed}" if cfg.mode == "shuffled_atlas" else cfg.mode

            if cfg.mode in ("kspr", "shuffled_atlas") and retrieved_atlas:
                prompt_atlas = (
                    retrieved_atlas[: cfg.max_atlas_evidence_in_prompt]
                    if cfg.max_atlas_evidence_in_prompt > 0
                    else retrieved_atlas
                )
                numbered_ev = [
                    {
                        "number": i,
                        "structured_slot": e["structured_slot"],
                        "retrieval_key": e["retrieval_key"],
                        "visible_cue": e["visible_cue"],
                    }
                    for i, e in enumerate(prompt_atlas, start=1)
                ]
                ev_id_map = {i: e["atlas_entry_id"] for i, e in enumerate(prompt_atlas, start=1)}
                msg = _format_atlas_refinement_user_prompt(
                    atlas_user,
                    cname,
                    clean_rec,
                    numbered_ev,
                    current_elite_texts,
                    forbidden,
                    cfg.candidates_per_call,
                    compact_output=cfg.compact_prompt_output,
                )
                resp = client.request_json(
                    stage="atlas_refinement",
                    cache_key=f"ref::{mode_tag}::{cid}::r{t}::{sha256_text(msg)}",
                    system_msg=atlas_sys,
                    user_msg=msg,
                    temperature=cfg.refinement_temperature,
                    top_p=cfg.refinement_top_p,
                    validator=lambda obj: validate_candidate_response(
                        obj,
                        expected_count=cfg.candidates_per_call,
                        forbidden_terms=forbidden,
                        require_atlas_numbers=True,
                        max_evidence_number=len(numbered_ev),
                    ),
                    mock_context={
                        "structured_record": rec,
                        "num_candidates": cfg.candidates_per_call,
                        "round_idx": t,
                        "num_evidence": len(numbered_ev),
                    },
                )
                _evaluate_and_select(t, resp["candidates"], ev_id_map)

            elif cfg.mode == "direct_retrieval" and retrieved_base_descs:
                numbered_descs = [
                    {"number": i, "description": d["description"]}
                    for i, d in enumerate(retrieved_base_descs, start=1)
                ]
                ev_id_map = {i: d["description_id"] for i, d in enumerate(retrieved_base_descs, start=1)}
                msg = _format_direct_retrieval_user_prompt(
                    direct_user,
                    cname,
                    clean_rec,
                    numbered_descs,
                    current_elite_texts,
                    forbidden,
                    cfg.candidates_per_call,
                    compact_output=cfg.compact_prompt_output,
                )
                resp = client.request_json(
                    stage="direct_retrieval_refinement",
                    cache_key=f"ref::{mode_tag}::{cid}::r{t}::{sha256_text(msg)}",
                    system_msg=direct_sys,
                    user_msg=msg,
                    temperature=cfg.refinement_temperature,
                    top_p=cfg.refinement_top_p,
                    validator=lambda obj: validate_candidate_response(
                        obj,
                        expected_count=cfg.candidates_per_call,
                        forbidden_terms=forbidden,
                        require_base_desc_numbers=True,
                        max_evidence_number=len(numbered_descs),
                    ),
                    mock_context={
                        "structured_record": rec,
                        "num_candidates": cfg.candidates_per_call,
                        "round_idx": t,
                        "num_evidence": len(numbered_descs),
                    },
                )
                _evaluate_and_select(t, resp["candidates"], ev_id_map)

            else:
                # Matched no-Atlas control OR deterministic fallback when Atlas returns zero matches above threshold
                msg = _format_no_atlas_refinement_user_prompt(
                    no_atlas_user,
                    cname,
                    clean_rec,
                    current_elite_texts,
                    forbidden,
                    cfg.candidates_per_call,
                    compact_output=cfg.compact_prompt_output,
                )
                resp = client.request_json(
                    stage="no_atlas_refinement",
                    cache_key=f"ref::{mode_tag}::fallback::{cid}::r{t}::{sha256_text(msg)}",
                    system_msg=no_atlas_sys,
                    user_msg=msg,
                    temperature=cfg.refinement_temperature,
                    top_p=cfg.refinement_top_p,
                    validator=lambda obj: validate_candidate_response(
                        obj, expected_count=cfg.candidates_per_call, forbidden_terms=forbidden
                    ),
                    mock_context={
                        "structured_record": rec,
                        "num_candidates": cfg.candidates_per_call,
                        "round_idx": t,
                        "num_evidence": 0,
                    },
                )
                _evaluate_and_select(t, resp["candidates"], {})

        summary = {
            "category_id": cid,
            "category_name": cname,
            "mode": cfg.mode,
            "used_fallback_no_evidence": (
                cfg.mode in ("kspr", "shuffled_atlas") and len(retrieved_atlas) == 0
            ) or (cfg.mode == "direct_retrieval" and len(retrieved_base_descs) == 0),
            "retrieval_diagnostics": retrieval_diag,
            "num_retrieved_evidence": len(retrieved_atlas) if cfg.mode in ("kspr", "shuffled_atlas") else len(retrieved_base_descs),
            "retrieved_atlas_evidence": retrieved_atlas,
            "retrieved_base_descriptions": retrieved_base_descs,
            "elite_descriptions": pool_items,
        }
        return cid, summary, traces

    novel_results: Dict[str, Dict[str, Any]] = {}
    all_traces: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futures = [pool.submit(_reconstruct_one, c) for c in novel_categories]
        for fut in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc=f"Stage 4-5: Novel reconstruction ({cfg.mode})",
        ):
            cid, summary, tr = fut.result()
            novel_results[cid] = summary
            all_traces.extend(tr)

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{cfg.mode}_s{cfg.shuffle_seed}" if cfg.mode == "shuffled_atlas" else cfg.mode
    (out_dir / f"novel_reconstructed_{suffix}.json").write_text(
        json.dumps(novel_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / f"candidate_trace_{suffix}.jsonl").open("w", encoding="utf-8") as f:
        for row in all_traces:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return novel_results, all_traces


def export_prototype_cache_npy(
    all_categories: Sequence[Dict[str, Any]],
    base_evidence: Dict[str, Dict[str, Any]],
    novel_results: Dict[str, Dict[str, Any]],
    critic: FixedCLIPCritic,
    out_npy_path: Path,
    manifest_path: Optional[Path] = None,
) -> np.ndarray:
    """Eq. (6): Encode base & novel prototypes into a (C, D) float32 .npy cache ordered by category ID."""
    ordered = sorted(all_categories, key=lambda x: x["id"])
    rows: List[np.ndarray] = []
    manifest: List[Dict[str, Any]] = []

    for idx, cat in enumerate(ordered):
        cid = str(cat["id"])
        cname = cat["name"]
        if cid in base_evidence and base_evidence[cid].get("elite_descriptions"):
            descs = [e["description"] for e in base_evidence[cid]["elite_descriptions"]]
            source = "base_crop_grounded"
        elif cid in novel_results and novel_results[cid].get("elite_descriptions"):
            descs = [e["text"] for e in novel_results[cid]["elite_descriptions"]]
            source = f"novel_{novel_results[cid]['mode']}"
        else:
            descs = []
            source = "class_name_fallback"

        proto = critic.encode_prototype(descs, fallback_category=cname)
        rows.append(proto)
        manifest.append(
            {
                "row_index": idx,
                "category_id": cat["id"],
                "category_name": cname,
                "source": source,
                "num_descriptions": len(descs),
                "descriptions": descs,
            }
        )

    arr = np.stack(rows, axis=0).astype(np.float32)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy_path, arr)
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return arr


def export_classname_baseline_npy(
    all_categories: Sequence[Dict[str, Any]],
    critic: FixedCLIPCritic,
    out_npy_path: Path,
) -> np.ndarray:
    """Export matched class-name template baseline (C, D) float32 .npy using the exact same frozen CLIP encoder."""
    ordered = sorted(all_categories, key=lambda x: x["id"])
    rows = [critic.template_embs[critic.cat_to_idx[c["name"]]].astype(np.float32) for c in ordered]
    arr = np.stack(rows, axis=0).astype(np.float32)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy_path, arr)
    return arr
