"""Stages 1-3: Structured records, crop-grounded base evidence, Correlation Atlas, and retrieval operators."""

from __future__ import annotations

import concurrent.futures
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from .config import KSPRConfig
from .encoder import FixedCLIPCritic
from .llm_client import LVLMClient
from .text_utils import (
    build_forbidden_terms,
    deduplicate_texts,
    has_nonvisual_cue,
    load_prompt_template,
    normalize_for_match,
    normalize_text,
    serialize_structured_record,
    sha256_text,
    validate_association_response,
    validate_base_evidence_response,
    validate_structured_record_response,
)


def load_coco_categories_and_split(
    all_ann_path: Path,
    base_ann_path: Optional[Path] = None,
    base_names_override: Optional[Sequence[str]] = None,
    seen_cats_json: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load full category list in evaluator ID order and partition into base vs novel categories.

    Strictly enforces the information boundary: base categories come from the declared seen
    category manifest or training annotation file; all remaining categories are treated as novel.
    """
    all_data = json.loads(Path(all_ann_path).read_text(encoding="utf-8"))
    all_cats = sorted(all_data["categories"], key=lambda x: x["id"])

    if base_names_override is not None:
        base_name_set = {normalize_for_match(n) for n in base_names_override}
        base_cats = [c for c in all_cats if normalize_for_match(c["name"]) in base_name_set]
    elif seen_cats_json is not None:
        seen_data = json.loads(Path(seen_cats_json).read_text(encoding="utf-8"))
        raw_list = seen_data["categories"] if isinstance(seen_data, dict) and "categories" in seen_data else seen_data
        base_id_set = {c["id"] for c in raw_list}
        base_cats = [c for c in all_cats if c["id"] in base_id_set]
    elif base_ann_path is not None:
        base_data = json.loads(Path(base_ann_path).read_text(encoding="utf-8"))
        declared_base_ids = {c["id"] for c in base_data.get("categories", [])}
        if 0 < len(declared_base_ids) < len(all_cats):
            # File already declares the exact base subset (e.g. instances_train2017_seen_2.json)
            base_id_set = declared_base_ids
        else:
            # oriorder file lists all categories; infer base classes from annotated training boxes
            ann_cat_ids = {a["category_id"] for a in base_data.get("annotations", [])}
            base_id_set = ann_cat_ids if ann_cat_ids else declared_base_ids
        base_cats = [c for c in all_cats if c["id"] in base_id_set]
    else:
        raise ValueError("Provide base_ann_path, seen_cats_json, or base_names_override to define the base/novel split.")

    base_ids = {c["id"] for c in base_cats}
    novel_cats = [c for c in all_cats if c["id"] not in base_ids]
    return all_cats, base_cats, novel_cats


def sample_base_crops(
    base_ann_path: Path,
    train_image_dir: Path,
    base_categories: Sequence[Dict[str, Any]],
    m_base: int = 10,
    seed: int = 42,
    min_crop_size: int = 8,
) -> Dict[str, List[Dict[str, Any]]]:
    """Sample M_base annotated ground-truth crops per base category using a fixed seed (Section 3.2.1)."""
    data = json.loads(Path(base_ann_path).read_text(encoding="utf-8"))
    img_map = {img["id"]: img for img in data["images"]}
    base_id_to_name = {c["id"]: c["name"] for c in base_categories}

    by_cat: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in data.get("annotations", []):
        cid = ann["category_id"]
        if cid not in base_id_to_name:
            continue
        if ann.get("iscrowd", 0):
            continue
        bbox = ann.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4 or bbox[2] < min_crop_size or bbox[3] < min_crop_size:
            continue
        img_info = img_map.get(ann["image_id"])
        if not img_info:
            continue
        by_cat[cid].append(
            {
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": img_info["file_name"],
                "image_path": str(Path(train_image_dir) / img_info["file_name"]),
                "bbox": [float(v) for v in bbox],
                "category_id": str(cid),
                "category_name": base_id_to_name[cid],
            }
        )

    rng = random.Random(seed)
    sampled: Dict[str, List[Dict[str, Any]]] = {}
    for cat in sorted(base_categories, key=lambda x: x["id"]):
        cid = cat["id"]
        pool = sorted(by_cat.get(cid, []), key=lambda x: (x["image_id"], x["annotation_id"]))
        if len(pool) > m_base:
            chosen = rng.sample(pool, m_base)
            chosen.sort(key=lambda x: (x["image_id"], x["annotation_id"]))
        else:
            chosen = pool
        sampled[str(cid)] = chosen
    return sampled


def crop_box_from_image(image_path: str, bbox: Sequence[float]) -> Image.Image:
    x, y, w, h = bbox
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        W, H = rgb.size
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(W, max(x1 + 1, int(round(x + w))))
        y2 = min(H, max(y1 + 1, int(round(y + h))))
        return rgb.crop((x1, y1, x2, y2)).copy()


def build_structured_records(
    cfg: KSPRConfig,
    client: LVLMClient,
    categories: Sequence[Dict[str, Any]],
    out_path: Path,
    aliases_map: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Stage 1: Build text-only structured records R_c for both base and novel categories."""
    sys_tmpl, user_tmpl, prompt_sha = load_prompt_template("01_structured_record_prompt.txt")
    ordered_slots = cfg.resolve_slots()
    cfg_sha = cfg.config_sha256()

    slot_json_lines = ",\n".join(f'    "{s}": ["..."]' for s in ordered_slots)
    expected_json_block = (
        "{\n"
        f'  "domain": "{cfg.domain}",\n'
        '  "slots": {\n'
        f"{slot_json_lines}\n"
        "  },\n"
        '  "uncertain_cues": []\n'
        "}"
    )

    def _process_cat(cat: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        cid = str(cat["id"])
        cname = normalize_text(cat["name"])
        aliases = (aliases_map or {}).get(cid, []) or (aliases_map or {}).get(cname, [])
        forbidden = build_forbidden_terms(cname, aliases)

        user_msg = (
            user_tmpl.replace("<NORMALIZED_CATEGORY_NAME>", cname)
            .replace("<DOMAIN>", cfg.domain)
            .replace("<ORDERED_SLOT_LIST>", "[" + ", ".join(ordered_slots) + "]")
        )
        # Replace example return block so it exactly reflects ordered_slots
        ret_idx = user_msg.find("Return exactly:")
        if ret_idx != -1:
            hints: List[str] = []
            if cfg.max_cues_per_slot > 0:
                hints.append(f"Keep each slot concise: at most {cfg.max_cues_per_slot} distinct high-signal atomic cues per slot.")
            if cfg.compact_prompt_output:
                hints.append("Return compact minified JSON on a single line without extra indentation.")
            cap_note = ("\n" + " ".join(hints) + "\n\n") if hints else "\n"
            user_msg = user_msg[:ret_idx] + cap_note + "Return exactly:\n" + expected_json_block

        resp = client.request_json(
            stage="structured_record",
            cache_key=f"{cfg.domain}::{cid}::{cname}::{','.join(ordered_slots)}::cap{cfg.max_cues_per_slot}",
            system_msg=sys_tmpl,
            user_msg=user_msg,
            temperature=cfg.structured_record_temperature,
            top_p=cfg.structured_record_top_p,
            validator=lambda obj: validate_structured_record_response(obj, cfg.domain, ordered_slots, forbidden),
            mock_context={
                "category_name": cname,
                "domain": cfg.domain,
                "ordered_slots": ordered_slots,
            },
        )

        # Attach local identifiers matching structured_record.schema.json
        slots_with_ids: Dict[str, List[Dict[str, str]]] = {}
        cue_counter = 1
        for slot in ordered_slots:
            raw_cues = resp["slots"].get(slot, [])
            if cfg.max_cues_per_slot > 0:
                raw_cues = raw_cues[: cfg.max_cues_per_slot]
            entries = []
            for cue_txt in raw_cues:
                entries.append({"cue_id": f"cue_{cid}_{cue_counter:03d}", "text": cue_txt})
                cue_counter += 1
            slots_with_ids[slot] = entries

        record = {
            "record_id": f"rec_{cid}",
            "category_id": cid,
            "domain": cfg.domain,
            "slot_order": list(ordered_slots),
            "slots": slots_with_ids,
            "uncertain_cues": resp["uncertain_cues"],
            "generator": {
                "model": cfg.model,
                "revision": cfg.model_revision,
                "prompt_sha256": prompt_sha,
                "config_sha256": cfg_sha,
            },
        }
        return cid, record

    records: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futures = [pool.submit(_process_cat, c) for c in categories]
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Stage 1: Structured records"):
            cid, rec = fut.result()
            records[cid] = rec

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def build_base_visual_evidence(
    cfg: KSPRConfig,
    client: LVLMClient,
    critic: FixedCLIPCritic,
    base_categories: Sequence[Dict[str, Any]],
    sampled_crops: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
    all_forbidden_terms: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Stage 2: Crop-grounded base descriptions + Fixed CLIP Critic selection of top P_base elites (Eq. 2)."""
    sys_tmpl, user_tmpl, prompt_sha = load_prompt_template("02_base_visual_evidence_prompt.txt")
    global_forbidden = list(all_forbidden_terms or [])

    def _describe_crop(cid: str, cname: str, idx: int, crop_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if cfg.mock:
            crop_img = Image.new("RGB", (64, 64), color=((int(cid) * 37 + idx * 19) % 255, 120, 80))
        else:
            if not Path(crop_meta["image_path"]).exists():
                return None
            crop_img = crop_box_from_image(crop_meta["image_path"], crop_meta["bbox"])

        # Appearance-only prompt: image ONLY, NO category name passed to LVLM (Supplementary Section 1)
        user_msg = user_tmpl.replace("image: <BASE_CATEGORY_ANNOTATED_CROP>", "image: [attached crop]")
        if cfg.compact_prompt_output:
            user_msg += (
                "\nKeep description concise (15-30 words), each aspect text under 8 words "
                "(at most 4 aspects), and return compact single-line JSON."
            )
        forbidden = build_forbidden_terms(cname, global_forbidden)

        resp = client.request_json(
            stage="base_evidence",
            cache_key=f"crop::{cid}::{crop_meta['image_id']}::{crop_meta['annotation_id']}::c={cfg.compact_prompt_output}",
            system_msg=sys_tmpl,
            user_msg=user_msg,
            temperature=cfg.base_evidence_temperature,
            top_p=cfg.base_evidence_top_p,
            validator=lambda obj: validate_base_evidence_response(obj, forbidden),
            image=crop_img,
            image_max_side=cfg.crop_max_side,
            mock_context={"category_name": cname, "crop_index": idx},
        )
        return {
            "description_id": f"base_{cid}_desc_{idx + 1:02d}",
            "crop_index": idx,
            "annotation_id": crop_meta["annotation_id"],
            "image_id": crop_meta["image_id"],
            "description": resp["description"],
            "aspects": resp["aspects"],
            "excluded_nonvisual_cues": resp["excluded_nonvisual_cues"],
            "_image": crop_img,
        }

    # Generate all crop descriptions in parallel
    tasks = []
    for cat in base_categories:
        cid = str(cat["id"])
        cname = normalize_text(cat["name"])
        for idx, crop_meta in enumerate(sampled_crops.get(cid, [])):
            tasks.append((cid, cname, idx, crop_meta))

    raw_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futs = {pool.submit(_describe_crop, cid, cname, idx, cm): cid for cid, cname, idx, cm in tasks}
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Stage 2: Base crop evidence"):
            cid = futs[fut]
            res = fut.result()
            if res is not None:
                raw_by_cat[cid].append(res)

    # Filter, deduplicate, score with Eq. (2), and select top P_base elites
    base_evidence: Dict[str, Dict[str, Any]] = {}
    for cat in base_categories:
        cid = str(cat["id"])
        cname = normalize_text(cat["name"])
        items = sorted(raw_by_cat.get(cid, []), key=lambda x: x["crop_index"])
        # Remove descriptions with nonvisual cues
        filtered = [x for x in items if not has_nonvisual_cue(x["description"])]
        if not filtered:
            filtered = items

        deduped = deduplicate_texts(
            filtered,
            text_key="description",
            encode_fn=critic.encoder.encode_texts,
            cosine_threshold=cfg.dedup_cosine_threshold,
        )

        if deduped:
            scores = critic.score_base_descriptions(
                [x["description"] for x in deduped],
                [x["_image"] for x in deduped],
                category=cat["name"],
            )
            for item, sc in zip(deduped, scores):
                item["scores"] = sc
                item.pop("_image", None)
            deduped.sort(key=lambda x: x["scores"]["total"], reverse=True)
            elites = deduped[: cfg.p_base]
            for rank, item in enumerate(elites, start=1):
                item["elite_rank"] = rank
        else:
            elites = []

        for item in items:
            item.pop("_image", None)

        base_evidence[cid] = {
            "category_id": cid,
            "category_name": cname,
            "prompt_sha256": prompt_sha,
            "num_sampled_crops": len(sampled_crops.get(cid, [])),
            "elite_descriptions": elites,
            "all_candidates": [
                {k: v for k, v in x.items() if k != "_image"} for x in deduped
            ],
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(base_evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return base_evidence


def build_correlation_atlas(
    cfg: KSPRConfig,
    client: LVLMClient,
    critic: FixedCLIPCritic,
    base_categories: Sequence[Dict[str, Any]],
    structured_records: Dict[str, Dict[str, Any]],
    base_evidence: Dict[str, Dict[str, Any]],
    out_path: Path,
    aliases_map: Optional[Dict[str, List[str]]] = None,
) -> List[Dict[str, Any]]:
    """Stage 3: Association mining & Eq. (3) scoring to construct Correlation Atlas A."""
    sys_tmpl, user_tmpl, _ = load_prompt_template("03_association_mining_prompt.txt")
    ordered_slots = cfg.resolve_slots()

    def _mine_category(cat: Dict[str, Any]) -> List[Dict[str, Any]]:
        cid = str(cat["id"])
        cname = normalize_text(cat["name"])
        rec = structured_records[cid]
        elites = base_evidence.get(cid, {}).get("elite_descriptions", [])
        if not elites:
            return []

        aliases = (aliases_map or {}).get(cid, []) or (aliases_map or {}).get(cname, [])
        forbidden = build_forbidden_terms(cname, aliases)

        # Clean structured record payload (no local IDs sent to API per Supplementary Section 1)
        clean_rec = {
            "domain": rec["domain"],
            "slots": {s: [c["text"] for c in rec["slots"].get(s, [])] for s in rec["slot_order"]},
        }
        numbered_elites = [
            {"number": idx, "description": e["description"]}
            for idx, e in enumerate(elites, start=1)
        ]

        user_msg = (
            user_tmpl.replace("<NORMALIZED_BASE_CATEGORY_NAME>", cname)
            .replace("<STRUCTURED_RECORD_JSON>", json.dumps(clean_rec, ensure_ascii=False, separators=(",", ":")))
        )
        # Replace placeholder numbered_elite_descriptions block with compact JSON
        start_m = user_msg.find("numbered_elite_descriptions:")
        ret_m = user_msg.find("Return exactly:")
        if start_m != -1 and ret_m != -1:
            compact_hint = (
                "For nonvisual or unsupported cues, set visible_cue to \"\" and keep reason under 5 words; "
                "prioritize visual associations and return compact single-line JSON.\n\n"
                if cfg.compact_prompt_output
                else ""
            )
            user_msg = (
                user_msg[:start_m]
                + "numbered_elite_descriptions: "
                + json.dumps(numbered_elites, ensure_ascii=False, separators=(",", ":"))
                + "\n\n"
                + compact_hint
                + user_msg[ret_m:]
            )

        resp = client.request_json(
            stage="association_mining",
            cache_key=f"assoc::{cid}::{sha256_text(json.dumps(numbered_elites, sort_keys=True))}",
            system_msg=sys_tmpl,
            user_msg=user_msg,
            temperature=cfg.association_temperature,
            top_p=cfg.association_top_p,
            validator=lambda obj: validate_association_response(obj, ordered_slots, len(elites), forbidden),
            mock_context={
                "structured_record": rec,
                "num_elite_descriptions": len(elites),
            },
        )

        # Map slot -> atomic source cues to find best matching source cue r_hat
        slot_cues = {s: [c["text"] for c in rec["slots"].get(s, [])] for s in rec["slot_order"]}
        elite_texts = [e["description"] for e in elites]
        elite_ids = [e["description_id"] for e in elites]
        src_artifact_sha = sha256_text(json.dumps({"record": clean_rec, "elites": elite_texts}, sort_keys=True))

        entries: List[Dict[str, Any]] = []
        seen_pairs = set()
        for prop in resp["associations"]:
            if prop["status"] != "visual":
                continue
            rk = prop["retrieval_key"]
            vc = prop["visible_cue"]
            slot = prop["structured_slot"]
            if not rk or not vc or has_nonvisual_cue(vc):
                continue
            pair_key = (slot, normalize_for_match(rk), normalize_for_match(vc))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Determine source cue r_hat from the structured record slot (highest CLIP sim if paraphrased)
            cand_src_cues = slot_cues.get(slot, []) or [rk]
            if len(cand_src_cues) == 1:
                r_hat = cand_src_cues[0]
            else:
                rk_emb = critic.encoder.encode_texts([rk])[0]
                src_embs = critic.encoder.encode_texts(cand_src_cues)
                r_hat = cand_src_cues[int(np.argmax(src_embs @ rk_emb))]

            # Eq. (3)
            assoc_score, sem_corr, vis_sup = critic.score_association(
                retrieval_key=rk,
                source_cue=r_hat,
                visible_cue=vc,
                elite_descriptions=elite_texts,
            )
            supp_ids = [elite_ids[n - 1] for n in prop["support_description_numbers"]]
            entries.append(
                {
                    "atlas_entry_id": "",  # assigned deterministically after sorting
                    "structured_slot": slot,
                    "retrieval_key": rk,
                    "visible_cue": vc,
                    "source_category_id": cid,
                    "source_description_ids": supp_ids,
                    "association_score": float(assoc_score),
                    "semantic_correspondence": float(sem_corr),
                    "visual_support": float(vis_sup),
                    "is_visual": True,
                    "source_artifact_sha256": src_artifact_sha,
                }
            )
        return entries

    all_entries: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futures = [pool.submit(_mine_category, c) for c in base_categories]
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Stage 3: Correlation Atlas"):
            all_entries.extend(fut.result())

    # Deterministic ordering & local atlas_entry_id assignment (atlas_entry.schema.json)
    all_entries.sort(
        key=lambda e: (
            int(e["source_category_id"]) if e["source_category_id"].isdigit() else e["source_category_id"],
            e["structured_slot"],
            normalize_for_match(e["retrieval_key"]),
            normalize_for_match(e["visible_cue"]),
        )
    )
    for i, e in enumerate(all_entries, start=1):
        e["atlas_entry_id"] = f"atlas_{i:05d}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_entries


class AtlasRetriever:
    """Implements Eq. (4) Atlas retrieval operator V_A, shuffled-Atlas control, and R7 direct-retrieval control."""

    def __init__(
        self,
        atlas_entries: Sequence[Dict[str, Any]],
        critic: FixedCLIPCritic,
        k_ret: int = 10,
        low_match_threshold: float = 0.0,
        shuffled: bool = False,
        shuffle_seed: int = 0,
    ):
        self.critic = critic
        self.k_ret = k_ret
        self.low_match_threshold = low_match_threshold
        self.entries = [dict(e) for e in atlas_entries]

        if shuffled and len(self.entries) > 1:
            # Permute cue-attribute links while preserving Atlas inventory & score distribution
            rng = random.Random(shuffle_seed)
            perm = list(range(len(self.entries)))
            rng.shuffle(perm)
            orig_cues = [e["visible_cue"] for e in self.entries]
            orig_desc_ids = [e["source_description_ids"] for e in self.entries]
            orig_src_cats = [e["source_category_id"] for e in self.entries]
            for i, p in enumerate(perm):
                self.entries[i]["visible_cue"] = orig_cues[p]
                self.entries[i]["source_description_ids"] = orig_desc_ids[p]
                self.entries[i]["source_category_id"] = orig_src_cats[p]

        if self.entries:
            self.key_embs = critic.encoder.encode_texts([e["retrieval_key"] for e in self.entries])
            self.scores = np.array([float(e["association_score"]) for e in self.entries], dtype=np.float32)
        else:
            self.key_embs = np.zeros((0, critic.encoder.dim), dtype=np.float32)
            self.scores = np.zeros((0,), dtype=np.float32)

    def retrieve_with_diagnostics(
        self,
        structured_record: Dict[str, Any],
        fallback_strategy: str = "relaxed_atlas",
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Eq. (4) retrieval with explicit coverage tracking and low-match fallback behavior."""
        if not self.entries:
            return [], {
                "num_query_cues": 0,
                "matched_cues": [],
                "unmatched_cues": [],
                "fallback_level": "record_only",
                "mean_retrieval_weight": 0.0,
                "max_retrieval_weight": 0.0,
            }

        atomic_cues: List[str] = []
        for slot in structured_record["slot_order"]:
            for c in structured_record["slots"].get(slot, []):
                txt = c["text"] if isinstance(c, dict) else c
                if txt:
                    atomic_cues.append(txt)

        if not atomic_cues:
            return [], {
                "num_query_cues": 0,
                "matched_cues": [],
                "unmatched_cues": [],
                "fallback_level": "record_only",
                "mean_retrieval_weight": 0.0,
                "max_retrieval_weight": 0.0,
            }

        q_embs = self.critic.encoder.encode_texts(atomic_cues)  # (Q, D)
        best_by_visible_cue: Dict[str, Dict[str, Any]] = {}
        matched_cues: List[str] = []
        unmatched_cues: List[str] = []

        k_eff = min(self.k_ret, len(self.entries))
        for q_text, q_emb in zip(atomic_cues, q_embs):
            weights = (self.key_embs @ q_emb) * self.scores  # w_A(e_i | q)
            top_idx = np.argsort(-weights)[:k_eff]
            cue_hit = False
            for idx in top_idx:
                w = float(weights[idx])
                if w < self.low_match_threshold:
                    continue
                cue_hit = True
                entry = self.entries[int(idx)]
                vc_key = normalize_for_match(entry["visible_cue"])
                prev = best_by_visible_cue.get(vc_key)
                if prev is None or w > prev["retrieval_weight"]:
                    best_by_visible_cue[vc_key] = {
                        "atlas_entry_id": entry["atlas_entry_id"],
                        "structured_slot": entry["structured_slot"],
                        "retrieval_key": entry["retrieval_key"],
                        "visible_cue": entry["visible_cue"],
                        "source_category_id": entry["source_category_id"],
                        "source_description_ids": entry["source_description_ids"],
                        "association_score": entry["association_score"],
                        "retrieval_weight": w,
                        "matched_query_cue": q_text,
                    }
            if cue_hit:
                matched_cues.append(q_text)
            else:
                unmatched_cues.append(q_text)

        fallback_level = "primary"
        if not best_by_visible_cue and fallback_strategy == "relaxed_atlas":
            # Soft record-level fallback when all atomic cues fall below low_match_threshold
            fallback_level = "relaxed_atlas"
            ser = serialize_structured_record(structured_record)
            ser_emb = self.critic.encoder.encode_texts([ser])[0]
            weights = (self.key_embs @ ser_emb) * self.scores
            for idx in np.argsort(-weights)[:k_eff]:
                entry = self.entries[int(idx)]
                vc_key = normalize_for_match(entry["visible_cue"])
                w = float(weights[idx])
                if vc_key not in best_by_visible_cue or w > best_by_visible_cue[vc_key]["retrieval_weight"]:
                    best_by_visible_cue[vc_key] = {
                        "atlas_entry_id": entry["atlas_entry_id"],
                        "structured_slot": entry["structured_slot"],
                        "retrieval_key": entry["retrieval_key"],
                        "visible_cue": entry["visible_cue"],
                        "source_category_id": entry["source_category_id"],
                        "source_description_ids": entry["source_description_ids"],
                        "association_score": entry["association_score"],
                        "retrieval_weight": w,
                        "matched_query_cue": "[record_level_fallback]",
                    }
        elif not best_by_visible_cue:
            fallback_level = "record_only"

        results = sorted(best_by_visible_cue.values(), key=lambda x: x["retrieval_weight"], reverse=True)
        weights_list = [r["retrieval_weight"] for r in results]
        diag = {
            "num_query_cues": len(atomic_cues),
            "matched_cues": matched_cues,
            "unmatched_cues": unmatched_cues,
            "fallback_level": fallback_level,
            "mean_retrieval_weight": float(np.mean(weights_list)) if weights_list else 0.0,
            "max_retrieval_weight": float(np.max(weights_list)) if weights_list else 0.0,
        }
        return results, diag

    def retrieve(self, structured_record: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Eq. (4): union of top-K_ret entries across atomic cues; duplicate visible_cue keeps max weight."""
        results, _ = self.retrieve_with_diagnostics(structured_record, fallback_strategy="record_only")
        return results


class DirectBaseDescriptionRetriever:
    """Reviewer 7 requested baseline: retrieve raw base crop descriptions directly using novel structured record."""

    def __init__(
        self,
        base_categories: Sequence[Dict[str, Any]],
        structured_records: Dict[str, Dict[str, Any]],
        base_evidence: Dict[str, Dict[str, Any]],
        critic: FixedCLIPCritic,
        top_k: int = 10,
    ):
        self.critic = critic
        self.top_k = top_k
        self.pool: List[Dict[str, Any]] = []
        pool_record_texts: List[str] = []

        for cat in base_categories:
            cid = str(cat["id"])
            rec = structured_records.get(cid)
            elites = base_evidence.get(cid, {}).get("elite_descriptions", [])
            if not rec or not elites:
                continue
            ser = serialize_structured_record(rec) or cat["name"]
            for e in elites:
                self.pool.append(
                    {
                        "source_category_id": cid,
                        "description_id": e["description_id"],
                        "description": e["description"],
                        "base_critic_score": float(e.get("scores", {}).get("total", 1.0)),
                    }
                )
                pool_record_texts.append(ser)

        if pool_record_texts:
            self.rec_embs = critic.encoder.encode_texts(pool_record_texts)
            self.desc_embs = critic.encoder.encode_texts([p["description"] for p in self.pool])
        else:
            self.rec_embs = np.zeros((0, critic.encoder.dim), dtype=np.float32)
            self.desc_embs = np.zeros((0, critic.encoder.dim), dtype=np.float32)

    def retrieve(self, novel_structured_record: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.pool:
            return []
        q_ser = serialize_structured_record(novel_structured_record)
        q_emb = self.critic.encoder.encode_texts([q_ser])[0]
        # Rank raw base descriptions by similarity of novel record to base record & description
        sims = 0.5 * (self.rec_embs @ q_emb) + 0.5 * (self.desc_embs @ q_emb)
        k_eff = min(self.top_k, len(self.pool))
        top_idx = np.argsort(-sims)[:k_eff]
        out = []
        for idx in top_idx:
            item = dict(self.pool[int(idx)])
            item["retrieval_weight"] = float(sims[int(idx)])
            out.append(item)
        return out
