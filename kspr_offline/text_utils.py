"""Deterministic text normalization, prompt loading, filtering, deduplication, and strict JSON validation."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import ALLOWED_ASPECT_TYPES, PROMPTS_DIR

# Non-visual domain terms removed by the deterministic filter (Supplementary Section "Critic and Post-processing").
NONVISUAL_PATTERNS: Tuple[re.Pattern, ...] = tuple(
    re.compile(rf"\b{pat}\b", re.IGNORECASE)
    for pat in (
        r"delicious",
        r"tasty",
        r"yummy",
        r"flavor(?:ful|s)?",
        r"flavour(?:ful|s)?",
        r"taste[sd]?",
        r"sweet(?:ness)?",
        r"salty",
        r"sour(?:ness)?",
        r"bitter(?:ness)?",
        r"spicy",
        r"savory",
        r"savoury",
        r"umami",
        r"mouthfeel",
        r"aroma(?:tic)?",
        r"fragrant",
        r"smell(?:s|ing)?",
        r"scent(?:ed)?",
        r"origin(?:ates|ated|ating)?",
        r"traditional(?:ly)?",
        r"authentic",
        r"cultural(?:ly)?",
        r"regional",
        r"restaurant",
        r"hidden filling",
        r"camera(?:\s+angle)?",
        r"watermark",
        r"lighting",
        r"viewpoint",
        r"tableware",
        r"background",
    )
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    """NFKC normalize, collapse whitespace, strip boundaries; preserve original case."""
    s = unicodedata.normalize("NFKC", str(text))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_for_match(text: str) -> str:
    """Case-normalized key used for exact dedup and forbidden-term matching."""
    return normalize_text(text).lower()


def load_prompt_template(filename: str) -> Tuple[str, str, str]:
    """Load canonical [SYSTEM] and [USER] templates plus raw file SHA-256."""
    path = PROMPTS_DIR / filename
    raw = path.read_text(encoding="utf-8")
    digest = sha256_text(raw)

    sys_marker = "[SYSTEM]"
    user_marker = "[USER]"
    s_idx = raw.find(sys_marker)
    u_idx = raw.find(user_marker)
    if s_idx == -1 or u_idx == -1 or u_idx <= s_idx:
        raise ValueError(f"Malformed prompt template: {path}")

    system_msg = raw[s_idx + len(sys_marker) : u_idx].strip()
    user_msg = raw[u_idx + len(user_marker) :].strip()
    return system_msg, user_msg, digest


def build_forbidden_terms(category_name: str, aliases: Optional[Sequence[str]] = None) -> List[str]:
    terms: List[str] = []
    seen = set()
    for raw in [category_name, *(aliases or [])]:
        norm = normalize_for_match(raw)
        if norm and norm not in seen:
            seen.add(norm)
            terms.append(norm)
    return terms


def find_forbidden_term_hits(text: str, forbidden_terms: Sequence[str]) -> List[str]:
    """Case-normalized whole-word matching for forbidden category names and aliases."""
    norm = normalize_for_match(text)
    hits: List[str] = []
    for term in forbidden_terms:
        t = normalize_for_match(term)
        if not t:
            continue
        pattern = rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])"
        if re.search(pattern, norm):
            hits.append(t)
    return hits


def has_nonvisual_cue(text: str) -> bool:
    norm = normalize_text(text)
    return any(p.search(norm) for p in NONVISUAL_PATTERNS)


def serialize_structured_record(record: Dict[str, Any]) -> str:
    """Deterministic serialization following declared slot order and cue order."""
    slot_order = record["slot_order"]
    slots = record["slots"]
    parts: List[str] = []
    for slot in slot_order:
        cues = slots.get(slot, [])
        cue_texts = [
            normalize_text(c["text"] if isinstance(c, dict) else c)
            for c in cues
            if normalize_text(c["text"] if isinstance(c, dict) else c)
        ]
        if cue_texts:
            parts.append(f"{slot}: " + ", ".join(cue_texts))
    return "; ".join(parts)


def parse_strict_json_object(raw_text: str, allow_markdown_fence: bool = False) -> Dict[str, Any]:
    """Reject responses containing text outside a single JSON object (no silent repair)."""
    stripped = raw_text.strip()
    if allow_markdown_fence and stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise ValueError("Response contains text outside the JSON object.")
    obj = json.loads(stripped)
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON value must be an object.")
    return obj


def _check_exact_keys(obj: Dict[str, Any], expected: Sequence[str], context: str) -> None:
    keys = set(obj.keys())
    exp = set(expected)
    if keys != exp:
        raise ValueError(f"{context}: expected exact keys {sorted(exp)}, got {sorted(keys)}")


def validate_structured_record_response(
    obj: Dict[str, Any],
    domain: str,
    ordered_slots: Sequence[str],
    forbidden_terms: Sequence[str],
) -> Dict[str, Any]:
    _check_exact_keys(obj, ["domain", "slots", "uncertain_cues"], "structured_record")
    if not isinstance(obj["domain"], str) or normalize_for_match(obj["domain"]) != normalize_for_match(domain):
        raise ValueError(f"structured_record: invalid domain {obj['domain']!r}")
    if not isinstance(obj["slots"], dict):
        raise ValueError("structured_record: slots must be an object")
    if list(obj["slots"].keys()) != list(ordered_slots):
        # Accept dict with identical keys only if exact match in order
        if set(obj["slots"].keys()) != set(ordered_slots):
            raise ValueError(f"structured_record: slot keys mismatch {list(obj['slots'].keys())}")
    if not isinstance(obj["uncertain_cues"], list) or not all(isinstance(x, str) for x in obj["uncertain_cues"]):
        raise ValueError("structured_record: uncertain_cues must be list[str]")

    cleaned_slots: Dict[str, List[str]] = {}
    for slot in ordered_slots:
        val = obj["slots"][slot]
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            raise ValueError(f"structured_record: slot {slot} must be list[str]")
        seen = set()
        kept: List[str] = []
        for cue in val:
            c = normalize_text(cue)
            if not c:
                continue
            if find_forbidden_term_hits(c, forbidden_terms):
                continue
            key = normalize_for_match(c)
            if key not in seen:
                seen.add(key)
                kept.append(c)
        cleaned_slots[slot] = kept
    return {
        "domain": domain,
        "slots": cleaned_slots,
        "uncertain_cues": [normalize_text(x) for x in obj["uncertain_cues"] if normalize_text(x)],
    }


def validate_base_evidence_response(
    obj: Dict[str, Any],
    forbidden_terms: Sequence[str],
) -> Dict[str, Any]:
    _check_exact_keys(obj, ["description", "aspects", "excluded_nonvisual_cues"], "base_evidence")
    desc = normalize_text(obj["description"]) if isinstance(obj["description"], str) else ""
    if not desc:
        raise ValueError("base_evidence: description must be non-empty string")
    if find_forbidden_term_hits(desc, forbidden_terms):
        raise ValueError("base_evidence: description contains forbidden category term")
    if not isinstance(obj["aspects"], list):
        raise ValueError("base_evidence: aspects must be a list")
    cleaned_aspects = []
    for asp in obj["aspects"]:
        if not isinstance(asp, dict):
            raise ValueError("base_evidence: aspect must be object")
        _check_exact_keys(asp, ["type", "text", "certainty"], "base_evidence.aspect")
        if asp["type"] not in ALLOWED_ASPECT_TYPES:
            raise ValueError(f"base_evidence: unsupported aspect type {asp['type']!r}")
        if asp["certainty"] not in ("high", "medium"):
            raise ValueError(f"base_evidence: invalid certainty {asp['certainty']!r}")
        txt = normalize_text(asp["text"]) if isinstance(asp["text"], str) else ""
        if not txt:
            raise ValueError("base_evidence: empty aspect text")
        if find_forbidden_term_hits(txt, forbidden_terms):
            raise ValueError("base_evidence: aspect contains forbidden category term")
        cleaned_aspects.append({"type": asp["type"], "text": txt, "certainty": asp["certainty"]})
    if not isinstance(obj["excluded_nonvisual_cues"], list) or not all(
        isinstance(x, str) for x in obj["excluded_nonvisual_cues"]
    ):
        raise ValueError("base_evidence: excluded_nonvisual_cues must be list[str]")
    return {
        "description": desc,
        "aspects": cleaned_aspects,
        "excluded_nonvisual_cues": [normalize_text(x) for x in obj["excluded_nonvisual_cues"] if normalize_text(x)],
    }


def validate_association_response(
    obj: Dict[str, Any],
    valid_slots: Sequence[str],
    num_elite_descriptions: int,
    forbidden_terms: Sequence[str],
) -> Dict[str, Any]:
    _check_exact_keys(obj, ["associations"], "association_mining")
    if not isinstance(obj["associations"], list):
        raise ValueError("association_mining: associations must be list")
    cleaned = []
    for item in obj["associations"]:
        if not isinstance(item, dict):
            raise ValueError("association_mining: association item must be object")
        _check_exact_keys(
            item,
            [
                "structured_slot",
                "retrieval_key",
                "visible_cue",
                "support_description_numbers",
                "status",
                "reason",
            ],
            "association_mining.item",
        )
        if item["structured_slot"] not in valid_slots:
            raise ValueError(f"association_mining: invalid slot {item['structured_slot']!r}")
        if item["status"] not in ("visual", "nonvisual", "unsupported"):
            raise ValueError(f"association_mining: invalid status {item['status']!r}")
        if not isinstance(item["retrieval_key"], str) or not isinstance(item["visible_cue"], str):
            raise ValueError("association_mining: retrieval_key and visible_cue must be strings")
        if not isinstance(item["reason"], str):
            raise ValueError("association_mining: reason must be string")
        nums = item["support_description_numbers"]
        if not isinstance(nums, list) or not all(isinstance(n, int) for n in nums):
            raise ValueError("association_mining: support_description_numbers must be list[int]")
        valid_nums = sorted({n for n in nums if 1 <= n <= num_elite_descriptions})
        rk = normalize_text(item["retrieval_key"])
        vc = normalize_text(item["visible_cue"])
        if item["status"] == "visual":
            if not rk or not vc or not valid_nums:
                continue
            if find_forbidden_term_hits(vc, forbidden_terms):
                continue
        cleaned.append(
            {
                "structured_slot": item["structured_slot"],
                "retrieval_key": rk,
                "visible_cue": vc,
                "support_description_numbers": valid_nums,
                "status": item["status"],
                "reason": normalize_text(item["reason"]),
            }
        )
    return {"associations": cleaned}


def validate_candidate_response(
    obj: Dict[str, Any],
    expected_count: int,
    forbidden_terms: Sequence[str],
    require_atlas_numbers: bool = False,
    require_base_desc_numbers: bool = False,
    max_evidence_number: int = 0,
) -> Dict[str, Any]:
    _check_exact_keys(obj, ["candidates"], "candidate_generation")
    cands = obj["candidates"]
    if not isinstance(cands, list) or len(cands) != expected_count:
        raise ValueError(
            f"candidate_generation: must return exactly {expected_count} candidates, got "
            f"{len(cands) if isinstance(cands, list) else type(cands)}"
        )

    expected_item_keys = ["text", "supporting_structured_cues", "excluded_nonvisual_cues"]
    if require_atlas_numbers:
        expected_item_keys.append("supporting_atlas_evidence_numbers")
    if require_base_desc_numbers:
        expected_item_keys.append("supporting_base_description_numbers")

    cleaned = []
    for cand in cands:
        if not isinstance(cand, dict):
            raise ValueError("candidate_generation: candidate must be object")
        _check_exact_keys(cand, expected_item_keys, "candidate_generation.item")
        text = normalize_text(cand["text"]) if isinstance(cand["text"], str) else ""
        if not text:
            raise ValueError("candidate_generation: empty candidate text")
        if find_forbidden_term_hits(text, forbidden_terms):
            raise ValueError(f"candidate_generation: candidate contains forbidden term: {text!r}")

        scues = cand["supporting_structured_cues"]
        if not isinstance(scues, list):
            raise ValueError("candidate_generation: supporting_structured_cues must be list")
        norm_scues = []
        for sc in scues:
            if not isinstance(sc, dict) or set(sc.keys()) != {"slot", "cue"}:
                raise ValueError("candidate_generation: supporting_structured_cue must have exact keys slot, cue")
            if not isinstance(sc["slot"], str) or not isinstance(sc["cue"], str):
                raise ValueError("candidate_generation: slot and cue must be strings")
            norm_scues.append({"slot": normalize_text(sc["slot"]), "cue": normalize_text(sc["cue"])})

        excl = cand["excluded_nonvisual_cues"]
        if not isinstance(excl, list) or not all(isinstance(x, str) for x in excl):
            raise ValueError("candidate_generation: excluded_nonvisual_cues must be list[str]")

        item_out: Dict[str, Any] = {
            "text": text,
            "supporting_structured_cues": norm_scues,
            "excluded_nonvisual_cues": [normalize_text(x) for x in excl if normalize_text(x)],
        }
        if require_atlas_numbers:
            nums = cand["supporting_atlas_evidence_numbers"]
            if not isinstance(nums, list) or not all(isinstance(n, int) for n in nums):
                raise ValueError("candidate_generation: supporting_atlas_evidence_numbers must be list[int]")
            item_out["supporting_atlas_evidence_numbers"] = sorted(
                {n for n in nums if 1 <= n <= max_evidence_number}
            )
        if require_base_desc_numbers:
            nums = cand["supporting_base_description_numbers"]
            if not isinstance(nums, list) or not all(isinstance(n, int) for n in nums):
                raise ValueError("candidate_generation: supporting_base_description_numbers must be list[int]")
            item_out["supporting_base_description_numbers"] = sorted(
                {n for n in nums if 1 <= n <= max_evidence_number}
            )
        cleaned.append(item_out)
    return {"candidates": cleaned}


def validate_cfcr_response(
    obj: Dict[str, Any],
    forbidden_terms: Sequence[str],
    max_aspects: int = 32,
) -> Dict[str, Any]:
    _check_exact_keys(obj, ["aspects", "excluded_or_uncertain"], "cfcr")
    if not isinstance(obj["aspects"], list):
        raise ValueError("cfcr: aspects must be list")
    if not isinstance(obj["excluded_or_uncertain"], list) or not all(
        isinstance(x, str) for x in obj["excluded_or_uncertain"]
    ):
        raise ValueError("cfcr: excluded_or_uncertain must be list[str]")

    cleaned = []
    seen = set()
    for asp in obj["aspects"]:
        if not isinstance(asp, dict):
            raise ValueError("cfcr: aspect must be object")
        _check_exact_keys(asp, ["type", "text"], "cfcr.aspect")
        if asp["type"] not in ALLOWED_ASPECT_TYPES:
            raise ValueError(f"cfcr: unsupported aspect type {asp['type']!r}")
        txt = normalize_text(asp["text"]) if isinstance(asp["text"], str) else ""
        if not txt:
            continue
        if find_forbidden_term_hits(txt, forbidden_terms):
            raise ValueError(f"cfcr: aspect contains forbidden category term: {txt!r}")
        if has_nonvisual_cue(txt):
            continue
        k = (asp["type"], normalize_for_match(txt))
        if k in seen:
            continue
        seen.add(k)
        cleaned.append({"type": asp["type"], "text": txt})
        if len(cleaned) >= max_aspects:
            break

    return {
        "aspects": cleaned,
        "excluded_or_uncertain": [normalize_text(x) for x in obj["excluded_or_uncertain"] if normalize_text(x)],
    }


def deduplicate_texts(
    items: Sequence[Dict[str, Any]],
    text_key: str,
    encode_fn: Callable[[List[str]], np.ndarray],
    cosine_threshold: float = 0.98,
) -> List[Dict[str, Any]]:
    """Exact normalized dedup followed by cosine-similarity dedup at 0.98 (preserves order)."""
    exact_kept: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        key = normalize_for_match(item[text_key])
        if not key or key in seen:
            continue
        seen.add(key)
        exact_kept.append(item)

    if len(exact_kept) <= 1:
        return exact_kept

    embs = encode_fn([x[text_key] for x in exact_kept])
    kept: List[Dict[str, Any]] = []
    kept_embs: List[np.ndarray] = []
    for item, emb in zip(exact_kept, embs):
        if kept_embs:
            sims = np.dot(np.stack(kept_embs, axis=0), emb)
            if float(np.max(sims)) >= cosine_threshold:
                continue
        kept.append(item)
        kept_embs.append(emb)
    return kept
