"""Stage 6: Category-agnostic CFCR appearance narrative extraction, leakage audit, and CLIP feature export."""

from __future__ import annotations

import concurrent.futures
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from .config import KSPRConfig
from .encoder import BaseClipEncoder
from .llm_client import LVLMClient
from .text_utils import (
    find_forbidden_term_hits,
    load_prompt_template,
    normalize_for_match,
    validate_cfcr_response,
)


def extract_cfcr_narratives(
    cfg: KSPRConfig,
    client: LVLMClient,
    encoder: BaseClipEncoder,
    coco_ann_path: Path,
    image_dir: Path,
    out_jsonl_path: Path,
    out_pkl_dir: Optional[Path] = None,
    aliases: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Extract category-agnostic visible aspects per image (Prompt 06, max 32 aspects) and optional .pkl features."""
    sys_tmpl, user_tmpl, prompt_sha = load_prompt_template("06_cfcr_appearance_prompt.txt")
    cfg_sha = cfg.config_sha256()

    data = json.loads(Path(coco_ann_path).read_text(encoding="utf-8"))
    all_cat_names = [normalize_for_match(c["name"]) for c in data.get("categories", [])]
    alias_list = [normalize_for_match(a) for a in (aliases or [])]
    all_forbidden = sorted(set(all_cat_names + alias_list))

    images = data.get("images", [])
    if limit is not None:
        images = images[:limit]

    if out_pkl_dir is not None:
        out_pkl_dir.mkdir(parents=True, exist_ok=True)

    def _process_image(img_meta: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Optional[Path], Tuple[int, int]]]:
        img_id = str(img_meta["id"])
        file_name = img_meta["file_name"]
        img_path = Path(image_dir) / file_name
        if cfg.mock:
            im = Image.new("RGB", (128, 128), color=(140, 110, 90))
            w, h = int(img_meta.get("width", 128)), int(img_meta.get("height", 128))
        else:
            if not img_path.exists():
                return None
            with Image.open(img_path) as opened:
                im = opened.convert("RGB").copy()
            w, h = im.size

        user_msg = user_tmpl.replace("image: <CURRENT_TEST_IMAGE>", "image: [attached image]")
        if cfg.compact_prompt_output:
            user_msg += "\nKeep each aspect concise (under 10 words, at most 16 aspects) and return compact single-line JSON."
        resp = client.request_json(
            stage="cfcr",
            cache_key=f"cfcr::{img_id}::{file_name}::c={cfg.compact_prompt_output}",
            system_msg=sys_tmpl,
            user_msg=user_msg,
            temperature=cfg.cfcr_temperature,
            top_p=cfg.cfcr_top_p,
            validator=lambda obj: validate_cfcr_response(
                obj, forbidden_terms=all_forbidden, max_aspects=cfg.cfcr_max_aspects
            ),
            image=im,
            image_max_side=cfg.cfcr_max_side,
            mock_context={"image_id": img_id},
        )

        # Independent leakage audit conforming to cfcr_narrative.schema.json
        cat_hits: List[str] = []
        alias_hits: List[str] = []
        aspects_with_ids = []
        for idx, asp in enumerate(resp["aspects"], start=1):
            cat_hits.extend(find_forbidden_term_hits(asp["text"], all_cat_names))
            alias_hits.extend(find_forbidden_term_hits(asp["text"], alias_list))
            aspects_with_ids.append(
                {
                    "aspect_id": f"asp_{img_id}_{idx:02d}",
                    "type": asp["type"],
                    "text": asp["text"],
                }
            )

        record = {
            "image_id": img_id,
            "aspects": aspects_with_ids,
            "generator": {
                "model": cfg.model,
                "revision": cfg.model_revision,
                "prompt_sha256": prompt_sha,
                "config_sha256": cfg_sha,
            },
            "leakage_audit": {
                "category_name_hits": sorted(set(cat_hits)),
                "alias_hits": sorted(set(alias_hits)),
                "audit_version": cfg.audit_version,
            },
        }
        pkl_path = (out_pkl_dir / f"{Path(file_name).stem}.pkl") if out_pkl_dir is not None else None
        return record, pkl_path, (w, h)

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futures = [pool.submit(_process_image, im) for im in images]
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Stage 6: CFCR narratives"):
            res = fut.result()
            if res is None:
                continue
            record, pkl_path, (w, h) = res
            records.append(record)
            if pkl_path is not None:
                aspect_texts = [a["text"] for a in record["aspects"]]
                feats = encoder.encode_texts(aspect_texts) if aspect_texts else np.zeros((1, encoder.dim), dtype=np.float32)
                # Full-image box + aspect CLIP features matching CustomDatasetMapper expectations
                boxes = np.tile(np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32), (len(feats), 1))
                with pkl_path.open("wb") as pf:
                    pickle.dump((boxes, feats), pf)

    records.sort(key=lambda r: int(r["image_id"]) if r["image_id"].isdigit() else r["image_id"])
    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records
