#!/usr/bin/env python3
"""Fast ground-truth crop zero-shot classification diagnostic for comparing prototype caches (.npy).

Evaluates any set of (C, 512) prototype caches (e.g. class_name_baseline vs no_atlas vs
direct_retrieval vs shuffled_atlas vs kspr) on annotated validation crops using frozen CLIP,
separating prototype classification quality from detector RPN proposal recall (R3/R5/R7 diagnostic).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kspr_offline.atlas import crop_box_from_image, load_coco_categories_and_split
from kspr_offline.encoder import build_encoder, l2_normalize


def evaluate_prototypes_on_gt_crops(
    val_ann_path: Path,
    base_ann_path: Path,
    val_image_dir: Path,
    prototype_files: Dict[str, Path],
    clip_model: str = "ViT-B/32",
    device: str | None = None,
    max_crops_per_class: int = 20,
    batch_size: int = 128,
) -> Dict[str, Dict[str, float]]:
    all_cats, base_cats, novel_cats = load_coco_categories_and_split(val_ann_path, base_ann_path)
    ordered = sorted(all_cats, key=lambda x: x["id"])
    cat_id_to_row = {c["id"]: i for i, c in enumerate(ordered)}
    base_rows = {cat_id_to_row[c["id"]] for c in base_cats}
    novel_rows = {cat_id_to_row[c["id"]] for c in novel_cats}

    val_data = json.loads(val_ann_path.read_text(encoding="utf-8"))
    img_map = {im["id"]: im for im in val_data["images"]}

    per_class_anns: Dict[int, List[dict]] = defaultdict(list)
    for ann in val_data.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        cid = ann["category_id"]
        if cid not in cat_id_to_row:
            continue
        bbox = ann.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4 or bbox[2] < 8 or bbox[3] < 8:
            continue
        if len(per_class_anns[cid]) < max_crops_per_class:
            per_class_anns[cid].append(ann)

    encoder = build_encoder(clip_model_name=clip_model, device=device, mock=False)
    crop_feats: List[np.ndarray] = []
    crop_labels: List[int] = []

    pending_imgs = []
    pending_labels = []
    flat_anns = [a for anns in per_class_anns.values() for a in anns]
    for ann in tqdm(flat_anns, desc="Encoding GT crops"):
        img_info = img_map.get(ann["image_id"])
        if not img_info:
            continue
        p = val_image_dir / img_info["file_name"]
        if not p.exists():
            continue
        pending_imgs.append(crop_box_from_image(str(p), ann["bbox"]))
        pending_labels.append(cat_id_to_row[ann["category_id"]])
        if len(pending_imgs) >= batch_size:
            crop_feats.append(encoder.encode_images(pending_imgs))
            crop_labels.extend(pending_labels)
            pending_imgs.clear()
            pending_labels.clear()

    if pending_imgs:
        crop_feats.append(encoder.encode_images(pending_imgs))
        crop_labels.extend(pending_labels)

    if not crop_feats:
        raise RuntimeError("No valid validation crops were encoded.")

    feats = np.concatenate(crop_feats, axis=0)  # (N, D)
    labels = np.array(crop_labels, dtype=np.int64)  # (N,)
    is_base = np.array([l in base_rows for l in labels], dtype=bool)
    is_novel = np.array([l in novel_rows for l in labels], dtype=bool)

    results: Dict[str, Dict[str, float]] = {}
    for name, npy_path in prototype_files.items():
        protos = l2_normalize(np.load(npy_path).astype(np.float32), axis=1)  # (C, D)
        logits = feats @ protos.T  # (N, C)
        top1 = np.argmax(logits, axis=1)
        top5 = np.argsort(-logits, axis=1)[:, :5]
        hit1 = (top1 == labels).astype(np.float32)
        hit5 = np.array([lbl in row for lbl, row in zip(labels, top5)], dtype=np.float32)

        def _macro_acc(mask: np.ndarray) -> float:
            sub_labels = labels[mask]
            sub_hits = hit1[mask]
            uniq = np.unique(sub_labels)
            if len(uniq) == 0:
                return 0.0
            return float(np.mean([sub_hits[sub_labels == u].mean() for u in uniq]) * 100.0)

        results[name] = {
            "num_crops": int(len(labels)),
            "all_top1_micro": float(hit1.mean() * 100.0),
            "all_top5_micro": float(hit5.mean() * 100.0),
            "base_top1_macro": _macro_acc(is_base),
            "novel_top1_macro": _macro_acc(is_novel),
            "novel_top1_micro": float(hit1[is_novel].mean() * 100.0) if is_novel.any() else 0.0,
            "novel_top5_micro": float(hit5[is_novel].mean() * 100.0) if is_novel.any() else 0.0,
        }
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate KSPR .npy prototype caches on GT crops with frozen CLIP.")
    p.add_argument("--val-ann", type=Path, required=True)
    p.add_argument("--base-ann", type=Path, required=True)
    p.add_argument("--val-images", type=Path, required=True)
    p.add_argument("--prototypes", nargs="+", required=True, help="Pairs of name=path/to/prototypes.npy")
    p.add_argument("--clip-model", default="ViT-B/32")
    p.add_argument("--device", default=None)
    p.add_argument("--max-crops-per-class", type=int, default=20)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    proto_map: Dict[str, Path] = {}
    for spec in args.prototypes:
        if "=" not in spec:
            raise ValueError(f"Expected name=path format, got {spec!r}")
        k, v = spec.split("=", 1)
        proto_map[k] = Path(v)

    res = evaluate_prototypes_on_gt_crops(
        val_ann_path=args.val_ann,
        base_ann_path=args.base_ann,
        val_image_dir=args.val_images,
        prototype_files=proto_map,
        clip_model=args.clip_model,
        device=args.device,
        max_crops_per_class=args.max_crops_per_class,
    )
    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
