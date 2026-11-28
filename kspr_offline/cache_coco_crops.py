#!/usr/bin/env python3
"""Cache frozen OpenAI CLIP ViT-B/32 image embeddings for OV-COCO GT crops.

Strictly separates:
  1. train_base_crops.npz : COCO train2017 BASE (48) classes ONLY (for base-side calibration / Eq. 2 critic)
  2. val_65_crops.npz     : COCO val2017 ALL 65 OV-COCO classes (48 base + 17 novel, held-out evaluation ONLY)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import clip
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def crop_with_padding(img: Image.Image, bbox: List[float], pad_ratio: float = 0.0) -> Image.Image:
    x, y, w, h = bbox
    W, H = img.size
    cx, cy = x + w / 2.0, y + h / 2.0
    nw, nh = w * (1.0 + pad_ratio), h * (1.0 + pad_ratio)
    x1 = max(0, int(round(cx - nw / 2.0)))
    y1 = max(0, int(round(cy - nh / 2.0)))
    x2 = min(W, max(x1 + 1, int(round(cx + nw / 2.0))))
    y2 = min(H, max(y1 + 1, int(round(cy + nh / 2.0))))
    return img.crop((x1, y1, x2, y2))


def encode_split_crops(
    ann_path: Path,
    image_dir: Path,
    allowed_cat_ids: set,
    cat_id_to_idx: Dict[int, int],
    model,
    preprocess,
    device: str,
    max_per_class: int,
    min_box_size: int = 32,
    pad_ratio: float = 0.1,
    seed: int = 42,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    img_map = {im["id"]: im for im in data["images"]}

    by_cat: Dict[int, List[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        cid = ann["category_id"]
        if cid not in allowed_cat_ids:
            continue
        x, y, w, h = ann["bbox"]
        if w < min_box_size or h < min_box_size:
            continue
        by_cat[cid].append(ann)

    rng = random.Random(seed)
    selected: List[dict] = []
    for cid in sorted(by_cat.keys()):
        pool = by_cat[cid]
        if max_per_class > 0 and len(pool) > max_per_class:
            pool = rng.sample(pool, max_per_class)
        selected.extend(pool)

    # Group by image_id so each image is opened only once
    by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in selected:
        by_img[ann["image_id"]].append(ann)

    feats_all: List[np.ndarray] = []
    labels_all: List[int] = []
    areas_all: List[float] = []

    pending_tensors: List[torch.Tensor] = []
    pending_labels: List[int] = []
    pending_areas: List[float] = []

    def _flush() -> None:
        if not pending_tensors:
            return
        batch = torch.stack(pending_tensors, dim=0).to(device)
        with torch.no_grad():
            f = model.encode_image(batch).float()
            f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        feats_all.append(f.cpu().numpy().astype(np.float32))
        labels_all.extend(pending_labels)
        areas_all.extend(pending_areas)
        pending_tensors.clear()
        pending_labels.clear()
        pending_areas.clear()

    for img_id, anns in tqdm(by_img.items(), desc=f"Encoding {ann_path.name}"):
        im_info = img_map.get(img_id)
        if not im_info:
            continue
        p = image_dir / im_info["file_name"]
        if not p.exists():
            continue
        with Image.open(p) as opened:
            rgb = opened.convert("RGB")
            for ann in anns:
                crop = crop_with_padding(rgb, ann["bbox"], pad_ratio=pad_ratio)
                pending_tensors.append(preprocess(crop))
                pending_labels.append(cat_id_to_idx[ann["category_id"]])
                pending_areas.append(float(ann["bbox"][2] * ann["bbox"][3]))
                if len(pending_tensors) >= batch_size:
                    _flush()
    _flush()

    return (
        np.concatenate(feats_all, axis=0),
        np.array(labels_all, dtype=np.int64),
        np.array(areas_all, dtype=np.float32),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coco-root", type=Path, default=Path("/22liushoulong/datasets/coco_real"))
    p.add_argument("--out-dir", type=Path, default=Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe"))
    p.add_argument("--clip-model", default="ViT-B/32")
    p.add_argument("--max-train-per-class", type=int, default=120)
    p.add_argument("--max-val-per-class", type=int, default=300)
    p.add_argument("--min-box-size", type=int, default=32)
    p.add_argument("--pad-ratio", type=float, default=0.1)
    p.add_argument("--skip-val", action="store_true", help="Skip re-encoding val_65 if already cached")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[CLIP] Loading {args.clip_model} on {device}...")
    model, preprocess = clip.load(args.clip_model, device=device)
    model.eval()

    val_65_ann = args.coco_root / "annotations" / "instances_val2017.65.json"
    train_base_ann = args.coco_root / "zero-shot" / "instances_train2017_seen_2.json"
    seen_names = set(json.loads((args.coco_root / "zero-shot" / "mscoco_seen_classes.json").read_text())) - {"background"}
    unseen_names = set(json.loads((args.coco_root / "zero-shot" / "mscoco_unseen_classes.json").read_text()))

    val_data = json.loads(val_65_ann.read_text(encoding="utf-8"))
    cats_65 = sorted(val_data["categories"], key=lambda x: x["id"])
    assert len(cats_65) == 65, len(cats_65)
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats_65)}
    cat_name_to_idx = {c["name"]: i for i, c in enumerate(cats_65)}
    base_cat_ids = {c["id"] for c in cats_65 if c["name"] in seen_names}
    novel_cat_ids = {c["id"] for c in cats_65 if c["name"] in unseen_names}
    assert len(base_cat_ids) == 48 and len(novel_cat_ids) == 17, (len(base_cat_ids), len(novel_cat_ids))

    # Build train_base category_id -> 65-class index mapping BY NAME (train_seen uses COCO 1..90 IDs,
    # whereas val_65 uses contiguous 0..64 IDs!).
    train_cats = json.loads(train_base_ann.read_text(encoding="utf-8"))["categories"]
    train_id_to_idx = {c["id"]: cat_name_to_idx[c["name"]] for c in train_cats if c["name"] in seen_names}
    assert len(train_id_to_idx) == 48, f"Expected 48 train base cats, got {len(train_id_to_idx)}"

    meta = {
        "categories_65": cats_65,
        "base_indices": sorted(cat_id_to_idx[cid] for cid in base_cat_ids),
        "novel_indices": sorted(cat_id_to_idx[cid] for cid in novel_cat_ids),
        "clip_model": args.clip_model,
        "min_box_size": args.min_box_size,
        "pad_ratio": args.pad_ratio,
    }
    (args.out_dir / "ov_coco_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 1. Cache train2017 BASE (48) crops ONLY
    tr_f, tr_y, tr_a = encode_split_crops(
        ann_path=train_base_ann,
        image_dir=args.coco_root / "train2017",
        allowed_cat_ids=set(train_id_to_idx.keys()),
        cat_id_to_idx=train_id_to_idx,
        model=model,
        preprocess=preprocess,
        device=device,
        max_per_class=args.max_train_per_class,
        min_box_size=args.min_box_size,
        pad_ratio=args.pad_ratio,
    )
    np.savez_compressed(args.out_dir / "coco_train_base_crops.npz", feats=tr_f, labels=tr_y, areas=tr_a)
    print(f"[Cached] train_base: feats={tr_f.shape}, unique_classes={len(np.unique(tr_y))}")

    if args.skip_val and (args.out_dir / "coco_val_65_crops.npz").exists():
        print("[Skipped] coco_val_65_crops.npz already exists.")
        return

    # 2. Cache val2017 ALL 65 classes (held-out evaluation only!)
    va_f, va_y, va_a = encode_split_crops(
        ann_path=val_65_ann,
        image_dir=args.coco_root / "val2017",
        allowed_cat_ids=base_cat_ids | novel_cat_ids,
        cat_id_to_idx=cat_id_to_idx,
        model=model,
        preprocess=preprocess,
        device=device,
        max_per_class=args.max_val_per_class,
        min_box_size=args.min_box_size,
        pad_ratio=args.pad_ratio,
    )
    np.savez_compressed(args.out_dir / "coco_val_65_crops.npz", feats=va_f, labels=va_y, areas=va_a)
    print(f"[Cached] val_65: feats={va_f.shape}, unique_classes={len(np.unique(va_y))}")


if __name__ == "__main__":
    main()
