#!/usr/bin/env python3
"""Cache CLIP ViT-B/32 GT-box crop embeddings for UECFOOD256 (204 Base / 52 Novel).
Strict zero-leakage:
  - train_base_crops.npz : ONLY the 204 Base (seen) classes from train2017 (up to 80 crops/class)
  - val_all_crops.npz    : ALL 7,014 annotations across all 256 classes from val2017
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def extract_crops(coco_json: Path, img_dir: Path, model, preprocess, device: str, id_to_idx: dict, max_per_class: int = 0):
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    img_map = {im["id"]: im for im in data["images"]}
    anns = data["annotations"]

    if max_per_class > 0:
        by_cls = defaultdict(list)
        for a in anns:
            if a["category_id"] in id_to_idx:
                by_cls[a["category_id"]].append(a)
        selected = []
        for cid in sorted(by_cls):
            selected.extend(by_cls[cid][:max_per_class])
        anns = selected

    feats_list, labels_list = [], []
    batch_imgs, batch_lbls = [], []

    for ann in tqdm(anns, desc=f"Caching UECFOOD256/{coco_json.name}"):
        cid = ann["category_id"]
        if cid not in id_to_idx:
            continue
        im_info = img_map[ann["image_id"]]
        p = img_dir / im_info["file_name"]
        if not p.exists():
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        iw, ih = img.size
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(iw, int(x + w)), min(ih, int(y + h))
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            continue
        batch_imgs.append(preprocess(img.crop((x1, y1, x2, y2))))
        batch_lbls.append(id_to_idx[cid])

        if len(batch_imgs) >= 64:
            x_t = torch.stack(batch_imgs).to(device)
            with torch.no_grad(), torch.cuda.amp.autocast():
                f = model.encode_image(x_t).float()
                f = f / f.norm(dim=-1, keepdim=True)
            feats_list.append(f.cpu().numpy())
            labels_list.extend(batch_lbls)
            batch_imgs.clear()
            batch_lbls.clear()

    if batch_imgs:
        x_t = torch.stack(batch_imgs).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            f = model.encode_image(x_t).float()
            f = f / f.norm(dim=-1, keepdim=True)
        feats_list.append(f.cpu().numpy())
        labels_list.extend(batch_lbls)

    return np.concatenate(feats_list, axis=0).astype(np.float32), np.array(labels_list, dtype=np.int64)


def main():
    t0 = time.time()
    root = Path("/22liushoulong/datasets/uecfood256")
    out_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/uecfood_kspr_probe")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_json = root / "annotations" / "instances_train2017_base.json"
    va_json = root / "annotations" / "instances_val2017.json"

    val_data = json.loads(va_json.read_text(encoding="utf-8"))
    tr_data = json.loads(tr_json.read_text(encoding="utf-8"))

    all_cats = sorted(val_data["categories"], key=lambda x: x["id"])
    id_to_idx = {c["id"]: i for i, c in enumerate(all_cats)}
    seen_ids = {a["category_id"] for a in tr_data["annotations"]}

    base_indices = [i for i, c in enumerate(all_cats) if c["id"] in seen_ids]
    novel_indices = [i for i, c in enumerate(all_cats) if c["id"] not in seen_ids]

    meta = {
        "dataset": "UECFOOD256",
        "clip_model": "ViT-B/32",
        "categories": all_cats,
        "base_indices": base_indices,
        "novel_indices": novel_indices,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    tr_f, tr_y = extract_crops(tr_json, root / "train2017", model, preprocess, device, id_to_idx, max_per_class=80)
    va_f, va_y = extract_crops(va_json, root / "val2017", model, preprocess, device, id_to_idx, max_per_class=0)
    assert len(set(tr_y.tolist()) & set(novel_indices)) == 0, "LEAKAGE DETECTED!"

    np.savez(out_dir / "train_base_crops.npz", feats=tr_f, labels=tr_y)
    np.savez(out_dir / "val_all_crops.npz", feats=va_f, labels=va_y)
    print(f"\n[UECFOOD256] Done in {time.time()-t0:.1f}s | Base train: {tr_f.shape} ({len(np.unique(tr_y))} seen, 0 unseen) | Val: {va_f.shape}")


if __name__ == "__main__":
    main()
