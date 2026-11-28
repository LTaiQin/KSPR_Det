#!/usr/bin/env python3
"""Cache CLIP ViT-B/32 GT-box crop embeddings for Stanford Cars (146 Base / 50 Novel)
and Stanford Dogs (90 Base / 30 Novel). Strict zero-leakage: train crops contain ONLY Base classes!
"""

import json
import time
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def extract_crops(coco_json: Path, img_dir: Path, model, preprocess, device: str, id_to_idx: dict):
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    img_map = {im["id"]: im for im in data["images"]}
    anns = data["annotations"]

    feats_list, labels_list = [], []
    batch_imgs, batch_lbls = [], []

    for ann in tqdm(anns, desc=f"Caching {coco_json.parent.parent.name}/{coco_json.name}"):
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


def cache_dataset(ds_dir_name: str, out_subdir: str, model, preprocess, device: str):
    t0 = time.time()
    ds_root = Path("/22liushoulong/datasets") / ds_dir_name
    out_dir = Path("/22liushoulong/first_paper/KSPR_Det/output") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_json = ds_root / "zero-shot" / "instances_train2017_seen_2_oriorder.json"
    va_json = ds_root / "zero-shot" / "instances_val2017_all_2_oriorder.json"

    val_data = json.loads(va_json.read_text(encoding="utf-8"))
    tr_data = json.loads(tr_json.read_text(encoding="utf-8"))

    all_cats = sorted(val_data["categories"], key=lambda x: x["id"])
    id_to_idx = {c["id"]: i for i, c in enumerate(all_cats)}
    seen_ids = {a["category_id"] for a in tr_data["annotations"]}

    base_indices = [i for i, c in enumerate(all_cats) if c["id"] in seen_ids]
    novel_indices = [i for i, c in enumerate(all_cats) if c["id"] not in seen_ids]

    meta = {
        "dataset": ds_dir_name,
        "clip_model": "ViT-B/32",
        "categories": all_cats,
        "base_indices": base_indices,
        "novel_indices": novel_indices,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    tr_f, tr_y = extract_crops(tr_json, ds_root / "train2017", model, preprocess, device, id_to_idx)
    va_f, va_y = extract_crops(va_json, ds_root / "val2017", model, preprocess, device, id_to_idx)
    assert len(set(tr_y.tolist()) & set(novel_indices)) == 0, f"LEAKAGE DETECTED in {ds_dir_name}!"

    np.savez(out_dir / "train_base_crops.npz", feats=tr_f, labels=tr_y)
    np.savez(out_dir / "val_all_crops.npz", feats=va_f, labels=va_y)
    print(f"\n[{ds_dir_name}] Done in {time.time()-t0:.1f}s | Base train: {tr_f.shape} ({len(np.unique(tr_y))} seen, 0 unseen) | Val: {va_f.shape}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    cache_dataset("stanfordCars_COCO_STYLE", "cars_kspr_probe", model, preprocess, device)
    cache_dataset("Stanford_Dogs_COCO_STYLE", "dogs_kspr_probe", model, preprocess, device)


if __name__ == "__main__":
    main()
