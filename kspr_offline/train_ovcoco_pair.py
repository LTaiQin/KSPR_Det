#!/usr/bin/env python3
"""Controlled Paired OV-COCO Training & Evaluation in KSPR_Det (CFCR/DDFM OFF).

Trains TWO models with 100% identical KSPR_Det architecture (CustomRCNN + CustomRes5ROIHeads
+ CustomFastRCNNOutputLayers + ZeroShotClassifier, CFCR/DDFM OFF), identical seed, identical
backbone/RPN/Res5 initialization, identically re-initialized cls_score.linear (zero bias
toward any pre-existing text embeddings!), and identical box+caption training stream:

  - Group A (Baseline Old Text): ZEROSHOT_WEIGHT_PATH = coco80_photo_baseline.npy ("a photo of a {c}")
  - Group B (Our V6b New Text):  ZEROSHOT_WEIGHT_PATH = coco80_v6_static.npy

Evaluates both models on the official 4,836-image OV-COCO val2017 benchmark
(instances_val2017_all_2_oriorder.json: 48 Base + 17 Novel) with official pycocotools
COCOEvaluator and saves a complete side-by-side AP50 comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.insert(0, "/22liushoulong/first_paper/KSPR_Det")

from detectron2.config import get_cfg
from detectron2.data import (
    DatasetCatalog,
    DatasetMapper,
    build_detection_test_loader,
    build_detection_train_loader,
)
from detectron2.data import transforms as T
from detectron2.data.datasets.builtin_meta import _get_builtin_metadata
from detectron2.data.datasets.register_coco import register_coco_instances
from detectron2.modeling import build_model
from detectron2.structures import Boxes, Instances
from detectron2.utils.events import EventStorage

from ovd.config import add_ovd_config
from kspr_offline.eval_ovcoco_detector import OVCOCOEvaluator


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def register_ovcoco_datasets(coco_root: Path) -> Dict[str, str]:
    meta = _get_builtin_metadata("coco")
    names = {
        "box_train": "ovcoco_pair_train_seen_oriorder",
        "val": "ovcoco_pair_val_all_oriorder",
    }
    if names["box_train"] not in DatasetCatalog.list():
        register_coco_instances(
            names["box_train"],
            meta,
            str(coco_root / "zero-shot" / "instances_train2017_seen_2_oriorder.json"),
            str(coco_root / "train2017"),
        )
    if names["val"] not in DatasetCatalog.list():
        register_coco_instances(
            names["val"],
            meta,
            str(coco_root / "zero-shot" / "instances_val2017_all_2_oriorder.json"),
            str(coco_root / "val2017"),
        )
    return names


class CaptionTagDataset(torch.utils.data.Dataset):
    """Lightweight COCO Caption Image-Label Dataset (pos_category_ids mapped to 0..79)."""

    def __init__(self, json_path: Path, img_root: Path, id_to_contig: Dict[int, int], short_edge: int = 400, max_size: int = 667):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        self.img_root = img_root
        self.items: List[dict] = []
        for im in raw["images"]:
            pos_raw = im.get("pos_category_ids", [])
            pos_contig = sorted({id_to_contig[cid] for cid in pos_raw if cid in id_to_contig})
            if pos_contig:
                self.items.append({
                    "file_name": str(img_root / im["file_name"]),
                    "pos_category_ids": pos_contig,
                })
        self.aug = T.AugmentationList([
            T.ResizeShortestEdge(short_edge_length=(short_edge, short_edge), max_size=max_size, sample_style="choice"),
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        from detectron2.data import detection_utils as d2_utils
        rec = self.items[idx]
        img = d2_utils.read_image(rec["file_name"], format="BGR")
        aug_in = T.AugInput(img)
        self.aug(aug_in)
        img_t = torch.as_tensor(np.ascontiguousarray(aug_in.image.transpose(2, 0, 1)))
        h, w = img_t.shape[1], img_t.shape[2]
        return {
            "image": img_t,
            "height": h,
            "width": w,
            "pos_category_ids": rec["pos_category_ids"],
        }


def build_kspr_model(
    zs_weight_path: Path,
    coco_root: Path,
    init_ckpt: Path,
    seed: int,
    device: str = "cuda",
):
    cfg = get_cfg()
    add_ovd_config(cfg)
    cfg.merge_from_file("/22liushoulong/first_paper/KSPR_Det/configs/coco/Base-OVD-RCNN-C4.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 80
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.02
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = str(zs_weight_path)
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = str(
        coco_root / "zero-shot" / "instances_train2017_seen_2_oriorder_cat_info.json"
    )
    cfg.MODEL.ROI_BOX_HEAD.IMAGE_LABEL_LOSS = "max_size"
    cfg.MODEL.ROI_BOX_HEAD.PMS_LOSS_WEIGHT = 0.1
    cfg.MODEL.ROI_BOX_HEAD.WS_NUM_PROPS = 32
    cfg.MODEL.ROI_BOX_HEAD.IGNORE_ZERO_CATS = True
    cfg.WITH_IMAGE_LABELS = True
    cfg.FP16 = True
    cfg.MODEL.DEVICE = device

    seed_everything(seed)
    model = build_model(cfg)

    # Load shared backbone + RPN + Res5 + bbox_pred, EXCLUDING cls_score.linear & cls_score.zs_weight
    # so BOTH Baseline and New-Text start with 100% IDENTICAL freshly-initialized projection head!
    ckpt = torch.load(str(init_ckpt), map_location="cpu")["model"]
    filtered = {
        k: v for k, v in ckpt.items()
        if not k.startswith("roi_heads.box_predictor.cls_score.")
        and not k.startswith("text_encoder.")
    }
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"  [Init] Loaded shared detector weights ({len(filtered)} keys); freshly initialized cls_score.linear & loaded {zs_weight_path.name}")
    # Guarantee deterministic identical initialization of cls_score.linear across both runs
    seed_everything(seed + 100)
    nn.init.normal_(model.roi_heads.box_predictor.cls_score.linear.weight, std=0.01)
    nn.init.constant_(model.roi_heads.box_predictor.cls_score.linear.bias, 0.0)
    # Explicitly verify zs_weight matches zs_weight_path (frozen buffer)
    zw = torch.tensor(np.load(zs_weight_path), dtype=torch.float32).t().contiguous()
    zw = torch.cat([zw, torch.zeros((512, 1), dtype=torch.float32)], dim=1)
    zw = F.normalize(zw, p=2, dim=0)
    model.roi_heads.box_predictor.cls_score.zs_weight.copy_(zw)

    model.to(device)
    return cfg, model


def compute_caption_max_size_loss(model, cap_batch: List[dict], device: str) -> torch.Tensor:
    """Official Detic/KSPR max_size image-label loss on caption-tagged COCO images (CFCR/DDFM OFF)."""
    images = model.preprocess_image(cap_batch)
    with autocast():
        features = model.backbone(images.tensor)
    features_f = {k: v.float() for k, v in features.items()}
    with torch.no_grad():
        was_training = model.proposal_generator.training
        model.proposal_generator.eval()
        proposals, _ = model.proposal_generator(images, features_f, None)
        if was_training:
            model.proposal_generator.train()
    # Keep top-32 RPN proposals + whole-image box (Detic ADD_IMAGE_BOX=True)
    ws_props = []
    for p, im_sz in zip(proposals, images.image_sizes):
        p_top = p[:32]
        p_top.proposal_boxes.clip(im_sz)
        img_box = Boxes(torch.tensor([[0.0, 0.0, float(im_sz[1]), float(im_sz[0])]], device=device))
        all_boxes = Boxes.cat([p_top.proposal_boxes, img_box])
        inst = Instances(im_sz)
        inst.proposal_boxes = all_boxes
        ws_props.append(inst)

    proposal_boxes = [x.proposal_boxes for x in ws_props]
    with autocast():
        box_features = model.roi_heads._shared_roi_transform(
            [features[f] for f in model.roi_heads.in_features], proposal_boxes
        )
        pooled = box_features.mean(dim=[2, 3])
    predictions = model.roi_heads.box_predictor(pooled.float(), des_feats=None)

    # Exact Detic max_size loss on largest proposal per image
    num_per_img = [len(p) for p in ws_props]
    scores_split = predictions[0].split(num_per_img, dim=0)
    total_loss = predictions[0].new_zeros(1)[0]
    B = len(cap_batch)
    for sc, item, p in zip(scores_split, cap_batch, ws_props):
        labels = item["pos_category_ids"]
        if len(labels) == 0 or sc.shape[0] == 0:
            continue
        sizes = p.proposal_boxes.area()
        ind = sizes[:-1].argmax().item() if len(sizes) > 1 else 0
        img_loss = sc.new_zeros(1)[0]
        for lab in labels:
            target = sc.new_zeros(sc.shape[1])
            target[lab] = 1.0
            img_loss = img_loss + F.binary_cross_entropy_with_logits(sc[ind], target, reduction="sum")
        total_loss = total_loss + img_loss / len(labels)
    return 0.1 * (total_loss / max(B, 1))


@torch.no_grad()
def evaluate_model(model, cfg, val_name: str, seen_names: set, unseen_names: set, eval_dir: Path) -> dict:
    model.eval()
    eval_dir.mkdir(parents=True, exist_ok=True)
    evaluator = OVCOCOEvaluator(val_name, str(eval_dir), seen_names, unseen_names)
    evaluator.reset()
    loader = build_detection_test_loader(cfg, val_name)
    for batch in tqdm(loader, desc=f"Eval {eval_dir.name}", leave=False):
        outputs = model(batch)
        evaluator.process(batch, outputs)
    evaluator.evaluate()
    model.train()
    return evaluator.ovcoco_summary


def train_one_experiment(
    exp_name: str,
    zs_weight_path: Path,
    coco_root: Path,
    init_ckpt: Path,
    out_dir: Path,
    max_steps: int,
    eval_every: int,
    box_bs: int,
    cap_bs: int,
    lr: float,
    seed: int,
    seen_names: set,
    unseen_names: set,
    ds_names: Dict[str, str],
) -> dict:
    exp_dir = out_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*86}\n[START] {exp_name} | zs_weight={zs_weight_path.name} | steps={max_steps} | seed={seed}\n{'='*86}")

    cfg, model = build_kspr_model(zs_weight_path, coco_root, init_ckpt, seed=seed)

    # Box dataloader (48 Base classes ONLY)
    cfg_box = cfg.clone()
    cfg_box.DATASETS.TRAIN = (ds_names["box_train"],)
    cfg_box.SOLVER.IMS_PER_BATCH = box_bs
    cfg_box.DATALOADER.NUM_WORKERS = 4
    seed_everything(seed)
    box_loader = build_detection_train_loader(
        cfg_box,
        mapper=DatasetMapper(
            cfg_box,
            is_train=True,
            augmentations=[
                T.ResizeShortestEdge(short_edge_length=(640, 672, 704, 736, 768, 800), max_size=1333, sample_style="choice"),
                T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
            ],
        ),
    )
    box_iter = iter(box_loader)

    # Caption image-label dataloader (COCO captions_train2017_tags_allcaps.json)
    id_to_contig = _get_builtin_metadata("coco")["thing_dataset_id_to_contiguous_id"]
    cap_ds = CaptionTagDataset(
        coco_root / "annotations" / "captions_train2017_tags_allcaps.json",
        coco_root / "train2017",
        id_to_contig=id_to_contig,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    cap_loader = torch.utils.data.DataLoader(
        cap_ds,
        batch_size=cap_bs,
        shuffle=True,
        num_workers=4,
        collate_fn=lambda x: x,
        drop_last=True,
        generator=gen,
        pin_memory=False,
    )
    cap_iter = iter(cap_loader)

    # Optimizer: higher LR on freshly-initialized cls_score.linear (5x), standard fine-tune LR on backbone/RoI
    head_params, body_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "cls_score.linear" in n:
            head_params.append(p)
        else:
            body_params.append(p)

    optimizer = torch.optim.SGD(
        [
            {"params": body_params, "lr": lr * 0.25},
            {"params": head_params, "lr": lr * 2.5},
        ],
        momentum=0.9,
        weight_decay=1e-4,
    )
    warmup = min(300, max(50, max_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, max_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    history = []
    t_start = time.time()
    running_box, running_cap = 0.0, 0.0

    with EventStorage(0) as storage:
        for step in range(1, max_steps + 1):
            storage.step()
            optimizer.zero_grad(set_to_none=True)

            # 1. Box-supervised step on 48 Base classes (KSPR_Det CustomRCNN forward)
            box_batch = next(box_iter)
            loss_dict = model(box_batch)
            loss_box = sum(v for v in loss_dict.values())

            # 2. Caption max_size weak-supervision step (exact Detic/OV-COCO protocol)
            try:
                cap_batch = next(cap_iter)
            except StopIteration:
                cap_iter = iter(cap_loader)
                cap_batch = next(cap_iter)
            loss_cap = compute_caption_max_size_loss(model, cap_batch, device="cuda")

            total_loss = loss_box + loss_cap
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_box += float(loss_box.item())
            running_cap += float(loss_cap.item())

            if step % 200 == 0 or step == 1 or step == max_steps:
                denom = 1 if step == 1 else (step % 200 if step % 200 != 0 else 200)
                dt = time.time() - t_start
                sps = step / max(dt, 1e-6)
                eta_min = (max_steps - step) / max(sps, 1e-6) / 60.0
                print(
                    f"  [{exp_name}] step {step:5d}/{max_steps} | "
                    f"loss_box={running_box/denom:.3f} loss_cap={running_cap/denom:.3f} | "
                    f"lr_head={optimizer.param_groups[1]['lr']:.5f} | {sps:.2f} step/s | ETA {eta_min:.1f}m",
                    flush=True,
                )
                running_box, running_cap = 0.0, 0.0

            if eval_every >= 0 and ((eval_every > 0 and step % eval_every == 0) or step == max_steps):
                torch.save({"model": model.state_dict(), "step": step}, exp_dir / f"model_{step:06d}.pth")
                ev = evaluate_model(model, cfg, ds_names["val"], seen_names, unseen_names, exp_dir / f"eval_{step:06d}")
                ev["step"] = step
                history.append(ev)
                print(
                    f"  >>> [EVAL {exp_name} @ step {step}] "
                    f"AP50_Novel={ev['AP50_novel']:.2f} | AP50_Base={ev['AP50_base']:.2f} | "
                    f"AP50_All65={ev['AP50_all65']:.2f} | AP_Novel={ev['AP_novel']:.2f}",
                    flush=True,
                )

    (exp_dir / "eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history[-1] if history else {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--box-bs", type=int, default=4)
    p.add_argument("--cap-bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", choices=["all", "baseline", "v6b"], default="all")
    p.add_argument("--out-dir", type=Path, default=Path("/22liushoulong/first_paper/KSPR_Det/output/ovcoco_paired_train"))
    args = p.parse_args()

    coco_root = Path("/22liushoulong/datasets/coco_real")
    probe_dir = Path("/22liushoulong/first_paper/KSPR_Det/output/coco_clip_probe")
    init_ckpt = Path("/22liushoulong/projects-zsfood-baselines/Detic-zsfood/Detic/models/Detic_OVCOCO_CLIP_R50_1x_max-size_caption.pth")

    seen_names = set(json.loads((coco_root / "zero-shot" / "mscoco_seen_classes.json").read_text())) - {"background"}
    unseen_names = set(json.loads((coco_root / "zero-shot" / "mscoco_unseen_classes.json").read_text()))
    ds_names = register_ovcoco_datasets(coco_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    if args.only in ("all", "baseline"):
        results["A_baseline_photo"] = train_one_experiment(
            exp_name="A_baseline_photo",
            zs_weight_path=probe_dir / "coco80_photo_baseline.npy",
            coco_root=coco_root,
            init_ckpt=init_ckpt,
            out_dir=args.out_dir,
            max_steps=args.max_steps,
            eval_every=args.eval_every,
            box_bs=args.box_bs,
            cap_bs=args.cap_bs,
            lr=args.lr,
            seed=args.seed,
            seen_names=seen_names,
            unseen_names=unseen_names,
            ds_names=ds_names,
        )
    if args.only in ("all", "v6b"):
        results["B_ours_v6b"] = train_one_experiment(
            exp_name="B_ours_v6b",
            zs_weight_path=probe_dir / "coco80_v6_static.npy",
            coco_root=coco_root,
            init_ckpt=init_ckpt,
            out_dir=args.out_dir,
            max_steps=args.max_steps,
            eval_every=args.eval_every,
            box_bs=args.box_bs,
            cap_bs=args.cap_bs,
            lr=args.lr,
            seed=args.seed,
            seen_names=seen_names,
            unseen_names=unseen_names,
            ds_names=ds_names,
        )

    if "A_baseline_photo" in results and "B_ours_v6b" in results:
        a, b = results["A_baseline_photo"], results["B_ours_v6b"]
        print("\n" + "=" * 86)
        print("PAIRED KSPR_Det OV-COCO TRAINING COMPARISON (CFCR/DDFM OFF, 4,836 val2017 imgs)")
        print("=" * 86)
        print(f"{'Experiment':26s} | {'AP50_Novel':>10s} | {'AP50_Base':>9s} | {'AP50_All65':>10s} | {'AP_Novel':>8s}")
        print("-" * 86)
        print(f"{'A: Old Text (photo)':26s} | {a['AP50_novel']:10.2f} | {a['AP50_base']:9.2f} | {a['AP50_all65']:10.2f} | {a['AP_novel']:8.2f}")
        print(f"{'B: Ours V6b New Text':26s} | {b['AP50_novel']:10.2f} | {b['AP50_base']:9.2f} | {b['AP50_all65']:10.2f} | {b['AP_novel']:8.2f}")
        print(f"{'Delta (Ours - Old)':26s} | {b['AP50_novel']-a['AP50_novel']:+10.2f} | {b['AP50_base']-a['AP50_base']:+9.2f} | {b['AP50_all65']-a['AP50_all65']:+10.2f} | {b['AP_novel']-a['AP_novel']:+8.2f}")

        print("\n=== PER-CLASS 17 NOVEL AP50 (Old Text vs Ours V6b) ===")
        pa, pb = a["per_novel_ap50"], b["per_novel_ap50"]
        for c in sorted(pa.keys()):
            print(f"  {c:16s}: Old={pa[c]:6.2f} -> Ours={pb[c]:6.2f} ({pb[c]-pa[c]:+6.2f})")

    (args.out_dir / "paired_comparison_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
