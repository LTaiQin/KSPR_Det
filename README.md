<div align="center">

<h1>KSPR-Det: Knowledge-Constrained Semantic Prototype Reconstruction for Fine-Grained Open-Vocabulary Object Detection</h1>

<p>
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9">
  <img src="https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 1.12.1">
  <a href="https://huggingface.co/datasets/LTaiQin/ZSFooD_vlm_des"><img src="https://img.shields.io/badge/HF_Dataset-ZSFooD2_VLM_Features-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF Dataset"></a>
  <a href="https://huggingface.co/TaiQin/KSPR-Det"><img src="https://img.shields.io/badge/HF_Checkpoints-Detector_Weights-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF Checkpoints"></a>
</p>

</div>

---

**KSPR-Det** is a fine-grained open-vocabulary object detection framework built on [Object-Centric OVD](https://github.com/hanoonaR/object-centric-ovd), [Detectron2](https://github.com/facebookresearch/detectron2), and frozen [CLIP](https://github.com/openai/CLIP) (ViT-B/32). It mines base-grounded semantic-to-visibility relations into a **Correlation Atlas** to constrain novel prototype reconstruction under strict zero-shot isolation, paired with optional online **CFCR** feature refinement.

## Overview

<p align="center">
  <img src="assets/fig2_architecture.png" alt="KSPR-Det Overall Architecture" width="96%">
</p>

- **Offline KSPR ([`kspr_offline/`](kspr_offline/)):** Builds structured records, mines base-only visual-lift associations (`VisLift`), reconstructs novel category prototypes, and exports a `(C, 512)` `.npy` classifier weight cache (`ZEROSHOT_WEIGHT_PATH`).
- **Online CFCR ([`ovd/modeling/roi_heads/`](ovd/modeling/roi_heads/)):** Optional image-side context-conditioned feature refinement (`DDFM.py` / `cfcr.py`).

---

## Model Zoo & Core Results

All **29 `.npy` prototype matrices** are included under [`weights/prototypes/`](weights/prototypes/). Core detector checkpoints (`.pth`) are hosted on [Hugging Face (`TaiQin/KSPR-Det`)](https://huggingface.co/TaiQin/KSPR-Det) (and upstream Object-Centric OVD for OV-COCO).

| Benchmark & Setting | Result (AP50 N / B / All) | Prototype (.npy) | Checkpoint |
|:--|:--:|:--|:--:|
| **ZSFooD — KSPR-Det + CFCR (ours)** | **`29.13 / 88.87 / 75.11`** | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | [Weights](https://huggingface.co/TaiQin/KSPR-Det/resolve/main/zsfood_kspr_det_cfcr.pth) |
| ZSFooD — KSPR (offline only) | `21.72 / 90.52 / 74.67` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | [Weights](https://huggingface.co/TaiQin/KSPR-Det/resolve/main/zsfood_kspr_offline.pth) |
| **UEC FOOD 256 — KSPR-Det + CFCR (ours)** | **`30.67 / 23.41 / 26.02`** | [`uec256_kspr_iter12.npy`](weights/prototypes/uecfood256/uec256_kspr_iter12.npy) | [Weights](https://huggingface.co/TaiQin/KSPR-Det/resolve/main/uecfood256_kspr_det_cfcr.pth) |
| **OV-COCO — Full General KSPR (zero retraining)** | **`26.49 / 54.45 / 47.14`** | [`coco80_full_general_kspr.npy`](weights/prototypes/ovcoco/coco80_full_general_kspr.npy) | [Weights](https://github.com/hanoonaR/object-centric-ovd/releases/download/v1.0/coco_ovd_rkd.pth) |
| ZSFooD — CLIFF + KSPR transfer | `17.54 / 88.91 / 72.47` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | [Weights](https://huggingface.co/TaiQin/KSPR-Det/resolve/main/zsfood_cliff_kspr.pth) |
| Stanford Dogs — KSPR | `47.57 / 58.33 / 55.64` | [`stanford_dogs_kspr_iter6.npy`](weights/prototypes/fine_grained_domains/stanford_dogs_kspr_iter6.npy) | [Weights](https://huggingface.co/TaiQin/KSPR-Det/resolve/main/stanford_dogs_kspr.pth) |
| Stanford Cars — KSPR | `22.86 / 70.08 / 58.04` | [`stanford_cars_kspr_iter6.npy`](weights/prototypes/fine_grained_domains/stanford_cars_kspr_iter6.npy) | [Weights](https://huggingface.co/TaiQin/KSPR-Det/resolve/main/stanford_cars_kspr.pth) |
| CUB-200-2011 — KSPR Prototype | `67.86%` Novel Top-1 | [`cub200_kspr_iter16.npy`](weights/prototypes/fine_grained_domains/cub200_kspr_iter16.npy) | — (frozen CLIP) |

> Multi-seed verification logs (18 runs) are bundled in [`logs_three_seeds/`](logs_three_seeds/) (`python tools/verify_three_seed_logs.py`), and additional evaluation JSONs are in [`results/`](results/).

---

## Qualitative Results

<p align="center">
  <img src="assets/fig3_qualitative_zsfood.jpg" alt="Qualitative detection comparison on ZSFooD" width="96%">
</p>

---

## Quick Start

### 1. Installation

```bash
conda create -n ksprdet python=3.9 -y && conda activate ksprdet
conda install pytorch==1.12.1 torchvision==0.13.1 cudatoolkit=11.3 -c pytorch -y
python -m pip install -r requirements.txt

git clone https://github.com/facebookresearch/detectron2.git detectron2-src
git -C detectron2-src checkout 9604f5995cc628619f0e4fd913453b4d7d61db3f
python -m pip install -e detectron2-src
```

### 2. Datasets

Place or symlink datasets under `datasets/` (default root in [`ovd/datasets/coco_zeroshot.py`](ovd/datasets/coco_zeroshot.py)):

| Benchmark | Split (Base / Novel) | Source |
|:--|:--:|:--|
| **ZSFooD / ZSFooD2** | 184 / 44 | [Hugging Face (`LTaiQin/ZSFooD_vlm_des`)](https://huggingface.co/datasets/LTaiQin/ZSFooD_vlm_des) |
| **UEC FOOD 256** | 205 / 51 | [http://foodcam.mobi/dataset256.html](http://foodcam.mobi/dataset256.html) |
| **OV-COCO (MS COCO 2017)** | 48 / 17 | [https://cocodataset.org/#download](https://cocodataset.org/#download) |
| **CUB-200-2011** | 150 / 50 | [Caltech Vision Lab](https://www.vision.caltech.edu/datasets/cub_200_2011/) |
| **Stanford Dogs** | 90 / 30 | [Stanford Vision Lab](http://vision.stanford.edu/aditya86/ImageNetDogs/) |
| **Stanford Cars** | 146 / 50 | [Stanford AI Lab](https://ai.stanford.edu/~jkrause/cars/car_dataset.html) |

### 3. Offline Prototype Construction (`.npy`)

Defaults to Aliyun DashScope (`qwen2.5-vl-72b-instruct`). Set your own API key via environment variable (see [`kspr_offline/README.md`](kspr_offline/README.md) for full options):

```bash
export KSPR_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export KSPR_MODEL="qwen2.5-vl-72b-instruct"
export DASHSCOPE_API_KEY="your_api_key"

python kspr_offline/run_pipeline.py \
  --stage all \
  --domain food \
  --all-ann datasets/ZSFooD2/zero-shot/instances_val2017_all_2_oriorder.json \
  --base-ann datasets/ZSFooD2/zero-shot/instances_train2017_seen_2.json \
  --train-images datasets/ZSFooD2/train2017 \
  --mode kspr \
  --out-dir output/kspr_offline_zsfood
```

### 4. Detector Training & Evaluation

```bash
# Train
python train_net.py \
  --num-gpus 8 \
  --config-file configs/detector_seeds/uecfood_kspr_explicit_atlas_seed99.yaml \
  MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH weights/prototypes/uecfood256/uec256_kspr_iter12.npy \
  SEED 99 \
  OUTPUT_DIR output/uecfood_kspr_seed99

# Evaluate
python train_net.py \
  --num-gpus 1 \
  --config-file configs/coco/COCO_OVD_Base_PIS.yaml \
  --eval-only \
  MODEL.WEIGHTS checkpoints/zsfood_kspr_det_cfcr.pth \
  MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy
```

---

## Acknowledgements

Built on [Object-Centric OVD](https://github.com/hanoonaR/object-centric-ovd), [Detectron2](https://github.com/facebookresearch/detectron2), and [CLIP](https://github.com/openai/CLIP).
