<div align="center">

<h1>KSPR-Det: Knowledge-Constrained Semantic Prototype Reconstruction for Fine-Grained Open-Vocabulary Object Detection</h1>

<p>
  <a href="https://github.com/LTaiQin/KSPR_Det"><img src="https://img.shields.io/badge/Status-Major_Revision_(PR--D--26--12115)-1B365D?style=flat-square" alt="Status"></a>
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9">
  <img src="https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 1.12.1">
  <a href="https://huggingface.co/datasets/LTaiQin/ZSFooD_vlm_des"><img src="https://img.shields.io/badge/HF_Dataset-ZSFooD2_VLM_Features-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF Dataset"></a>
  <a href="https://huggingface.co/LTaiQin/DPDN-Det"><img src="https://img.shields.io/badge/HF_Checkpoints-Detector_Weights-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF Checkpoints"></a>
</p>

<p>
  <strong>Shoulong Liu, Weiqing Min, Xinlong Wang, Tao Yao, Guorui Sheng*, Shuqiang Jiang</strong>
</p>

</div>

---

**KSPR-Det** is a semantic-to-visibility relation transfer framework for **Fine-Grained Open-Vocabulary Object Detection (FG-OVD)** built on [Object-Centric OVD](https://github.com/hanoonaR/object-centric-ovd), [Detectron2](https://github.com/facebookresearch/detectron2), and frozen [CLIP](https://github.com/openai/CLIP) (ViT-B/32).

Across visually similar categories, category names or unconstrained LLM/LVLM descriptions routinely inject **region-unobservable traits** (taste, preparation history, habitat stories, origin) that never appear inside local detector crops. Rather than enriching category semantics blindly, KSPR-Det discovers **which semantic cues correspond to crop-observable visual attributes** on base classes and transfers those verified relations to constrain novel prototype reconstruction under **strict zero-shot isolation** (zero novel images, boxes, or detector feedback).

---

## Method Overview

KSPR-Det resolves open-vocabulary recognition mismatch from two complementary sides:

<p align="center">
  <img src="assets/fig2_architecture.png" alt="KSPR-Det Overall Architecture" width="98%">
  <br>
  <em>Figure 2: Overall architecture combining offline Base-Grounded Correlation Atlas &amp; KSPR reconstruction (left) with optional online CFCR context refinement (right).</em>
</p>

1. **Offline Category-Side Core — Knowledge-Constrained Semantic Prototype Reconstruction ([`kspr_offline/`](kspr_offline/)):**
   - **Structured Records:** Constructs 3–4 slot orthogonal semantic records $\mathcal{R}_c$ per domain ([schemas](kspr_offline/schemas/)).
   - **Base-Grounded Differential Visual Lift (`VisLift`):** Grounds base crops into frozen CLIP space and filters candidate cue–attribute links using base-only $\mathrm{VisLift}(a,r) > \tau_{\mathrm{lift}}$, rejecting spurious associations into a source-traceable **Correlation Atlas**.
   - **Atlas-Constrained Reconstruction & Deterministic Fallback:** Generates candidate descriptions for $C_{\mathrm{novel}}$ anchored by $\mathcal{R}_u$ and verified Atlas evidence $\mathcal{K}_u$, selects top-$P_{\mathrm{target}}=5$ descriptions with a fixed CLIP critic, and deterministically falls back to the canonical class-name anchor when $\mathcal{K}_u = \varnothing$.
   - **Zero Online Overhead:** Runs once per declared vocabulary and exports a $(|C_{\mathrm{base}}|+|C_{\mathrm{novel}}|)\times 512$ `.npy` weight cache directly loaded into the detector's linear classifier (`131 ms/img` vs. `130 ms/img` baseline).
2. **Optional Online Image-Side Extension — Context-Conditioned Feature Refinement ([`DDFM.py`](ovd/modeling/roi_heads/DDFM.py) / [`cfcr.py`](ovd/modeling/roi_heads/cfcr.py)):**
   - Extracts object-intrinsic visible aspects from the current scene image via one frozen LVLM call, clusters aspects via DBSCAN, and refines RoI features at fine and group granularities via gated residual fusion (`+1.05M` params, `~1 ms` detector fusion).

---

## Key Quantitative Results

### 1. Primary Benchmarks & 18-Run Multi-Seed Verification (Tables 1–2)

All numbers below are exact three-seed means and sample standard deviations (`ddof=1`) across detector seeds **9, 99, and 999**. All **18 complete raw Detectron2 training and evaluation logs** are bundled in [`logs_three_seeds/`](logs_three_seeds/) and can be verified in one command:

```bash
python tools/verify_three_seed_logs.py
```

| Dataset | Setting | Online LVLM | AP50-N (Mean ± SD) | AP50-B (Mean ± SD) | AP50-All (Mean ± SD) | Verified `seed=99` (N / B / All) |
|:--|:--|:--:|--:|--:|--:|:--:|
| **ZSFooD** | Class-name baseline | No | 10.40 ± 1.44 | 90.15 ± 0.75 | 71.78 ± 0.91 | 11.37 / 90.78 / 72.48 |
| **ZSFooD** | KSPR reconstruction | No | 23.43 ± 1.28 | **90.62 ± 0.98** | **75.14 ± 0.46** | 24.20 / 90.18 / 74.98 |
| **ZSFooD** | **KSPR-Det (ours)** | Yes | **28.05 ± 1.10** | 89.03 ± 0.81 | 74.98 ± 0.54 | **28.44 / 88.12 / 74.37** |
| **UEC FOOD 256** | Class-name baseline | No | 9.50 ± 1.20 | 13.35 ± 1.14 | 11.97 ± 1.02 | 8.87 / 12.04 / 10.91 |
| **UEC FOOD 256** | KSPR reconstruction | No | 27.31 ± 1.43 | 21.52 ± 1.10 | 23.60 ± 1.06 | 26.39 / 20.25 / 22.46 |
| **UEC FOOD 256** | **KSPR-Det (ours)** | Yes | **30.01 ± 1.58** | **24.14 ± 0.99** | **26.25 ± 1.04** | **30.77 / 25.27 / 27.25** |

### 2. General-Domain OV-COCO & Matched Concept-Enrichment Baselines (Tables 7–8)

Under a shared frozen CLIP ViT-B/32 RKD detector across all **4,836 `val2017` images** (**zero retraining** and zero novel-image leakage, raw JSONs in [`results/`](results/)):

| Method / Condition | OV-COCO AP50-N | OV-COCO AP-N | OV-COCO AP50-All65 | CUB-200 Novel Top-1 (%) | UEC-256 Novel / All (%) |
|:--|:--:|--:|--:|--:|:--:|
| Class-name baseline | 23.51 | 13.40 | 46.43 | 64.49 | 61.58 / 26.86 |
| Shuffled Atlas (mismatched edges) | 25.70 (+2.19) | 14.53 | 46.92 | 60.98 | 58.68 / 25.94 |
| No-Atlas direct description | 26.10 (+2.59) | 14.82 | 47.03 | — | — |
| DetCLIP-style concept enrichment | 24.64 | 14.12 | — | 64.72 | 59.75 / 28.19 |
| LaMI-DETR-style LLM relation | 21.03 | 12.10 | — | 64.25 | 62.75 / 28.38 |
| Base → Novel Atlas transfer only | 26.40 (+2.89) | 15.07 | 47.09 | 66.88 | 63.15 / — |
| **Full KSPR (ours)** | **26.49 (+2.98)** | **15.08** | **47.14** | **67.86** | **69.34 / 30.46** |

> Additional verified diagnostics in [`results/`](results/): **Class-agnostic RPN recall** (`99.28%` AR50@300 novel on ZSFooD, `97.78%` on UEC FOOD 256), **CUB VisLift sweep** (`+12.06%` on 12 out-of-family unseen species), and **Oracle Seen Visual Centroid alignment** (`0.3782` cosine, `92.16%` Top-1, `100.00%` Top-5 on UEC FOOD 256).

---

## Qualitative Results

<p align="center">
  <img src="assets/fig3_qualitative_zsfood.jpg" alt="Qualitative detection comparison on ZSFooD trays" width="98%">
  <br>
  <em>Figure 3: Enlarged qualitative detection comparison on five ZSFooD tray scenes (Ground Truth vs. Class-Name, LLM Prompt, LVLM Prompt, and KSPR).</em>
</p>

---

## Model Zoo: Results, Prototypes (.npy) & Weights (.pth)

- All **29 `.npy` prototype matrices** (`10.51 MB` total) are hosted directly in [`weights/prototypes/`](weights/prototypes/) and can be passed directly to `MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH`.
- Detector checkpoints (`.pth`, `295–369 MB` each) exceed GitHub's 100 MB Git file limit; live checkpoints use implicit clickable `[Weights]` links below (the ZSFooD peak checkpoint on [Hugging Face](https://huggingface.co/LTaiQin/DPDN-Det) and the zero-retraining OV-COCO RKD backbone from upstream Object-Centric OVD; remaining 14 ablation/transfer checkpoints are marked `Pending` until cloud/release upload completes).

| Ref | Benchmark & Setting | Result (AP50 N / B / All) | Prototype (.npy) | Checkpoint |
|:--|:--|:--:|:--|:--:|
| `Table 4/5` | ZSFooD — Class-name (caption-free) | `10.86 / 87.88 / 70.14` | [`zsfood_classname.npy`](weights/prototypes/zsfood/zsfood_classname.npy) | Pending |
| `Table 5` | ZSFooD — CFCR only (caption-free) | `10.51 / 90.67 / 72.20` | [`zsfood_classname.npy`](weights/prototypes/zsfood/zsfood_classname.npy) | Pending |
| `Table 4/5` | ZSFooD — KSPR (caption-free) | `21.72 / 90.52 / 74.67` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | Pending |
| `Table 5/S5` | ZSFooD — KSPR-Det (caption-free) | `24.30 / 91.18 / 75.77` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | Pending |
| `Table 1/5` | **ZSFooD — KSPR-Det + CFCR (peak)** | **`29.13 / 88.87 / 75.11`** | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | [Weights](https://huggingface.co/LTaiQin/DPDN-Det/resolve/main/model_best.pth) |
| `Table S5` | ZSFooD — Transformer fusion | `27.65 / 88.09 / 74.17` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | Pending |
| `Table S5` | ZSFooD — Mamba fusion | `27.93 / 89.52 / 75.33` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | Pending |
| `Table 4` | ZSFooD — LLM baseline | `9.23 / 89.63 / 71.11` | [`zsfood_llm_baseline.npy`](weights/prototypes/zsfood/zsfood_llm_baseline.npy) | Pending |
| `Ablation` | ZSFooD — LLM + CFCR | `11.41 / 90.95 / 72.63` | [`zsfood_llm_baseline.npy`](weights/prototypes/zsfood/zsfood_llm_baseline.npy) | Pending |
| `Table 1/6` | UEC FOOD 256 — Class-name | `9.89 / 11.80 / 11.11` | [`uec256_photo_baseline.npy`](weights/prototypes/uecfood256/uec256_photo_baseline.npy) | Pending |
| `Table 1/6` | **UEC FOOD 256 — KSPR-Det + CFCR** | **`30.67 / 23.41 / 26.02`** | [`uec256_kspr_iter12.npy`](weights/prototypes/uecfood256/uec256_kspr_iter12.npy) | Pending |
| `Table S7` | ZSFooD — CLIFF + KSPR transfer | `17.54 / 88.91 / 72.47` | [`zsfood_kspr_qwen25vl72b.npy`](weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy) | Pending |
| `Table S12` | Stanford Dogs — Class-name | `38.58 / 54.83 / 50.77` | [`stanford_dogs_classname.npy`](weights/prototypes/fine_grained_domains/stanford_dogs_classname.npy) | Pending |
| `Table S12` | Stanford Dogs — KSPR | `47.57 / 58.33 / 55.64` | [`stanford_dogs_kspr_iter6.npy`](weights/prototypes/fine_grained_domains/stanford_dogs_kspr_iter6.npy) | Pending |
| `Table S12` | Stanford Cars — KSPR | `22.86 / 70.08 / 58.04` | [`stanford_cars_kspr_iter6.npy`](weights/prototypes/fine_grained_domains/stanford_cars_kspr_iter6.npy) | Pending |
| `Table 7/8` | **OV-COCO — Full General KSPR** | **`26.49 / 54.45 / 47.14`** | [`coco80_full_general_kspr.npy`](weights/prototypes/ovcoco/coco80_full_general_kspr.npy) | [Weights](https://github.com/hanoonaR/object-centric-ovd/releases/download/v1.0/coco_ovd_rkd.pth) |
| `Table 8` | OV-COCO — Base→Novel Atlas Transfer | `26.40 / 54.42 / 47.09` | [`coco80_atlas_transfer_only.npy`](weights/prototypes/ovcoco/coco80_atlas_transfer_only.npy) | [Weights](https://github.com/hanoonaR/object-centric-ovd/releases/download/v1.0/coco_ovd_rkd.pth) |
| `Table 8` | OV-COCO — No-Atlas Direct Desc. | `26.10 / 54.44 / 47.03` | [`coco80_r7_no_atlas.npy`](weights/prototypes/ovcoco/coco80_r7_no_atlas.npy) | [Weights](https://github.com/hanoonaR/object-centric-ovd/releases/download/v1.0/coco_ovd_rkd.pth) |
| `Table 8` | OV-COCO — Shuffled Atlas | `25.70 / 54.44 / 46.92` | [`coco80_r7_shuffled_atlas.npy`](weights/prototypes/ovcoco/coco80_r7_shuffled_atlas.npy) | [Weights](https://github.com/hanoonaR/object-centric-ovd/releases/download/v1.0/coco_ovd_rkd.pth) |
| `Table S15/S17` | UEC FOOD 256 — KSPR Stage-5 Final | `69.34%` N / `30.46%` All (Top-1) | [`uec256_kspr_stage5_final.npy`](weights/prototypes/uecfood256/uec256_kspr_stage5_final.npy) | — (frozen CLIP) |
| `Table S15` | UEC FOOD 256 — Explicit Atlas Only | `63.15%` N / `28.29%` All (Top-1) | [`uec256_kspr_explicit_atlas.npy`](weights/prototypes/uecfood256/uec256_kspr_explicit_atlas.npy) | — (frozen CLIP) |
| `Table S15/S17` | UEC FOOD 256 — Direct LLM (No Atlas) | `70.03%` N / `30.09%` All (Top-1) | [`uec256_direct_llm.npy`](weights/prototypes/uecfood256/uec256_direct_llm.npy) | — (frozen CLIP) |
| `Table S15/S17` | UEC FOOD 256 — Simple Base Retrieval | `61.63%` N / `28.49%` All (Top-1) | [`uec256_r7_1_simple_retrieval.npy`](weights/prototypes/uecfood256/uec256_r7_1_simple_retrieval.npy) | — (frozen CLIP) |
| `Table S15/S17` | UEC FOOD 256 — Shuffled Atlas | `58.68%` N / `25.94%` All (Top-1) | [`uec256_r7_shuffled_atlas.npy`](weights/prototypes/uecfood256/uec256_r7_shuffled_atlas.npy) | — (frozen CLIP) |
| `Table S12` | CUB-200-2011 — KSPR Prototype | `67.86%` Novel Top-1 | [`cub200_kspr_iter16.npy`](weights/prototypes/fine_grained_domains/cub200_kspr_iter16.npy) | — (frozen CLIP) |

<details>
<summary>Table S11: 11 LVLM Backbone Sensitivity Prototype Matrices (ZSFooD, 228×512)</summary>

All 11 LVLM prototype caches (`fp32`, `(228, 512)`) are included directly under [`weights/prototypes/lvlm_sensitivity_table_s11/`](weights/prototypes/lvlm_sensitivity_table_s11/):

- [`doubao_seed_1_6_vision.npy`](weights/prototypes/lvlm_sensitivity_table_s11/doubao_seed_1_6_vision.npy)
- [`gemini25_flash.npy`](weights/prototypes/lvlm_sensitivity_table_s11/gemini25_flash.npy)
- [`glm_4_5v.npy`](weights/prototypes/lvlm_sensitivity_table_s11/glm_4_5v.npy)
- [`gpt5_snapshot.npy`](weights/prototypes/lvlm_sensitivity_table_s11/gpt5_snapshot.npy)
- [`grok4_snapshot.npy`](weights/prototypes/lvlm_sensitivity_table_s11/grok4_snapshot.npy)
- [`qwen25_vl_3b.npy`](weights/prototypes/lvlm_sensitivity_table_s11/qwen25_vl_3b.npy)
- [`qwen25_vl_7b.npy`](weights/prototypes/lvlm_sensitivity_table_s11/qwen25_vl_7b.npy)
- [`qwen25_vl_32b.npy`](weights/prototypes/lvlm_sensitivity_table_s11/qwen25_vl_32b.npy)
- [`qwen25_vl_72b_iter05.npy`](weights/prototypes/lvlm_sensitivity_table_s11/qwen25_vl_72b_iter05.npy)
- [`qwen_vl_max.npy`](weights/prototypes/lvlm_sensitivity_table_s11/qwen_vl_max.npy)
- [`qwen_vl_plus.npy`](weights/prototypes/lvlm_sensitivity_table_s11/qwen_vl_plus.npy)

</details>

### Evaluation Logs & Raw JSON Outputs

- **18 Multi-Seed Detectron2 Logs:** [`logs_three_seeds/`](logs_three_seeds/) (`zsfood_{classname,kspr_recon,kspr_det}_seed{9,99,999}.txt` and `uec_{classname,kspr_recon,kspr_det}_seed{9,99,999}.txt`).
- **Revision Quantitative Result JSONs:** [`results/`](results/) (`table7_*.json`, `table8_ovcoco_kspr_ablation.json`, `table9_rpn_recall_zsfood_uec.json`, `table_s15_*.json`, `table_s16_*.json`, `table_s17_*.json`).

---

## Dataset Preparation & Download Guide

KSPR-Det is evaluated across **six benchmarks spanning five domains**. Place or symlink datasets under `datasets/` (and update `_root` in [`ovd/datasets/coco_zeroshot.py`](ovd/datasets/coco_zeroshot.py) if stored elsewhere):

### Download Sources

| Benchmark | Split (Base / Novel) | Official Images / Base Annotations | Open-Vocabulary & VLM Features |
|:--|:--:|:--|:--|
| **ZSFooD / ZSFooD2** | 184 / 44 (228 cls) | Included with [`LTaiQin/ZSFooD_vlm_des`](https://huggingface.co/datasets/LTaiQin/ZSFooD_vlm_des) | VLM descriptions & zero-shot split JSONs: [`LTaiQin/ZSFooD_vlm_des`](https://huggingface.co/datasets/LTaiQin/ZSFooD_vlm_des) |
| **UEC FOOD 256** | 205 / 51 (256 cls; 91/51 val) | Official release: [http://foodcam.mobi/dataset256.html](http://foodcam.mobi/dataset256.html) | Schema & evaluation scripts: [`kspr_offline/`](kspr_offline/) |
| **OV-COCO (MS COCO 2017)** | 48 / 17 (65 OVD cls) | MS COCO 2017 (`train2017`, `val2017`): [https://cocodataset.org/#download](https://cocodataset.org/#download) | Split & RKD transfer: [`kspr_offline/general_domain_kspr.py`](kspr_offline/general_domain_kspr.py) |
| **CUB-200-2011** | 150 / 50 (200 species) | Caltech Vision Lab: [https://www.vision.caltech.edu/datasets/cub_200_2011/](https://www.vision.caltech.edu/datasets/cub_200_2011/) | Prototype evaluation: [`kspr_offline/cub_kspr_vs_direct_llm.py`](kspr_offline/cub_kspr_vs_direct_llm.py) |
| **Stanford Dogs** | 90 / 30 (120 breeds) | Stanford Vision Lab: [http://vision.stanford.edu/aditya86/ImageNetDogs/](http://vision.stanford.edu/aditya86/ImageNetDogs/) | Prototype evaluation: [`kspr_offline/dogs_kspr_vs_direct_llm.py`](kspr_offline/dogs_kspr_vs_direct_llm.py) |
| **Stanford Cars** | 146 / 50 (196 models) | Stanford AI Lab: [https://ai.stanford.edu/~jkrause/cars/car_dataset.html](https://ai.stanford.edu/~jkrause/cars/car_dataset.html) | Prototype evaluation: [`kspr_offline/cars_kspr_vs_direct_llm.py`](kspr_offline/cars_kspr_vs_direct_llm.py) |

### Expected ZSFooD2 Directory Layout

```text
datasets/
└── ZSFooD2/
    ├── train2017/
    ├── val2017/
    ├── annotations/
    │   ├── instances_train2017.json
    │   ├── instances_val2017.json
    │   └── captions_train2017_tags_allcaps_pis.json
    └── zero-shot/
        ├── instances_train2017_seen_2.json
        ├── instances_train2017_seen_2_oriorder.json
        ├── instances_val2017_seen_2.json
        ├── instances_val2017_unseen_2.json
        └── instances_val2017_all_2_oriorder.json
```

---

## Installation

Tested with Python 3.9, PyTorch 1.12.1, torchvision 0.13.1, CUDA 11.3, and Detectron2 (`9604f5995cc628619f0e4fd913453b4d7d61db3f`):

```bash
git clone https://github.com/LTaiQin/KSPR_Det.git
cd KSPR_Det

conda create -n ksprdet python=3.9 -y
conda activate ksprdet
conda install pytorch==1.12.1 torchvision==0.13.1 cudatoolkit=11.3 -c pytorch -y
python -m pip install -r requirements.txt

git clone https://github.com/facebookresearch/detectron2.git detectron2-src
git -C detectron2-src checkout 9604f5995cc628619f0e4fd913453b4d7d61db3f
python -m pip install -e detectron2-src
```

---

## Five-Step Offline Prototype Construction

See [`kspr_offline/README.md`](kspr_offline/README.md) for the complete command reference. All steps preserve strict zero-shot isolation (novel categories never touch benchmark images or bounding boxes):

1. **Cache Base-Only Ground-Truth Crops:** Extract $\ell_2$-normalized frozen CLIP embeddings strictly from base training boxes (`kspr_offline/cache_*_crops.py`).
2. **Define Schema & Populate Structured Records:** Define 3–4 orthogonal visual slots (`kspr_offline/schemas/`) and run text-only record generation (`kspr_offline/prompts/01_structured_record_prompt.txt`).
3. **Mine & Filter Correlation Atlas (`VisLift`):** Mine cue–attribute links on base crops and reject noisy candidates with $\mathrm{VisLift}(a, r) \le \tau_{\mathrm{lift}}$ (`kspr_offline/atlas.py`, default $\tau_{\mathrm{lift}}=0$).
4. **Atlas-Constrained Novel Reconstruction & Fallback:** Retrieve verified attributes (falling back to the canonical class name when $\mathcal{K}_u = \varnothing$) and score candidates with the fixed CLIP critic (`kspr_offline/reconstructor.py`).
5. **Export Prototype Cache (`.npy`):** Export the $(|C_{\mathrm{base}}|+|C_{\mathrm{novel}}|)\times 512$ matrix via [`kspr_offline/run_pipeline.py`](kspr_offline/run_pipeline.py) and pass it to `MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH`.

---

## Detector Training & Evaluation

Important config path fields before launching on a new machine:
- `MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH` — path to any `.npy` prototype cache (e.g., `weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy`)
- `MODEL.PIS_PROP_PATH` — path to caption/PIS proposals (`ZSFooD2/annotations/captions_train2017_tags_allcaps_pis.json`)
- `MODEL.VLM_TRAIN_DES_PATH` / `MODEL.VLM_EVAL_DES_PATH` — optional online CFCR appearance-narrative caches (`--no-cfcr` disables online VLM usage completely)

```bash
# Multi-seed training (90k iterations, total batch size 24, seeds 9 / 99 / 999)
python train_net.py \
  --num-gpus 8 \
  --config-file configs/detector_seeds/uecfood_kspr_explicit_atlas_seed99.yaml \
  MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH weights/prototypes/uecfood256/uec256_kspr_iter12.npy \
  SEED 99 \
  OUTPUT_DIR output/uecfood_kspr_seed99

# Evaluation only (plugging any checkpoint + .npy prototype cache)
python train_net.py \
  --num-gpus 1 \
  --config-file configs/coco/COCO_OVD_Base_PIS.yaml \
  --eval-only \
  MODEL.WEIGHTS /path/to/checkpoint.pth \
  MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH weights/prototypes/zsfood/zsfood_kspr_qwen25vl72b.npy
```

---

## Repository Structure

```text
.
├── assets/                          # architecture & qualitative figures used in this README
├── configs/                         # Detectron2 training configs (COCO, LVIS, multi-seed)
├── datasets/zeroshot_weights/       # baseline CLIP class-name prototype templates
├── kspr_offline/                    # complete offline KSPR Correlation Atlas & evaluation suite
│   ├── prompts/                     # 8 canonical prompts across all reconstruction stages
│   ├── schemas/                     # JSON schemas (structured records, Atlas, traces, CFCR)
│   └── ...                          # Atlas miner, reconstructor, OV-COCO / DetCLIP / RPN evals
├── logs_three_seeds/                # all 18 raw Detectron2 training & evaluation logs
├── ovd/                             # detector heads, dataset registrations, evaluators, CFCR (DDFM.py)
├── results/                         # exact evaluation JSONs for Tables 7, 8, 9, S15, S16, S17
├── tools/
│   └── verify_three_seed_logs.py    # automated verifier for Tables 1, 2, 4, 5, and 6
├── weights/prototypes/              # all 29 released .npy prototype matrices across 6 benchmarks & 11 LVLMs
├── train_net.py                     # detector training and evaluation entry point
└── requirements.txt
```

---

## Citation

```bibtex
@article{liu2026ksprdet,
  title   = {Knowledge-Constrained Semantic Prototype Reconstruction for Fine-Grained Open-Vocabulary Object Detection},
  author  = {Liu, Shoulong and Min, Weiqing and Wang, Xinlong and Yao, Tao and Sheng, Guorui and Jiang, Shuqiang},
  journal = {Pattern Recognition (Under Major Revision)},
  year    = {2026}
}
```

## Acknowledgements

This codebase builds on [Object-Centric OVD](https://github.com/hanoonaR/object-centric-ovd), [Detectron2](https://github.com/facebookresearch/detectron2), and [CLIP](https://github.com/openai/CLIP).
