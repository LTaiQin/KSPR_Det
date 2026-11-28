# KSPR-Det Offline Pipeline (`kspr_offline`)

This package implements the complete offline **Knowledge-Constrained Semantic Prototype Reconstruction (KSPR)** and **CFCR appearance-narrative** pipeline described in the KSPR-Det manuscript (Sections 3.2–3.3, Eqs. 2–6, Algorithm 1) and Supplementary Material (6 canonical prompts, 4 JSON schemas, Table S1 settings).

## Key Guarantees vs. Legacy Local Scripts

1. **Strict Zero-Shot Information Boundary**: Novel categories never touch benchmark images, ground-truth crops, or detector feedback. Only base-category training crops (`--base-ann` + `--train-images`) enter Stage 2 and Correlation Atlas mining (Stage 3).
2. **Exact Paper Equations & Canonical Prompts**:
   - **Stage 1 (`01_structured_record_prompt.txt`)**: Text-only structured records $\mathcal{R}_c$ for base and novel categories (supports `food`, `bird`, `dog`, `car`, `general`/COCO, or custom `--slots`).
   - **Stage 2 (`02_base_visual_evidence_prompt.txt`)**: Fixed-seed sampling of $M_{\mathrm{base}}=10$ annotated base crops, category-name-free visual description, and Eq. (2) Fixed CLIP Critic ($\lambda_{\mathrm{base}}=0.9, K_{\mathrm{comp}}=5$) selecting top $P_{\mathrm{base}}=5$ elites.
   - **Stage 3 (`03_association_mining_prompt.txt`)**: Source-traceable cue–attribute association mining scored by Eq. (3) to build Correlation Atlas $\mathbf{A}$.
   - **Stages 4–5 (`04` & `05` prompts, Algorithm 1)**: Eq. (4) Atlas retrieval operator $\mathcal{V}_{\mathbf{A}}$ ($K_{\mathrm{ret}}=10$), initial generation (10 candidates, $T=0.7$) + 4 refinement rounds (10 candidates each, $T=0.8$, total $M_{\mathrm{target}}=50$), Eq. (5) Fixed CLIP Critic ($\lambda_{\mathrm{novel}}=0.9$), NFKC normalization, forbidden-term rejection, nonvisual filter, exact + `0.98` cosine dedup, and Eq. (6) prototype cache export `.npy` directly compatible with `MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH`.
   - **Stage 6 (`06_cfcr_appearance_prompt.txt`)**: Category-agnostic current-image aspect extraction (max 32 aspects), leakage audit, and `.pkl` feature export.
3. **Built-in Revision Ablation Modes** (sharing identical base prototypes, critic, and 50-candidate budget):
   - `--mode kspr`: Full Correlation Atlas reconstruction.
   - `--mode no_atlas`: Matched iterative reconstruction without Atlas.
   - `--mode shuffled_atlas --shuffle-seed 0`: Permuted cue–attribute Atlas links.
   - `--mode direct_retrieval`: Directly retrieves raw base crop descriptions using the novel structured record without constructing cue–attribute associations (Reviewer 7 control).
4. **No Hardcoded Secrets or Fixed Model**: Reads endpoint, model, and API keys strictly from CLI flags (`--base-url`, `--model`) or environment variables (`KSPR_BASE_URL`, `KSPR_MODEL`, `KSPR_API_KEYS` / `KSPR_API_KEY` / `OPENAI_API_KEY`). Every accepted API response is cached under `<out-dir>/api_cache/` for resume and auditability.

## Quick Start

### 1. Set Endpoint, Model, and API Key(s)

```bash
export KSPR_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export KSPR_MODEL="qwen4-max"
export DASHSCOPE_API_KEY="your_key"
# or pass --env-file /path/to/.env directly on the CLI
```

### 2. Full KSPR Prototype Reconstruction on ZSFooD2

```bash
python kspr_offline/run_pipeline.py \
  --stage all \
  --domain food \
  --all-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_val2017_all_2_oriorder.json \
  --base-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_train2017_seen_2.json \
  --train-images /22liushoulong/datasets/ZSFooD2/train2017 \
  --mode kspr \
  --out-dir output/kspr_offline_zsfood
```

This writes `output/kspr_offline_zsfood/kspr_prototypes_kspr.npy` with shape `(228, 512)`, ready for `MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH`.

### 3. Run Revision Controls (Reusing Cached Stage 1–3 Artifacts)

```bash
# Reviewer 7: Direct retrieval of raw base crop descriptions (no Atlas links)
python kspr_offline/run_pipeline.py \
  --stage reconstruct \
  --domain food \
  --all-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_val2017_all_2_oriorder.json \
  --base-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_train2017_seen_2.json \
  --mode direct_retrieval \
  --out-dir output/kspr_offline_zsfood

# Matched no-Atlas control
python kspr_offline/run_pipeline.py \
  --stage reconstruct \
  --domain food \
  --all-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_val2017_all_2_oriorder.json \
  --base-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_train2017_seen_2.json \
  --mode no_atlas \
  --out-dir output/kspr_offline_zsfood

# Shuffled Atlas control (3 permutations: seed 0, 1, 2)
python kspr_offline/run_pipeline.py \
  --stage reconstruct \
  --domain food \
  --all-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_val2017_all_2_oriorder.json \
  --base-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_train2017_seen_2.json \
  --mode shuffled_atlas --shuffle-seed 0 \
  --out-dir output/kspr_offline_zsfood
```

### 4. New Dataset Example (e.g., COCO Base/Novel)

```bash
python kspr_offline/run_pipeline.py \
  --stage all \
  --domain general \
  --all-ann /path/to/coco/instances_val2017.json \
  --base-ann /path/to/coco/instances_train2017_seen_48.json \
  --train-images /path/to/coco/train2017 \
  --mode kspr \
  --out-dir output/kspr_offline_coco
```

### 5. Fast GT-Crop Zero-Shot Classification Diagnostic (Separating Prototype Quality from RPN Recall)

```bash
python kspr_offline/eval_prototypes_crops.py \
  --val-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_val2017_all_2_oriorder.json \
  --base-ann /22liushoulong/datasets/ZSFooD2/zero-shot/instances_train2017_seen_2.json \
  --val-images /22liushoulong/datasets/ZSFooD2/val2017 \
  --prototypes \
    class_name=output/kspr_offline_zsfood/class_name_baseline.npy \
    no_atlas=output/kspr_offline_zsfood/kspr_prototypes_no_atlas.npy \
    direct_retrieval=output/kspr_offline_zsfood/kspr_prototypes_direct_retrieval.npy \
    kspr=output/kspr_offline_zsfood/kspr_prototypes_kspr.npy \
  --out-json output/kspr_offline_zsfood/gt_crop_eval.json
```

### 6. Offline End-to-End Dry Run (No API Calls)

```bash
python kspr_offline/test_pipeline.py
```

## Outputs Written to `--out-dir`

- `structured_records.json` — Stage 1 text-only structured records (`structured_record.schema.json`)
- `base_visual_evidence.json` — Stage 2 crop-grounded base descriptions + Eq. (2) critic scores
- `correlation_atlas.json` — Stage 3 source-traceable Correlation Atlas (`atlas_entry.schema.json`)
- `novel_reconstructed_<mode>.json` & `candidate_trace_<mode>.jsonl` — Stage 4–5 traces (`candidate_trace.schema.json`)
- `class_name_baseline.npy` & `kspr_prototypes_<mode>.npy` — `(C, 512)` `float32` caches for `ZEROSHOT_WEIGHT_PATH`
- `audit_report_<mode>.json` / `.md` — Automated zero-shot boundary audit, Atlas stats, low-match fallback telemetry, and prototype margins
- `comparison_report.md` — Side-by-side qualitative comparison across `kspr`, `direct_retrieval`, `no_atlas`, `shuffled_atlas`
- `api_usage_stats_<mode>.json` — Token, call, cache-hit, retry, and latency breakdown per stage
