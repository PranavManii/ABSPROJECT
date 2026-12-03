# PharmaIntelligence — BioFusion-MoE Research Platform

**PharmaIntelligence** is a cross-platform computational research platform for predicting **Human Intestinal Absorption (HIA)**, **Human Oral Bioavailability (HOB)**, and associated ADME/pharmacokinetic properties from molecular structures using **BioFusion-MoE** (*Biologically Constrained Multimodal Molecular Mixture of Experts*).

> **Scientific & Regulatory Disclaimer:** This platform is intended strictly for **computational research and preliminary drug discovery screening**. It is **not** intended for clinical diagnosis, prescribing, or replacement of laboratory ADME/PK experiments.

---

## 1. Architecture Overview

- **Backend (`backend/`):** FastAPI modular monolith with SQLAlchemy 2.0, Alembic migrations, RDKit standardization & descriptors, ETKDGv3 conformers, PyTorch + PyTorch Geometric multimodal encoders, centralized device manager (`auto` / `cpu` / `cuda` / `mps`), temperature scaling, split conformal uncertainty, Applicability Domain (Tanimoto + scaffold + embedding OOD), SHAP/Integrated Gradients/GNNExplainer explainability, SELFIES/MedChem NSGA-II optimizer, NetworkX/Neo4j Knowledge Graph, and LangGraph autonomous research workflow.
- **BioFusion-MoE Neural Architecture:**
  1. **Sequence Encoder:** ChemBERTa/MoLFormer + PEFT LoRA (when `use_pretrained_hf=True`) or offline `LightweightSmilesTransformer`.
  2. **Graph Encoder:** PyG Graph Transformer (local `GINEConv` + global `TransformerConv` + 8-step RWPE + gated attention pooling).
  3. **3D Conformer Encoder:** E(3)-invariant Gaussian RBF + local angular geometry over ETKDGv3 conformer ensembles.
  4. **Tabular Encoder:** Residual MLP over 26 RDKit descriptors, optional Mordred 2D descriptors, and ECFP4/MACCS fingerprints with training-only `TabularPreprocessor`.
  5. **Adaptive Cross-Attention Fusion & BioMoE:** Multi-head cross-attention + GLU fusion (emitting per-sample modality weights) routed across 6 biological experts (`solubility`, `permeability`, `transporter`, `metabolism`, `intestinal_absorption`, `bioavailability`).
  6. **Mechanistic PK & Ordinal Heads:** Enforces $F = F_a \times F_g \times F_h$ and $P(\text{HOB} > 50\%) \le P(\text{HOB} > 20\%)$.
- **Frontend (`frontend/`):** Next.js 16 + React 19 + TypeScript Research Studio. Client browsers require no Python, PyTorch, CUDA, or local GPU—all ML computation runs on the backend.

---

## 2. Installation & Platform Setup

### Prerequisites
- **Python:** `3.11+` (verified on Python `3.11.9`)
- **Node.js:** `20+` / `22+` with `npm` (for Next.js frontend)

### Automated Setup Scripts
- **Windows (PowerShell):**
  ```powershell
  .\scripts\setup_windows.ps1 -WithDev -CpuTorch
  ```
- **Linux / macOS:**
  ```bash
  CPU_ONLY=1 WITH_DEV=1 bash ./scripts/setup_unix.sh
  ```

### Manual Setup (CPU-Only — Recommended for 8 GB+ Laptops/Desktops)
```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install CPU-only PyTorch (no CUDA toolkit required)
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install backend in editable mode (with optional dev tools pytest/ruff)
cd backend
pip install -e ".[dev]" --no-build-isolation

# 4. Install frontend dependencies
cd ../frontend
npm install
```

### Optional GPU Setup (NVIDIA CUDA / Apple Silicon)
- **NVIDIA CUDA:** Install the CUDA-matched PyTorch wheel from `https://pytorch.org/get-started/locally/` instead of the CPU wheel, then set `DEVICE=auto` or `DEVICE=cuda`. Do not hardcode specific GPUs; the backend detects total/free VRAM and adapts batch sizes automatically with OOM backoff and CPU fallback.
- **AMD ROCm:** Supported only when a ROCm-compatible PyTorch build is installed on Linux (`DEVICE=auto` / `DEVICE=cuda`).
- **Apple Silicon (M-series):** Standard macOS PyTorch wheels support Metal Performance Shaders (`DEVICE=auto` or `DEVICE=mps`), with automatic CPU fallback if MPS is unavailable.

---

## 3. Hardware Compatibility & Environment Configuration

Copy `.env.example` to `.env` in the repository root or `backend/` as needed. Key variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEVICE` | `auto` | Execution mode: `auto`, `cpu`, `cuda`, or `mps` |
| `CPU_THREADS` | `0` | `0` caps CPU threads (`min(4, max(1, cores // 2))`) to keep laptops responsive |
| `INFERENCE_BATCH_SIZE` | `0` | `0` selects adaptive batching (CPU: 16 on <=9 GB RAM else 32; CUDA: 16/32/64 by VRAM) |
| `USE_AMP` | `false` | Mixed precision disabled by default for numerical parity |
| `DATABASE_URL` | `sqlite:///./data/pharmaintelligence.db` | Lightweight SQLite default; PostgreSQL + pgvector optional for Docker/prod |
| `USE_CELERY` | `false` | Optional async Celery/Redis workers |
| `NEO4J_ENABLED` | `false` | Uses embedded NetworkX ADME graph when `false` |
| `SECRET_KEY` | dev default | Must be replaced with a random 64-byte secret when `APP_ENV=production` |

**Measured Resource Baseline (Windows 10/11, Python 3.11.9, CPU-only `torch 2.15.0+cpu`, `CPU_THREADS=4`):**
- `BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid` (`biofusion_hybrid_v3.pt` + `hybrid_heads_seed42.joblib`): `7.72 MB` + `1.79 MB`; 9-molecule batch inference (`mc_samples=8`): `414.2 ms` cold, `311.8 ms` warm cached, `~780.6 MB` process RSS.
- `BioFusion-MoE 3.0.0-tdc-hob` (`biofusion_moe_v3.pt`): `7.71 MB`; 9-molecule batch inference (`mc_samples=8`): `316.3 ms` cold, `149.5 ms` warm cached, `~652.4 MB` process RSS (`BioFusionMoE` has `1,218,325` parameters; vectorized `Conformer3DEncoder` achieves ~5.5x faster batch-128 encoding).

---

## 4. Database, Migrations & Model Registration

### Database & Backups
- SQLite (`backend/data/pharmaintelligence.db`) is enabled by default with foreign-key enforcement (`PRAGMA foreign_keys=ON`).
- **Always back up before migrations:**
  ```bash
  # Example using SQLite hot backup or file copy before alembic upgrade
  cd backend && ../.venv/bin/alembic upgrade head
  ```

### Pretrained Model Registration
- When `backend/artifacts/models/tdc_hob_v3/biofusion_hybrid_v3.pt` exists, new guest workspaces (`POST /api/v1/auth/register`) and new projects (`POST /api/v1/projects`) automatically register **`BioFusion-MoE-Hybrid` `3.1.0-tdc-hybrid`** (`stage="production"`) using portable relative paths (`artifacts/models/tdc_hob_v3/biofusion_hybrid_v3.pt`), while keeping **`BioFusion-MoE` `3.0.0-tdc-hob`** (`experimental`) and legacy **`BioFusion-MoE` `2.0.0-tdc`** (`archived`, fallback default if v3 artifacts are absent) reversibly available.
- To register or re-link the checkpoint manually for an existing workspace (reads local `.tab` files under `backend/data/datasets/` without requiring `PyTDC`):
  ```bash
  cd backend
  ../.venv/bin/python scripts/register_tdc_model.py \
    --checkpoint artifacts/models/tdc_hob_v3/biofusion_hybrid_v3.pt \
    --metrics artifacts/models/tdc_hob_v3/hybrid_validation_report.json
  ```
- Undertrained `experimental` models are never selected automatically when a `production` model exists, though researchers may intentionally switch model stages (`PATCH /api/v1/training/models/{id}/stage` or **Advanced Research -> Models**) with visible warnings.

---

## 5. Datasets, Scientific Methodology & Benchmark Results

### Dataset Provenance, Licensing & Audit (`backend/data/datasets/*.tab`)
1. `HIA_Hou` (`hia_hou.tab`, Hou et al. 2007): 578 raw / 578 unique InChIKeys, 403 scaffolds, 0 duplicates, 0 conflicts, **86.5% positive** (500/578, binary `>=30%` FA).
2. `Bioavailability_Ma` (`bioavailability_ma.tab`, Ma et al. 2008): 640 raw / 640 unique InChIKeys, 456 scaffolds, 0 duplicates, 0 conflicts, **76.9% positive** (492/640). Binary classification proxy for `HOB >= 20%`, not a direct continuous HOB% assay.
3. `Caco2_Wang` (`caco2_wang.tab`, Wang et al. 2016): 910 raw / 897 unique InChIKeys, 474 scaffolds, 13 duplicates, **12 conflicting measurements**.
4. `Pgp_Broccatelli` (`pgp_broccatelli.tab`, Broccatelli et al. 2011): 1,219 raw / 1,212 unique InChIKeys, 700 scaffolds, 7 duplicates, 0 conflicts, 53.4% positive.
5. `Solubility_AqSolDB` (`solubility_aqsoldb.tab`, Sorkun et al. 2019): 9,982 raw (2 invalid) / 9,583 unique InChIKeys, 4,533 scaffolds, 397 duplicates, **197 conflicting measurements** (deterministically subsampled to 2,000 in multitask merge).
6. Curated FDA/Literature reference (`app/datasets/loaders.py`): 32 compounds / 32 unique InChIKeys (25 scaffolds) supplying the **only** direct `target_hia_continuous`, `target_hob_continuous`, `target_hob_50`, and `target_metabolism` labels (`30 train / 1 val / 1 test` under scaffold split `seed=42`; 1 label disagreement with `HIA_Hou` on Metformin `1` vs `0` (`55.0%`), 0 disagreements with `Bioavailability_Ma`).
7. **Regenerated v3 clean table & split manifests (`backend/data/processed/tdc_adme_v3/` — excluded from Git):** Because TDC bundles datasets under `CC BY 4.0` while several upstream journal supplements (`HIA_Hou`, `Bioavailability_Ma`, `Caco2_Wang`, `Pgp_Broccatelli`) and curated FDA reference rows (`loaders.py`) have uncertain independent redistribution rights without primary-publisher clearance, the derived `cleaned_tdc_multitask.jsonl` (`4,798` unique InChIKeys) and `split_manifest_seed{42,101,2025}.json` files are excluded from Git (see Section 6 to regenerate them deterministically from `backend/data/datasets/*.tab` with zero InChIKey/Murcko scaffold leakage: `3,358 train / 719 val / 721 test` on `seed=42`, `verify_no_leakage(..., check_scaffolds=True) == True`). They are **not** required for runtime inference.

### Zero-Leakage Scaffold-Split Comparison (Strict Tuned-Threshold Protocol)

**Multi-seed `BioFusion-MoE v3` (Seeds `42, 101, 2025`, `mean +/- std`):**
- **HIA:** `ROC-AUC = 0.9692 +/- 0.0112`, `PR-AUC = 0.9925 +/- 0.0033`, `BalAcc = 0.9126 +/- 0.0211`, `F1 = 0.9424`, `MCC = 0.7567`, `Brier = 0.0614`, `ECE = 0.0643`
- **HOB20:** `ROC-AUC = 0.6461 +/- 0.0295`, `PR-AUC = 0.8362 +/- 0.0365`, `BalAcc = 0.6151 +/- 0.0411`, `F1 = 0.6693`, `MCC = 0.1996`, `Brier = 0.1676`, `ECE = 0.1126`

**Cross-Model Fair Comparison (Zero-Leakage Test Splits, `v2.0.0-tdc` evaluated on strict unseen test molecules excluding v2 train):**

| Model | Seed 42 HIA AUC / BalAcc | Seed 42 HOB20 AUC / BalAcc | Seed 2025 HIA AUC / BalAcc | Seed 2025 HOB20 AUC / BalAcc | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid`** | `0.9723` / `0.8899` | **`0.6926`** / **`0.6479`** | **`0.9914`** / **`0.9932`** | `0.7209` / `0.6725` | **Production default** (Neural + CatBoost + BalRF `v3_rich`, OOF-gated calibration) |
| `BioFusion-MoE 3.0.0-tdc-hob` | `0.9539` / `0.9032` | `0.6701` / `0.6732` | `0.9730` / `0.8928` | `0.6637` / `0.5852` | Multimodal neural v3 (`experimental`) |
| `BioFusion-MoE v2.0.0-tdc` (unseen subset) | `0.9318` / `0.8771` | `0.6503` / `0.5586` | `0.9743` / `0.8750` | `0.6194` / `0.5972` | Legacy checkpoint (`archived`; historical reported AUC `0.9849`/`0.5929`) |
| `CatBoost` (`v3_rich`) | `0.9764` / `0.9047` | `0.6038` / `0.5799` | `0.9937` / `0.9324` | `0.7198` / `0.5813` | Single-endpoint tree baseline |
| `LightGBM` | `0.9785` / `0.8504` | `0.6062` / `0.5338` | `0.9865` / `0.9527` | `0.6538` / `0.5967` | Single-endpoint tree baseline |
| `Balanced Random Forest` | `0.9457` / `0.8489` | `0.6533` / `0.5837` | `0.9505` / `0.8784` | **`0.7225`** / **`0.6956`** | Class-balanced bootstrap RF |
| `Random Forest` | `0.9703` / `0.9211` | `0.6605` / `0.6011` | `0.9811` / `0.8851` | `0.7016` / `0.5813` | Single-endpoint RF |
| `Logistic Regression` | `0.9150` / `0.8356` | `0.6933` / `0.6472` | `0.9928` / `0.9527` | `0.6088` / `0.5857` | Linear baseline |

**Key Architecture Ablation Findings (`seed=42`):**
- `full_biofusion_v3` achieved the highest HOB20 balanced accuracy (`0.6732`, `MCC=0.3218`) among all 9 ablations; removing `BioMoE` (`no_biomoe`) dropped HOB20 `BalAcc` to `0.5628` (`MCC=0.1145`), removing `PK` (`no_pk_layer`) dropped HIA `BalAcc` from `0.9032` to `0.8176` and HOB20 `BalAcc` to `0.6233`, and replacing gated cross-attention with simple concatenation (`fusion_concat`) or weighted average (`fusion_weighted_avg`) dropped HOB20 `BalAcc` to `0.6038` and `0.6025`.

### Known Scientific Limitations
- **Continuous HIA/HOB & HOB50 Label Scarcity:** Across `4,798` compounds, only **32 curated rows** contain direct `target_hia_continuous`, `target_hob_continuous`, `target_hob_50`, or `target_metabolism` values (`1 val / 1 test` on `seed=42`). Consequently, `BioFusion-MoE 3.0.0-tdc-hob` and `3.1.0-tdc-hybrid` disable fake continuous regression supervision (`continuous_hia_supported=False`, `continuous_hob_supported=False`) and explicitly return **`None` ("Unavailable — binary labels only")** for `hia_continuous_pct` and `hob_continuous_pct`, along with explicit uncertainty/warning notices.
- **HOB20 Biological & Assay Ceiling (~0.69–0.72 ROC-AUC):** Binary oral bioavailability (`F>=20%`) aggregates absorption, gut-wall CYP3A4 metabolism, hepatic first-pass clearance, and formulation effects without experimental intrinsic clearance (`CLint`) labels in TDC, causing strong scaffold-split variance across tree and neural models (`0.60–0.72`). Conformal classification provides valid 90% coverage uncertainty sets (`ambiguous` sets `{0, 1}` when confidence is insufficient).
- **Sanity-Check Overlap Caveat:** Of the 9 qualitative reference drugs, 6 (`Aspirin`, `Caffeine`, `Paracetamol`, `Ibuprofen`, `Propranolol`, `Atenolol`) occur in the `seed=42` training fold while **`Mannitol` (`val`), `Acyclovir` (`val`), and `Metformin` (`test`)** are genuinely outside training. Always rely on scaffold-held-out test splits rather than training-fold drug recall.

### Prediction Interpretation
- Binary labels (`hia_binary`, `hob_20_binary`, `hob_50_binary`) use the checkpoint's validation-tuned `decision_thresholds` (`0.4379`, `0.8737`, `0.5000` for `3.1.0-tdc-hybrid`) and strictly enforce $P(\text{HOB}>50\%) \le P(\text{HOB}>20\%)$ and `hob_50_binary <= hob_20_binary`.
- When `continuous_hia_supported` / `continuous_hob_supported` is `False`, `hia_continuous_pct` and `hob_continuous_pct` are returned as `null` (`Unavailable (binary labels only)`) instead of unvalidated point guesses.
- 3D structures displayed in the browser use MMFF94/UFF-optimized ETKDGv3 conformers, whereas model inference uses the checkpoint's unoptimized ETKDGv3 ensemble (`num_conformers=1`).

---

## 6. Running the Application & Tests

### Start Locally
```bash
# Terminal 1 — Backend
cd backend
../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
cd frontend
npm run dev
```
Open `http://localhost:3000` (API docs at `http://localhost:8000/docs`).

### Docker Deployment
- **Lightweight CPU-only SQLite container:**
  ```bash
  docker compose -f docker-compose.lite.yml up --build
  ```
- **Full production stack (PostgreSQL + pgvector, Redis, Celery, Neo4j, MLflow):**
  ```bash
  docker compose up --build
  ```

### Verification Commands
```bash
# Backend lint & tests
cd backend
../.venv/bin/ruff check app tests scripts
../.venv/bin/pytest -v

# Frontend checks
cd ../frontend
npx tsc --noEmit
npm run lint
npm run build
```

### Reproducible Training, Ablations & Validation Execution
```bash
cd backend
# 1. Regenerate processed dataset + zero-leakage manifests (`backend/data/processed/tdc_adme_v3/`),
#    then run full v3 neural training, HPO, 3-seed evaluation, 9 ablations, and cross-model comparison:
../.venv/bin/python -u scripts/train_and_validate_v3.py --mode full

# 2. Build BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid + OOF-calibrated uncertainty report:
../.venv/bin/python -u scripts/build_hybrid_v3.py

# 3. Reproducible standalone TDC experiment (non-destructive output directory):
../.venv/bin/python -u scripts/experiment_tdc.py --output-dir artifacts/models/tdc_repro
```
Running `--mode full` regenerates `cleaned_tdc_multitask.jsonl` and `split_manifest_seed{42,101,2025}.json` locally under `backend/data/processed/tdc_adme_v3/` from `backend/data/datasets/*.tab` and `CURATED_REFERENCE_ADME_DATA`, and outputs `v3_validation_report.json`, `hybrid_validation_report.json`, and `biofusion_hybrid_v3.pt` without overwriting `artifacts/models/tdc_multitask/biofusion_moe.pt`. Note: inference requires only the checkpoints in `artifacts/models/tdc_hob_v3/` and never requires regenerating `backend/data/processed/`.

---

## 7. Troubleshooting

- **`PyTDC is not installed`:** Local `.tab` datasets in `backend/data/datasets/` are used automatically; `PyTDC` is only needed if downloading new TDC datasets.
- **WebGL unavailable in browser:** The 3D structure inspector automatically displays a fallback message while preserving calculated descriptors and `.sdf` export.
- **Accelerator OOM / missing CUDA:** Set `DEVICE=cpu` or leave `DEVICE=auto`; inference automatically halves batch sizes and falls back to CPU on OOM.

---

## 8. Changelog (2026-12-03 / 2026-12-04 Improvements)

- **BioFusion-MoE v3 & Hybrid `3.1.0-tdc-hybrid` (`train_and_validate_v3.py`, `build_hybrid_v3.py`):** Added bounded RDKit ETKDGv3 conformer timeouts (`maxIterations=20`), ~5.5x faster vectorized `Conformer3DEncoder`, dynamic `SequenceEncoder` batch padding, `v3_rich` FCFP4-1024 pharmacophoric descriptors, normalized class-weighted ordinal & ROC-AUC early stopping, OOF-gated Platt/Isotonic/Temperature calibration, 9 systematic architecture ablations, multi-seed evaluation (`42, 101, 2025`), and reversible production registration of `BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid` (`HOB20 AUC=0.6926–0.7209`, `HIA AUC=0.9723–0.9914`) with conformal 90% classification uncertainty sets.
- **Continuous Label Validity & Null-Safety:** Enforced minimum continuous label support (`>=25 train, >=15 val, >=15 test`) so models trained on TDC binary datasets return explicit `null` (`"Unavailable (binary labels only)"`) for `hia_continuous_pct` / `hob_continuous_pct` across backend APIs, explainability, generative optimization, and existing frontend text nodes without altering UI/UX design.
- **Model Management & Guest Provisioning:** Added `app/ml/pretrained.py` with cached checkpoint validation, portable relative path storage, idempotent `register_tdc_model.py`, automatic production registration on new guest/project creation, and frontend `activeModelId` preference for `production` over `experimental`/`archived` entries.
- **Uncertainty, Calibration & Thresholds:** Added heteroscedastic Gaussian NLL loss (`app/ml/losses.py`), masked best-checkpoint `val_residuals_hob` & `val_cal_scores_hia`, OOF-CV calibration selection (`app/uncertainty/calibration.py`), honest `"unavailable"` reporting for uncalibrated/unmasked intervals (`app/uncertainty/conformal.py`), aligned ordinal binary evaluation, and threshold-synchronized frontend interpretations.
- **Preprocessing & Leakage Fixes:** Unified `standardize_smiles` across training, `merge_multitask_frames` (InChIKey merging), `scaffold_split` (InChIKey pre-grouping resolving tautomer/scaffold overlaps), and inference; fixed SHAP `keep_mask_` raw-value misalignment and returned per-sample `modality_weights`.
- **Hardware & Packaging:** Added centralized `app/core/device.py` (`auto|cpu|cuda|mps`, bounded CPU threads, adaptive batching, OOM backoff + CPU fallback), fixed `backend/pyproject.toml` `readme` + setuptools package discovery, updated `Dockerfile`/`docker-compose.yml` + added `docker-compose.lite.yml`, added setup scripts, and eliminated RDKit `GetValence` deprecation warnings.
