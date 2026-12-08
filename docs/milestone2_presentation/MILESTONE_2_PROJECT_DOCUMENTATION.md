# PharmaIntelligence / OralAbsPredict — Milestone-2 Research Project Documentation

**Project Title:** PharmaIntelligence / OralAbsPredict (`BioFusion-MoE Hybrid v3.1`)  
**Repository Branch:** `feature/pharmaintelligence-improvements` (verified at local commit `f7f73f4`)  
**Scope:** Computational ADME & Oral Bioavailability Research Platform (Strictly for research screening; not clinical diagnosis or prescribing)

---

## 1. Architecture & Workflow Diagrams (16:9 Presentation Exports)

All three diagrams are exported at **4K UHD 16:9 (`3840 × 2160` px PNG)** and **scalable vector SVG** under `docs/milestone2_presentation/`:

1. **Final System Architecture:** [`01_final_system_architecture.png`](01_final_system_architecture.png) / [`01_final_system_architecture.svg`](01_final_system_architecture.svg)
2. **Detailed BioFusion-MoE Hybrid v3.1 Model Architecture:** [`02_biofusion_hybrid_v3_1_architecture.png`](02_biofusion_hybrid_v3_1_architecture.png) / [`02_biofusion_hybrid_v3_1_architecture.svg`](02_biofusion_hybrid_v3_1_architecture.svg)
3. **Training, Ablation & Validation Workflow:** [`03_training_validation_workflow.png`](03_training_validation_workflow.png) / [`03_training_validation_workflow.svg`](03_training_validation_workflow.svg)

---

## 2. Architecture-to-Implementation Mapping Table

Every component shown in the diagrams maps directly to actual implemented modules in the repository:

| Architecture Component | Source File(s) | Framework / Libraries | Implemented Functionality |
| :--- | :--- | :--- | :--- |
| **Landing & Architecture Atlas** | `frontend/src/app/page.tsx`, `frontend/src/components/exhibit/*` | Next.js 16, React 19, Three.js, `@react-three/fiber`, `@react-three/drei`, GSAP | Interactive dark-theme project overview and conceptual 3D molecular transport visualization navigating to Research Studio. |
| **Research Studio Shell & Navigation** | `frontend/src/app/(studio)/*`, `frontend/src/components/studio/studio-shell.tsx`, `primitives.tsx`, `motion/reveal.tsx` | Next.js App Router, Tailwind CSS v4, Lucide Icons, Framer Motion | Responsive dark research UI across 9 studio routes (`/analysis`, `/predictions`, `/assistant`, `/optimization`, `/agents`, `/knowledge-graph`, `/history`, `/advanced`, `/settings`) with finite-number-safe `<Bar>` and `<CountUp>`. |
| **3D Structure & Conformer Viewer** | `frontend/src/components/studio/structure-pane.tsx`, `conformer-canvas.tsx` | `3dmol` (WebGL), React Query | Interactive 3D conformer selector (`MMFF94/UFF` optimized geometry), atom/bond inspection, `.sdf` download, and 3D `HIA attribution` color mapping. |
| **Null-Safe Frontend Formatting & Contracts** | `frontend/src/lib/format.ts`, `api.ts`, `auth-context.tsx`, `nullable-contract.ts`, `frontend/tests/null-safety.test.mjs` | TypeScript 5, TanStack Query, Node Test Runner | Typed API client (`PredictionOutputs`, `UncertaintyData`, `ExplanationResponse`), honest `"Unavailable"` rendering for null continuous/aleatoric/HOB epistemic fields, and automatic guest workspace provisioning preferring `production` models. |
| **FastAPI App, CORS & Diagnostics** | `backend/app/main.py`, `core/config.py`, `core/exceptions.py`, `core/logging.py`, `core/security.py` | FastAPI, Pydantic Settings, PyJWT, Passlib/bcrypt | Modular monolith with lifespan DB init, `X-Correlation-ID` tracing, JWT + API key auth, RBAC (`require_permission`), `/health` and `/ready` readiness telemetry. |
| **Hardware & Execution Device Manager** | `backend/app/core/device.py` | PyTorch, `psutil` (optional) | Resolves `auto\|cpu\|cuda\|mps`, caps CPU threads (4 on multi-core hosts), computes RAM/VRAM-aware adaptive batch sizes, and performs OOM batch halving + CPU fallback. |
| **REST API Routers (`/api/v1`)** | `backend/app/api/v1/{router.py, auth.py, projects.py, molecules.py, datasets.py, training.py, predictions.py, explainability.py, knowledge_graph.py, generative.py, agents.py, active_learning.py, jobs.py}` | FastAPI, SQLAlchemy 2.0 | 12 domain routers exposing prediction, batch screening, SDF/CSV ingest, training/ablation/HPO jobs, reversible model stage updates, IG/SHAP explainability, KG queries, NSGA-II optimization, SSE agent streams, and active learning. |
| **Molecular Validation & Standardization** | `backend/app/molecular/{parsers.py, standardization.py, service.py}` | RDKit (`rdMolStandardize`, `MurckoScaffold`) | Parses SMILES/MOL/SDF/CSV; strips salts (`FragmentChooser`) while preserving stereochemistry; generates canonical SMILES, InChI, InChIKey, Bemis-Murcko scaffolds, and transformation audit logs. |
| **3D Conformers & Graph Builder** | `backend/app/molecular/{conformers.py, graph_builder.py}` | RDKit (`ETKDGv3`, `MMFF94`/`UFF`), PyTorch Geometric | Bounded `ETKDGv3` (`maxIterations=20`, `useRandomCoords` for heavy atoms `> 75`); unoptimized conformers for inference vs MMFF/UFF-optimized for 3D UI; builds PyG graphs (`15D` atom, `6D` bond, `8D` random-walk PE). |
| **Descriptors & `v3_rich` Features** | `backend/app/molecular/descriptors.py` | RDKit (`rdFingerprintGenerator`, `MACCSkeys`, `SA_Score`), Mordred | Extracts 26 core physicochemical descriptors + ECFP4 (`512`) + MACCS (`167`) = `705D` (`v1`), plus `FCFP4` count fingerprints (`1,024`) = `1,729D` (`v3_rich`), with optional 2D Mordred descriptors. |
| **Dataset Loaders & Zero-Leakage Splits** | `backend/app/datasets/{loaders.py, tdc_loader.py, splitting.py}` | Pandas, RDKit (`MurckoScaffold`) | Reads local TDC `.tab` files (`backend/data/datasets/*.tab`) + `CURATED_REFERENCE_ADME_DATA` (32 compounds); merges & deduplicates by InChIKey (`4,798` unique); executes InChIKey-grouped `scaffold_split` verified by `verify_no_leakage(..., check_scaffolds=True)`. |
| **Sequence, Graph, 3D & Tabular Encoders** | `backend/app/ml/models/{sequence_encoder.py, graph_encoder.py, conformer_encoder.py, tabular_encoder.py}` | PyTorch, PyTorch Geometric (`GINEConv`, `TransformerConv`, `GATv2Conv`) | `LightweightSmilesTransformer` (2L/4H, optional ChemBERTa+LoRA); `GraphEncoder` (3× GPS hybrid local+global + attention/mean pool); vectorized `Conformer3DEncoder` (`GaussianRBF(32)` + local angles); `TabularPreprocessor` (train-only impute/mask/scale `1,729->1,709`) + ResMLP. |
| **Multimodal Fusion, BioMoE & PK Layer** | `backend/app/ml/models/{biofusion_moe.py, fusion.py, biomoe.py, pk_layer.py, multitask_heads.py}` | PyTorch | `BioFusionMoE` (`1,453,525` params, `d_model=96`): Cross-Attention + Self-Attention + GLU fusion emitting per-molecule weights -> 6 routed biological experts (`BioMoELayer`) -> `MechanisticPKLayer` enforcing $F = F_a F_g F_h$ -> ordinal `UnifiedMultiTaskHeads` ($P(\text{HOB}>50\%) \le P(\text{HOB}>20\%)$). |
| **Losses, Trainer & Classical Baselines** | `backend/app/ml/{losses.py, trainer.py, baselines.py}` | PyTorch, CatBoost, LightGBM, Scikit-Learn, `imbalanced-learn` | Normalized class-weighted ordinal & masked multitask losses, ROC-AUC early stopping, chunked CPU evaluation, 9 ablation modes, and fair baselines (`CatBoost`, `LightGBM`, `RandomForest`, `BalancedRF`, `LogReg`). |
| **Inference Engine & Model Registry** | `backend/app/ml/{inference.py, pretrained.py}` | PyTorch, `joblib`, CatBoost, `imbalanced-learn` | Cached checkpoint loader + `hybrid_heads_seed42.joblib` probability blending, MC Dropout (`mc_samples=8`), null-safe continuous/aleatoric guards, monotonic `HOB50 <= HOB20`, and auto-registration of `BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid` with `2.0.0-tdc` fallback. |
| **Calibration, Conformal & Domain Engine** | `backend/app/uncertainty/{calibration.py, conformal.py, domain.py}` | NumPy, SciPy, Scikit-Learn (`IsotonicRegression`, `LogisticRegression`), RDKit | 5-fold OOF-CV calibration selector (`none`, `temperature`, `platt`, `isotonic`), split conformal 90% classification sets & regression guardrails, and Applicability Domain check (`max_tanimoto`, Murcko novelty, OOD embedding z-score). |
| **Explainability Studio** | `backend/app/explainability/{gradient_attr.py, shap_explainer.py, atom_mapping.py, counterfactuals.py}` | PyTorch, `shap` (`KernelExplainer`), RDKit (`BRICS`, `MolDraw2DSVG`) | 16-step Integrated Gradients atom scores, continuous edge masks, surviving-feature-aligned KernelSHAP (`MolLogP`, `ESOL_LogS_Approx`, `Chi1v`, etc.), BRICS fragment scores (`substructure_smiles`, `mean_importance`), highlighted SVG, and reaction counterfactuals. |
| **Multi-Objective Molecular Optimizer** | `backend/app/generative/{optimizer.py, filters.py}` | `selfies`, RDKit | SELFIES + medicinal-chemistry SMARTS mutations ranked via NSGA-II non-dominated sorting with uncertainty penalty, PAINS/Brenk alerts, SA score, Tanimoto similarity, and AD filtering. |
| **Biomedical Knowledge Graph** | `backend/app/knowledge_graph/{service.py, seed_kg.py}` | `networkx`, optional `neo4j` driver | Embedded MultiDiGraph (or external Neo4j) separating curated `EVIDENCE` paths from inferred `HYPOTHESIS` paths with test-set `exclude_inchikeys` leakage guards. |
| **9-Agent Autonomous Workflow** | `backend/app/agents/{graph.py, state.py, tools.py, report.py}` | `langgraph`, `langchain-core` | 9-node stateful graph (`MolecularIntelligence -> Research -> Prediction -> BioReasoning -> Critic -> Design -> ExperimentPlan -> ActiveLearning -> Report`) streaming live SSE updates and compiling cited Markdown reports. |
| **Active Learning & Workers** | `backend/app/active_learning/pipeline.py`, `backend/app/workers/tasks.py` | RDKit, SQLAlchemy, optional Celery/Redis | Epistemic uncertainty + MaxMin diversity acquisition ranking, experimental measurement ingestion, champion/challenger comparison, and async training tasks. |
| **ORM Persistence & Reproduction** | `backend/app/db/{models.py, session.py, base.py}`, `backend/scripts/{train_and_validate_v3.py, build_hybrid_v3.py, register_tdc_model.py}` | SQLAlchemy 2.0, Alembic, SQLite / PostgreSQL + pgvector | 18 SQLAlchemy tables enforcing `PRAGMA foreign_keys=ON`; reproducible CPU scripts outputting `biofusion_hybrid_v3.pt`, `v3_validation_report.json`, and `hybrid_validation_report.json`. |

---

## 3. Technology Stack

- **Frontend:** Next.js `16.4.6` (React `19.3.0`, App Router), TypeScript `5`, Tailwind CSS `4`, TanStack React Query `5`, `3dmol` `3.0.0`, Three.js (`@react-three/fiber` / `drei`), Framer Motion, GSAP, Sonner, Lucide Icons.
- **Backend & API:** Python `3.11.9`, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy `2.0`, Alembic, PyJWT, Passlib/bcrypt, optional Celery + Redis.
- **Machine Learning & Cheminformatics:** PyTorch (`2.15.0+cpu` verified), PyTorch Geometric, RDKit (`>=2024.3.5`), Mordred (`mordredcommunity`), CatBoost (`1.2.10`), LightGBM (`4.7.0`), Scikit-Learn (`1.9.1`), `imbalanced-learn` (`0.14.2`), Optuna (`5.1.0`), SHAP, SELFIES, HuggingFace `transformers` + `peft` (optional online ChemBERTa+LoRA).
- **Knowledge & Orchestration:** LangGraph + LangChain Core, NetworkX (default embedded graph) + optional Neo4j driver, MLflow tracking (optional).
- **Database & Packaging:** SQLite (`backend/data/pharmaintelligence.db`) default zero-infra storage + optional PostgreSQL (`pgvector`), Docker (`docker-compose.yml` and `docker-compose.lite.yml`), Windows/Unix setup scripts (`scripts/setup_windows.ps1`, `scripts/setup_unix.sh`).

---

## 4. Complete System Workflow

1. **Workspace Initialization:** A researcher opens Next.js (`http://localhost:3000`). On first visit, `AuthProvider` (`auth-context.tsx`) registers an isolated guest account via `POST /api/v1/auth/register`. The backend automatically invokes `ensure_pretrained_production_model()`, registering **`BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid`** (`stage="production"`) alongside legacy `BioFusion-MoE 2.0.0-tdc` (`stage="archived"`).
2. **Molecular Input & Dual-Path Preprocessing:** Users submit SMILES (or SDF/CSV). `POST /api/v1/molecules/parse` calls `standardize_molecule()` to strip salts, preserve stereochemistry, compute RDKit physicochemical descriptors + `InChIKey` + Bemis-Murcko scaffold, and generate `MMFF94/UFF`-optimized 3D conformers solely for browser rendering (`StructurePane`).
3. **Multimodal + Hybrid Ensemble Inference:** `POST /api/v1/predictions/predict` executes `predict_with_biofusion()` on unoptimized inference conformers (`num_conformers=1` for v3) and `v3_rich` (`1,729D` raw -> `1,709` kept) tabular features:
   - Runs `MC Dropout` (`T=8` stochastic passes) through the 4 encoders, `AdaptiveCrossAttentionFusion`, `BioMoELayer`, `MechanisticPKLayer`, and `UnifiedMultiTaskHeads` to obtain neural probabilities, `Fa/Fg/Fh/F`, per-sample modality weights, expert utilizations, and epistemic stds.
   - Runs `hybrid_heads_seed42.joblib` (`CatBoost` + `BalancedRF`) on `1,729D` raw features, blends endpoint probabilities (`0.50 BF + 0.50 CB` for HIA; `0.34 BF + 0.50 CB + 0.16 BRF` for HOB20), applies stored OOF Platt calibrators, clamps `hob_50_prob <= hob_20_prob`, and applies checkpoint thresholds (`0.4379` HIA, `0.8737` HOB20, `0.5000` HOB50).
4. **Uncertainty, Conformal & Domain Guards:** `assess_applicability_domain()` computes `max_tanimoto`, training Murcko scaffold membership, and embedding OOD z-score. `conformal_classification_set()` emits 90% prediction sets (`{0}`, `{1}`, or `{0, 1}` ambiguous). Unsupported continuous percentages (`hia_continuous_pct`, `hob_continuous_pct`), `epistemic_hob_std`, untrained aleatoric stds, and split-conformal HOB regression intervals are returned strictly as `null` / `available: false` with explicit entries in `warnings_json`.
5. **Post-Prediction Scientific Workflows:** Results persist in SQLite and feed directly into `/explainability/explain` (IG, GNN edge masks, SHAP, BRICS fragments, counterfactuals), `/generative/optimize` (NSGA-II Pareto design), `/knowledge-graph/query` (leakage-guarded evidence lookup), `/agents/runs` (9-agent LangGraph SSE synthesis), and `/active-learning/propose`.

---

## 5. Major Implemented Modules

- **BioFusion-MoE v3 Multimodal Neural Engine (`backend/app/ml/models/`):** 4 specialized encoders (`d_model=96`) fused via query-conditioned cross-attention and GLU gating, routed across 6 biological experts, constrained by mechanistic oral bioavailability equations ($F = F_a F_g F_h$), and coupled to monotonic ordinal classification heads (`P(HOB > 50%) <= P(HOB > 20%)`).
- **Hybrid v3.1 Calibration & Safeguard Layer (`inference.py`, `calibration.py`, `conformal.py`, `domain.py`):** Validation-weighted blending with `CatBoost` + `BalancedRandomForest`, 5-fold OOF calibrator gating, split conformal prediction sets, applicability domain monitoring, and strict non-fabrication guarantees (`null` instead of unvalidated continuous regression).
- **Multimodal Explainability Studio (`backend/app/explainability/`):** 16-step Integrated Gradients on atom features, GNN edge-mask gradients, `KernelSHAP` over surviving physicochemical descriptors (`keep_mask_`-aligned), BRICS fragment decomposition, and SMARTS-reaction counterfactuals.
- **Autonomous LangGraph Research Suite (`agents/`, `knowledge_graph/`, `generative/`, `active_learning/`):** 9-agent pipeline streaming real-time reasoning events via SSE, evidence-vs-hypothesis Biomedical KG with held-out InChIKey filtering, SELFIES/MedChem NSGA-II candidate optimization, and MaxMin + epistemic active learning.
- **Research Studio Frontend (`frontend/src/`):** 9-page Next.js application featuring interactive 3Dmol WebGL conformers, null-safe numerical formatting (`lib/format.ts`), domain/threshold/warning transparency badges, and automated guest provisioning.

---

## 6. Key Improvements Over the Original Project (`v2.0.0-tdc` Baseline)

1. **Zero Data Leakage & Audited Dataset Integrity:** Unified `standardize_smiles()` across training, merging, splitting, and inference; merged by `InChIKey` before scaffold grouping (`4,798` unique compounds across 5 TDC `.tab` datasets + 32 curated drugs), resolving tautomer/salt overlaps so `verify_no_leakage(..., check_scaffolds=True) == True`.
2. **Resolved Hang & 5.5x Compute Speedup:** Added bounded `ETKDGv3` (`maxIterations=20`, `useRandomCoords` fallback for large molecules `> 75` heavy atoms), vectorized `Conformer3DEncoder.forward()` across padded conformers (`0.1331 s` batch-128, ~`5.5x` faster), added dynamic SMILES batch padding, and chunked CPU validation to avoid `3.5 GB` temporary tensor allocations.
3. **Eliminated Undertrained Model Selection & Premature Stopping:** Replaced `0.5`-cutoff early stopping (which halted `v2.0.0-tdc` at epoch `6`) with threshold-free `ROC-AUC` selection, added normalized class-weighted ordinal losses + `v3_rich` (`1,729D`) descriptors, and prioritized validated `production` models in guest provisioning and frontend workspace initialization.
4. **Substantially Stronger Held-Out Generalization:** Upgraded `HOB > 20%` test ROC-AUC from `0.5929` historical (`0.6194–0.6503` on unseen subset for `v2.0.0-tdc`) to **`0.6926`** (`seed=42`) / **`0.7209`** (`seed=2025`) with **`BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid`**, while sustaining **`0.9723–0.9914`** HIA ROC-AUC.
5. **Calibrated Probabilities & Honest Uncertainty:** Integrated 5-fold OOF-gated Platt/Isotonic/Temperature calibration, 90% split conformal classification sets, explicit `null` guards when continuous labels lack support (`n_val < 15`) or aleatoric heads are untrained, and removed hardcoded frontend threshold mismatches.
6. **Fixed Explainability & Frontend Runtime Crashes:** Fixed SHAP `keep_mask_` misalignment, propagated checkpoint `feature_set` (`v3_rich` `1,729D`) into Integrated Gradients & SHAP, returned per-molecule modality attention weights instead of batch means, fixed `epistemic_hob_std.toFixed()` `null` crashes (`analysis-workspace.tsx:642`), and fixed `substructure_smiles` / `mean_importance` key mapping in `advanced-page.tsx`.
7. **Portability, Hardware Management & Clean Packaging:** Added centralized `device.py` (`auto|cpu|cuda|mps`), `docker-compose.lite.yml`, Windows/Unix setup scripts, portable relative checkpoint paths, and complete pre-commit cleanup/verification.

---

## 7. Verified Performance Metrics & Benchmarks

All metrics below are directly measured on held-out **zero-leakage Murcko scaffold test splits** (strict tuned-threshold protocol, `BioFusion-MoE v2.0.0-tdc` evaluated only on unseen test molecules outside `v2` train):

### Cross-Model Test Comparison (`Seed 42` & `Seed 2025`)

| Model | Seed 42 HIA AUC / BalAcc | Seed 42 HOB20 AUC / BalAcc | Seed 2025 HIA AUC / BalAcc | Seed 2025 HOB20 AUC / BalAcc |
| :--- | :---: | :---: | :---: | :---: |
| **`BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid`** | `0.9723` / `0.8899` | `0.6926` / `0.6479` | `0.9914` / **`0.9932`** | `0.7209` / `0.6725` |
| `BioFusion-MoE 3.0.0-tdc-hob` (Neural) | `0.9539` / `0.9032` | `0.6701` / `0.6732` | `0.9730` / `0.8928` | `0.6637` / `0.5852` |
| `BioFusion-MoE v2.0.0-tdc` (Unseen subset) | `0.9318` / `0.8771` | `0.6503` / `0.5586` | `0.9743` / `0.8750` | `0.6194` / `0.5972` |
| `CatBoost` (`v3_rich`) | `0.9764` / `0.9047` | `0.6038` / `0.5799` | `0.9937` / `0.9324` | `0.7198` / `0.5813` |
| `LightGBM` | `0.9785` / `0.8504` | `0.6062` / `0.5338` | `0.9865` / `0.9527` | `0.6538` / `0.5967` |
| `Balanced Random Forest` | `0.9457` / `0.8489` | `0.6533` / `0.5837` | `0.9505` / `0.8784` | **`0.7225`** / **`0.6956`** |
| `Random Forest` | `0.9703` / `0.9211` | `0.6605` / `0.6011` | `0.9811` / `0.8851` | `0.7016` / `0.5813` |
| `Logistic Regression` | `0.9150` / `0.8356` | `0.6933` / `0.6472` | `0.9928` / `0.9527` | `0.6088` / `0.5857` |

### Additional Verified Metrics
- **3-Seed Neural Stability (`BioFusion-MoE 3.0.0-tdc-hob`, seeds `42, 101, 2025`):** HIA `ROC-AUC = 0.9692 ± 0.0112`, `PR-AUC = 0.9925 ± 0.0033`, `BalAcc = 0.9126 ± 0.0211`, `ECE = 0.0643`; HOB20 `ROC-AUC = 0.6461 ± 0.0295`, `PR-AUC = 0.8362 ± 0.0365`, `BalAcc = 0.6151 ± 0.0411`, `ECE = 0.1126`.
- **Architecture Ablation Takeaways (`seed=42`):** `full_biofusion_v3` achieved the top HOB20 `BalAcc = 0.6732` (`MCC = 0.3218`); removing `BioMoE` (`no_biomoe`) dropped HOB20 `BalAcc` to `0.5628` (`MCC = 0.1145`); removing `MechanisticPKLayer` (`no_pk_layer`) dropped HIA `BalAcc` from `0.9032` to `0.8176`.
- **Hybrid v3.1 Calibration & 90% Conformal Coverage:** `seed=42` HIA Platt `ECE=0.0559, Brier=0.0596`, conformal coverage `92.2%`; HOB20 Platt `ECE=0.1548, Brier=0.1964`, conformal coverage `80.0%` (`ambiguity=12.9%`); `seed=2025` HIA Isotonic `ECE=0.0565`, conformal coverage `98.9%`; HOB20 uncalibrated `ECE=0.1252`, conformal coverage `94.9%`.
- **CPU Runtime Latency & Memory:** `BioFusion-MoE-Hybrid 3.1.0-tdc-hybrid` 9-molecule batch inference (`MC=8`) on Windows CPU: `414.2 ms` cold, `311.8 ms` warm, `780.6 MB` process RSS (`707.15 MB` peak RSS during training).
- **Software Quality Verification:** Backend `ruff check app tests scripts` (`All checks passed!`), `pytest -v` (`37 passed`), isolated `git archive HEAD` checkout (`7` regression tests passed + live CPU inference), frontend `node --test tests/null-safety.test.mjs` (`2/2` passed), `npx tsc --noEmit` (`0`), `npm run lint` (`0`), `next build --webpack` (`0` across 12 routes), and full live Chrome browser walkthrough (`0` console errors, `0` uncaught exceptions, `0` HTTP `>= 400` failures).

---

## 8. Challenges Faced & Engineering Solutions

1. **Challenge: `v2.0.0-tdc` Undertrained Guest Provisioning & Overestimated Early Benchmark Comparisons**
   - *Cause:* Guest workspaces previously fell back to a 6-epoch experimental checkpoint, and random splitting allowed salt/tautomer leakage across train/test.
   - *Solution:* Built `app/ml/pretrained.py` for automatic, idempotent registration of validated `production` models using portable relative paths, and implemented `InChIKey`-first merging + Murcko scaffold pre-grouping verified with `verify_no_leakage(..., check_scaffolds=True)`.
2. **Challenge: Slow RDKit 3D Conformer Embedding & CPU RAM Spikes**
   - *Cause:* Large/macrocyclic TDC compounds (`>75` heavy atoms) stalled `ETKDGv3` for 25–120s, and unchunked forward/eval allocations spiked RAM (`~3.5 GB`).
   - *Solution:* Bounded `ETKDGv3` (`maxIterations=20`, `useRandomCoords=True` for `>75` atoms), vectorized `Conformer3DEncoder.forward()` (~5.5x faster), added dynamic SMILES batch padding, and chunked validation scoring.
3. **Challenge: Extreme Continuous-Label Scarcity (`32` rows across `4,798` compounds)**
   - *Cause:* Only curated FDA reference drugs supplied continuous HIA/HOB percentages and `F >= 50%` labels (`1 val / 1 test` on `seed=42`), making regression point guesses & conformal CI statistically invalid.
   - *Solution:* Enforced minimum sample gates (`n_train >= 25, n_val >= 15, n_test >= 15`), returned explicit `null` + `"Unavailable (binary labels only)"` warnings across backend and UI, and replaced synthetic continuous metrics with calibrated binary/conformal outputs.
4. **Challenge: Explainability Feature-Set & Key-Name Mismatches**
   - *Cause:* `gradient_attr.py` and `shap_explainer.py` extracted legacy `705D` (`v1`) features against `v3_rich` (`1,729D`) checkpoints (`ValueError: shapes (1,705) (1729,)`), and `advanced-page.tsx` looked for `row.smiles`/`row.attribution` instead of `substructure_smiles`/`mean_importance`.
   - *Solution:* Propagated `checkpoint.feature_set` to IG/SHAP extractors, aligned SHAP indices via `keep_mask_`, normalized target names (`"hob_20"` -> `"hob_20_prob"`), and aligned substructure rendering.
5. **Challenge: Live Frontend Crash on Nullable Hybrid Uncertainty**
   - *Cause:* `analysis-workspace.tsx:642` called `uncertainty.epistemic_hob_std.toFixed(2)` when `epistemic_hob_std` was `null`.
   - *Solution:* Created shared finite-number guards (`frontend/src/lib/format.ts`), aligned TypeScript interfaces, audited all studio pages and `<Bar>`/`<CountUp>` primitives, and verified via Node unit tests and live Chrome walkthrough.
6. **Challenge: Upstream Dataset Redistribution Ambiguity**
   - *Cause:* While TDC distributes `.tab` files under `CC BY 4.0`, original ACS supplemental tables (`HIA_Hou`, `Bioavailability_Ma`, `Caco2_Wang`, `Pgp_Broccatelli`) and compiled curated reference drugs lack independent publisher clearance.
   - *Solution:* Excluded `backend/data/processed/` from Git via `.gitignore`, documented deterministic regeneration via `--mode full`, and verified via `git archive HEAD` that runtime inference never reads `data/processed/`.

---

## 9. Scientific Limitations & Future Scope

### Remaining Limitations
- **Biological Ceiling on Binary Oral Bioavailability (`~0.69–0.72` HOB20 ROC-AUC):** `Bioavailability_Ma` (`F >= 20%`) conflates passive absorption, formulation dissolution, gut-wall CYP3A4 metabolism, and hepatic first-pass clearance without experimental `CLint` labels in TDC, leading to strong scaffold-split sensitivity (`0.6926` vs `0.7209`).
- **Continuous & High-Threshold (`HOB > 50%`) Validation Gap:** Regression percentages and `F >= 50%` test metrics remain unvalidated until a larger curated continuous human oral bioavailability cohort is acquired (`>= 15` held-out validation and test scaffolds).
- **Training-Set Overlap on Familiar Reference Drugs:** Of 9 qualitative demo compounds, 6 (`Aspirin`, `Caffeine`, `Paracetamol`, `Ibuprofen`, `Propranolol`, `Atenolol`) appear in `seed=42` training, whereas `Mannitol` (`val`), `Acyclovir` (`val`), `Metformin` (`test`), and unseen TDC test compounds (`Anastrozole`, `Glipizide`, `Letrozole`) are outside training.
- **Target Platforms Untested Locally:** Runtime verification was performed strictly on Windows `10/11` CPU-only; Linux, macOS, Apple Silicon MPS, NVIDIA CUDA, AMD ROCm, and full Docker Compose builds remain untested here.

### Future Scope
- **Curated Experimental ADME Expansion:** Incorporate larger quantitative human clearance (`CLint`), CYP3A4/2D6 substrate, and verified human `%F` datasets from ChEMBL / FDA NDA reviews with row-level DOIs.
- **Pretrained Chemical Foundation Finetuning:** Benchmark LoRA-tuned `ChemBERTa` / `MoLFormer` representations (`use_pretrained_hf=True`) on GPU clusters alongside multi-conformer SE(3)/E(3) equivariant message passing.
- **Cross-Platform CI & Container Validation:** Add automated GitHub Actions verification across Linux/macOS CPU and CUDA Docker runners.

---

## 10. Live Milestone-2 Demonstration Sequence

1. **System Overview (`/`):** Open `http://localhost:3000`, briefly highlight the Three.js architectural exhibit, and click **Launch Research Studio** into `/analysis`.
2. **In-Domain Reference Prediction (`Aspirin`, `/analysis`):**
   - Point out the auto-provisioned production badge (`BioFusion-MoE-Hybrid v3.1.0-tdc-hybrid · CPU`).
   - Run **Aspirin** (`CC(=O)Oc1ccccc1C(=O)O`), showcasing `98.2%` HIA (`Likely absorbed`), `92.4%` HOB>20% (`Pass`), `91.0%` HOB>50% (`Pass`), honest `Continuous % unavailable (binary labels only)` / `Epistemic HOB σ Unavailable` readouts, and `In domain (1.000)`.
   - Interact with the **3D Structure Inspector**: switch conformers (`Conformer 1/2` -> `2/2`), click an atom, and toggle **HIA attribution**.
   - Tour the result tabs (`Molecular Properties`, `Pharmacokinetics: Fa=0.801, Fg=0.434, Fh=0.464, F=0.161`, `Uncertainty`, and `Expert Contributions`).
3. **Out-of-Domain Safety Demonstration (`Metformin`, `/analysis`):** Click the **Metformin** chip and run analysis to show the automatic `Low model familiarity` amber warning banner (`nearest similarity 0.24`), lowered `24.8%` HIA signal, and `Out of domain` flagging.
4. **Archive & Explainability (`Predictions` -> `/advanced`):** Open `/predictions` to filter by `Out of domain`, then navigate to `/advanced`: show `Models` registry, switch to `Explainability`, click **Explain** on Aspirin to walk through Atom IG attributions, KernelSHAP bars (`ESOL_LogS_Approx`, `NumAliphaticRings`), BRICS fragment scores (`c1ccccc1 0.459`, `O=CO 0.265`), and counterfactual edits.
5. **Candidate Design, Knowledge Graph & Agent Synthesis (`/optimization`, `/knowledge-graph`, `/assistant`, `/agents`):** Show NSGA-II Pareto optimization (`Candidate comparison` + side-by-side 3D conformers), query Aspirin in the leakage-guarded `embedded_networkx` Knowledge Graph (`4` evidence paths), and review a completed 9-agent LangGraph trace & Markdown report on `/assistant` / `/agents`.
6. **Settings & Health Telemetry (`/settings`):** Click **Recheck connection** under `Access & connection` to confirm live `/health` and `/ready` (`sqlite`, `embedded fallback`, `cpu`) status.
