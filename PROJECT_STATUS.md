# Project Status & Handover Report — PharmaIntelligence Backend

**Date:** 2026-11-29
**Role Completed:** Lead Software Architect & Senior Backend Engineer
**Next Agent:** Claude Opus 4.6 (Frontend Development & UI/UX — Next.js Research Studio)

---

## 1. Implementation Status Summary

All backend modules, database models, authentication & project isolation, BioFusion-MoE ML pipeline, OralAbsPredict baselines, uncertainty & explainability engines, biomedical knowledge graph, generative Pareto optimizer, LangGraph 9-agent orchestration, active learning pipeline, Celery worker setup, Docker Compose infrastructure, and unit/E2E tests are **implemented and verified**.

The frontend (`Next.js / React / TypeScript / Tailwind / shadcn/ui`) has **not** been implemented per handover instructions; full specifications are provided in `FRONTEND_REQUIREMENTS.md` and `API_CONTRACT.md`.

### Handover Documents Created
- `ARCHITECTURE.md` — End-to-end backend & BioFusion-MoE neural architecture
- `API_CONTRACT.md` — Complete `/api/v1/*` REST & SSE API contracts
- `DATABASE_SCHEMA.md` — PostgreSQL + pgvector & Neo4j relational/graph schemas
- `FRONTEND_REQUIREMENTS.md` — Next.js Research Studio UI/UX specs for all 6 workspaces
- `PROJECT_STATUS.md` — This verification & status report

---

## 2. Verification & Test Results (Directly Observed)

### Static Analysis (Ruff)
- Command: `cd backend && ../.venv/bin/ruff check app tests scripts`
- Result: **All checks passed** (0 errors).

### Automated Test Suite (`pytest`)
- Command: `cd backend && ../.venv/bin/pytest -v`
- Result: **14 passed, 0 failed** (in 67.29s).
- Covered suites:
  - `tests/test_molecular.py` (5 tests): salt removal & transformation audit log, stereochemistry preservation, invalid SMILES rejection, RDKit + Mordred descriptors + FCFP2/FCFP4/ECFP4/MACCS, ETKDGv3 conformers, PyG graph + RWPE, MOL/SDF/CSV parsers.
  - `tests/test_datasets_splitting.py` (2 tests): endpoint merge compatibility guard, dataset duplicate/conflict curation, Bemis–Murcko scaffold split, stratified random split, nested CV, and intentional data-leakage rejection (`DataLeakageError`).
  - `tests/test_biofusion_moe.py` (3 tests): `BioFusionMoE` forward pass, exact ordinal guarantee $P(\text{HOB}>50\%) \le P(\text{HOB}>20\%)$, mechanistic PK identity $F = F_a \times F_g \times F_h$, missing-modality resilience, multi-task/focal/PK/ordinal losses across `cross_attention` / `weighted_avg` / `concat` fusion modes, and OralAbsPredict baseline reproduction.
  - `tests/test_advanced_modules.py` (3 tests): temperature calibration, split conformal intervals & sets, Applicability Domain & OOD abstention, KG `EVIDENCE` vs `HYPOTHESIS` + held-out leakage exclusion, SHAP + Integrated Gradients + GNNExplainer edge masks + 2D SVG highlighting + counterfactuals, SELFIES/graph Pareto optimization, LangGraph 9-agent workflow with human approval checkpoint, and active learning acquisition + champion/challenger comparison.
  - `tests/test_api_e2e.py` (1 full HTTP E2E integration test): `/health`, `/ready`, `/auth/register`, `/projects` 403 tenant isolation, `/molecules/parse`, `/datasets/seed`, `/datasets/{id}/split`, `/training/biofusion`, `/training/baselines`, `/predictions/predict`, `/explainability/explain`, `/knowledge-graph/query`, `/generative/optimize`, `/agents/runs` -> `/approve` -> `/stream`, `/active-learning/propose`, and `/active-learning/measurements`.

### Reference Smoke Benchmark (`scripts/run_benchmark.py`)
Executed on the 31-compound curated FDA/literature reference ADME set (`train=20`, `val=4`, `test=7`, Bemis–Murcko scaffold split, `leakage_passed=true`):
- **HIA Baselines (`n_samples=7`):**
  - Logistic Regression (FCFP2): ROC-AUC `1.0000`, Balanced Acc `0.5000`, Brier `0.3029`
  - Balanced Random Forest (FCFP2): ROC-AUC `1.0000`, Balanced Acc `0.5000`, Brier `0.2316`
  - CatBoost (FCFP2): ROC-AUC `0.6667`, Balanced Acc `0.5000`, Brier `0.2480`
  - Random Forest (FCFP2): ROC-AUC `0.5417`, Balanced Acc `0.5000`, Brier `0.2615`
  - LightGBM (FCFP2): ROC-AUC `0.5000`, Balanced Acc `0.5000`, Brier `0.2500`
  - SVM (FCFP2): ROC-AUC `0.1667`, Balanced Acc `0.1667`, Brier `0.2948`
- **BioFusion-MoE (`cross_attention`, 15 epochs, `n_samples=7`):**
  - `hia_binary`: ROC-AUC `0.8333`, PR-AUC `0.9167`, Balanced Acc `0.5000`, Brier `0.2368`, ECE `0.1197`
  - `hob_50`: Balanced Acc `0.8750`, Accuracy `0.8571`, F1 `0.8571`, MCC `0.7500`, ROC-AUC `0.8333`
  - `hob_continuous`: MAE `19.5232`, RMSE `25.2833`, $R^2$ `0.0605`
  - `ordinal_consistency_rate`: `1.0` (100% consistent)
  - Learned modality weights: `sequence=0.2589`, `graph=0.2106`, `conformer_3d=0.2738`, `tabular=0.2566`
- **Fusion Ablations (10 epochs, `n_samples=7`):**
  - `cross_attention`: HOB continuous MAE `20.7156`, HIA ROC-AUC `0.7500`, HOB 50% ROC-AUC `0.9167`
  - `weighted_avg`: HOB continuous MAE `20.9166`, HIA ROC-AUC `0.5833`, HOB 50% ROC-AUC `0.6667`
  - `concat`: HOB continuous MAE `21.2419`, HIA ROC-AUC `0.6667`, HOB 50% ROC-AUC `0.9167`

> **Important Scientific Note:** The 31-compound curated reference benchmark verifies end-to-end training, splitting, and ablation execution offline; `n_samples=7` is too small for statistical significance claims. Full-scale scientific evaluation requires ingesting full Therapeutics Data Commons (`HIA_Hou`, `Bioavailability_Ma`, `Solubility_AqSolDB`, `Caco2_Wang`, `Pgp_Broccatelli`, `CYP3A4_Veith`) and OralAbsPredict supplementary datasets via `POST /api/v1/datasets/seed` (`source_type="tdc"`) or CSV upload.

---

## 3. Known Runtime Notes for Local Development vs Docker

1. **Sequence Backbone Mode:** By default `use_pretrained_hf=false` in `TrainBioFusionRequest` uses the deterministic `LightweightSmilesTransformer` so training works offline and fast on CPU/MPS. Setting `use_pretrained_hf=true` downloads and applies `seyonec/ChemBERTa-zinc-base-v1` + LoRA (`peft`).
2. **Database & Vector Storage:** Local dev defaults to SQLite (`DATABASE_URL=sqlite:///./data/pharmaintelligence.db`). Production Docker uses `pgvector/pgvector:pg16` with `VECTOR(256)` embeddings.
3. **Knowledge Graph:** `NEO4J_ENABLED=false` uses the embedded NetworkX ADME knowledge graph; `docker-compose.yml` provisions `neo4j:5.23-community` and sets `NEO4J_ENABLED=true`.
4. **macOS `libomp`:** On macOS without Homebrew `libomp`, `app/ml/baselines.py` automatically preloads `libomp.dylib` from `sklearn/.dylibs` or `torch/lib` before importing `lightgbm` (falling back cleanly to `HistGradientBoostingClassifier` if unavailable).
5. **Starting the Backend for Frontend Integration:**
   ```bash
   cd /Users/pranavmani/Documents/Projects/ABSPROJECT/backend
   ../.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   OpenAPI schema available at `http://localhost:8000/openapi.json` for TypeScript client generation.


---

## 4. Frontend Implementation Status (Completed)

**Role Completed:** Senior Frontend Engineer & UI/UX Designer  
**Stack:** Next.js 16.4.6 (App Router) · React 19 · TypeScript · Tailwind CSS v4 · `shadcn/ui` (`base-nova`) · `@tanstack/react-query` · `recharts` · `smiles-drawer` · `3dmol` · `next-themes` · `sonner`

### Implemented Workspaces & Core Systems
1. **Design System & App Shell (`frontend/src/components/app-shell.tsx`, `frontend/src/app/globals.css`)**:
   - Precision scientific workstation aesthetic with light/dark mode toggle, `font-mono tabular-nums` numeric alignment, responsive desktop sidebar + mobile `Sheet` drawer, global Project Switcher + creation modal, Model Selector with `experimental`/`staging`/`production` stage badges, API health indicator, `X-API-Key` generator dialog, and mandatory persistent scientific disclaimer footer.
2. **Authentication & Typed API Client (`frontend/src/lib/api.ts`, `frontend/src/lib/auth-context.tsx`, `frontend/src/components/auth-gate.tsx`)**:
   - JWT Bearer auth with automatic `401` refresh-token rotation, login/register gate, and typed client covering all 12 `/api/v1/*` endpoint groups plus `fetch` ReadableStream SSE client for authenticated agent streaming.
3. **Workspace 1 — Molecular Studio (`frontend/src/components/workspaces/molecular-studio.tsx`, `/`)**:
   - SMILES & MOL/V2000 input, quick preset molecules, salt-removal/neutralization/3D/Mordred toggles, batch CSV/SDF uploaders, live 2D `smiles-drawer` preview, interactive `3dmol` 3D conformer ensemble viewer with energy switcher and ETKDGv3 provenance tooltip, physicochemical descriptors, and standardization audit trail.
4. **Workspace 2 — Prediction Studio (`frontend/src/components/workspaces/prediction-studio.tsx`, `/predictions`)**:
   - Single & batch inference, missing-modality toggles, physiological/formulation parameter sliders, HIA/HOB cards with ordinal consistency badge ($P(>50\%) \le P(>20\%)$), conformal prediction intervals & sets, Applicability Domain banner (`in_domain` / `warning_boundary` / `out_of_domain` + abstention warning), Mechanistic PK flow ($F_a \rightarrow F_g \rightarrow F_h \rightarrow F$) with latent disclaimer, BioMoE expert utilization (distinguishing `Validated` vs `Latent` experts), and modality weights.
5. **Workspace 3 — Explainability & Knowledge Graph (`frontend/src/components/workspaces/explainability-studio.tsx`, `/explainability`)**:
   - Atom/bond salience SVG overlay, BRICS substructure badges, diverging Recharts SHAP bar chart with association disclaimer, structural counterfactuals table with 2D depictions, and Biomedical Knowledge Graph explorer separating `EVIDENCE` vs `HYPOTHESIS` paths with held-out InChIKey leakage guard.
6. **Workspace 4 — Molecular Design Studio (`frontend/src/components/workspaces/design-studio.tsx`, `/design`)**:
   - NSGA-II multi-objective configuration, Recharts Pareto-front scatter plot, and Seed vs. Candidate comparison cards with QED, SA score, PAINS/Brenk alerts, AD status, and mandatory *"Computational Candidate — Requires Experimental Validation"* badge.
7. **Workspace 5 — AI Research Workspace (`frontend/src/components/workspaces/agents-workspace.tsx`, `/agents`)**:
   - 9-Agent LangGraph launcher, live SSE execution timeline, Human Approval Checkpoint (`Approve & Compile Report` / `Reject` with reviewer notes), Citations drawer, and Markdown scientific report viewer with `.md` export.
8. **Workspace 6 — Model Laboratory (`frontend/src/components/workspaces/model-lab.tsx`, `/lab`)**:
   - Curated ADME dataset seeding, leakage-guarded Bemis–Murcko scaffold/stratified/nested-CV splitting, BioFusion-MoE training, OralAbsPredict baselines, fusion ablations, Optuna HPO, learning curves chart, model registry with stage promotion, and Active Learning proposal + Champion/Challenger comparison.

### Frontend Verification Results (Directly Observed)
- **TypeScript Check:** `cd frontend && npx tsc --noEmit` → **0 errors**.
- **ESLint:** `cd frontend && npm run lint` → **0 errors, 0 warnings**.
- **Production Build:** `cd frontend && npm run build` (`next build --webpack`) → **Succeeded** (`/` , `/predictions`, `/explainability`, `/design`, `/agents`, `/lab` all built cleanly).
- **Live Server HTTP Check:** Both FastAPI (`http://localhost:8000/health`, `/ready`) and Next.js (`http://localhost:3000` across all 6 routes) verified returning `HTTP 200`.

### Remaining Issues / Notes
- **Interactive Chrome DevTools Browser Test:** Automated browser subagent testing could not connect to Chrome because Chrome remote debugging was not enabled (`Could not find DevToolsActivePort` at `~/Library/Application Support/Google/Chrome/DevToolsActivePort`). Once Chrome remote debugging is enabled (`chrome://inspect/#remote-debugging`), interactive UI flows can be exercised directly in the browser.

---

## 5. Model Accuracy and Analysis-Efficiency Update (2026-12-02)

- Added a real merged TDC multitask ingestion path and trained `BioFusion-MoE v2.0.0-tdc` on a scaffold-held-out split. It is registered as the **production** model in the default Research Workspace.
- Training table: 2,209 valid records; scaffold split before 3D filtering was train/validation/test = 1,546/331/332. Bounded parallel ETKDG preparation excluded 42 compounds with failed or pathological conformer generation, leaving 1,518/323/326.
- **Held-out HIA (92 labels):** ROC-AUC `0.9849`, balanced accuracy `0.7105` at the conventional 0.5 operating point. A validation-only selected threshold (`0.9223`) produced held-out balanced accuracy `0.9041`; it is stored in the checkpoint and used by prediction classification output.
- **HOB20 proxy (111 labels):** ROC-AUC `0.5929`, balanced accuracy `0.5813` at 0.5. The validation-selected operating point did not generalize (`0.5156` held-out balanced accuracy), so this endpoint is explicitly not presented as an accuracy improvement. `Bioavailability_Ma` is an oral-bioavailability proxy for HOB>20%, not a direct HOB measurement.
- `HOB50` and continuous HOB were not evaluated on this held-out TDC subset because it lacks sufficient direct labels; ordinal probability consistency remained `1.0`.
- Added deterministic training conformer caching, mini-batches, bounded parallel conformer prefiltering, validation-only threshold selection, checkpoint/model LRU caching, and vectorized MC-dropout. No geometry, prediction, confidence, or attribution values are fabricated.
- Measured production-checkpoint analysis latency for five required molecules: 144.8 ms cold (no MC), 5.7 ms warm cached (no MC); 8-sample vectorized MC was 25.4 ms versus 37.1 ms sequential (`1.46×` faster). Checkpoint cache: 47.0 ms cold versus 0.1 ms cached.
- Verification after this update: backend `pytest` **27 passed**, Ruff clean; frontend TypeScript, ESLint, and production build clean. Browser QA completed real analyses for Aspirin, Caffeine, Metformin, Ibuprofen, Warfarin, and a custom ethanol SMILES; it also verified invalid-SMILES rejection, empty-conformer handling, and 390px mobile layouts without horizontal overflow.

### Autonomous Research Copilot update
- The former approval-gated Research Assistant was redesigned as an autonomous Research Copilot. New runs default to `require_human_approval=false` and automatically compile the final report after molecular profiling, evidence retrieval, model inference, critique, and experiment planning.
- The redesigned interface presents a question-first composer, preset investigation modes, a direct model-grounded answer, full scientific result, autonomous execution trace, live quantitative readout, and model/evidence caveats. Historical explicitly gated API runs remain readable for compatibility.
- Browser QA confirmed an automated Ibuprofen run completed without an approval panel, used production `BioFusion-MoE v2.0.0-tdc`, and returned HIA `0.9588`.
- **Next.js Turbopack in Sandbox:** `package.json` `"build"` uses `next build --webpack` with `"browserslist": ["defaults"]` to avoid Turbopack PostCSS child-process / parent-directory stat issues in restricted environments.
