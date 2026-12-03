# Frontend Requirements — PharmaIntelligence Research Studio (Handover for Claude Opus 4.6)

## 1. Objective & Design Aesthetic

Build an **Apple-level scientific research workstation** using **Next.js (App Router), React, TypeScript, Tailwind CSS, and shadcn/ui**.

- **Design Philosophy:** Minimal, precision scientific instrumentation inspired by Apple's macOS/Pro App aesthetics (clean typography, subtle 1px hairline borders, ample negative space, tabular numeric alignment `font-mono tabular-nums`, light and dark modes).
- **Avoid:** Excessive neon gradients, distracting animations, generic SaaS dashboard templates, cluttered KPI cards, or **ever displaying placeholder/mocked predictions as real model results**.
- **Mandatory Scientific Banner:** Display a subtle, persistent footer/status-bar notice: *"Computational research screening platform — not for clinical diagnosis or replacement of laboratory experiments."*

## 2. Authentication & Workspace Context

- **Auth Flow:** Login / Register views calling `POST /api/v1/auth/login` and `POST /api/v1/auth/register`. Persist JWT `access_token` and `refresh_token` securely and refresh on `401`.
- **Project Switcher:** Global workspace selector in the top bar populated from `GET /api/v1/projects` (and `POST /api/v1/projects` modal). All studio requests must pass the active `project_id`.
- **Model Selector:** Global or studio-level active `model_id` selector populated from `GET /api/v1/training/models?project_id=...`, clearly distinguishing `stage` (`experimental` vs `staging` vs `production`).

## 3. Six Required Research Workspaces

### Workspace 1: Molecular Studio
- **Inputs:**
  - SMILES string input with instant validation via `POST /api/v1/molecules/parse`
  - Interactive 2D chemical structure editor (e.g., Ketcher / JSME / SmilesDrawer) exporting SMILES or V2000 MOL block to `POST /api/v1/molecules/parse`
  - Drag-and-drop CSV/SDF batch uploaders (`POST /api/v1/molecules/upload/csv`, `/upload/sdf`)
- **Displays:**
  - Standardization audit trail (`standardization_log`: salt removal, normalization, charge/stereo warnings)
  - Physicochemical descriptor table (`descriptors_json`: MW, LogP, TPSA, HBD, HBA, Rotatable Bonds, QED, SA Score, Formal Charge)
  - Interactive 3D conformer viewer (3Dmol.js or Mol*) consuming `conformers_json[*].sdf_block` with conformer rank/energy switcher and explicit ETKDGv3 provenance tooltip.

### Workspace 2: Prediction Studio
- **Single & Batch Prediction:** Calls `POST /api/v1/predictions/predict` and `/batch`, plus optional physiological/formulation parameter sliders (`dose_mg_norm`, `solubility_enhancer`, `gastric_ph_norm`, `transit_time_norm`, `hepatic_qh_norm`) and modality availability toggles (`available_modalities`).
- **Required Visualizations:**
  - **HIA & HOB Cards:** `hia_prob`, `hia_continuous_pct`, `hob_continuous_pct`, and ordinal threshold bars showing `hob_20_prob` and `hob_50_prob` (visually confirming $P(>50\%) \le P(>20\%)$).
  - **Uncertainty & Conformal Intervals:** Display `hob_conformal_interval` (`[lower, upper]` at 90% coverage), `epistemic_hia_std`, `aleatoric_hob_std`, and `hia_conformal_set` ambiguity badge.
  - **Applicability Domain Banner:** Prominent status indicator (`in_domain` green, `warning_boundary` amber, `out_of_domain` red with `should_abstain` warning and nearest training neighbors Tanimoto table).
  - **Mechanistic PK Flow Diagram:** Visual flow $F_a \rightarrow F_g \rightarrow F_h \rightarrow F = F_a \times F_g \times F_h$ from `pk_factors_json`, displaying the latent-decomposition disclaimer.
  - **BioMoE & Modality Contribution Bars:** Render `biomoe_weights_json.utilization` (indicating which experts have `expert_validation_status === true` vs unvalidated latent!) and `modality_weights_json`.

### Workspace 3: Explainability Studio
- Calls `POST /api/v1/explainability/explain`.
- **Displays:**
  - Interactive 2D highlighted structure (`highlighted_svg` rendered safely + interactive hover over `atom_attributions_json` / `bond_attributions_json`).
  - Horizontal diverging bar chart for `shap_values_json` (with statistical-association disclaimer).
  - BRICS substructure attribution list (`substructure_attributions_json`).
  - Structural Counterfactuals comparison table (`counterfactuals_json`: SMILES, transformation, `delta_hia_prob`, `delta_hob_pct`) & Similar Training Molecules (`similar_molecules_json`).
  - Biomedical Knowledge Graph viewer (`POST /api/v1/knowledge-graph/query` & `GET /api/v1/knowledge-graph/snapshot`) visually distinguishing `EVIDENCE` vs `HYPOTHESIS` paths.

### Workspace 4: Molecular Design Studio
- Calls `POST /api/v1/generative/optimize` and `GET /api/v1/generative/runs`.
- **Displays:**
  - Multi-objective configuration (`generations`, `population_size`, `min_similarity`, `max_sa_score`).
  - Interactive 2D/3D **Pareto-Front Scatter Plot** (e.g., `hob_uncertainty_penalized` vs `synthesizability` or `similarity`, highlighting `on_pareto_front === true`).
  - Side-by-side Seed vs Candidate comparison cards (2D structure, QED, SA score, PAINS/Brenk alerts, AD status, uncertainty-penalized objectives, and mandatory *"Computational Candidate — Requires Experimental Validation"* badge).

### Workspace 5: AI Research Workspace
- Calls `POST /api/v1/agents/runs`, `/runs/{id}/stream` (SSE), and `/runs/{id}/approve`.
- **Displays:**
  - Goal & SMILES prompt bar + option toggles (`require_human_approval`, `run_design_optimization`).
  - Live Agent Execution Timeline (Molecular Intelligence -> Research -> Prediction -> Biological Reasoning -> Scientific Critic -> Molecular Design -> Experiment Planning -> Learning -> Human Approval Gate -> Scientific Report).
  - **Human Approval Checkpoint Controls:** When `status === "awaiting_approval"`, present Approve / Reject buttons with reviewer notes calling `POST /api/v1/agents/runs/{run_id}/approve`.
  - Evidence & Citations drawer (`citations_json`).
  - Rendered Markdown Scientific Report (`report_markdown`) with export/download button.

### Workspace 6: Model Laboratory
- **Dataset Registry & Splitting:** Seed curated/TDC datasets (`POST /api/v1/datasets/seed`), upload CSV (`POST /api/v1/datasets/upload`), create Bemis–Murcko scaffold / stratified / nested CV splits (`POST /api/v1/datasets/{id}/split`), display `leakage_check_passed` badge.
- **Training & Benchmarks:** Trigger BioFusion-MoE training (`POST /api/v1/training/biofusion`), OralAbsPredict classical baselines (`POST /api/v1/training/baselines`), fusion ablations (`POST /api/v1/training/ablations`), and Optuna HPO (`POST /api/v1/training/hpo`).
- **Model Comparison & Registry:** Side-by-side metric table (Balanced Acc, ROC-AUC, PR-AUC, MCC, F1, Brier, ECE, MAE, RMSE), learning curves chart (`learning_curves_json`), confusion matrices, and stage promotion controls (`PATCH /api/v1/training/models/{id}/stage`).
- **Active Learning Panel:** Propose uncertain/diverse batch (`POST /api/v1/active-learning/propose`), submit verified experimental measurements (`POST /api/v1/active-learning/measurements`), and champion vs challenger comparison (`GET /api/v1/active-learning/compare`).

## 4. Recommended Frontend Libraries

- **UI Primitives:** `shadcn/ui`, `lucide-react`, `tailwindcss`
- **Molecular Rendering:** `3Dmol` (3D conformers), `openchemlib` or `rdkit-js` / `smiles-drawer` (2D editor/rendering)
- **Scientific Charts:** `recharts` or `visx` / `plotly.js-dist-min` (Pareto scatter, SHAP waterfall/bars, learning curves, ROC/calibration)
- **Graph Visualization:** `cytoscape` or `react-force-graph-2d` (Knowledge Graph `EVIDENCE` vs `HYPOTHESIS` explorer)
- **Data Fetching:** `@tanstack/react-query` + typed OpenAPI TypeScript client generated from `http://localhost:8000/openapi.json`
