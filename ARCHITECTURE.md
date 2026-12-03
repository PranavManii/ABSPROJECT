# Architecture — PharmaIntelligence & BioFusion-MoE

## 1. System Architecture Overview

PharmaIntelligence uses a **modular-monolith backend** built on FastAPI, SQLAlchemy 2.0, PostgreSQL + pgvector, Redis + Celery, Neo4j (with embedded NetworkX fallback), MLflow, RDKit, Mordred, PyTorch, PyTorch Geometric, Hugging Face Transformers, and LangGraph.

```
[ Next.js 15 / React / TypeScript Research Studio (Claude Opus 4.6) ]
                              |  REST + SSE (Bearer JWT / X-API-Key)
                              v
[ FastAPI Modular Monolith (backend/app/api/v1/) ]
  |-- Auth & Project Isolation Middleware (JWT, RBAC, Correlation IDs)
  |-- Molecular Engine (RDKit Standardization, Mordred, ETKDGv3, PyG Graph)
  |-- Dataset Registry & Splitting (TDC/Curated, Scaffold/Stratified/NestedCV, Leakage Guard)
  |-- BioFusion-MoE & Baseline ML Engine (PyTorch, PyG, HF/PEFT, LightGBM, CatBoost, Optuna)
  |-- Uncertainty & Explainability Engine (Conformal, AD/OOD, SHAP, IG, GNNExplainer, SVG)
  |-- Biomedical Knowledge Graph (Neo4j / NetworkX, Evidence vs Hypothesis, Leakage Filter)
  |-- Constrained Generative Optimization (SELFIES + MedChem Edits + NSGA-II Pareto)
  |-- LangGraph 9-Agent Orchestrator (Human Approval Gate, Persistent State, SSE)
  |-- Active Learning Pipeline (Acquisition, Verified Lab Measurements, Challenger Eval)
                              |
        +---------------------+---------------------+
        v                     v                     v
[ PostgreSQL + pgvector ]  [ Redis + Celery ]   [ Neo4j + MLflow ]
```

## 2. Core Research Innovation: BioFusion-MoE

`BioFusionMoE` (`backend/app/ml/models/biofusion_moe.py`) implements the end-to-end differentiable pipeline:

1. **Multimodal Molecular Encoders** (`app/ml/models/`):
   - **Sequence Intelligence (`sequence_encoder.py`):** Pretrained ChemBERTa/MoLFormer via Hugging Face `transformers` + `peft` LoRA adapters (with frozen backbone option and masked SMILES token loss), plus an offline deterministic `LightweightSmilesTransformer` fallback when `use_pretrained_hf=False` or air-gapped.
   - **Graph Intelligence (`graph_encoder.py`):** PyTorch Geometric `GraphEncoder` supporting `graph_transformer` (GraphGPS-style local `GINEConv` + global `TransformerConv` attention), `gat` (`GATv2Conv`), and `mpnn` (`GINEConv`), augmented with 8-step Random-Walk Positional Encodings (`RWPE`) and gated global attention pooling.
   - **3D Molecular Intelligence (`conformer_encoder.py`):** E(3)-invariant `Conformer3DEncoder` operating on ETKDGv3 conformer ensembles using Gaussian RBF interatomic distance expansion, local angular geometry, and conformer-level attention pooling. Explicitly tags conformers as vacuum computational ensembles, not bound bioactive conformations.
   - **Physicochemical Intelligence (`tabular_encoder.py`):** Residual MLP over 26 core RDKit descriptors, optional Mordred 2D descriptors, and ECFP4/MACCS fingerprints, with `TabularPreprocessor` fitted strictly on the training split.

2. **Adaptive Cross-Attention Fusion Engine (`fusion.py`):**
   - Modality-specific linear + LayerNorm projections to `d_model`, learned modality type embeddings, missing-modality key-padding masks, training-time modality dropout, self-attention + global-query cross-attention, and GLU gated residual fusion.
   - Supports ablation modes: `cross_attention`, `weighted_avg`, and `concat`.
   - Remains fully operational if 1–3 modalities are `None` or masked out.

3. **Biological Mixture of Experts — BioMoE (`biomoe.py`):**
   - Adaptive routing network over 6 biologically specialized experts:
     - `solubility`
     - `permeability`
     - `transporter`
     - `metabolism`
     - `intestinal_absorption`
     - `bioavailability`
   - Includes Switch-style load-balancing loss, routing entropy regularization, and `expert_validation_status` tracking which experts received actual auxiliary supervision during training.

4. **Mechanistic Pharmacokinetic Layer (`pk_layer.py`):**
   - Differentiable estimation of $F_a, F_g, F_h \in (0.005, 0.995)$ conditioned on BioMoE representations and optional physiological/formulation covariates (`dose_mg_norm`, `solubility_enhancer`, `gastric_ph_norm`, `transit_time_norm`, `hepatic_qh_norm`).
   - Enforces $F = F_a \times F_g \times F_h$ and computes mechanistic consistency loss against observed HOB/HIA labels.
   - Explicitly attaches a scientific disclaimer marking $F_a, F_g, F_h$ as uncertain latent decompositions unless directly supervised.

5. **Unified Multi-Task & Ordinal-Consistent Heads (`multitask_heads.py`):**
   - Predicts `hia_prob`, `hia_continuous_pct`, `hob_continuous_pct`, `hob_20_prob`, `hob_50_prob`, `solubility_logs`, `permeability_logpapp`, `pgp_prob`, `metabolism_prob`, and heteroscedastic aleatoric stds.
   - **Mathematical Ordinal Guarantee:**
     $$P(\text{HOB} > 20\%) = \sigma(z_{20}), \quad P(\text{HOB} > 50\%) = P(\text{HOB} > 20\%) \cdot \sigma(z_{50 \mid 20})$$
     which guarantees $P(\text{HOB} > 50\%) \le P(\text{HOB} > 20\%)$ for all inputs.

## 3. Repository Directory Structure

```
ABSPROJECT/
├── ARCHITECTURE.md
├── API_CONTRACT.md
├── DATABASE_SCHEMA.md
├── FRONTEND_REQUIREMENTS.md
├── PROJECT_STATUS.md
├── README.md
├── docker-compose.yml
├── .env.example
└── backend/
    ├── Dockerfile
    ├── pyproject.toml
    ├── alembic.ini
    ├── alembic/
    ├── scripts/
    │   └── run_benchmark.py
    ├── tests/
    │   ├── conftest.py
    │   ├── test_molecular.py
    │   ├── test_datasets_splitting.py
    │   ├── test_biofusion_moe.py
    │   ├── test_advanced_modules.py
    │   └── test_api_e2e.py
    └── app/
        ├── main.py
        ├── core/          # config, security (JWT/API keys/RBAC), logging, exceptions
        ├── db/            # SQLAlchemy ORM models, PortableVector (pgvector/JSON), sessions
        ├── schemas/       # Pydantic v2 DTOs
        ├── molecular/     # standardization, descriptors, conformers, graph_builder, parsers, service
        ├── datasets/      # registry, loaders (TDC/curated), splitting & leakage checks
        ├── ml/            # BioFusion-MoE models, losses, baselines, metrics, trainer, inference
        ├── uncertainty/   # temperature calibration, split conformal, applicability domain
        ├── explainability/# SHAP, Integrated Gradients, GNNExplainer masks, atom SVG, counterfactuals
        ├── knowledge_graph/# Neo4j + NetworkX fallback, seed ADME graph, leakage guard
        ├── generative/    # RDKit/PAINS/Brenk filters, SELFIES/graph NSGA-II Pareto optimizer
        ├── agents/        # LangGraph 9-agent StateGraph, tools, human approval gate, report builder
        ├── active_learning/# uncertainty+diversity acquisition, champion/challenger comparison
        ├── workers/       # Celery app & async training tasks
        └── api/v1/        # FastAPI endpoints
```

## 4. Security & Multi-Tenancy

- **Authentication:** HS256 JWT Access + Refresh tokens (`/api/v1/auth/*`) and SHA-256 hashed API Keys (`X-API-Key`).
- **RBAC:** Roles `admin`, `reviewer`, `researcher`, `viewer` mapped to granular permissions (`read`, `write`, `train`, `promote`, `approve_agent`, `manage_users`).
- **Project Isolation:** Every domain resource (`Molecule`, `Dataset`, `ModelArtifact`, `ExperimentRun`, `PredictionRecord`, `ExplanationRecord`, `OptimizationRun`, `AgentRun`, `ActiveLearningBatch`, `BackgroundJob`) is scoped to `project_id` and enforced via `require_project_access()`.
- **Leakage Guards:** Dataset splitting verifies zero InChIKey, canonical SMILES, and (when `scaffold`) Bemis–Murcko scaffold overlap. Knowledge graph queries accept `exclude_inchikeys` to block held-out labels. Tabular scalers/imputers fit strictly on training partitions.
