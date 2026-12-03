# PharmaIntelligence — Molecular Intelligence Research Platform

**PharmaIntelligence** is a research-grade AI platform for predicting **Human Intestinal Absorption (HIA)**, **Human Oral Bioavailability (HOB)**, and associated ADME/pharmacokinetic properties from molecular structures, powered by the **BioFusion-MoE** (*Biologically Constrained Multimodal Molecular Mixture of Experts*) neural architecture.

> **Scientific & Regulatory Disclaimer:** This platform is intended strictly for **computational research and preliminary drug discovery screening**. It is **not** intended for clinical diagnosis, prescribing, or replacement of laboratory ADME/PK experiments.

## Key Innovations

1. **BioFusion-MoE Architecture:**
   - **4 Specialized Molecular Encoders:** Sequence Transformer (ChemBERTa/MoLFormer + LoRA or offline fallback), PyG Graph Transformer (local GINE + global TransformerConv + RWPE), E(3)-invariant 3D Conformer Encoder (Gaussian RBF + multi-conformer attention pooling over ETKDGv3 conformers), and Physicochemical Tabular Encoder (RDKit + Mordred + fingerprints with training-only scaling).
   - **Adaptive Cross-Attention Fusion Engine:** Modality projections, multi-head cross-attention, GLU gated residual fusion, modality dropout, and missing-modality masking (plus `weighted_avg` and `concat` ablations).
   - **BioMoE (Biological Mixture of Experts):** 6 specialized experts (`solubility`, `permeability`, `transporter`, `metabolism`, `intestinal_absorption`, `bioavailability`) with adaptive routing, load-balancing regularization, and explicit auxiliary validation tracking.
   - **Mechanistic Pharmacokinetic Layer:** Differentiable decomposition $F = F_a \times F_g \times F_h$ with bounded physiological outputs and mechanistic consistency losses.
   - **Unified Ordinal-Consistent Multi-Task Heads:** Guarantees $P(\text{HOB} > 50\%) \le P(\text{HOB} > 20\%)$ via cumulative conditional factorization.
2. **Trustworthy AI & Explainability:** Deep/MC-Dropout epistemic + heteroscedastic aleatoric uncertainty, Split Conformal intervals/sets, Temperature Scaling, Tanimoto/Scaffold/Embedding Applicability Domain & abstention, SHAP, Integrated Gradients, GNNExplainer edge masks, BRICS substructures, highlighted 2D SVG, and structural counterfactuals.
3. **Constrained Molecular Optimization & Autonomous Research Copilot:** SELFIES/graph NSGA-II Pareto-front candidate generation with structural, similarity, synthesizability, uncertainty, and applicability-domain checks. The Research Copilot automatically profiles a molecule, retrieves available evidence, predicts ADME properties, audits limitations, plans validation experiments, and compiles a scientific report.

## Current Production Model

- **Checkpoint:** `BioFusion-MoE v2.0.0-tdc`
- **Training data:** merged TDC ADME multitask table with 2,209 valid records. The training workflow uses a Bemis–Murcko scaffold split and bounded parallel ETKDG conformer preparation; 42 problematic conformer structures were excluded rather than assigned fabricated geometry.
- **Held-out HIA:** 92 labelled test compounds; ROC-AUC `0.9849`, balanced accuracy `0.7105` at threshold `0.5`. A validation-only operating threshold of `0.9223` produced held-out balanced accuracy `0.9041`.
- **HOB20 caveat:** HOB20 uses `Bioavailability_Ma` as an oral-bioavailability proxy, not a direct HOB measurement. Its held-out ROC-AUC was `0.5929`; it must not be interpreted as a demonstrated accuracy improvement.
- **Inference efficiency:** deterministic molecular feature caching, process-local checkpoint caching, and vectorized MC dropout are enabled. On five required molecules, measured warm no-MC inference was `5.7 ms`; vectorized 8-sample MC dropout was `1.46×` faster than sequential evaluation.

> Metrics are scaffold-held-out results for this local benchmark configuration, not clinical performance claims. HIA/HOB outputs remain computational screening signals that require experimental confirmation.

## Product Experience

- **Molecular Analysis:** SMILES input, standardization, descriptors, 2D/3D structure inspection, and real BioFusion-MoE predictions.
- **Research Copilot:** an autonomous, question-first workflow with plain-language interpretation of HIA, HOB, uncertainty, applicability-domain status, scientific limitations, and recommended experiments. New runs compile automatically without a human-approval stop.
- **Molecular Optimization:** generates and scores constrained research candidates. Pareto plots and comparison tables show real QED, synthetic-accessibility, similarity, HIA, domain, and structural-alert metrics. Candidates are computational proposals only.
- **Navigation:** the former user-facing Knowledge Graph and Research Agents sections have been removed from the Studio navigation and tool search. Internal evidence services remain available to the Copilot.

## Quickstart (Local Development)

```bash
cd /path/to/ABSPROJECT/backend
../.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

In a second terminal:

```bash
cd /path/to/ABSPROJECT/frontend
npm install
npm run dev
```

Open the application at `http://localhost:3000`.

## Running Tests & Benchmarks


```bash
cd backend
../.venv/bin/pytest -v
../.venv/bin/ruff check app tests scripts
../.venv/bin/python scripts/run_benchmark.py
```

Frontend checks:

```bash
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```
## Full Stack (Docker Compose)

```bash
docker compose up --build
```

Services: FastAPI Backend (`8000`), Celery Worker, PostgreSQL + pgvector (`5432`), Redis (`6379`), Neo4j (`7474`/`7687`), MLflow (`5000`).

## Architecture & Project Documentation

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — End-to-end backend & BioFusion-MoE architecture
- [`API_CONTRACT.md`](./API_CONTRACT.md) — Complete REST & SSE API contracts
- [`DATABASE_SCHEMA.md`](./DATABASE_SCHEMA.md) — PostgreSQL + pgvector & Neo4j schemas
- [`FRONTEND_REQUIREMENTS.md`](./FRONTEND_REQUIREMENTS.md) — Next.js Research Studio UI/UX specifications
- [`PROJECT_STATUS.md`](./PROJECT_STATUS.md) — Current implementation status & verified test results
