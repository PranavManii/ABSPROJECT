# API Contract — PharmaIntelligence Backend (`/api/v1`)

Base URL (local dev): `http://localhost:8000`
OpenAPI / Swagger UI: `http://localhost:8000/docs`

## 1. Authentication & Headers

- **JWT Bearer Token:** `Authorization: Bearer <access_token>`
- **API Key (alternative):** `X-API-Key: <pi_...>`
- **Correlation ID (optional):** `X-Correlation-ID: <uuid>` (echoed back in response headers & error payloads)

### Standard Error Envelope
All domain errors return JSON:
```json
{
  "error_code": "INVALID_MOLECULE | AUTHENTICATION_FAILED | FORBIDDEN | NOT_FOUND | CONFLICT | DATA_LEAKAGE_DETECTED | MODEL_NOT_READY | VALIDATION_ERROR",
  "message": "Human-readable explanation",
  "details": {},
  "correlation_id": "uuid"
}
```

## 2. System Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | No | Liveness check (`status`, `service`, `environment`) |
| `GET` | `/ready` | No | Readiness check (`database_url_scheme`, `neo4j_enabled`, `celery_enabled`) |

## 3. Authentication (`/api/v1/auth`)

| Method | Path | Request Body | Response (`200`/`201`) |
|---|---|---|---|
| `POST` | `/api/v1/auth/register` | `{ email, full_name, password }` | `TokenResponse` (creates user + default isolated Project) |
| `POST` | `/api/v1/auth/login` | `{ email, password }` | `TokenResponse` (`access_token`, `refresh_token`, `token_type`, `user`) |
| `POST` | `/api/v1/auth/refresh` | `{ refresh_token }` | `TokenResponse` |
| `GET` | `/api/v1/auth/me` | — | `UserResponse` (`id`, `email`, `full_name`, `role`, `is_active`, `created_at`) |
| `POST` | `/api/v1/auth/api-keys` | `{ name }` | `APIKeyResponse` (`id`, `name`, `key_prefix`, `raw_key` shown once) |

## 4. Projects (`/api/v1/projects`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/projects` | `{ name, description? }` | `ProjectResponse` (`id`, `owner_id`, `name`, `description`, `isolation_mode`, `created_at`) |
| `GET` | `/api/v1/projects` | — | `ProjectResponse[]` (scoped to user ownership/membership) |
| `GET` | `/api/v1/projects/{project_id}` | — | `ProjectResponse` (`403` if non-member) |

## 5. Molecular Processing (`/api/v1/molecules`)

`POST /api/v1/molecules/preview` requires read permission and accepts `{smiles, num_conformers?: 1..5}`. It standardizes the supplied input without saving a project record. The response contains `standardized_smiles`, `molecular_formula`, RDKit `descriptors`, and a computational `conformers` ensemble with SDF blocks. An empty ensemble means embedding was unavailable. For atom overlays, indices follow `MolFromSmiles(standardized_smiles)`; hydrogens added for the SDF follow the original atoms. Previews support up to 160 heavy atoms.

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/molecules/parse` | `{ project_id, smiles?, molblock?, name?, remove_salts=true, neutralize_charges=false, generate_3d=true, num_conformers=3, include_mordred=false }` | `MoleculeDetailResponse` (`conformers_json`, `descriptors_json`, `fingerprints_json`, `graph_summary_json`, `standardization_log`) |
| `POST` | `/api/v1/molecules/upload/sdf` | Multipart form: `project_id`, `file`, `remove_salts`, `generate_3d` | `BatchUploadResponse` (`created_count`, `duplicate_count`, `error_count`, `molecules[]`, `errors[]`) |
| `POST` | `/api/v1/molecules/upload/csv` | Multipart form: `project_id`, `file`, `smiles_column="smiles"`, `name_column="name"`, `remove_salts`, `generate_3d` | `BatchUploadResponse` |
| `GET` | `/api/v1/molecules?project_id=&limit=100&offset=0` | Query params | `MoleculeSummaryResponse[]` |
| `GET` | `/api/v1/molecules/{molecule_id}` | Path param | `MoleculeDetailResponse` |

## 6. Dataset Management & Splitting (`/api/v1/datasets`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/datasets/seed` | `{ project_id, source_type: "curated_adme" \| "tdc", tdc_name?, name, version }` | `DatasetResponse` |
| `POST` | `/api/v1/datasets/upload` | Multipart form: `project_id`, `name`, `version`, `source`, `endpoint_name`, `endpoint_type`, `measurement_units`, `species`, `smiles_column`, `target_column`, `file` | `DatasetResponse` |
| `GET` | `/api/v1/datasets?project_id=` | Query param | `DatasetResponse[]` |
| `GET` | `/api/v1/datasets/{dataset_id}` | Path param | `DatasetResponse` |
| `POST` | `/api/v1/datasets/{dataset_id}/split` | `{ split_method: "scaffold" \| "stratified_random" \| "nested_cv", val_ratio=0.15, test_ratio=0.15, seed=42, stratify_field="target_hia_binary" }` | `DatasetSplitResponse` (`train_count`, `val_count`, `test_count`, `leakage_check_passed`, `leakage_report_json`) |

## 7. Model Training, Benchmarks & Registry (`/api/v1/training`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/training/biofusion` | `{ project_id, dataset_id, split_id?, model_name, version, epochs=20, lr=0.0015, d_model=96, fusion_mode: "cross_attention"\|"weighted_avg"\|"concat", graph_arch: "graph_transformer"\|"gat"\|"mpnn", use_pretrained_hf=false, use_focal=false, seed=42, run_async=false }` | `{ job_id, experiment_id, model_id?, status, metrics? }` |
| `POST` | `/api/v1/training/baselines` | `{ project_id, dataset_id, split_id?, endpoint="target_hia_binary", model_names?, seed=42 }` | `ExperimentRunResponse` (`metrics_json` per baseline model) |
| `POST` | `/api/v1/training/ablations` | `{ project_id, dataset_id, split_id?, epochs=12, seed=42 }` | `ExperimentRunResponse` (`ablation_results_json`) |
| `POST` | `/api/v1/training/hpo` | Query params: `project_id`, `dataset_id`, `split_id?`, `n_trials=3`, `seed=42` | `ExperimentRunResponse` (`best_params`, `best_value`) |
| `GET` | `/api/v1/training/experiments?project_id=` | Query param | `ExperimentRunResponse[]` |
| `GET` | `/api/v1/training/models?project_id=` | Query param | `ModelArtifactResponse[]` |
| `PATCH` | `/api/v1/training/models/{model_id}/stage` | `{ stage: "experimental"\|"staging"\|"production"\|"archived", is_validated=true }` | `ModelArtifactResponse` (requires `promote` permission) |

## 8. Prediction Studio (`/api/v1/predictions`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/predictions/predict` | `{ project_id, model_id, molecule_id?, smiles?, physiological_params?, use_mc_dropout=true, available_modalities=[true,true,true,true] }` | `PredictionResponse` |
| `POST` | `/api/v1/predictions/batch` | `{ project_id, model_id, molecule_ids?, smiles_list?, use_mc_dropout=true }` | `PredictionResponse[]` |
| `GET` | `/api/v1/predictions?project_id=&limit=50` | Query params | `PredictionResponse[]` |

### `PredictionResponse` Payload Structure
```json
{
  "id": "uuid",
  "project_id": "uuid",
  "molecule_id": "uuid",
  "model_id": "uuid",
  "outputs_json": {
    "hia_prob": 0.89,
    "hia_binary": 1,
    "hia_continuous_pct": 88.4,
    "hob_continuous_pct": 64.2,
    "hob_20_prob": 0.85,
    "hob_20_binary": 1,
    "hob_50_prob": 0.68,
    "hob_50_binary": 1,
    "solubility_logs": -2.14,
    "permeability_logpapp": -4.62,
    "pgp_inhibition_prob": 0.21,
    "metabolism_prob": 0.38
  },
  "pk_factors_json": {
    "fa": 0.88,
    "fg": 0.85,
    "fh": 0.86,
    "f_total": 0.6433,
    "disclaimer": "..."
  },
  "biomoe_weights_json": {
    "utilization": { "solubility": 0.18, "permeability": 0.21, "transporter": 0.14, "metabolism": 0.15, "intestinal_absorption": 0.17, "bioavailability": 0.15 },
    "expert_validation_status": { "solubility": true, "...": true }
  },
  "modality_weights_json": { "sequence": 0.24, "graph": 0.28, "conformer_3d": 0.22, "tabular": 0.26 },
  "uncertainty_json": {
    "epistemic_hia_std": 0.032,
    "epistemic_hob_std": 2.4,
    "aleatoric_hia_std": 0.04,
    "aleatoric_hob_std": 0.85,
    "hob_conformal_interval": { "lower": 50.2, "upper": 78.2, "half_width": 14.0, "target_coverage": 0.9, "method": "split_conformal" },
    "hia_conformal_set": { "prediction_set": [1], "is_ambiguous": false, "confidence_level": 0.9 }
  },
  "applicability_domain_json": {
    "status": "in_domain | warning_boundary | out_of_domain",
    "should_abstain": false,
    "max_tanimoto": 0.82,
    "mean_top3_tanimoto": 0.64,
    "is_novel_scaffold": false,
    "embedding_ood_zscore": 0.41,
    "ood_score": 0.15,
    "warnings": [],
    "nearest_neighbors": []
  },
  "warnings_json": []
}
```

## 9. Explainability (`/api/v1/explainability`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/explainability/explain` | `{ project_id, model_id, molecule_id, prediction_id?, target="hia_prob", include_shap=true, include_counterfactuals=true }` | `ExplanationResponse` (`atom_attributions_json`, `bond_attributions_json`, `shap_values_json`, `substructure_attributions_json`, `counterfactuals_json`, `similar_molecules_json`, `highlighted_svg`) |

## 10. Biomedical Knowledge Graph (`/api/v1/knowledge-graph`)

| Method | Path | Request | Response |
|---|---|---|---|
| `GET` | `/api/v1/knowledge-graph/snapshot?limit_nodes=60` | Query param | `{ backend, num_nodes, num_edges, nodes[], edges[] }` |
| `POST` | `/api/v1/knowledge-graph/query` | `{ smiles, exclude_inchikeys: string[], include_hypotheses: false }` | `{ backend, inchikey, leakage_guard_active, matched_substructures[], evidence_paths[], hypothesis_paths[], direct_molecule_records[] }` |

## 11. Generative Molecular Optimization (`/api/v1/generative`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/generative/optimize` | `{ project_id, model_id, seed_molecule_id, generations=3, population_size=10, min_similarity=0.35, max_sa_score=6.0 }` | `OptimizationRunResponse` (`pareto_front_json`, `all_candidates_json`, `status`) |
| `GET` | `/api/v1/generative/runs?project_id=` | Query param | `OptimizationRunResponse[]` |

## 12. Autonomous Research Agents (`/api/v1/agents`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/agents/runs` | `{ project_id, model_id, smiles, goal, require_human_approval=true, run_design_optimization=false }` | `AgentRunResponse` |
| `POST` | `/api/v1/agents/runs/{run_id}/approve` | `{ approved: true, notes? }` | `AgentRunResponse` (resumes & generates `report_markdown` + `report_json`) |
| `GET` | `/api/v1/agents/runs?project_id=` | Query param | `AgentRunResponse[]` |
| `GET` | `/api/v1/agents/runs/{run_id}` | Path param | `AgentRunResponse` |
| `GET` | `/api/v1/agents/runs/{run_id}/stream` | Path param | `text/event-stream` (`event: timeline_step`, `event: status`) |

## 13. Active Learning & Background Jobs (`/api/v1/active-learning`, `/api/v1/jobs`)

| Method | Path | Request | Response |
|---|---|---|---|
| `POST` | `/api/v1/active-learning/propose` | `{ project_id, model_id, dataset_id?, candidate_smiles[], top_k=5 }` | `{ id, project_id, model_id, status, candidates[] }` |
| `POST` | `/api/v1/active-learning/measurements` | `{ project_id, molecule_id, dataset_id?, endpoint_name, measured_value, units, assay_conditions? }` | Verified measurement record |
| `GET` | `/api/v1/active-learning/compare?project_id=&champion_model_id=&challenger_model_id=` | Query params | `{ champion_value, challenger_value, delta, promote_recommended }` |
| `GET` | `/api/v1/jobs?project_id=` | Query param | `JobResponse[]` |
| `GET` | `/api/v1/jobs/{job_id}` | Path param | `JobResponse` |
