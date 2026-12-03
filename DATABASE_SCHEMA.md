# Database Schema — PharmaIntelligence

The relational and vector persistence layer is defined in `backend/app/db/models.py` using SQLAlchemy 2.0 ORM and managed via Alembic (`backend/alembic/`).

- **Production / Docker:** PostgreSQL 16 with `pgvector` extension (`PortableVector(256)` maps to `VECTOR(256)`).
- **Local Dev / Automated Tests:** SQLite (`PortableVector(256)` transparently stores JSON float arrays).

## 1. Core Tables

### `users` & `api_keys`
| Table | Key Columns | Notes |
|---|---|---|
| `users` | `id` (UUID PK), `email` (unique), `full_name`, `hashed_password`, `role` (`admin`/`reviewer`/`researcher`/`viewer`), `is_active`, `created_at`, `updated_at` | Bcrypt password hashes via passlib |
| `api_keys` | `id`, `user_id` (FK -> `users.id`), `name`, `key_prefix`, `key_hash` (unique SHA-256), `is_active`, `expires_at`, `last_used_at` | Raw key returned once on creation |

### `projects` & `project_members`
| Table | Key Columns | Notes |
|---|---|---|
| `projects` | `id`, `owner_id` (FK -> `users.id`), `name`, `description`, `isolation_mode` | Strict tenant workspace boundary |
| `project_members` | `id`, `project_id` (FK), `user_id` (FK), `role` | Unique constraint `(project_id, user_id)` |

### `molecules`
Stores standardized chemical entities, audit logs, descriptors, fingerprints, 3D conformers, graph summaries, and latent vector embeddings.
- `id` (UUID PK), `project_id` (FK -> `projects.id`, indexed)
- `name`, `original_input`, `input_format` (`smiles` | `mol` | `sdf` | `csv`)
- `original_smiles`, `canonical_smiles`, `standardized_smiles`, `inchi`, `inchikey` (indexed with `project_id`), `murcko_scaffold`, `molecular_formula`
- Physicochemical properties: `molecular_weight`, `logp`, `tpsa`, `hbd`, `hba`, `rotatable_bonds`, `formal_charge`, `num_rings`, `aromatic_rings`, `qed`, `sa_score`, `stereocenters_count`, `has_salts_removed`
- JSON payloads: `standardization_log`, `descriptors_json`, `fingerprints_json`, `conformers_json`, `graph_summary_json`
- Vector column: `embedding_vector` (`VECTOR(256)` in PostgreSQL pgvector)

### `datasets`, `dataset_records`, & `dataset_splits`
| Table | Key Columns | Notes |
|---|---|---|
| `datasets` | `id`, `project_id`, `name`, `version`, `source`, `license`, `endpoint_name`, `endpoint_type`, `measurement_units`, `assay_conditions`, `species`, `experimental_method`, `num_records`, `num_valid`, `num_duplicates`, `num_conflicts`, `num_missing_labels`, `content_hash`, `is_immutable`, `metadata_json` | Immutable evaluation sets flagged `is_immutable=true` |
| `dataset_records` | `id`, `dataset_id` (FK), `molecule_id` (nullable FK), `compound_name`, `smiles`, `canonical_smiles`, `inchikey`, `murcko_scaffold`, `split_group`, `target_hia_binary`, `target_hia_continuous`, `target_hob_continuous`, `target_hob_20`, `target_hob_50`, `target_solubility`, `target_permeability`, `target_pgp`, `target_metabolism`, `assay_metadata_json`, `has_conflict` | Multi-task masked label support |
| `dataset_splits` | `id`, `dataset_id` (FK), `split_method` (`scaffold` \| `stratified_random` \| `nested_cv`), `seed`, `train_count`, `val_count`, `test_count`, `leakage_check_passed`, `leakage_report_json`, `split_assignments_json` | Stores exact record IDs per partition |

### `model_artifacts` & `experiment_runs`
| Table | Key Columns | Notes |
|---|---|---|
| `model_artifacts` | `id`, `project_id`, `name`, `version`, `architecture_type`, `stage` (`experimental` \| `staging` \| `production` \| `archived`), `dataset_id`, `dataset_version`, `config_json`, `metrics_json`, `calibration_json`, `artifact_path`, `mlflow_run_id`, `is_validated`, `parent_model_id` | Full model versioning & rollback lineage |
| `experiment_runs` | `id`, `project_id`, `dataset_id`, `model_id`, `run_type` (`biofusion_moe` \| `baseline` \| `ablation` \| `optuna_hpo` \| `retraining`), `status`, `config_json`, `metrics_json`, `ablation_results_json`, `learning_curves_json`, `mlflow_run_id`, `error_message` | Tracks training curves & benchmarks |

### `prediction_records` & `explanation_records`
| Table | Key Columns | Notes |
|---|---|---|
| `prediction_records` | `id`, `project_id`, `molecule_id`, `model_id`, `outputs_json`, `pk_factors_json`, `biomoe_weights_json`, `modality_weights_json`, `uncertainty_json`, `applicability_domain_json`, `warnings_json` | Stores full BioFusion-MoE outputs & AD status |
| `explanation_records` | `id`, `project_id`, `prediction_id`, `molecule_id`, `atom_attributions_json`, `bond_attributions_json`, `shap_values_json`, `substructure_attributions_json`, `counterfactuals_json`, `similar_molecules_json`, `highlighted_svg` | XAI artifact store |

### `optimization_runs`, `agent_runs`, `active_learning_batches`, `experimental_measurements`, `background_jobs`, `audit_logs`
- `optimization_runs`: `seed_molecule_id`, `model_id`, `objectives_json`, `constraints_json`, `pareto_front_json`, `all_candidates_json`, `status`.
- `agent_runs`: `goal`, `status` (`running` \| `awaiting_approval` \| `completed` \| `rejected`), `current_node`, `state_json`, `timeline_json`, `citations_json`, `approval_request_json`, `approved_by`, `report_markdown`, `report_json`.
- `active_learning_batches`: `model_id`, `dataset_id`, `acquisition_strategy`, `candidates_json`, `status`.
- `experimental_measurements`: `molecule_id`, `dataset_id`, `endpoint_name`, `measured_value`, `units`, `assay_conditions`, `verified_by`, `is_verified`, `promoted_to_training`.
- `background_jobs`: `job_type`, `celery_task_id`, `status`, `progress`, `result_json`, `error_message`.
- `audit_logs`: `user_id`, `project_id`, `action`, `resource_type`, `resource_id`, `details_json`.

## 2. Biomedical Knowledge Graph Schema (Neo4j / NetworkX)

- **Node Types:** `PKProperty`, `Transporter`, `Enzyme`, `Pathway`, `Substructure`, `Publication`, `Molecule`
- **Node/Edge Provenance Properties:**
  - `kind`: `"EVIDENCE"` (curated literature/experimental assay) or `"HYPOTHESIS"` (model-generated; separated by query parameter `include_hypotheses`)
  - `confidence`: float in `[0, 1]`
  - `provenance`: DOI, PMID, or TDC/dataset identifier (e.g. `DOI:10.1016/j.ejmech.2026.119043`)
