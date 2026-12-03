const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const API_V1 = `${API_BASE}/api/v1`;

export class ApiError extends Error {
  constructor(
    public status: number,
    public errorCode: string,
    message: string,
    public details?: Record<string, unknown>,
    public correlationId?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export function getAccessToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem("pi_access_token");
}

async function refreshAccessToken(): Promise<string | null> {
  if (typeof window === "undefined") return null;
  const refreshToken = localStorage.getItem("pi_refresh_token");
  if (!refreshToken) return null;
  try {
    const res = await fetch(`${API_V1}/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: refreshToken }),
    });
    if (!res.ok) return null;
    const data = await res.json();
    localStorage.setItem("pi_access_token", data.access_token);
    localStorage.setItem("pi_refresh_token", data.refresh_token);
    return data.access_token;
  } catch {
    return null;
  }
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const token = getAccessToken();
  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string>),
  };
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  let res = await fetch(`${API_V1}${path}`, { ...options, headers });

  if (res.status === 401 && token) {
    const newToken = await refreshAccessToken();
    if (newToken) {
      headers["Authorization"] = `Bearer ${newToken}`;
      res = await fetch(`${API_V1}${path}`, { ...options, headers });
    }
  }

  if (!res.ok) {
    let body: Record<string, unknown> = {};
    try {
      body = await res.json();
    } catch {
      /* empty */
    }
    const detail =
      typeof body.detail === "string"
        ? body.detail
        : Array.isArray(body.detail)
          ? body.detail.map((d: { msg?: string }) => d.msg).join("; ")
          : undefined;
    throw new ApiError(
      res.status,
      (body.error_code as string) || "HTTP_ERROR",
      (body.message as string) || detail || res.statusText || "Request failed",
      body.details as Record<string, unknown>,
      body.correlation_id as string,
    );
  }

  if (res.status === 204) return undefined as T;
  return res.json();
}

// --- Auth ---
export const authApi = {
  register: (data: { email: string; full_name: string; password: string }) =>
    apiFetch<TokenResponse>("/auth/register", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  login: (data: { email: string; password: string }) =>
    apiFetch<TokenResponse>("/auth/login", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  me: () => apiFetch<UserResponse>("/auth/me"),
  createApiKey: (name: string) =>
    apiFetch<{ id: string; name: string; key_prefix: string; raw_key: string }>(
      "/auth/api-keys",
      { method: "POST", body: JSON.stringify({ name }) },
    ),
};

// --- Projects ---
export const projectsApi = {
  list: () => apiFetch<ProjectResponse[]>("/projects"),
  get: (id: string) => apiFetch<ProjectResponse>(`/projects/${id}`),
  create: (data: { name: string; description?: string }) =>
    apiFetch<ProjectResponse>("/projects", {
      method: "POST",
      body: JSON.stringify(data),
    }),
};

// --- Molecules ---
export const moleculesApi = {
  preview: (smiles: string, count: number, signal?: AbortSignal) =>
    apiFetch<StructurePreview>("/molecules/preview", {
      method: "POST", body: JSON.stringify({ smiles, num_conformers: count }), signal,
    }),
  parse: (data: MoleculeParseRequest) =>
    apiFetch<MoleculeDetailResponse>("/molecules/parse", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  list: (projectId: string, limit = 100, offset = 0) =>
    apiFetch<MoleculeSummaryResponse[]>(
      `/molecules?project_id=${encodeURIComponent(projectId)}&limit=${limit}&offset=${offset}`,
    ),
  get: (id: string) => apiFetch<MoleculeDetailResponse>(`/molecules/${id}`),
  uploadSdf: (
    projectId: string,
    file: File,
    opts?: { remove_salts?: boolean; generate_3d?: boolean },
  ) => {
    const fd = new FormData();
    fd.append("project_id", projectId);
    fd.append("file", file);
    if (opts?.remove_salts !== undefined)
      fd.append("remove_salts", String(opts.remove_salts));
    if (opts?.generate_3d !== undefined)
      fd.append("generate_3d", String(opts.generate_3d));
    return apiFetch<BatchUploadResponse>("/molecules/upload/sdf", {
      method: "POST",
      body: fd,
    });
  },
  uploadCsv: (
    projectId: string,
    file: File,
    opts?: { smiles_column?: string; name_column?: string },
  ) => {
    const fd = new FormData();
    fd.append("project_id", projectId);
    fd.append("file", file);
    if (opts?.smiles_column) fd.append("smiles_column", opts.smiles_column);
    if (opts?.name_column) fd.append("name_column", opts.name_column);
    return apiFetch<BatchUploadResponse>("/molecules/upload/csv", {
      method: "POST",
      body: fd,
    });
  },
};

// --- Datasets ---
export const datasetsApi = {
  seed: (data: DatasetSeedRequest) =>
    apiFetch<DatasetResponse>("/datasets/seed", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  upload: (projectId: string, file: File, meta: Record<string, string>) => {
    const fd = new FormData();
    fd.append("project_id", projectId);
    fd.append("file", file);
    Object.entries(meta).forEach(([k, v]) => fd.append(k, v));
    return apiFetch<DatasetResponse>("/datasets/upload", {
      method: "POST",
      body: fd,
    });
  },
  list: (projectId: string) =>
    apiFetch<DatasetResponse[]>(
      `/datasets?project_id=${encodeURIComponent(projectId)}`,
    ),
  get: (id: string) => apiFetch<DatasetResponse>(`/datasets/${id}`),
  split: (datasetId: string, data: DatasetSplitRequest) =>
    apiFetch<DatasetSplitResponse>(`/datasets/${datasetId}/split`, {
      method: "POST",
      body: JSON.stringify(data),
    }),
};

// --- Training ---
export const trainingApi = {
  trainBioFusion: (data: TrainBioFusionRequest) =>
    apiFetch<TrainBioFusionResponse>("/training/biofusion", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  trainBaselines: (data: TrainBaselinesRequest) =>
    apiFetch<ExperimentRunResponse>("/training/baselines", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  runAblations: (data: RunAblationRequest) =>
    apiFetch<ExperimentRunResponse>("/training/ablations", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  runHpo: (params: {
    project_id: string;
    dataset_id: string;
    split_id?: string;
    n_trials?: number;
    seed?: number;
  }) => {
    const qs = new URLSearchParams({
      project_id: params.project_id,
      dataset_id: params.dataset_id,
      n_trials: String(params.n_trials ?? 3),
      seed: String(params.seed ?? 42),
    });
    if (params.split_id) qs.set("split_id", params.split_id);
    return apiFetch<ExperimentRunResponse>(`/training/hpo?${qs.toString()}`, {
      method: "POST",
    });
  },
  listExperiments: (projectId: string) =>
    apiFetch<ExperimentRunResponse[]>(
      `/training/experiments?project_id=${encodeURIComponent(projectId)}`,
    ),
  listModels: (projectId: string) =>
    apiFetch<ModelArtifactResponse[]>(
      `/training/models?project_id=${encodeURIComponent(projectId)}`,
    ),
  updateModelStage: (
    modelId: string,
    data: { stage: string; is_validated?: boolean },
  ) =>
    apiFetch<ModelArtifactResponse>(`/training/models/${modelId}/stage`, {
      method: "PATCH",
      body: JSON.stringify(data),
    }),
};

// --- Predictions ---
export const predictionsApi = {
  predict: (data: PredictSingleRequest) =>
    apiFetch<PredictionResponse>("/predictions/predict", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  batch: (data: PredictBatchRequest) =>
    apiFetch<PredictionResponse[]>("/predictions/batch", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  list: (projectId: string, limit = 50) =>
    apiFetch<PredictionResponse[]>(
      `/predictions?project_id=${encodeURIComponent(projectId)}&limit=${limit}`,
    ),
};

// --- Explainability ---
export const explainabilityApi = {
  explain: (data: ExplainRequest) =>
    apiFetch<ExplanationResponse>("/explainability/explain", {
      method: "POST",
      body: JSON.stringify(data),
    }),
};

// --- Knowledge Graph ---
export const knowledgeGraphApi = {
  snapshot: (limitNodes = 60) =>
    apiFetch<KGSnapshotResponse>(
      `/knowledge-graph/snapshot?limit_nodes=${limitNodes}`,
    ),
  query: (data: KGQueryRequest) =>
    apiFetch<KGQueryResponse>("/knowledge-graph/query", {
      method: "POST",
      body: JSON.stringify(data),
    }),
};

// --- Generative ---
export const generativeApi = {
  optimize: (data: OptimizeMoleculeRequest) =>
    apiFetch<OptimizationRunResponse>("/generative/optimize", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  listRuns: (projectId: string) =>
    apiFetch<OptimizationRunResponse[]>(
      `/generative/runs?project_id=${encodeURIComponent(projectId)}`,
    ),
};

// --- Agents ---
export const agentsApi = {
  createRun: (data: AgentRunCreateRequest) =>
    apiFetch<AgentRunResponse>("/agents/runs", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  getRun: (runId: string) => apiFetch<AgentRunResponse>(`/agents/runs/${runId}`),
  listRuns: (projectId: string) =>
    apiFetch<AgentRunResponse[]>(
      `/agents/runs?project_id=${encodeURIComponent(projectId)}`,
    ),
  approve: (runId: string, data: { approved: boolean; notes?: string }) =>
    apiFetch<AgentRunResponse>(`/agents/runs/${runId}/approve`, {
      method: "POST",
      body: JSON.stringify(data),
    }),
  streamWithFetch: async (
    runId: string,
    onEvent: (event: string, data: unknown) => void,
    signal?: AbortSignal,
  ) => {
    const token = getAccessToken();
    const res = await fetch(`${API_V1}/agents/runs/${runId}/stream`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      signal,
    });
    if (!res.ok || !res.body) return;
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        let eventName = "message";
        let dataLine = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (dataLine) {
          try {
            onEvent(eventName, JSON.parse(dataLine));
          } catch {
            onEvent(eventName, dataLine);
          }
        }
      }
    }
  },
};

// --- Active Learning ---
export const activeLearningApi = {
  propose: (data: ActiveLearningProposeRequest) =>
    apiFetch<ActiveLearningBatchResponse>("/active-learning/propose", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  submitMeasurement: (data: ExperimentalMeasurementRequest) =>
    apiFetch<Record<string, unknown>>("/active-learning/measurements", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  compare: (params: {
    project_id: string;
    champion_model_id: string;
    challenger_model_id: string;
  }) =>
    apiFetch<ComparisonResponse>(
      `/active-learning/compare?project_id=${encodeURIComponent(params.project_id)}&champion_model_id=${encodeURIComponent(params.champion_model_id)}&challenger_model_id=${encodeURIComponent(params.challenger_model_id)}`,
    ),
};

// --- Jobs ---
export const jobsApi = {
  list: (projectId: string) =>
    apiFetch<JobResponse[]>(
      `/jobs?project_id=${encodeURIComponent(projectId)}`,
    ),
  get: (jobId: string) => apiFetch<JobResponse>(`/jobs/${jobId}`),
};

// --- System ---
export const systemApi = {
  health: () =>
    fetch(`${API_BASE}/health`).then((r) =>
      r.json() as Promise<{ status: string; service: string; environment: string }>,
    ),
  ready: () =>
    fetch(`${API_BASE}/ready`).then((r) =>
      r.json() as Promise<{
        status: string;
        database_url_scheme: string;
        neo4j_enabled: boolean;
        celery_enabled: boolean;
      }>,
    ),
};

export { API_BASE, API_V1 };

// ======== Types ========

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  user: UserResponse;
}

export interface UserResponse {
  id: string;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
  created_at: string;
}

export interface ProjectResponse {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  isolation_mode: string;
  created_at: string;
}

export interface MoleculeParseRequest {
  project_id: string;
  smiles?: string;
  molblock?: string;
  name?: string;
  remove_salts?: boolean;
  neutralize_charges?: boolean;
  generate_3d?: boolean;
  num_conformers?: number;
  include_mordred?: boolean;
}

export interface StructurePreview {
  standardized_smiles: string;
  molecular_formula: string;
  descriptors: Record<string, number>;
  conformers: MoleculeDetailResponse["conformers_json"];
}

export interface MoleculeSummaryResponse {
  id: string;
  project_id: string;
  name: string | null;
  original_smiles: string;
  canonical_smiles: string;
  standardized_smiles: string;
  inchikey: string;
  murcko_scaffold: string | null;
  molecular_formula: string | null;
  molecular_weight: number | null;
  logp: number | null;
  tpsa: number | null;
  qed: number | null;
  sa_score: number | null;
  formal_charge: number | null;
  stereocenters_count: number;
  has_salts_removed: boolean;
  created_at: string;
}

export interface MoleculeDetailResponse extends MoleculeSummaryResponse {
  inchi: string | null;
  hbd: number | null;
  hba: number | null;
  rotatable_bonds: number | null;
  num_rings: number | null;
  aromatic_rings: number | null;
  standardization_log: Array<Record<string, unknown>>;
  descriptors_json: Record<string, unknown>;
  fingerprints_json: Record<string, unknown>;
  conformers_json: Array<{
    rank?: number;
    conformer_id?: number;
    energy_kcal_mol?: number;
    sdf_block?: string;
    provenance?: string;
  }>;
  graph_summary_json: Record<string, unknown>;
}

export interface BatchUploadResponse {
  created_count: number;
  duplicate_count: number;
  error_count: number;
  molecules: MoleculeSummaryResponse[];
  errors: Array<Record<string, unknown>>;
}

export interface DatasetSeedRequest {
  project_id: string;
  source_type?: "curated_adme" | "tdc" | "tdc_multitask";
  tdc_name?: string;
  name?: string;
  version?: string;
  max_records?: number;
}

export interface DatasetSplitRequest {
  split_method?: "scaffold" | "stratified_random" | "nested_cv";
  val_ratio?: number;
  test_ratio?: number;
  seed?: number;
  stratify_field?: string;
}

export interface DatasetResponse {
  id: string;
  project_id: string;
  name: string;
  version: string;
  source: string;
  license: string;
  endpoint_name: string;
  endpoint_type: string;
  measurement_units: string;
  species: string;
  num_records: number;
  num_valid: number;
  num_duplicates: number;
  num_conflicts: number;
  num_missing_labels: number;
  content_hash: string;
  is_immutable: boolean;
  created_at: string;
}

export interface DatasetSplitResponse {
  id: string;
  dataset_id: string;
  split_method: string;
  seed: number;
  train_count: number;
  val_count: number;
  test_count: number;
  leakage_check_passed: boolean;
  leakage_report_json: Record<string, unknown>;
  created_at: string;
}

export interface TrainBioFusionRequest {
  project_id: string;
  dataset_id: string;
  split_id?: string;
  model_name?: string;
  version?: string;
  epochs?: number;
  lr?: number;
  d_model?: number;
  fusion_mode?: "cross_attention" | "weighted_avg" | "concat";
  graph_arch?: "graph_transformer" | "gat" | "mpnn";
  use_pretrained_hf?: boolean;
  use_focal?: boolean;
  seed?: number;
  run_async?: boolean;
}

export interface TrainBioFusionResponse {
  job_id: string;
  experiment_id: string;
  model_id?: string;
  status: string;
  metrics?: Record<string, unknown>;
}

export interface TrainBaselinesRequest {
  project_id: string;
  dataset_id: string;
  split_id?: string;
  endpoint?: string;
  model_names?: string[];
  seed?: number;
}

export interface RunAblationRequest {
  project_id: string;
  dataset_id: string;
  split_id?: string;
  epochs?: number;
  seed?: number;
}

export interface ModelArtifactResponse {
  id: string;
  project_id: string;
  name: string;
  version: string;
  architecture_type: string;
  stage: string;
  dataset_id: string | null;
  dataset_version: string | null;
  config_json: Record<string, unknown>;
  metrics_json: Record<string, unknown>;
  is_validated: boolean;
  mlflow_run_id: string | null;
  created_at: string;
}

export interface ExperimentRunResponse {
  id: string;
  project_id: string;
  dataset_id: string | null;
  model_id: string | null;
  run_type: string;
  status: string;
  config_json: Record<string, unknown>;
  metrics_json: Record<string, unknown>;
  ablation_results_json: Record<string, unknown>;
  learning_curves_json: Array<Record<string, unknown>>;
  created_at: string;
}

export interface PredictSingleRequest {
  project_id: string;
  model_id: string;
  molecule_id?: string;
  smiles?: string;
  physiological_params?: {
    dose_mg_norm?: number;
    solubility_enhancer?: number;
    gastric_ph_norm?: number;
    transit_time_norm?: number;
    hepatic_qh_norm?: number;
  };
  use_mc_dropout?: boolean;
  available_modalities?: [boolean, boolean, boolean, boolean];
}

export interface PredictBatchRequest {
  project_id: string;
  model_id: string;
  molecule_ids?: string[];
  smiles_list?: string[];
  use_mc_dropout?: boolean;
}

export interface PredictionOutputs {
  hia_prob: number;
  hia_prob_uncalibrated?: number;
  hia_binary: number;
  hia_continuous_pct: number | null;
  hob_continuous_pct: number | null;
  continuous_hia_supported?: boolean;
  continuous_hob_supported?: boolean;
  continuous_hia_status?: string;
  continuous_hob_status?: string;
  hob_20_prob: number;
  hob_20_binary: number;
  hob_50_prob: number;
  hob_50_binary: number;
  solubility_logs: number | null;
  permeability_logpapp: number | null;
  pgp_inhibition_prob: number | null;
  metabolism_prob: number | null;
  decision_thresholds?: {
    hia_binary: number;
    hob_20: number;
    hob_50: number;
  };
  calibration_applied?: boolean;
}

export interface PKFactors {
  fa: number | null;
  fg: number | null;
  fh: number | null;
  f_total: number | null;
  mechanistic_latent_unvalidated?: boolean;
  disclaimer: string;
}

export interface BioMoEWeights {
  utilization: Record<string, number | null>;
  expert_validation_status: Record<string, boolean>;
}

export interface UncertaintyData {
  epistemic_hia_std: number | null;
  epistemic_hob_prob_std?: number | null;
  epistemic_hob_std: number | null;
  aleatoric_hia_std: number | null;
  aleatoric_hob_std: number | null;
  aleatoric_status?: string;
  calibration_applied?: boolean;
  execution_device?: string | null;
  conformer_mode?: string | null;
  hob_conformal_interval: {
    lower: number | null;
    upper: number | null;
    half_width: number | null;
    target_coverage: number;
    n_calibration?: number;
    method: string;
    available?: boolean;
    reason?: string | null;
  };
  hia_conformal_set: {
    prediction_set: number[];
    is_ambiguous: boolean;
    confidence_level: number;
    threshold?: number;
    n_calibration?: number;
    method?: string;
    calibrated?: boolean;
  };
  hob20_conformal_set?: {
    prediction_set: number[];
    is_ambiguous: boolean;
    confidence_level: number;
    threshold?: number;
    n_calibration?: number;
    method?: string;
    calibrated?: boolean;
  } | null;
}

export interface ApplicabilityDomain {
  status: "in_domain" | "warning_boundary" | "out_of_domain";
  should_abstain: boolean;
  max_tanimoto: number;
  mean_top3_tanimoto: number;
  is_novel_scaffold: boolean;
  embedding_ood_zscore: number;
  ood_score: number;
  warnings: string[];
  nearest_neighbors: Array<Record<string, unknown>>;
}

export interface PredictionResponse {
  id: string;
  project_id: string;
  molecule_id: string;
  model_id: string;
  outputs_json: PredictionOutputs;
  pk_factors_json: PKFactors;
  biomoe_weights_json: BioMoEWeights;
  modality_weights_json: Record<string, number>;
  uncertainty_json: UncertaintyData;
  applicability_domain_json: ApplicabilityDomain;
  warnings_json: string[];
  created_at: string;
}

export interface ExplainRequest {
  project_id: string;
  model_id: string;
  molecule_id: string;
  prediction_id?: string;
  target?: string;
  include_shap?: boolean;
  include_counterfactuals?: boolean;
}

export interface ExplanationResponse {
  id: string;
  project_id: string;
  molecule_id: string;
  prediction_id: string | null;
  atom_attributions_json: Array<{
    raw_attribution?: number;
    normalized_importance?: number;
    atom_idx?: number;
    symbol?: string;
    attribution?: number;
    score?: number;
  }>;
  bond_attributions_json: Array<Record<string, unknown>>;
  shap_values_json: Array<{
    feature?: string;
    shap_value?: number | null;
    abs_importance?: number | null;
    raw_value?: number | null;
    value?: number | null;
    association_note?: string;
  }>;
  substructure_attributions_json: Array<{
    substructure_smiles?: string;
    mean_importance?: number | null;
    atom_indices?: number[];
    smiles?: string;
    smarts?: string;
    attribution?: number | null;
    label?: string;
  }>;
  counterfactuals_json: Array<{
    smiles?: string;
    transformation?: string;
    tanimoto_similarity?: number | null;
    hia_prob?: number | null;
    delta_hia_prob?: number | null;
    hob_20_prob?: number | null;
    delta_hob_20_prob?: number | null;
    hob_continuous_pct?: number | null;
    delta_hob_pct?: number | null;
    similarity?: number | null;
  }>;
  similar_molecules_json: Array<Record<string, unknown>>;
  highlighted_svg: string | null;
  created_at: string;
}

export interface KGQueryRequest {
  smiles: string;
  exclude_inchikeys?: string[];
  include_hypotheses?: boolean;
}

export interface KGSnapshotResponse {
  backend: string;
  num_nodes: number;
  num_edges: number;
  nodes: Array<{ id: string; label?: string; type?: string; [k: string]: unknown }>;
  edges: Array<{
    source: string;
    target: string;
    relation?: string;
    evidence_type?: string;
    confidence?: number;
    [k: string]: unknown;
  }>;
}

export interface KGQueryResponse {
  backend: string;
  inchikey: string;
  leakage_guard_active: boolean;
  matched_substructures: Array<Record<string, unknown>>;
  evidence_paths: Array<Record<string, unknown>>;
  hypothesis_paths: Array<Record<string, unknown>>;
  direct_molecule_records: Array<Record<string, unknown>>;
}

export interface OptimizeMoleculeRequest {
  project_id: string;
  model_id: string;
  seed_molecule_id: string;
  generations?: number;
  population_size?: number;
  min_similarity?: number;
  max_sa_score?: number;
}

export interface OptimizationRunResponse {
  id: string;
  project_id: string;
  seed_molecule_id: string;
  model_id: string;
  pareto_front_json: Array<CandidateMolecule>;
  all_candidates_json: Array<CandidateMolecule>;
  status: string;
  created_at: string;
}

export interface CandidateMolecule {
  smiles: string;
  qed?: number;
  sa_score?: number;
  similarity?: number;
  hob_uncertainty_penalized?: number;
  hia_prob?: number;
  hob_20_prob?: number;
  hob_continuous_pct?: number;
  metabolic_stability?: number;
  synthesizability?: number;
  on_pareto_front?: boolean;
  pareto_rank?: number;
  structural_alerts?: string[];
  ad_status?: string;
  [k: string]: unknown;
}

export interface AgentRunCreateRequest {
  project_id: string;
  model_id: string;
  smiles: string;
  goal?: string;
  require_human_approval?: boolean;
  run_design_optimization?: boolean;
}

export interface AgentRunResponse {
  id: string;
  project_id: string;
  user_id: string;
  goal: string;
  status: string;
  current_node: string;
  timeline_json: Array<{ agent?: string; summary?: string; timestamp?: string }>;
  citations_json: Array<Record<string, unknown>>;
  approval_request_json: Record<string, unknown> | null;
  approved_by: string | null;
  report_markdown: string | null;
  report_json: Record<string, unknown> | null;
  analysis_json: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface ActiveLearningProposeRequest {
  project_id: string;
  model_id: string;
  dataset_id?: string;
  candidate_smiles: string[];
  top_k?: number;
}

export interface ActiveLearningBatchResponse {
  id: string;
  project_id: string;
  model_id: string;
  status: string;
  candidates: Array<Record<string, unknown>>;
}

export interface ExperimentalMeasurementRequest {
  project_id: string;
  molecule_id: string;
  dataset_id?: string;
  endpoint_name: string;
  measured_value: number;
  units?: string;
  assay_conditions?: string;
}

export interface ComparisonResponse {
  champion_value: number;
  challenger_value: number;
  delta: number;
  promote_recommended: boolean;
}

export interface JobResponse {
  id: string;
  project_id: string;
  job_type: string;
  status: string;
  progress: number;
  result_json: Record<string, unknown> | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}
