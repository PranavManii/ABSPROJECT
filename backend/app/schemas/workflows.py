"""Prediction, Explainability, Knowledge Graph, Generative, Agent, Active Learning, and Job schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class PhysiologicalParams(BaseModel):
    dose_mg_norm: float = 0.0
    solubility_enhancer: float = 0.0
    gastric_ph_norm: float = 0.0
    transit_time_norm: float = 0.0
    hepatic_qh_norm: float = 0.0


class PredictSingleRequest(BaseModel):
    project_id: str
    model_id: str
    molecule_id: str | None = None
    smiles: str | None = None
    physiological_params: PhysiologicalParams | None = None
    use_mc_dropout: bool = True
    available_modalities: tuple[bool, bool, bool, bool] = (True, True, True, True)


class PredictBatchRequest(BaseModel):
    project_id: str
    model_id: str
    molecule_ids: list[str] | None = None
    smiles_list: list[str] | None = None
    use_mc_dropout: bool = True


class PredictionResponse(BaseModel):
    id: str
    project_id: str
    molecule_id: str
    model_id: str
    outputs_json: dict[str, Any]
    pk_factors_json: dict[str, Any]
    biomoe_weights_json: dict[str, Any]
    modality_weights_json: dict[str, Any]
    uncertainty_json: dict[str, Any]
    applicability_domain_json: dict[str, Any]
    warnings_json: list[str]
    created_at: datetime


class ExplainRequest(BaseModel):
    project_id: str
    model_id: str
    molecule_id: str
    prediction_id: str | None = None
    target: str = "hia_prob"
    include_shap: bool = True
    include_counterfactuals: bool = True


class ExplanationResponse(BaseModel):
    id: str
    project_id: str
    molecule_id: str
    prediction_id: str | None
    atom_attributions_json: list[dict[str, Any]]
    bond_attributions_json: list[dict[str, Any]]
    shap_values_json: list[dict[str, Any]]
    substructure_attributions_json: list[dict[str, Any]]
    counterfactuals_json: list[dict[str, Any]]
    similar_molecules_json: list[dict[str, Any]]
    highlighted_svg: str | None
    created_at: datetime


class KGQueryRequest(BaseModel):
    smiles: str
    exclude_inchikeys: list[str] = Field(default_factory=list)
    include_hypotheses: bool = False


class OptimizeMoleculeRequest(BaseModel):
    project_id: str
    model_id: str
    seed_molecule_id: str
    generations: int = Field(default=3, ge=1, le=10)
    population_size: int = Field(default=10, ge=2, le=40)
    min_similarity: float = Field(default=0.35, ge=0.1, le=0.95)
    max_sa_score: float = Field(default=6.0, ge=2.0, le=9.5)


class OptimizationRunResponse(BaseModel):
    id: str
    project_id: str
    seed_molecule_id: str
    model_id: str
    pareto_front_json: list[dict[str, Any]]
    all_candidates_json: list[dict[str, Any]]
    status: str
    created_at: datetime


class AgentRunCreateRequest(BaseModel):
    project_id: str
    model_id: str
    smiles: str
    goal: str = "Comprehensive HIA, HOB, mechanistic PK, and optimization assessment"
    # Autonomous runs compile their report without a review stop by default.
    # Retained for API compatibility with historical, explicitly gated runs.
    require_human_approval: bool = False
    run_design_optimization: bool = False


class AgentApprovalRequest(BaseModel):
    approved: bool = True
    notes: str | None = None


class AgentRunResponse(BaseModel):
    id: str
    project_id: str
    user_id: str
    goal: str
    status: str
    current_node: str
    timeline_json: list[dict[str, Any]]
    citations_json: list[dict[str, Any]]
    approval_request_json: dict[str, Any] | None
    approved_by: str | None
    report_markdown: str | None
    report_json: dict[str, Any] | None
    # A reviewable, non-generative subset of the workflow state. This makes
    # preliminary results visible before a human approves report compilation.
    analysis_json: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class ActiveLearningProposeRequest(BaseModel):
    project_id: str
    model_id: str
    dataset_id: str | None = None
    candidate_smiles: list[str]
    top_k: int = Field(default=5, ge=1, le=50)


class ExperimentalMeasurementCreateRequest(BaseModel):
    project_id: str
    molecule_id: str
    dataset_id: str | None = None
    endpoint_name: str
    measured_value: float
    units: str = "dimensionless"
    assay_conditions: str | None = None


class JobResponse(BaseModel):
    id: str
    project_id: str
    job_type: str
    status: str
    progress: float
    result_json: dict[str, Any] | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
