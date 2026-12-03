"""Dataset registry, splitting, training, and benchmarking schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class DatasetSeedRequest(BaseModel):
    project_id: str
    source_type: Literal["curated_adme", "tdc", "tdc_multitask"] = "curated_adme"
    tdc_name: str | None = None
    name: str = "Curated_ADME_Benchmark"
    version: str = "1.0.0"
    # Caps merged TDC rows for interactive training; 0 keeps the full table.
    max_records: int | None = Field(default=0, ge=0, le=10000)


class DatasetSplitRequest(BaseModel):
    split_method: Literal["stratified_random", "scaffold", "nested_cv"] = "scaffold"
    val_ratio: float = Field(default=0.15, ge=0.05, le=0.4)
    test_ratio: float = Field(default=0.15, ge=0.05, le=0.4)
    seed: int = 42
    stratify_field: str = "target_hia_binary"


class DatasetResponse(BaseModel):
    id: str
    project_id: str
    name: str
    version: str
    source: str
    license: str
    endpoint_name: str
    endpoint_type: str
    measurement_units: str
    species: str
    num_records: int
    num_valid: int
    num_duplicates: int
    num_conflicts: int
    num_missing_labels: int
    content_hash: str
    is_immutable: bool
    created_at: datetime


class DatasetSplitResponse(BaseModel):
    id: str
    dataset_id: str
    split_method: str
    seed: int
    train_count: int
    val_count: int
    test_count: int
    leakage_check_passed: bool
    leakage_report_json: dict[str, Any]
    created_at: datetime


class TrainBioFusionRequest(BaseModel):
    project_id: str
    dataset_id: str
    split_id: str | None = None
    model_name: str = "BioFusion-MoE"
    version: str = "1.0.0"
    epochs: int = Field(default=20, ge=2, le=200)
    lr: float = Field(default=0.0015, gt=0.0, le=0.1)
    d_model: int = Field(default=96, ge=32, le=512)
    fusion_mode: Literal["cross_attention", "weighted_avg", "concat"] = "cross_attention"
    graph_arch: Literal["graph_transformer", "gat", "mpnn"] = "graph_transformer"
    use_pretrained_hf: bool = False
    use_focal: bool = False
    seed: int = 42
    run_async: bool = False


class TrainBaselinesRequest(BaseModel):
    project_id: str
    dataset_id: str
    split_id: str | None = None
    endpoint: str = "target_hia_binary"
    model_names: list[str] | None = None
    seed: int = 42


class RunAblationRequest(BaseModel):
    project_id: str
    dataset_id: str
    split_id: str | None = None
    epochs: int = Field(default=12, ge=2, le=100)
    seed: int = 42


class ModelStageUpdateRequest(BaseModel):
    stage: Literal["experimental", "staging", "production", "archived"]
    is_validated: bool = True


class ModelArtifactResponse(BaseModel):
    id: str
    project_id: str
    name: str
    version: str
    architecture_type: str
    stage: str
    dataset_id: str | None
    dataset_version: str | None
    config_json: dict[str, Any]
    metrics_json: dict[str, Any]
    is_validated: bool
    mlflow_run_id: str | None
    created_at: datetime


class ExperimentRunResponse(BaseModel):
    id: str
    project_id: str
    dataset_id: str | None
    model_id: str | None
    run_type: str
    status: str
    config_json: dict[str, Any]
    metrics_json: dict[str, Any]
    ablation_results_json: dict[str, Any]
    learning_curves_json: list[dict[str, Any]]
    created_at: datetime
