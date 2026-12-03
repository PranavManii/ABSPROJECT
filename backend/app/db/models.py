"""Complete relational & vector ORM schema for PharmaIntelligence."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, PortableVector, TimestampMixin, new_uuid


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="researcher", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    api_keys: Mapped[list[APIKey]] = relationship(back_populates="user", cascade="all, delete-orphan")


class APIKey(Base, TimestampMixin):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped[User] = relationship(back_populates="api_keys")


class Project(Base, TimestampMixin):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    isolation_mode: Mapped[str] = mapped_column(String(32), default="strict", nullable=False)

    members: Mapped[list[ProjectMember]] = relationship(back_populates="project", cascade="all, delete-orphan")


class ProjectMember(Base, TimestampMixin):
    __tablename__ = "project_members"
    __table_args__ = (UniqueConstraint("project_id", "user_id", name="uq_project_member"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(32), default="researcher", nullable=False)

    project: Mapped[Project] = relationship(back_populates="members")


class Molecule(Base, TimestampMixin):
    __tablename__ = "molecules"
    __table_args__ = (
        Index("ix_molecules_project_inchikey", "project_id", "inchikey"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    original_input: Mapped[str] = mapped_column(Text, nullable=False)
    input_format: Mapped[str] = mapped_column(String(32), default="smiles", nullable=False)
    original_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    standardized_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    inchi: Mapped[str | None] = mapped_column(Text, nullable=True)
    inchikey: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    murcko_scaffold: Mapped[str | None] = mapped_column(Text, nullable=True)
    molecular_formula: Mapped[str | None] = mapped_column(String(128), nullable=True)
    molecular_weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    logp: Mapped[float | None] = mapped_column(Float, nullable=True)
    tpsa: Mapped[float | None] = mapped_column(Float, nullable=True)
    hbd: Mapped[int | None] = mapped_column(Integer, nullable=True)
    hba: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rotatable_bonds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    formal_charge: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_rings: Mapped[int | None] = mapped_column(Integer, nullable=True)
    aromatic_rings: Mapped[int | None] = mapped_column(Integer, nullable=True)
    qed: Mapped[float | None] = mapped_column(Float, nullable=True)
    sa_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    stereocenters_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    has_salts_removed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    standardization_log: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    descriptors_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    fingerprints_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    conformers_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    graph_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    embedding_vector: Mapped[list[float] | None] = mapped_column(PortableVector(256), nullable=True)


class Dataset(Base, TimestampMixin):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[str] = mapped_column(String(64), default="1.0.0", nullable=False)
    source: Mapped[str] = mapped_column(String(255), nullable=False)
    license: Mapped[str] = mapped_column(String(128), default="CC-BY-4.0 / Research", nullable=False)
    endpoint_name: Mapped[str] = mapped_column(String(128), nullable=False)
    endpoint_type: Mapped[str] = mapped_column(String(64), nullable=False)
    measurement_units: Mapped[str] = mapped_column(String(64), default="dimensionless", nullable=False)
    assay_conditions: Mapped[str | None] = mapped_column(Text, nullable=True)
    species: Mapped[str] = mapped_column(String(64), default="Homo sapiens", nullable=False)
    experimental_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    num_records: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    num_valid: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    num_duplicates: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    num_conflicts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    num_missing_labels: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    file_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_immutable: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    records: Mapped[list[DatasetRecord]] = relationship(back_populates="dataset", cascade="all, delete-orphan")


class DatasetRecord(Base, TimestampMixin):
    __tablename__ = "dataset_records"
    __table_args__ = (
        Index("ix_dataset_records_ds_inchikey", "dataset_id", "inchikey"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    molecule_id: Mapped[str | None] = mapped_column(ForeignKey("molecules.id", ondelete="SET NULL"), nullable=True)
    compound_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    smiles: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    inchikey: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    murcko_scaffold: Mapped[str | None] = mapped_column(Text, nullable=True)
    split_group: Mapped[str | None] = mapped_column(String(32), nullable=True)

    target_hia_binary: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_hia_continuous: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_hob_continuous: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_hob_20: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_hob_50: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_solubility: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_permeability: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_pgp: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_metabolism: Mapped[int | None] = mapped_column(Integer, nullable=True)

    assay_metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    has_conflict: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    dataset: Mapped[Dataset] = relationship(back_populates="records")


class DatasetSplit(Base, TimestampMixin):
    __tablename__ = "dataset_splits"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    split_method: Mapped[str] = mapped_column(String(64), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    train_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    val_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    test_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    leakage_check_passed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    leakage_report_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    split_assignments_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class ModelArtifact(Base, TimestampMixin):
    __tablename__ = "model_artifacts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[str] = mapped_column(String(64), default="1.0.0", nullable=False)
    architecture_type: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(32), default="experimental", nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    dataset_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    calibration_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_validated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    parent_model_id: Mapped[str | None] = mapped_column(String(36), nullable=True)


class ExperimentRun(Base, TimestampMixin):
    __tablename__ = "experiment_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    model_id: Mapped[str | None] = mapped_column(ForeignKey("model_artifacts.id", ondelete="SET NULL"), nullable=True)
    run_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    ablation_results_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    learning_curves_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class PredictionRecord(Base, TimestampMixin):
    __tablename__ = "prediction_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    molecule_id: Mapped[str] = mapped_column(ForeignKey("molecules.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id", ondelete="CASCADE"), nullable=False, index=True)
    outputs_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    pk_factors_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    biomoe_weights_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    modality_weights_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    uncertainty_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    applicability_domain_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    warnings_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)


class ExplanationRecord(Base, TimestampMixin):
    __tablename__ = "explanation_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    prediction_id: Mapped[str | None] = mapped_column(ForeignKey("prediction_records.id", ondelete="SET NULL"), nullable=True)
    molecule_id: Mapped[str] = mapped_column(ForeignKey("molecules.id", ondelete="CASCADE"), nullable=False, index=True)
    atom_attributions_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    bond_attributions_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    shap_values_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    substructure_attributions_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    counterfactuals_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    similar_molecules_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    highlighted_svg: Mapped[str | None] = mapped_column(Text, nullable=True)


class OptimizationRun(Base, TimestampMixin):
    __tablename__ = "optimization_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    seed_molecule_id: Mapped[str] = mapped_column(ForeignKey("molecules.id", ondelete="CASCADE"), nullable=False)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id", ondelete="CASCADE"), nullable=False)
    objectives_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    constraints_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    pareto_front_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    all_candidates_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)


class AgentRun(Base, TimestampMixin):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="running", nullable=False)
    current_node: Mapped[str] = mapped_column(String(64), default="start", nullable=False)
    state_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    timeline_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    approval_request_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    approved_by: Mapped[str | None] = mapped_column(String(36), nullable=True)
    report_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    report_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class ActiveLearningBatch(Base, TimestampMixin):
    __tablename__ = "active_learning_batches"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id", ondelete="CASCADE"), nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    acquisition_strategy: Mapped[str] = mapped_column(String(64), default="uncertainty_diversity", nullable=False)
    candidates_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="proposed", nullable=False)


class ExperimentalMeasurement(Base, TimestampMixin):
    __tablename__ = "experimental_measurements"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    molecule_id: Mapped[str] = mapped_column(ForeignKey("molecules.id", ondelete="CASCADE"), nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    endpoint_name: Mapped[str] = mapped_column(String(64), nullable=False)
    measured_value: Mapped[float] = mapped_column(Float, nullable=False)
    units: Mapped[str] = mapped_column(String(64), nullable=False)
    assay_conditions: Mapped[str | None] = mapped_column(Text, nullable=True)
    verified_by: Mapped[str] = mapped_column(String(36), nullable=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    promoted_to_training: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class BackgroundJob(Base, TimestampMixin):
    __tablename__ = "background_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    celery_task_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class AuditLog(Base, TimestampMixin):
    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    project_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
