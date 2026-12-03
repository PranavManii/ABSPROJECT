"""Active Learning & Continuous Experimental Feedback endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.active_learning.pipeline import (
    compare_champion_vs_challenger,
    select_active_learning_candidates,
)
from app.api.deps import get_current_user, record_audit_log, require_permission, require_project_access
from app.core.exceptions import NotFoundError
from app.db.models import (
    ActiveLearningBatch,
    ExperimentalMeasurement,
    ModelArtifact,
    Molecule,
    User,
)
from app.db.session import get_db
from app.ml.inference import load_checkpoint
from app.schemas.workflows import (
    ActiveLearningProposeRequest,
    ExperimentalMeasurementCreateRequest,
)

router = APIRouter(prefix="/active-learning", tags=["Active Learning"])


@router.post("/propose", status_code=201)
def propose_active_learning_batch(
    payload: ActiveLearningProposeRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    model_art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.id == payload.model_id, ModelArtifact.project_id == payload.project_id)
        .first()
    )
    if not model_art:
        raise NotFoundError(f"Model '{payload.model_id}' not found.")

    ckpt = load_checkpoint(model_art.artifact_path)
    selected = select_active_learning_candidates(
        checkpoint=ckpt,
        candidate_smiles=payload.candidate_smiles,
        top_k=payload.top_k,
    )
    batch = ActiveLearningBatch(
        project_id=payload.project_id,
        model_id=model_art.id,
        dataset_id=payload.dataset_id,
        candidates_json=selected,
        status="proposed",
    )
    db.add(batch)
    db.commit()
    db.refresh(batch)
    return {
        "id": batch.id,
        "project_id": batch.project_id,
        "model_id": batch.model_id,
        "status": batch.status,
        "candidates": batch.candidates_json,
    }


@router.post("/measurements", status_code=201)
def submit_verified_measurement(
    payload: ExperimentalMeasurementCreateRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    """Record human-verified wet-lab measurement (never accepts model predictions as ground truth)."""
    require_project_access(payload.project_id, user, db)
    mol_obj = (
        db.query(Molecule)
        .filter(Molecule.id == payload.molecule_id, Molecule.project_id == payload.project_id)
        .first()
    )
    if not mol_obj:
        raise NotFoundError(f"Molecule '{payload.molecule_id}' not found.")

    meas = ExperimentalMeasurement(
        project_id=payload.project_id,
        molecule_id=mol_obj.id,
        dataset_id=payload.dataset_id,
        endpoint_name=payload.endpoint_name,
        measured_value=payload.measured_value,
        units=payload.units,
        assay_conditions=payload.assay_conditions,
        verified_by=user.id,
        is_verified=True,
    )
    db.add(meas)
    db.commit()
    db.refresh(meas)
    record_audit_log(
        db,
        user.id,
        payload.project_id,
        "experimental_measurement_verified",
        "measurement",
        meas.id,
        {"endpoint": payload.endpoint_name, "value": payload.measured_value},
    )
    return {
        "id": meas.id,
        "molecule_id": meas.molecule_id,
        "endpoint_name": meas.endpoint_name,
        "measured_value": meas.measured_value,
        "units": meas.units,
        "is_verified": meas.is_verified,
        "verified_by": meas.verified_by,
    }


@router.get("/compare")
def compare_models(
    project_id: str,
    champion_model_id: str,
    challenger_model_id: str,
    endpoint: str = "hia_binary",
    metric: str = "roc_auc",
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    champ = db.query(ModelArtifact).filter(ModelArtifact.id == champion_model_id, ModelArtifact.project_id == project_id).first()
    chal = db.query(ModelArtifact).filter(ModelArtifact.id == challenger_model_id, ModelArtifact.project_id == project_id).first()
    if not champ or not chal:
        raise NotFoundError("Champion or challenger model not found.")
    return compare_champion_vs_challenger(
        champion_metrics=champ.metrics_json,
        challenger_metrics=chal.metrics_json,
        primary_metric=metric,
        endpoint=endpoint,
    )
