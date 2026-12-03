"""Model Training, OralAbsPredict Baseline Benchmarking, Ablations, Optuna HPO, and Registry endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, record_audit_log, require_permission, require_project_access
from app.core.config import get_settings
from app.core.exceptions import NotFoundError, ValidationError
from app.db.models import (
    BackgroundJob,
    Dataset,
    DatasetRecord,
    DatasetSplit,
    ExperimentRun,
    ModelArtifact,
    User,
)
from app.db.session import get_db
from app.ml.baselines import run_baseline_benchmark
from app.ml.trainer import run_ablation_suite, run_optuna_hpo
from app.schemas.training import (
    ExperimentRunResponse,
    ModelArtifactResponse,
    ModelStageUpdateRequest,
    RunAblationRequest,
    TrainBaselinesRequest,
    TrainBioFusionRequest,
)
from app.workers.tasks import celery_train_biofusion_task, execute_training_job

router = APIRouter(prefix="/training", tags=["Training & Model Registry"])


def _load_split_records(
    db: Session, dataset_id: str, split_id: str | None
) -> tuple[list[DatasetRecord], list[DatasetRecord], list[DatasetRecord]]:
    records = db.query(DatasetRecord).filter(DatasetRecord.dataset_id == dataset_id).all()
    if len(records) < 6:
        raise ValidationError("Dataset needs at least 6 records to train.")
    rec_map = {r.id: r for r in records}
    split_obj = (
        db.query(DatasetSplit).filter(DatasetSplit.id == split_id).first()
        if split_id
        else db.query(DatasetSplit)
        .filter(DatasetSplit.dataset_id == dataset_id)
        .order_by(DatasetSplit.created_at.desc())
        .first()
    )
    if split_obj and split_obj.split_assignments_json:
        a = split_obj.split_assignments_json
        return (
            [rec_map[rid] for rid in a.get("train", []) if rid in rec_map],
            [rec_map[rid] for rid in a.get("val", []) if rid in rec_map],
            [rec_map[rid] for rid in a.get("test", []) if rid in rec_map],
        )
    n = len(records)
    t1, t2 = max(1, int(n * 0.7)), max(2, int(n * 0.85))
    return records[:t1], records[t1:t2], records[t2:]


@router.post("/biofusion", status_code=201)
def train_biofusion(
    payload: TrainBioFusionRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_permission("train")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    ds = db.query(Dataset).filter(Dataset.id == payload.dataset_id, Dataset.project_id == payload.project_id).first()
    if not ds:
        raise NotFoundError(f"Dataset '{payload.dataset_id}' not found in project.")

    train_cfg = {
        "epochs": payload.epochs,
        "lr": payload.lr,
        "d_model": payload.d_model,
        "fusion_mode": payload.fusion_mode,
        "graph_arch": payload.graph_arch,
        "use_pretrained_hf": payload.use_pretrained_hf,
        "use_focal": payload.use_focal,
        "seed": payload.seed,
    }
    exp = ExperimentRun(
        project_id=payload.project_id,
        dataset_id=payload.dataset_id,
        run_type="biofusion_moe",
        status="queued",
        config_json=train_cfg,
    )
    job = BackgroundJob(
        project_id=payload.project_id,
        user_id=user.id,
        job_type="train_biofusion_moe",
        status="queued",
        progress=0.0,
    )
    db.add(exp)
    db.add(job)
    db.commit()
    db.refresh(exp)
    db.refresh(job)

    kwargs: dict[str, Any] = {
        "job_id": job.id,
        "experiment_id": exp.id,
        "project_id": payload.project_id,
        "dataset_id": payload.dataset_id,
        "split_id": payload.split_id,
        "model_name": payload.model_name,
        "version": payload.version,
        "train_config": train_cfg,
    }

    settings = get_settings()
    if payload.run_async and settings.use_celery:
        task = celery_train_biofusion_task.delay(**kwargs)
        job.celery_task_id = task.id
        db.commit()
        return {"job_id": job.id, "experiment_id": exp.id, "status": "queued"}
    elif payload.run_async:
        background_tasks.add_task(execute_training_job, **kwargs)
        return {"job_id": job.id, "experiment_id": exp.id, "status": "queued"}
    else:
        execute_training_job(**kwargs)
        db.refresh(exp)
        db.refresh(job)
        return {
            "job_id": job.id,
            "experiment_id": exp.id,
            "model_id": exp.model_id,
            "status": exp.status,
            "metrics": exp.metrics_json,
        }


@router.post("/baselines", response_model=ExperimentRunResponse, status_code=201)
def train_baselines(
    payload: TrainBaselinesRequest,
    user: User = Depends(require_permission("train")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    train_recs, val_recs, test_recs = _load_split_records(db, payload.dataset_id, payload.split_id)

    tr_all = [r for r in (train_recs + val_recs) if getattr(r, payload.endpoint, None) is not None]
    te_all = [r for r in test_recs if getattr(r, payload.endpoint, None) is not None]
    if len(tr_all) < 4 or len(te_all) < 2:
        raise ValidationError(f"Insufficient labeled samples for endpoint '{payload.endpoint}'.")

    smiles_tr = [r.canonical_smiles for r in tr_all]
    y_tr = np.asarray([int(getattr(r, payload.endpoint)) for r in tr_all])
    smiles_te = [r.canonical_smiles for r in te_all]
    y_te = np.asarray([int(getattr(r, payload.endpoint)) for r in te_all])

    bench = run_baseline_benchmark(
        smiles_train=smiles_tr,
        y_train=y_tr,
        smiles_test=smiles_te,
        y_test=y_te,
        endpoint=payload.endpoint,
        model_names=payload.model_names,
        seed=payload.seed,
    )

    exp = ExperimentRun(
        project_id=payload.project_id,
        dataset_id=payload.dataset_id,
        run_type="baseline",
        status="completed",
        config_json={"endpoint": payload.endpoint, "models": payload.model_names, "seed": payload.seed},
        metrics_json=bench["metrics"],
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return ExperimentRunResponse.model_validate(exp, from_attributes=True)


@router.post("/ablations", response_model=ExperimentRunResponse, status_code=201)
def run_ablations(
    payload: RunAblationRequest,
    user: User = Depends(require_permission("train")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    train_recs, val_recs, test_recs = _load_split_records(db, payload.dataset_id, payload.split_id)
    settings = get_settings()
    ablation_dir = Path(settings.artifacts_dir) / "ablations" / payload.project_id

    ablation_res = run_ablation_suite(
        train_records=train_recs,
        val_records=val_recs,
        test_records=test_recs,
        artifact_root=ablation_dir,
        epochs=payload.epochs,
        seed=payload.seed,
    )
    exp = ExperimentRun(
        project_id=payload.project_id,
        dataset_id=payload.dataset_id,
        run_type="ablation",
        status="completed",
        config_json={"epochs": payload.epochs, "seed": payload.seed},
        ablation_results_json=ablation_res,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return ExperimentRunResponse.model_validate(exp, from_attributes=True)


@router.post("/hpo", response_model=ExperimentRunResponse, status_code=201)
def run_hpo(
    project_id: str,
    dataset_id: str,
    split_id: str | None = None,
    n_trials: int = 3,
    seed: int = 42,
    user: User = Depends(require_permission("train")),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    train_recs, val_recs, test_recs = _load_split_records(db, dataset_id, split_id)
    settings = get_settings()
    hpo_res = run_optuna_hpo(
        train_records=train_recs,
        val_records=val_recs,
        test_records=test_recs,
        artifact_root=Path(settings.artifacts_dir) / "hpo" / project_id,
        n_trials=n_trials,
        seed=seed,
    )
    exp = ExperimentRun(
        project_id=project_id,
        dataset_id=dataset_id,
        run_type="optuna_hpo",
        status="completed",
        config_json={"n_trials": n_trials, "seed": seed},
        metrics_json=hpo_res,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return ExperimentRunResponse.model_validate(exp, from_attributes=True)


@router.get("/experiments", response_model=list[ExperimentRunResponse])
def list_experiments(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    exps = (
        db.query(ExperimentRun)
        .filter(ExperimentRun.project_id == project_id)
        .order_by(ExperimentRun.created_at.desc())
        .all()
    )
    return [ExperimentRunResponse.model_validate(e, from_attributes=True) for e in exps]


@router.get("/models", response_model=list[ModelArtifactResponse])
def list_models(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    models = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.project_id == project_id)
        .order_by(ModelArtifact.created_at.desc())
        .all()
    )
    return [ModelArtifactResponse.model_validate(m, from_attributes=True) for m in models]


@router.patch("/models/{model_id}/stage", response_model=ModelArtifactResponse)
def update_model_stage(
    model_id: str,
    payload: ModelStageUpdateRequest,
    user: User = Depends(require_permission("promote")),
    db: Session = Depends(get_db),
):
    model = db.query(ModelArtifact).filter(ModelArtifact.id == model_id).first()
    if not model:
        raise NotFoundError(f"Model '{model_id}' not found.")
    require_project_access(model.project_id, user, db)
    prev_stage = model.stage
    model.stage = payload.stage
    model.is_validated = payload.is_validated
    db.commit()
    db.refresh(model)
    record_audit_log(
        db,
        user.id,
        model.project_id,
        "model_stage_updated",
        "model",
        model.id,
        {"from": prev_stage, "to": payload.stage},
    )
    return ModelArtifactResponse.model_validate(model, from_attributes=True)
