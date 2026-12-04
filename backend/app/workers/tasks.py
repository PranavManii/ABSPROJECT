"""Celery & BackgroundTasks execution routines for BioFusion-MoE training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.db.models import BackgroundJob, Dataset, DatasetRecord, DatasetSplit, ExperimentRun, ModelArtifact
from app.db.session import get_session_factory
from app.ml.trainer import train_biofusion_moe
from app.workers.celery_app import celery_app


def execute_training_job(
    job_id: str,
    experiment_id: str,
    project_id: str,
    dataset_id: str,
    split_id: str | None,
    model_name: str,
    version: str,
    train_config: dict[str, Any],
) -> None:
    """Execute BioFusion-MoE training and persist ModelArtifact, ExperimentRun, and BackgroundJob."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        job = db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        exp = db.query(ExperimentRun).filter(ExperimentRun.id == experiment_id).first()
        dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if not job or not exp or not dataset:
            return

        job.status = "running"
        job.progress = 0.1
        exp.status = "running"
        db.commit()

        records = db.query(DatasetRecord).filter(DatasetRecord.dataset_id == dataset_id).all()
        rec_map = {r.id: r for r in records}

        split_obj = None
        if split_id:
            split_obj = db.query(DatasetSplit).filter(DatasetSplit.id == split_id).first()
        else:
            split_obj = (
                db.query(DatasetSplit)
                .filter(DatasetSplit.dataset_id == dataset_id)
                .order_by(DatasetSplit.created_at.desc())
                .first()
            )

        if split_obj and split_obj.split_assignments_json:
            assign = split_obj.split_assignments_json
            train_recs = [rec_map[rid] for rid in assign.get("train", []) if rid in rec_map]
            val_recs = [rec_map[rid] for rid in assign.get("val", []) if rid in rec_map]
            test_recs = [rec_map[rid] for rid in assign.get("test", []) if rid in rec_map]
        else:
            n = len(records)
            t1 = max(1, int(n * 0.7))
            t2 = max(t1 + 1, int(n * 0.85))
            train_recs, val_recs, test_recs = records[:t1], records[t1:t2], records[t2:]

        settings = get_settings()
        artifact_dir = Path(settings.models_dir) / project_id / experiment_id
        result = train_biofusion_moe(
            train_records=train_recs,
            val_records=val_recs,
            test_records=test_recs,
            artifact_dir=artifact_dir,
            config=train_config,
        )

        model_art = ModelArtifact(
            project_id=project_id,
            name=model_name,
            version=version,
            architecture_type="BioFusion-MoE",
            stage="experimental",
            dataset_id=dataset_id,
            dataset_version=dataset.version,
            config_json={
                **train_config,
                "decision_thresholds": result.get("decision_thresholds", {}),
                "temperature_scalers": result.get("temperature_scalers", {}),
                "execution_device": result.get("execution_device"),
                "modality_weights": result["modality_weights"],
                "expert_utilization": result["expert_utilization"],
                "expert_validation_status": result["expert_validation_status"],
            },
            metrics_json={
                **result["metrics"],
                "decision_thresholds": result.get("decision_thresholds", {}),
                "metrics_at_tuned_threshold": result.get("metrics_tuned", {}),
            },
            calibration_json=result.get("calibration_report", {}),
            artifact_path=result["checkpoint_path"],
            mlflow_run_id=result["mlflow_run_id"],
            is_validated=True,
        )
        db.add(model_art)
        db.flush()

        exp.model_id = model_art.id
        exp.status = "completed"
        exp.metrics_json = result["metrics"]
        exp.learning_curves_json = result["learning_curves"]
        exp.mlflow_run_id = result["mlflow_run_id"]

        job.status = "completed"
        job.progress = 1.0
        job.result_json = {
            "model_id": model_art.id,
            "experiment_id": exp.id,
            "metrics": result["metrics"],
        }
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        exp = db.query(ExperimentRun).filter(ExperimentRun.id == experiment_id).first()
        if job:
            job.status = "failed"
            job.error_message = str(exc)
        if exp:
            exp.status = "failed"
            exp.error_message = str(exc)
        db.commit()
    finally:
        db.close()


@celery_app.task(name="pharmaintelligence.train_biofusion")
def celery_train_biofusion_task(**kwargs: Any) -> None:
    execute_training_job(**kwargs)
