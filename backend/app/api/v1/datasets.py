"""Dataset management, curation, TDC/CSV ingestion, and leak-free splitting endpoints."""

from __future__ import annotations

import csv
import io
from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_permission, require_project_access
from app.core.exceptions import NotFoundError, ValidationError
from app.datasets.loaders import load_curated_reference_rows, load_tdc_dataset
from app.datasets.registry import ingest_dataset_records
from app.datasets.tdc_loader import load_tdc_multitask_rows
from app.datasets.splitting import (
    nested_cv_splits,
    scaffold_split,
    stratified_random_split,
    verify_no_leakage,
)
from app.db.models import Dataset, DatasetRecord, DatasetSplit, User
from app.db.session import get_db
from app.schemas.training import (
    DatasetResponse,
    DatasetSeedRequest,
    DatasetSplitRequest,
    DatasetSplitResponse,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/seed", response_model=DatasetResponse, status_code=201)
def seed_dataset(
    payload: DatasetSeedRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    if payload.source_type == "tdc":
        if not payload.tdc_name:
            raise ValidationError("'tdc_name' is required when source_type='tdc'.")
        rows = load_tdc_dataset(payload.tdc_name)
        source_label = f"Therapeutics Data Commons ({payload.tdc_name})"
        endpoint_name = payload.tdc_name
        endpoint_type = "single_task_tdc"
    elif payload.source_type == "tdc_multitask":
        rows = load_tdc_multitask_rows(max_tdc_rows=payload.max_records or 0)
        source_label = (
            "Therapeutics Data Commons multitask ADME "
            "(HIA_Hou, Bioavailability_Ma, Caco2_Wang, Pgp_Broccatelli, Solubility_AqSolDB)"
        )
        endpoint_name = "multitask_adme"
        endpoint_type = "multitask"
    else:
        rows = load_curated_reference_rows()
        source_label = "Curated FDA / Literature ADME Benchmark (HIA, HOB, AqSol, Caco-2, P-gp, CYP)"
        endpoint_name = "multitask_adme"
        endpoint_type = "multitask"

    ds, _ = ingest_dataset_records(
        db=db,
        project_id=payload.project_id,
        name=payload.name,
        version=payload.version,
        source=source_label,
        license_name="CC-BY-4.0 / Academic Research",
        endpoint_name=endpoint_name,
        endpoint_type=endpoint_type,
        measurement_units="mixed_standard_adme",
        species="Homo sapiens",
        experimental_method="Literature / Clinical / In-vitro ADME",
        assay_conditions="Standard oral / Caco-2 / aqueous pH 7.4",
        rows=rows,
        is_immutable=True,
    )
    return DatasetResponse.model_validate(ds, from_attributes=True)


@router.post("/upload", response_model=DatasetResponse, status_code=201)
async def upload_dataset_csv(
    project_id: str = Form(...),
    name: str = Form(...),
    version: str = Form("1.0.0"),
    source: str = Form("User Upload"),
    endpoint_name: str = Form("hia_binary"),
    endpoint_type: str = Form("classification"),
    measurement_units: str = Form("dimensionless"),
    species: str = Form("Homo sapiens"),
    smiles_column: str = Form("smiles"),
    target_column: str = Form("target_hia_binary"),
    file: UploadFile = File(...),
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    content = (await file.read()).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames or smiles_column not in reader.fieldnames:
        raise ValidationError(f"CSV must contain '{smiles_column}' column.")

    valid_targets = {
        "target_hia_binary",
        "target_hia_continuous",
        "target_hob_continuous",
        "target_hob_20",
        "target_hob_50",
        "target_solubility",
        "target_permeability",
        "target_pgp",
        "target_metabolism",
    }
    if target_column not in valid_targets:
        raise ValidationError(f"target_column must be one of {sorted(valid_targets)}.")

    rows: list[dict[str, Any]] = []
    for r in reader:
        raw_y = (r.get(target_column) or "").strip()
        y_val: float | int | None = None
        if raw_y != "":
            y_val = int(float(raw_y)) if target_column in {"target_hia_binary", "target_hob_20", "target_hob_50", "target_pgp", "target_metabolism"} else float(raw_y)
        rows.append(
            {
                "name": r.get("name"),
                "smiles": r[smiles_column],
                target_column: y_val,
            }
        )

    ds, _ = ingest_dataset_records(
        db=db,
        project_id=project_id,
        name=name,
        version=version,
        source=source,
        license_name="User Provided",
        endpoint_name=endpoint_name,
        endpoint_type=endpoint_type,
        measurement_units=measurement_units,
        species=species,
        experimental_method="User Assay",
        assay_conditions=None,
        rows=rows,
    )
    return DatasetResponse.model_validate(ds, from_attributes=True)


@router.get("", response_model=list[DatasetResponse])
def list_datasets(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    datasets = (
        db.query(Dataset)
        .filter(Dataset.project_id == project_id)
        .order_by(Dataset.created_at.desc())
        .all()
    )
    return [DatasetResponse.model_validate(d, from_attributes=True) for d in datasets]


@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(
    dataset_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")
    require_project_access(ds.project_id, user, db)
    return DatasetResponse.model_validate(ds, from_attributes=True)


@router.post("/{dataset_id}/split", response_model=DatasetSplitResponse, status_code=201)
def create_dataset_split(
    dataset_id: str,
    payload: DatasetSplitRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")
    require_project_access(ds.project_id, user, db)
    records = db.query(DatasetRecord).filter(DatasetRecord.dataset_id == dataset_id).all()
    if len(records) < 6:
        raise ValidationError("Dataset requires at least 6 valid records for splitting.")

    if payload.split_method == "scaffold":
        assignments = scaffold_split(
            records, val_ratio=payload.val_ratio, test_ratio=payload.test_ratio, seed=payload.seed
        )
        leak_report = verify_no_leakage(records, assignments, check_scaffolds=True)
    elif payload.split_method == "stratified_random":
        assignments = stratified_random_split(
            records,
            stratify_field=payload.stratify_field,
            val_ratio=payload.val_ratio,
            test_ratio=payload.test_ratio,
            seed=payload.seed,
        )
        leak_report = verify_no_leakage(records, assignments, check_scaffolds=False)
    else:
        folds = nested_cv_splits(records, target_field=payload.stratify_field, seed=payload.seed)
        assignments = {
            "train": folds[0]["inner_folds"][0]["train_ids"],
            "val": folds[0]["inner_folds"][0]["val_ids"],
            "test": folds[0]["test_ids"],
            "nested_folds": folds,
        }
        leak_report = verify_no_leakage(
            records,
            {"train": assignments["train"], "val": assignments["val"], "test": assignments["test"]},
        )

    split_obj = DatasetSplit(
        dataset_id=dataset_id,
        split_method=payload.split_method,
        seed=payload.seed,
        train_count=len(assignments["train"]),
        val_count=len(assignments["val"]),
        test_count=len(assignments["test"]),
        leakage_check_passed=bool(leak_report["passed"]),
        leakage_report_json=leak_report,
        split_assignments_json=assignments,
    )
    db.add(split_obj)
    db.commit()
    db.refresh(split_obj)
    return DatasetSplitResponse.model_validate(split_obj, from_attributes=True)
