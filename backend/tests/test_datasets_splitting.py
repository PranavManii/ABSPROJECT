"""Unit tests for Section 16 & 17: Dataset curation, splitting, endpoint guards, and leakage checks."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from app.core.exceptions import DataLeakageError, ValidationError
from app.datasets.loaders import load_curated_reference_rows
from app.datasets.registry import check_endpoint_merge_compatibility, ingest_dataset_records
from app.datasets.splitting import (
    nested_cv_splits,
    scaffold_split,
    stratified_random_split,
    verify_no_leakage,
)
from app.db.models import DatasetRecord, Project, User
from app.db.session import get_session_factory


def test_endpoint_merge_compatibility_guard():
    with pytest.raises(ValidationError):
        check_endpoint_merge_compatibility("hia_binary", "dim", "Homo sapiens", "hob_50", "dim", "Homo sapiens")
    with pytest.raises(ValidationError):
        check_endpoint_merge_compatibility("hia_binary", "dim", "Homo sapiens", "hia_binary", "dim", "Rattus norvegicus")


def test_dataset_ingest_splitting_and_leakage_detection(test_env):
    SessionLocal = get_session_factory()
    db: Session = SessionLocal()
    try:
        user = User(email="ds_test@example.com", full_name="DS Tester", hashed_password="x")
        db.add(user)
        db.flush()
        proj = Project(owner_id=user.id, name="DS Project")
        db.add(proj)
        db.commit()

        rows = load_curated_reference_rows()
        # Inject an intentional duplicate with conflicting label
        rows.append({"name": "Aspirin_dup", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "target_hia_binary": 0})
        ds, summary = ingest_dataset_records(
            db=db,
            project_id=proj.id,
            name="Test_ADME",
            version="1.0.0",
            source="UnitTest",
            license_name="MIT",
            endpoint_name="multitask",
            endpoint_type="multitask",
            measurement_units="mixed",
            species="Homo sapiens",
            experimental_method="Lit",
            assay_conditions=None,
            rows=rows,
        )
        assert summary.num_duplicates == 1
        assert summary.num_conflicts == 1

        records = db.query(DatasetRecord).filter(DatasetRecord.dataset_id == ds.id).all()
        scaff_assign = scaffold_split(records, val_ratio=0.15, test_ratio=0.20, seed=42)
        report = verify_no_leakage(records, scaff_assign, check_scaffolds=True)
        assert report["passed"] is True

        strat_assign = stratified_random_split(records, val_ratio=0.15, test_ratio=0.20, seed=42)
        report_st = verify_no_leakage(records, strat_assign, check_scaffolds=False)
        assert report_st["passed"] is True

        folds = nested_cv_splits(records, outer_folds=3, inner_folds=2)
        assert len(folds) == 3

        # Intentional leakage must raise DataLeakageError
        leaky = {"train": [records[0].id], "test": [records[0].id]}
        with pytest.raises(DataLeakageError):
            verify_no_leakage(records, leaky)
    finally:
        db.close()
