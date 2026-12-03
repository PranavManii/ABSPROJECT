"""Reproducible CLI script to run OralAbsPredict baselines & BioFusion-MoE benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from app.core.config import get_settings
from app.core.security import hash_password
from app.datasets.loaders import load_curated_reference_rows
from app.datasets.registry import ingest_dataset_records
from app.datasets.splitting import scaffold_split, verify_no_leakage
from app.db.models import DatasetRecord, Project, User
from app.db.session import get_session_factory, init_db
from app.ml.baselines import run_baseline_benchmark
from app.ml.trainer import run_ablation_suite, train_biofusion_moe


def main() -> None:
    settings = get_settings()
    settings.ensure_directories()
    init_db()
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == "benchmark@pharmaintelligence.local").first()
        if not user:
            user = User(
                email="benchmark@pharmaintelligence.local",
                full_name="Benchmark Runner",
                hashed_password=hash_password("BenchmarkPass123!"),
                role="admin",
            )
            db.add(user)
            db.flush()
            proj = Project(owner_id=user.id, name="Benchmark Workspace")
            db.add(proj)
            db.commit()
            db.refresh(proj)
        else:
            proj = db.query(Project).filter(Project.owner_id == user.id).first()

        assert proj is not None
        rows = load_curated_reference_rows()
        ds, summary = ingest_dataset_records(
            db=db,
            project_id=proj.id,
            name="Curated_ADME_Benchmark",
            version="1.0.0",
            source="FDA/Literature Reference",
            license_name="Research",
            endpoint_name="multitask_adme",
            endpoint_type="multitask",
            measurement_units="mixed",
            species="Homo sapiens",
            experimental_method="Literature",
            assay_conditions=None,
            rows=rows,
            is_immutable=True,
        )
        records = db.query(DatasetRecord).filter(DatasetRecord.dataset_id == ds.id).all()
        rec_map = {r.id: r for r in records}
        assign = scaffold_split(records, val_ratio=0.15, test_ratio=0.20, seed=42)
        leak = verify_no_leakage(records, assign, check_scaffolds=True)

        tr = [rec_map[i] for i in assign["train"]]
        va = [rec_map[i] for i in assign["val"]]
        te = [rec_map[i] for i in assign["test"]]

        # 1. OralAbsPredict Baselines on HIA
        tr_hia = [r for r in tr + va if r.target_hia_binary is not None]
        te_hia = [r for r in te if r.target_hia_binary is not None]
        baseline_res = run_baseline_benchmark(
            smiles_train=[r.canonical_smiles for r in tr_hia],
            y_train=np.asarray([r.target_hia_binary for r in tr_hia]),
            smiles_test=[r.canonical_smiles for r in te_hia],
            y_test=np.asarray([r.target_hia_binary for r in te_hia]),
            endpoint="target_hia_binary",
            model_names=["logistic_regression", "random_forest", "balanced_random_forest", "svm", "lightgbm", "catboost"],
            seed=42,
        )

        # 2. BioFusion-MoE
        bf_res = train_biofusion_moe(
            train_records=tr,
            val_records=va,
            test_records=te,
            artifact_dir=Path(settings.models_dir) / "benchmark",
            config={"epochs": 15, "seed": 42},
        )

        # 3. Ablation suite
        ablation_res = run_ablation_suite(
            train_records=tr,
            val_records=va,
            test_records=te,
            artifact_root=Path(settings.artifacts_dir) / "benchmark_ablations",
            epochs=10,
            seed=42,
        )

        output = {
            "dataset_summary": {
                "num_valid": summary.num_valid,
                "split_counts": {k: len(v) for k, v in assign.items()},
                "leakage_passed": leak["passed"],
            },
            "baselines_hia": baseline_res["metrics"],
            "biofusion_moe": {
                "metrics": bf_res["metrics"],
                "modality_weights": bf_res["modality_weights"],
                "expert_utilization": bf_res["expert_utilization"],
                "expert_validation_status": bf_res["expert_validation_status"],
            },
            "fusion_ablations": ablation_res,
        }
        print(json.dumps(output, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
