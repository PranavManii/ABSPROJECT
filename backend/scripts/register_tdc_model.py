"""Register an externally trained TDC checkpoint as a validated production model.

The dataset row is curated through the same registry used by the API so duplicate
and conflict handling stays identical to interactive ingestion.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.datasets.registry import ingest_dataset_records
from app.datasets.tdc_loader import load_tdc_multitask_rows
from app.db.models import Dataset, Project
from app.db.session import get_session_factory, init_db
from app.ml.pretrained import ensure_pretrained_production_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--project-id", default=None)
    parser.add_argument("--max-tdc-rows", type=int, default=2200)
    parser.add_argument("--version", default="2.0.0-tdc")
    parser.add_argument("--name", default="BioFusion-MoE")
    parser.add_argument("--stage", default="production", choices=("production", "experimental", "archived"))
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    metrics_path = Path(args.metrics).resolve()
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not metrics_path.exists():
        raise SystemExit(f"Metrics file not found: {metrics_path}")

    settings = get_settings()
    settings.ensure_directories()
    init_db()
    db = get_session_factory()()
    try:
        if args.project_id:
            project = db.query(Project).filter(Project.id == args.project_id).first()
        else:
            project = db.query(Project).order_by(Project.created_at.asc()).first()
        if project is None:
            raise SystemExit("No matching project exists; start the app once to bootstrap the workspace.")

        name = "TDC_ADME_Multitask"
        dataset = (
            db.query(Dataset)
            .filter(Dataset.project_id == project.id, Dataset.name == name)
            .first()
        )
        if dataset is None:
            rows = load_tdc_multitask_rows(
                cache_dir=str(settings.datasets_dir),
                max_tdc_rows=args.max_tdc_rows,
            )
            dataset, curation = ingest_dataset_records(
                db=db,
                project_id=project.id,
                name=name,
                version="1.0.0",
                source=(
                    "Therapeutics Data Commons multitask ADME "
                    "(HIA_Hou, Bioavailability_Ma, Caco2_Wang, Pgp_Broccatelli, Solubility_AqSolDB)"
                ),
                license_name="CC-BY-4.0 / Academic Research",
                endpoint_name="multitask_adme",
                endpoint_type="multitask",
                measurement_units="mixed_standard_adme",
                species="Homo sapiens",
                experimental_method="Literature / Clinical / In-vitro ADME",
                assay_conditions="Standard oral / Caco-2 / aqueous pH 7.4",
                rows=rows,
                is_immutable=True,
            )
            print(f"dataset {dataset.id}: {curation.num_valid} valid records")

        artifact = ensure_pretrained_production_model(
            db=db,
            project_id=project.id,
            checkpoint_path=checkpoint,
            metrics_path=metrics_path,
            dataset_id=dataset.id,
            dataset_version=dataset.version,
            version=args.version,
            name=args.name,
            stage=args.stage,
            force_promote=(args.stage == "production"),
        )
        if artifact is None:
            raise SystemExit(f"Incompatible or unreadable checkpoint: {checkpoint}")
        print(f"registered {artifact.stage} model {artifact.id} ({artifact.name} {artifact.version}) -> {checkpoint}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
