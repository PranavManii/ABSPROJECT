"""Register an externally trained TDC checkpoint as a validated production model.

The dataset row is curated through the same registry used by the API so duplicate
and conflict handling stays identical to interactive ingestion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.datasets.registry import ingest_dataset_records
from app.datasets.tdc_loader import load_tdc_multitask_rows
from app.db.models import Dataset, ModelArtifact, Project
from app.db.session import get_session_factory, init_db


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--project-id", default=None)
    parser.add_argument("--max-tdc-rows", type=int, default=2200)
    parser.add_argument("--version", default="2.0.0-tdc")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    metrics_path = Path(args.metrics).resolve()
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    summary = json.loads(metrics_path.read_text())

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
            rows = load_tdc_multitask_rows(max_tdc_rows=args.max_tdc_rows)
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

        previous = (
            db.query(ModelArtifact)
            .filter(ModelArtifact.project_id == project.id, ModelArtifact.stage == "production")
            .all()
        )
        for model in previous:
            model.stage = "archived"

        artifact = ModelArtifact(
            project_id=project.id,
            name="BioFusion-MoE",
            version=args.version,
            architecture_type="BioFusion-MoE",
            stage="production",
            dataset_id=dataset.id,
            dataset_version=dataset.version,
            config_json={
                "training_dataset": "TDC multitask ADME",
                "split": summary.get("split"),
                "split_after_conformer_filter": summary.get("split_after_conformer_filter"),
                "excluded_conformer_failures": len(summary.get("excluded_smiles", [])),
                "elapsed_seconds": summary.get("elapsed_seconds"),
                "decision_thresholds": summary.get("decision_thresholds", {}),
                "hob20_label_proxy": (
                    "Bioavailability_Ma oral-bioavailability labels are mapped to the "
                    "HOB>20% task as a documented proxy, not a direct HOB measurement."
                ),
                **summary.get("config", {}),
            },
            metrics_json={
                # Keep the historical top-level endpoint keys (0.5 operating point)
                # for existing consumers, and expose tuned results alongside them.
                **summary.get("metrics", {}),
                "decision_thresholds": summary.get("decision_thresholds", {}),
                "metrics_at_tuned_threshold": summary.get("metrics_tuned", {}),
            },
            artifact_path=str(checkpoint),
            is_validated=True,
        )
        db.add(artifact)
        db.commit()
        db.refresh(artifact)
        print(f"registered production model {artifact.id} ({artifact.version}) -> {checkpoint}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
