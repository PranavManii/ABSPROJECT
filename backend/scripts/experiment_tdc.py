"""Train and evaluate BioFusion-MoE on the merged, real TDC ADME benchmark.

Usage:
    ../.venv/bin/python -u scripts/experiment_tdc.py [--epochs 30] [--limit 0] [--output-dir ...]

Reproducibility guarantees:
- Standardizes all structures via `standardize_smiles` before splitting.
- Enforces Bemis-Murcko scaffold + InChIKey zero-leakage verification (`verify_no_leakage`).
- Filters pathological 3D conformers deterministically (no wall-clock race timeouts) and
  records exact excluded compounds + reasons, dataset content hash, split manifest, seed,
  dependency versions, and execution hardware metadata.
- Defaults to writing to a separate `artifacts/models/tdc_repro` directory so the original
  `artifacts/models/tdc_multitask/biofusion_moe.pt` checkpoint is never overwritten by default.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from app.core.device import resolve_device
from app.datasets.splitting import scaffold_split, verify_no_leakage
from app.datasets.tdc_loader import load_tdc_multitask_rows
from app.ml.trainer import _cached_conformers, train_biofusion_moe
from app.molecular.standardization import standardize_smiles

DEFAULT_ARTIFACT_ROOT = Path("./artifacts/models/tdc_repro")
TARGET_FIELDS = (
    "target_hia_binary",
    "target_hia_continuous",
    "target_hob_continuous",
    "target_hob_20",
    "target_hob_50",
    "target_solubility",
    "target_permeability",
    "target_pgp",
    "target_metabolism",
)


def build_records(
    limit: int = 0,
    max_tdc_rows: int = 0,
    cache_dir: str = "./data/datasets",
) -> tuple[list[SimpleNamespace], list[dict[str, str]]]:
    rows = load_tdc_multitask_rows(cache_dir=cache_dir, max_tdc_rows=max_tdc_rows)
    if limit:
        rows = rows[:limit]
    records: list[SimpleNamespace] = []
    excluded: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        try:
            std = standardize_smiles(row["smiles"], remove_salts=True, neutralize_charges=False)
        except Exception as exc:
            excluded.append({"smiles": str(row["smiles"]), "reason": f"standardization_failed: {exc}"})
            continue
        records.append(
            SimpleNamespace(
                id=f"tdc{idx}",
                smiles=row["smiles"],
                canonical_smiles=std.standardized_smiles,
                inchikey=std.inchikey,
                murcko_scaffold=std.murcko_scaffold,
                **{field: row.get(field) for field in TARGET_FIELDS},
            )
        )
    return records, excluded


def deterministic_conformer_prefilter(
    records: list[SimpleNamespace],
    num_conformers: int = 1,
    max_heavy_atoms: int = 90,
) -> tuple[list[SimpleNamespace], list[dict[str, str]]]:
    """Deterministically validate 3D ETKDGv3 conformer generation without wall-clock timeouts."""
    from rdkit import Chem

    kept: list[SimpleNamespace] = []
    excluded: list[dict[str, str]] = []
    for rec in records:
        mol = Chem.MolFromSmiles(rec.canonical_smiles)
        if mol is None:
            excluded.append({"smiles": rec.canonical_smiles, "inchikey": rec.inchikey, "reason": "invalid_smiles"})
            continue
        if mol.GetNumHeavyAtoms() > max_heavy_atoms:
            excluded.append({"smiles": rec.canonical_smiles, "inchikey": rec.inchikey, "reason": f"heavy_atoms>{max_heavy_atoms}"})
            continue
        payload = _cached_conformers(rec.canonical_smiles, num_conformers)
        if not payload:
            excluded.append({"smiles": rec.canonical_smiles, "inchikey": rec.inchikey, "reason": "etkdgv3_embedding_failed"})
            continue
        kept.append(rec)
    return kept, excluded


def label_summary(records: list[SimpleNamespace]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for field in ("target_hia_binary", "target_hob_20"):
        values = [int(getattr(r, field)) for r in records if getattr(r, field) is not None]
        summary[field] = {
            "n": len(values),
            "positive": sum(values),
            "negative": len(values) - sum(values),
        }
    return summary


def _dependency_versions() -> dict[str, str]:
    pkgs = ("torch", "torch-geometric", "rdkit", "numpy", "scipy", "scikit-learn", "pandas")
    out: dict[str, str] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = "unknown"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tdc-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default="./data/datasets")
    parser.add_argument("--output-dir", default=str(DEFAULT_ARTIFACT_ROOT))
    args = parser.parse_args()

    started = time.time()
    artifact_root = Path(args.output_dir)
    records, std_excluded = build_records(
        limit=args.limit,
        max_tdc_rows=args.max_tdc_rows,
        cache_dir=args.cache_dir,
    )
    records, conf_excluded = deterministic_conformer_prefilter(records, num_conformers=1)
    all_excluded = std_excluded + conf_excluded

    assignment = scaffold_split(records, val_ratio=0.15, test_ratio=0.15, seed=args.seed)
    leak_report = verify_no_leakage(records, assignment, check_scaffolds=True, raise_on_failure=True)
    by_id = {r.id: r for r in records}
    train = [by_id[i] for i in assignment["train"]]
    val = [by_id[i] for i in assignment["val"]]
    test = [by_id[i] for i in assignment["test"]]

    hasher = hashlib.sha256()
    for ik in sorted(r.inchikey for r in records):
        hasher.update(ik.encode("utf-8"))
    dataset_hash = hasher.hexdigest()

    result = train_biofusion_moe(
        train_records=train,
        val_records=val,
        test_records=test,
        artifact_dir=artifact_root,
        config={
            "epochs": args.epochs,
            "patience": args.patience,
            "d_model": args.d_model,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "num_conformers": 1,
            "seed": args.seed,
        },
    )

    device_info = resolve_device()
    split_manifest = {
        "dataset_version": "TDC_ADME_Multitask_v1",
        "dataset_sha256": dataset_hash,
        "seed": args.seed,
        "leakage_check_passed": leak_report["passed"],
        "counts": {"train": len(train), "val": len(val), "test": len(test), "excluded": len(all_excluded)},
        "train_inchikeys": [r.inchikey for r in train],
        "val_inchikeys": [r.inchikey for r in val],
        "test_inchikeys": [r.inchikey for r in test],
        "excluded_compounds": all_excluded,
    }
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    summary = {
        "dataset": "TDC multitask ADME (HIA_Hou + Bioavailability_Ma + Caco2_Wang + Pgp_Broccatelli + Solubility_AqSolDB + curated HOB)",
        "dataset_version": "1.0.0",
        "dataset_sha256": dataset_hash,
        "split": {k: len(v) for k, v in assignment.items()},
        "leakage_check_passed": leak_report["passed"],
        "excluded_compounds": all_excluded,
        "labels": {k: label_summary(v) for k, v in (("train", train), ("val", val), ("test", test))},
        "config": vars(args),
        "dependencies": _dependency_versions(),
        "hardware": {
            "platform": platform.platform(),
            "device": device_info.to_dict(),
            "torch_version": torch.__version__,
        },
        "metrics": result["metrics"],
        "metrics_tuned": result.get("metrics_tuned", {}),
        "decision_thresholds": result.get("decision_thresholds", {}),
        "temperature_scalers": result.get("temperature_scalers", {}),
        "calibration_report": result.get("calibration_report", {}),
        "best_epoch": max(
            result["learning_curves"], key=lambda c: c.get("val_selection_score", -9)
        )["epoch"],
        "elapsed_seconds": round(time.time() - started, 1),
        "checkpoint_path": result["checkpoint_path"],
    }
    out_path = artifact_root / "metrics.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
