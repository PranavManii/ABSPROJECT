"""Train and evaluate BioFusion-MoE on the merged, real TDC ADME benchmark.

Usage:
    ../.venv/bin/python -u scripts/experiment_tdc.py [--epochs 30] [--limit 0]

The split is a Bemis-Murcko scaffold split with no InChIKey overlap, so the
reported test metrics reflect unseen chemotypes rather than random leakage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from app.datasets.splitting import scaffold_split
from app.datasets.tdc_loader import load_tdc_multitask_rows
from app.ml.trainer import train_biofusion_moe

ARTIFACT_ROOT = Path("./artifacts/models/tdc_multitask")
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


def build_records(limit: int = 0, max_tdc_rows: int = 0) -> list[SimpleNamespace]:
    rows = load_tdc_multitask_rows(max_tdc_rows=max_tdc_rows)
    if limit:
        rows = rows[:limit]
    records: list[SimpleNamespace] = []
    for idx, row in enumerate(rows):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        records.append(
            SimpleNamespace(
                id=f"tdc{idx}",
                smiles=row["smiles"],
                canonical_smiles=Chem.MolToSmiles(mol),
                inchikey=Chem.MolToInchiKey(mol),
                murcko_scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                **{field: row.get(field) for field in TARGET_FIELDS},
            )
        )
    return records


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


def _build_conformer_payload(smiles: str):
    # Imported inside the worker so spawn pickling stays self-contained.
    from app.ml.trainer import _cached_conformers

    return smiles, _cached_conformers(smiles, 1)


def prime_conformers(
    records: list[SimpleNamespace],
    num_conformers: int = 1,
    workers: int = 8,
    timeout: float = 8.0,
) -> tuple[list[SimpleNamespace], list[str]]:
    """Generate conformers in parallel with a per-batch wall-clock budget.

    RDKit embedding can take minutes for a handful of pathological structures.
    Running workers in parallel and terminating a batch that exceeds the budget
    keeps dataset preparation bounded; those compounds are excluded and reported
    instead of silently receiving fabricated geometry.
    """
    import multiprocessing as mp
    import time

    from app.ml.trainer import prime_conformer_cache

    unique = list(dict.fromkeys(rec.smiles for rec in records))
    context = mp.get_context("spawn")
    pool = context.Pool(workers)
    feasible: set[str] = set()
    excluded: list[str] = []

    try:
        for start in range(0, len(unique), workers):
            batch = unique[start : start + workers]
            jobs = [(smi, pool.apply_async(_build_conformer_payload, (smi,))) for smi in batch]
            deadline = time.time() + timeout
            timed_out = False
            for smi, job in jobs:
                try:
                    _, payload = job.get(timeout=max(0.1, deadline - time.time()))
                except Exception:
                    timed_out = True
                    excluded.append(smi)
                    continue
                if payload:
                    prime_conformer_cache(smi, num_conformers, payload)
                    feasible.add(smi)
                else:
                    excluded.append(smi)
            if timed_out:
                pool.terminate()
                pool.join()
                pool = context.Pool(workers)
            if (start // workers) % 40 == 0:
                print(f"conformers {len(feasible)}/{len(unique)}", flush=True)
    finally:
        pool.terminate()
        pool.join()

    kept = [rec for rec in records if rec.smiles in feasible]
    print(
        f"conformers kept={len(kept)} excluded={len(set(excluded))}",
        flush=True,
    )
    return kept, sorted(set(excluded))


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
    args = parser.parse_args()

    started = time.time()
    records = build_records(limit=args.limit, max_tdc_rows=args.max_tdc_rows)
    assignment = scaffold_split(records, val_ratio=0.15, test_ratio=0.15, seed=args.seed)
    by_id = {r.id: r for r in records}
    train = [by_id[i] for i in assignment["train"]]
    val = [by_id[i] for i in assignment["val"]]
    test = [by_id[i] for i in assignment["test"]]
    print(
        "split",
        {k: len(v) for k, v in assignment.items()},
        "labels",
        {k: label_summary(v) for k, v in (("train", train), ("val", val), ("test", test))},
        flush=True,
    )

    # Generate deterministic conformers in parallel with a bounded budget so a
    # handful of pathological structures cannot stall dataset preparation.
    train, excluded_train = prime_conformers(train)
    val, excluded_val = prime_conformers(val)
    test, excluded_test = prime_conformers(test)
    excluded = sorted(set(excluded_train + excluded_val + excluded_test))
    print(
        "after conformer prefilter",
        {"train": len(train), "val": len(val), "test": len(test), "excluded": len(excluded)},
        flush=True,
    )

    result = train_biofusion_moe(
        train_records=train,
        val_records=val,
        test_records=test,
        artifact_dir=ARTIFACT_ROOT,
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

    summary = {
        "dataset": "TDC multitask ADME (HIA_Hou + Bioavailability_Ma + Caco2_Wang + Pgp_Broccatelli + Solubility_AqSolDB + curated HOB)",
        "split": {k: len(v) for k, v in assignment.items()},
        "split_after_conformer_filter": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "excluded": len(excluded),
        },
        "excluded_smiles": excluded,
        "labels": {k: label_summary(v) for k, v in (("train", train), ("val", val), ("test", test))},
        "config": vars(args),
        "metrics": result["metrics"],
        "metrics_tuned": result.get("metrics_tuned", {}),
        "decision_thresholds": result.get("decision_thresholds", {}),
        "best_epoch": max(
            result["learning_curves"], key=lambda c: c.get("val_selection_score", -9)
        )["epoch"],
        "elapsed_seconds": round(time.time() - started, 1),
        "checkpoint_path": result["checkpoint_path"],
    }
    out_path = ARTIFACT_ROOT / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
