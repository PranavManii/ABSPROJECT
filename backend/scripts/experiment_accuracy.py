"""Accuracy experiments on the curated 31-compound ADME reference set."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from app.datasets.loaders import load_curated_reference_rows
from app.datasets.splitting import scaffold_split
from app.ml.trainer import train_biofusion_moe

ARTIFACT_ROOT = Path("/tmp/pi-accuracy-experiments")


def make_records():
    records = []
    for idx, row in enumerate(load_curated_reference_rows()):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            # This RDKit build can raise from MurckoDecompose; grouping then uses InChI.
            scaffold = ""
        records.append(
            SimpleNamespace(
                id=f"r{idx}",
                smiles=row["smiles"],
                canonical_smiles=Chem.MolToSmiles(mol),
                inchikey=Chem.MolToInchiKey(mol),
                murcko_scaffold=scaffold,
                **{
                    key: row.get(key)
                    for key in (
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
                },
            )
        )
    return records


def summarize(res):
    m = res["metrics"]
    out = {}
    for key in ("hia_binary", "hob_20", "hob_50", "hob_continuous"):
        if key in m:
            out[key] = {
                k: m[key].get(k)
                for k in ("balanced_accuracy", "roc_auc", "f1_score", "brier_score", "mae", "rmse", "r2")
                if k in m[key]
            }
    out["ordinal"] = m.get("ordinal_consistency_rate")
    return out


def main():
    records = make_records()
    assignment = scaffold_split(records, val_ratio=0.15, test_ratio=0.20, seed=42)
    by_id = {r.id: r for r in records}
    tr = [by_id[i] for i in assignment["train"]]
    va = [by_id[i] for i in assignment["val"]]
    te = [by_id[i] for i in assignment["test"]]
    print("split", {k: len(v) for k, v in assignment.items()})

    configs = {
        "baseline": {"epochs": 15, "seed": 42},
        "long": {"epochs": 80, "patience": 20, "seed": 42},
        "wide_long": {"epochs": 80, "patience": 20, "d_model": 128, "lr": 1e-3, "seed": 42},
        "dropout": {"epochs": 80, "patience": 20, "d_model": 96, "lr": 1e-3, "seed": 2026},
    }
    results = {}
    for name, config in configs.items():
        res = train_biofusion_moe(
            train_records=tr,
            val_records=va,
            test_records=te,
            artifact_dir=ARTIFACT_ROOT / name,
            config=config,
        )
        results[name] = summarize(res)
        print(name, json.dumps(results[name]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
