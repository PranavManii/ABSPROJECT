"""Dataset loaders for TDC ADME benchmarks and curated OralAbsPredict-compatible reference sets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


# Curated literature-verified small-molecule pharmacokinetic benchmark drugs
# Used for offline validation, smoke testing, and reproducible baseline checks when TDC Hub is unreachable.
CURATED_REFERENCE_ADME_DATA: list[dict[str, Any]] = [
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 68.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.62, "target_permeability": -4.65, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "target_hia_binary": 1, "target_hia_continuous": 99.0, "target_hob_continuous": 99.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -0.95, "target_permeability": -4.35, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1", "target_hia_binary": 1, "target_hia_continuous": 92.0, "target_hob_continuous": 79.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.03, "target_permeability": -4.52, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 85.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -3.65, "target_permeability": -4.40, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Propranolol", "smiles": "CC(C)NCC(O)COc1cccc2ccccc12", "target_hia_binary": 1, "target_hia_continuous": 90.0, "target_hob_continuous": 26.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -2.78, "target_permeability": -4.45, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Verapamil", "smiles": "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 22.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -3.79, "target_permeability": -4.55, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Warfarin", "smiles": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "target_hia_binary": 1, "target_hia_continuous": 98.0, "target_hob_continuous": 93.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -4.20, "target_permeability": -4.48, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Metoprolol", "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 50.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.45, "target_permeability": -4.60, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Atenolol", "smiles": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "target_hia_binary": 0, "target_hia_continuous": 50.0, "target_hob_continuous": 50.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.30, "target_permeability": -5.95, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Furosemide", "smiles": "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", "target_hia_binary": 0, "target_hia_continuous": 61.0, "target_hob_continuous": 60.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -3.72, "target_permeability": -5.85, "target_pgp": 1, "target_metabolism": 0},
    {"name": "Acyclovir", "smiles": "Nc1nc(=O)c2ncn(COCCO)c2[nH]1", "target_hia_binary": 0, "target_hia_continuous": 21.0, "target_hob_continuous": 20.0, "target_hob_20": 0, "target_hob_50": 0, "target_solubility": -2.23, "target_permeability": -6.30, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Ranitidine", "smiles": "CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1", "target_hia_binary": 0, "target_hia_continuous": 50.0, "target_hob_continuous": 52.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.10, "target_permeability": -5.90, "target_pgp": 1, "target_metabolism": 0},
    {"name": "Cimetidine", "smiles": "CN/C(=N\\C#N)NCCSCc1nc[nH]c1C", "target_hia_binary": 1, "target_hia_continuous": 75.0, "target_hob_continuous": 65.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.38, "target_permeability": -5.70, "target_pgp": 1, "target_metabolism": 0},
    {"name": "Midazolam", "smiles": "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 44.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -4.60, "target_permeability": -4.30, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Omeprazole", "smiles": "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", "target_hia_binary": 1, "target_hia_continuous": 85.0, "target_hob_continuous": 40.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -3.40, "target_permeability": -4.75, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Ketoconazole", "smiles": "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1", "target_hia_binary": 1, "target_hia_continuous": 75.0, "target_hob_continuous": 75.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -5.10, "target_permeability": -4.80, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Digoxin", "smiles": "CC1OC(OC2C(O)CC(OC3C(O)CC(OC4CCC5(C)C(CCC6C5CCC5(C)C(C7=CC(=O)OC7)CCC65O)C4)OC3C)OC2C)CC(O)C1O", "target_hia_binary": 1, "target_hia_continuous": 75.0, "target_hob_continuous": 70.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -4.40, "target_permeability": -5.45, "target_pgp": 1, "target_metabolism": 0},
    {"name": "Metformin", "smiles": "CN(C)C(=N)N=C(N)N", "target_hia_binary": 0, "target_hia_continuous": 55.0, "target_hob_continuous": 55.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": 0.65, "target_permeability": -6.10, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Atorvastatin", "smiles": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O", "target_hia_binary": 0, "target_hia_continuous": 30.0, "target_hob_continuous": 14.0, "target_hob_20": 0, "target_hob_50": 0, "target_solubility": -4.85, "target_permeability": -5.40, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Simvastatin", "smiles": "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21", "target_hia_binary": 1, "target_hia_continuous": 85.0, "target_hob_continuous": 5.0, "target_hob_20": 0, "target_hob_50": 0, "target_solubility": -5.30, "target_permeability": -4.65, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Pravastatin", "smiles": "CCC(C)C(=O)OC1CC(O)C=C2C=CC(C)C(CCC(O)CC(O)CC(=O)O)C21", "target_hia_binary": 0, "target_hia_continuous": 34.0, "target_hob_continuous": 17.0, "target_hob_20": 0, "target_hob_50": 0, "target_solubility": -1.80, "target_permeability": -5.75, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Doxorubicin", "smiles": "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1", "target_hia_binary": 0, "target_hia_continuous": 5.0, "target_hob_continuous": 5.0, "target_hob_20": 0, "target_hob_50": 0, "target_solubility": -2.90, "target_permeability": -6.50, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Rifampin", "smiles": "CO[C@H]1/C=C/O[C@@]2(C)Oc3c(C)c(O)c4c(O)c(c(/C=N/N5CCN(C)CC5)c(O)c4c3C2=O)NC(=O)/C(C)=C\\C=C\\[C@H](C)[C@H](O)[C@@H](C)[C@@H](O)[C@@H](C)[C@H](OC(C)=O)[C@@H]1C", "target_hia_binary": 1, "target_hia_continuous": 90.0, "target_hob_continuous": 68.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -2.75, "target_permeability": -5.15, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Nifedipine", "smiles": "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]", "target_hia_binary": 1, "target_hia_continuous": 90.0, "target_hob_continuous": 50.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -4.65, "target_permeability": -4.40, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Diazepam", "smiles": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", "target_hia_binary": 1, "target_hia_continuous": 98.0, "target_hob_continuous": 95.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -3.75, "target_permeability": -4.25, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Theophylline", "smiles": "Cn1c(=O)c2[nH]cnc2n(C)c1=O", "target_hia_binary": 1, "target_hia_continuous": 98.0, "target_hob_continuous": 96.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -1.38, "target_permeability": -4.55, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Fluconazole", "smiles": "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 90.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -2.15, "target_permeability": -4.60, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Enalapril", "smiles": "CCOC(=O)[C@H](CCc1ccccc1)N[C@@H](C)C(=O)N1CCC[C@H]1C(=O)O", "target_hia_binary": 0, "target_hia_continuous": 60.0, "target_hob_continuous": 41.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -1.35, "target_permeability": -5.60, "target_pgp": 0, "target_metabolism": 1},
    {"name": "Lisinopril", "smiles": "NCCCC[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O", "target_hia_binary": 0, "target_hia_continuous": 25.0, "target_hob_continuous": 25.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -0.60, "target_permeability": -6.35, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Erythromycin", "smiles": "CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@H](N(C)C)[C@H]2O)[C@](C)(O)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O", "target_hia_binary": 0, "target_hia_continuous": 35.0, "target_hob_continuous": 25.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -2.55, "target_permeability": -5.80, "target_pgp": 1, "target_metabolism": 1},
    {"name": "Nadolol", "smiles": "CC(C)(C)NCC(O)COc1cccc2c1C[C@H](O)[C@H](O)C2", "target_hia_binary": 0, "target_hia_continuous": 33.0, "target_hob_continuous": 33.0, "target_hob_20": 1, "target_hob_50": 0, "target_solubility": -1.55, "target_permeability": -6.05, "target_pgp": 0, "target_metabolism": 0},
    {"name": "Sotalol", "smiles": "CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1", "target_hia_binary": 1, "target_hia_continuous": 95.0, "target_hob_continuous": 95.0, "target_hob_20": 1, "target_hob_50": 1, "target_solubility": -0.70, "target_permeability": -5.30, "target_pgp": 0, "target_metabolism": 0},
]


def load_curated_reference_rows() -> list[dict[str, Any]]:
    """Return curated FDA/literature ADME benchmark rows."""
    return [dict(row) for row in CURATED_REFERENCE_ADME_DATA]


def _resolve_local_tdc_tab(dataset_name: str, cache_dir: str = "./data/datasets") -> Path | None:
    """Return an existing local TDC `.tab` file if present in `cache_dir` or `backend/data/datasets`."""
    filename = f"{dataset_name.lower()}.tab"
    candidates = [
        Path(cache_dir) / filename,
        Path(__file__).resolve().parents[2] / "data" / "datasets" / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_tdc_adme_dataframe(dataset_name: str, cache_dir: str = "./data/datasets") -> pd.DataFrame:
    """Load a TDC ADME dataset from a local `.tab` cache when available, otherwise via `PyTDC`."""
    local_tab = _resolve_local_tdc_tab(dataset_name, cache_dir=cache_dir)
    if local_tab is not None:
        return pd.read_csv(local_tab, sep="\t")

    try:
        from tdc.single_pred import ADME  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTDC is not installed and no local dataset file was found for "
            f"'{dataset_name}'. Install optional dependency `PyTDC` or upload CSV/SDF."
        ) from exc

    return ADME(name=dataset_name, path=cache_dir).get_data()


def load_tdc_dataset(dataset_name: str, cache_dir: str = "./data/datasets") -> list[dict[str, Any]]:
    """Load an ADME dataset from local TDC `.tab` cache or Therapeutics Data Commons (`PyTDC`)."""
    df = load_tdc_adme_dataframe(dataset_name, cache_dir=cache_dir)
    rows: list[dict[str, Any]] = []
    name_lower = dataset_name.lower()

    for _, r in df.iterrows():
        smi = str(r["Drug"])
        y = float(r["Y"])
        entry: dict[str, Any] = {
            "name": str(r.get("Drug_ID") or ""),
            "smiles": smi,
        }
        if "hia" in name_lower:
            entry["target_hia_binary"] = int(y >= 0.5)
        elif "bioavailability" in name_lower:
            entry["target_hob_20"] = int(y >= 0.5)
        elif "solubility" in name_lower:
            entry["target_solubility"] = y
        elif "caco2" in name_lower:
            entry["target_permeability"] = y
        elif "pgp" in name_lower:
            entry["target_pgp"] = int(y >= 0.5)
        elif "cyp" in name_lower:
            entry["target_metabolism"] = int(y >= 0.5)
        rows.append(entry)
    return rows
