"""Multitask TDC ingestion: merge several real ADME endpoints into one labeled table."""

from __future__ import annotations

from typing import Any, Callable

from app.datasets.loaders import load_curated_reference_rows

# Endpoint mapping for TDC ADME datasets. Each entry is (dataset, target field, converter).
# Bioavailability_Ma is the human oral bioavailability classification (F >= 20%),
# which is the closest public supervision available for the 20% HOB endpoint.
TDC_MULTITASK_SPECS: tuple[tuple[str, str, Callable[[float], float | int]], ...] = (
    ("HIA_Hou", "target_hia_binary", lambda y: int(y >= 0.5)),
    ("Bioavailability_Ma", "target_hob_20", lambda y: int(y >= 0.5)),
    ("Caco2_Wang", "target_permeability", float),
    ("Pgp_Broccatelli", "target_pgp", lambda y: int(y >= 0.5)),
    ("Solubility_AqSolDB", "target_solubility", float),
)


def merge_multitask_frames(
    frames: list[tuple[str, str, Callable[[float], float | int], list[tuple[str, str, float]]]],
) -> list[dict[str, Any]]:
    """Merge (dataset_name, target_field, converter, [(drug_id, smiles, y)]) into unique rows.

    Rows are keyed by RDKit canonical SMILES. Existing labels are never overwritten:
    a compound present in several sources keeps the first value for each endpoint.
    """
    from rdkit import Chem

    allowed_elements = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for _dataset, field, convert, records in frames:
        for drug_id, smiles, y in records:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            # Keep the largest organic fragment so salt forms map to their parent
            # compound; skip organometallics and very large molecules whose 3D
            # embedding is both out of ADME scope and computationally unstable.
            fragments = Chem.GetMolFrags(mol, asMols=True)
            if not fragments:
                continue
            mol = max(fragments, key=lambda m: m.GetNumHeavyAtoms())
            elements = {atom.GetAtomicNum() for atom in mol.GetAtoms()}
            if elements - allowed_elements or mol.GetNumHeavyAtoms() > 90:
                continue
            key = Chem.MolToSmiles(mol)
            row = merged.get(key)
            if row is None:
                row = {"name": drug_id or key, "smiles": key}
                merged[key] = row
                order.append(key)
            if row.get(field) is None:
                row[field] = convert(y)

    return [merged[key] for key in order]


def load_tdc_multitask_rows(
    cache_dir: str = "./data/datasets",
    solubility_limit: int = 2000,
    seed: int = 42,
    max_tdc_rows: int = 0,
) -> list[dict[str, Any]]:
    """Download and merge HIA, oral bioavailability, Caco-2, P-gp, and solubility data.

    Requires the optional `PyTDC` dependency and network access on first use.
    Solubility is subsampled deterministically to keep CPU training tractable, and
    `max_tdc_rows` can cap the merged TDC table while still appending curated rows.
    """
    try:
        from tdc.single_pred import ADME  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTDC is not installed. Install optional dependency `PyTDC` or upload CSV/SDF."
        ) from exc

    frames: list[
        tuple[str, str, Callable[[float], float | int], list[tuple[str, str, float]]]
    ] = []
    for name, field, convert in TDC_MULTITASK_SPECS:
        df = ADME(name=name, path=cache_dir).get_data()
        if name == "Solubility_AqSolDB" and len(df) > solubility_limit:
            df = df.sample(n=solubility_limit, random_state=seed)
        records = [
            (str(r.get("Drug_ID") or ""), str(r["Drug"]), float(r["Y"]))
            for _, r in df.iterrows()
        ]
        frames.append((name, field, convert, records))

    # Curated rows contribute HOB continuous/50% supervision that TDC does not ship.
    merged = merge_multitask_frames(frames)
    if max_tdc_rows and len(merged) > max_tdc_rows:
        merged = merged[:max_tdc_rows]
    by_smiles = {row["smiles"]: row for row in merged}

    from rdkit import Chem

    for row in load_curated_reference_rows():
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        key = Chem.MolToSmiles(mol)
        target = by_smiles.get(key)
        if target is None:
            target = {"name": row.get("name") or key, "smiles": key}
            merged.append(target)
            by_smiles[key] = target
        for field in (
            "target_hia_binary",
            "target_hia_continuous",
            "target_hob_continuous",
            "target_hob_20",
            "target_hob_50",
            "target_solubility",
            "target_permeability",
            "target_pgp",
            "target_metabolism",
        ):
            if row.get(field) is not None and target.get(field) is None:
                target[field] = row[field]

    if len(merged) < 6:
        raise RuntimeError("TDC multitask ingestion produced fewer than 6 usable records.")
    return merged
