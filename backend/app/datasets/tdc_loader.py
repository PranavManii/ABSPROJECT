"""Multitask TDC ingestion: merge several real ADME endpoints into one labeled table."""

from __future__ import annotations

from typing import Any, Callable

from app.datasets.loaders import load_curated_reference_rows, load_tdc_adme_dataframe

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

    Rows are standardized and keyed by InChIKey so tautomer/salt variants merge cleanly.
    Existing labels are never overwritten: a compound present in several sources keeps
    the first value for each endpoint.
    """
    from app.molecular.standardization import standardize_smiles

    allowed_elements = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for _dataset, field, convert, records in frames:
        for drug_id, smiles, y in records:
            try:
                std = standardize_smiles(smiles, remove_salts=True, neutralize_charges=False)
                mol = std.mol
                canon_smi = std.standardized_smiles
                ik = std.inchikey
            except Exception:
                continue
            if mol is None:
                continue
            elements = {atom.GetAtomicNum() for atom in mol.GetAtoms()}
            if elements - allowed_elements or mol.GetNumHeavyAtoms() > 90:
                continue
            row = merged.get(ik)
            if row is None:
                row = {"name": drug_id or canon_smi, "smiles": canon_smi, "inchikey": ik}
                merged[ik] = row
                order.append(ik)
            if row.get(field) is None:
                row[field] = convert(y)

    return [merged[ik] for ik in order]


def load_tdc_multitask_rows(
    cache_dir: str = "./data/datasets",
    solubility_limit: int = 2000,
    seed: int = 42,
    max_tdc_rows: int = 0,
) -> list[dict[str, Any]]:
    """Load and merge HIA, oral bioavailability, Caco-2, P-gp, and solubility data.

    Prefers existing local `.tab` files under `cache_dir` (or `backend/data/datasets`)
    and falls back to `PyTDC` (`ADME`) only when a local dataset file is missing.
    Solubility is subsampled deterministically to keep CPU training tractable, and
    `max_tdc_rows` can cap the merged TDC table while still appending curated rows.
    """
    frames: list[
        tuple[str, str, Callable[[float], float | int], list[tuple[str, str, float]]]
    ] = []
    for name, field, convert in TDC_MULTITASK_SPECS:
        df = load_tdc_adme_dataframe(name, cache_dir=cache_dir)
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
    by_ik = {row["inchikey"]: row for row in merged}

    from app.molecular.standardization import standardize_smiles

    for row in load_curated_reference_rows():
        try:
            std = standardize_smiles(row["smiles"], remove_salts=True, neutralize_charges=False)
        except Exception:
            continue
        ik = std.inchikey
        key = std.standardized_smiles
        target = by_ik.get(ik)
        if target is None:
            target = {"name": row.get("name") or key, "smiles": key, "inchikey": ik}
            merged.append(target)
            by_ik[ik] = target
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
