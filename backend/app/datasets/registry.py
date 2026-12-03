"""Dataset registry with duplicate detection, conflict detection, and endpoint compatibility checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import ValidationError
from app.db.models import Dataset, DatasetRecord
from app.molecular.standardization import standardize_smiles


COMPATIBLE_ENDPOINT_GROUPS: dict[str, set[str]] = {
    "hia": {"hia_binary", "hia_continuous"},
    "hob": {"hob_continuous", "hob_20", "hob_50"},
    "solubility": {"solubility_logs"},
    "permeability": {"caco2_papp"},
    "transporter": {"pgp_inhibition", "pgp_substrate"},
    "metabolism": {"cyp_inhibition", "hlm_stability"},
    "multitask_adme": {
        "hia_binary",
        "hia_continuous",
        "hob_continuous",
        "hob_20",
        "hob_50",
        "solubility_logs",
        "caco2_papp",
        "pgp_inhibition",
        "cyp_inhibition",
    },
}


@dataclass
class CurationSummary:
    num_records: int
    num_valid: int
    num_duplicates: int
    num_conflicts: int
    num_missing_labels: int
    content_hash: str
    invalid_rows: list[dict[str, Any]]


def check_endpoint_merge_compatibility(
    endpoint_a: str,
    units_a: str,
    species_a: str,
    endpoint_b: str,
    units_b: str,
    species_b: str,
    justification: str | None = None,
) -> None:
    """Prevent silently merging incompatible experimental endpoints."""
    if species_a.lower() != species_b.lower() and not justification:
        raise ValidationError(
            f"Incompatible species ({species_a} vs {species_b}) cannot be merged without scientific justification."
        )
    if endpoint_a == endpoint_b and units_a != units_b and not justification:
        raise ValidationError(
            f"Incompatible measurement units ({units_a} vs {units_b}) for endpoint '{endpoint_a}'."
        )
    if endpoint_a != endpoint_b and not justification:
        raise ValidationError(
            f"Cannot merge distinct endpoints '{endpoint_a}' and '{endpoint_b}' without explicit scientific justification."
        )


def ingest_dataset_records(
    db: Session,
    project_id: str,
    name: str,
    version: str,
    source: str,
    license_name: str,
    endpoint_name: str,
    endpoint_type: str,
    measurement_units: str,
    species: str,
    experimental_method: str | None,
    assay_conditions: str | None,
    rows: list[dict[str, Any]],
    is_immutable: bool = False,
) -> tuple[Dataset, CurationSummary]:
    """Curate, standardize, deduplicate, and persist a dataset and its records."""
    hasher = hashlib.sha256()
    seen_inchikeys: dict[str, list[dict[str, Any]]] = {}
    valid_entries: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    num_duplicates = 0
    num_conflicts = 0
    num_missing = 0

    label_cols = [
        "target_hia_binary",
        "target_hia_continuous",
        "target_hob_continuous",
        "target_hob_20",
        "target_hob_50",
        "target_solubility",
        "target_permeability",
        "target_pgp",
        "target_metabolism",
    ]

    for idx, row in enumerate(rows):
        smiles = str(row.get("smiles") or "").strip()
        if not smiles:
            invalid_rows.append({"row": idx, "error": "Missing SMILES"})
            continue
        try:
            std = standardize_smiles(smiles)
        except Exception as exc:
            invalid_rows.append({"row": idx, "smiles": smiles, "error": str(exc)})
            continue

        hasher.update(std.inchikey.encode("utf-8"))

        entry = {
            "compound_name": row.get("name") or row.get("compound_name"),
            "smiles": smiles,
            "canonical_smiles": std.standardized_smiles,
            "inchikey": std.inchikey,
            "murcko_scaffold": std.murcko_scaffold,
            "target_hia_binary": row.get("target_hia_binary"),
            "target_hia_continuous": row.get("target_hia_continuous"),
            "target_hob_continuous": row.get("target_hob_continuous"),
            "target_hob_20": row.get("target_hob_20"),
            "target_hob_50": row.get("target_hob_50"),
            "target_solubility": row.get("target_solubility"),
            "target_permeability": row.get("target_permeability"),
            "target_pgp": row.get("target_pgp"),
            "target_metabolism": row.get("target_metabolism"),
            "assay_metadata_json": row.get("assay_metadata") or {},
            "has_conflict": False,
        }

        if all(entry[c] is None for c in label_cols):
            num_missing += 1

        if std.inchikey in seen_inchikeys:
            num_duplicates += 1
            prior = seen_inchikeys[std.inchikey][0]
            conflict = False
            for c in label_cols:
                v1, v2 = prior.get(c), entry.get(c)
                if v1 is not None and v2 is not None and abs(float(v1) - float(v2)) > 1e-3:
                    conflict = True
                    break
            if conflict:
                num_conflicts += 1
                entry["has_conflict"] = True
                prior["has_conflict"] = True
            seen_inchikeys[std.inchikey].append(entry)
        else:
            seen_inchikeys[std.inchikey] = [entry]
        valid_entries.append(entry)

    dataset = Dataset(
        project_id=project_id,
        name=name,
        version=version,
        source=source,
        license=license_name,
        endpoint_name=endpoint_name,
        endpoint_type=endpoint_type,
        measurement_units=measurement_units,
        assay_conditions=assay_conditions,
        species=species,
        experimental_method=experimental_method,
        num_records=len(rows),
        num_valid=len(valid_entries),
        num_duplicates=num_duplicates,
        num_conflicts=num_conflicts,
        num_missing_labels=num_missing,
        content_hash=hasher.hexdigest(),
        is_immutable=is_immutable,
        metadata_json={"invalid_rows_count": len(invalid_rows)},
    )
    db.add(dataset)
    db.flush()

    for entry in valid_entries:
        db.add(DatasetRecord(dataset_id=dataset.id, **entry))
    db.commit()
    db.refresh(dataset)

    summary = CurationSummary(
        num_records=len(rows),
        num_valid=len(valid_entries),
        num_duplicates=num_duplicates,
        num_conflicts=num_conflicts,
        num_missing_labels=num_missing,
        content_hash=dataset.content_hash,
        invalid_rows=invalid_rows,
    )
    return dataset, summary
