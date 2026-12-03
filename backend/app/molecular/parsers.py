"""Molecular input parsers for SMILES, MOL/SDF blocks, and CSV batch uploads."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Any

from rdkit import Chem

from app.core.exceptions import MolecularValidationError
from app.molecular.standardization import StandardizationResult, standardize_molecule


@dataclass
class ParsedMoleculeRecord:
    name: str | None
    standardization: StandardizationResult
    raw_properties: dict[str, Any]


def parse_smiles_input(
    smiles: str,
    name: str | None = None,
    remove_salts: bool = True,
    neutralize_charges: bool = False,
) -> ParsedMoleculeRecord:
    if not smiles or not smiles.strip():
        raise MolecularValidationError("SMILES string cannot be empty.")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise MolecularValidationError(f"Invalid SMILES: {smiles}")
    std = standardize_molecule(
        mol=mol,
        original_input=smiles,
        input_format="smiles",
        remove_salts=remove_salts,
        neutralize_charges=neutralize_charges,
    )
    return ParsedMoleculeRecord(name=name, standardization=std, raw_properties={})


def parse_molblock_input(
    molblock: str,
    name: str | None = None,
    input_format: str = "mol",
    remove_salts: bool = True,
    neutralize_charges: bool = False,
) -> ParsedMoleculeRecord:
    if not molblock or not molblock.strip():
        raise MolecularValidationError("MOL block cannot be empty.")
    mol = Chem.MolFromMolBlock(molblock, sanitize=True, removeHs=False)
    if mol is None:
        raise MolecularValidationError("Invalid MOL/V2000/V3000 block.")
    mol_name = name or (mol.GetProp("_Name") if mol.HasProp("_Name") else None) or None
    std = standardize_molecule(
        mol=mol,
        original_input=molblock,
        input_format=input_format,
        remove_salts=remove_salts,
        neutralize_charges=neutralize_charges,
    )
    return ParsedMoleculeRecord(name=mol_name, standardization=std, raw_properties={})


def parse_sdf_bytes(
    content: bytes,
    remove_salts: bool = True,
    neutralize_charges: bool = False,
) -> tuple[list[ParsedMoleculeRecord], list[dict[str, Any]]]:
    """Parse an SDF file into standardized records and per-entry error diagnostics."""
    records: list[ParsedMoleculeRecord] = []
    errors: list[dict[str, Any]] = []
    supplier = Chem.SDMolSupplier()
    supplier.SetData(content.decode("utf-8", errors="replace"), sanitize=True, removeHs=False)
    for idx, mol in enumerate(supplier):
        if mol is None:
            errors.append({"index": idx, "error": "Failed to parse SDF record."})
            continue
        try:
            props = {k: mol.GetProp(k) for k in mol.GetPropsAsDict().keys()}
            mol_name = mol.GetProp("_Name") if mol.HasProp("_Name") else None
            std = standardize_molecule(
                mol=mol,
                original_input=Chem.MolToMolBlock(mol),
                input_format="sdf",
                remove_salts=remove_salts,
                neutralize_charges=neutralize_charges,
            )
            records.append(
                ParsedMoleculeRecord(
                    name=mol_name or props.get("Name") or props.get("ID"),
                    standardization=std,
                    raw_properties=props,
                )
            )
        except Exception as exc:
            errors.append({"index": idx, "error": str(exc)})
    return records, errors


def parse_csv_bytes(
    content: bytes,
    smiles_column: str = "smiles",
    name_column: str | None = "name",
    remove_salts: bool = True,
    neutralize_charges: bool = False,
) -> tuple[list[ParsedMoleculeRecord], list[dict[str, Any]]]:
    """Parse a CSV upload containing a SMILES column into standardized records."""
    text = content.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise MolecularValidationError("CSV file has no header row.")

    field_map = {f.lower(): f for f in reader.fieldnames}
    actual_smiles_col = field_map.get(smiles_column.lower())
    if not actual_smiles_col:
        raise MolecularValidationError(
            f"SMILES column '{smiles_column}' not found. Available columns: {reader.fieldnames}"
        )
    actual_name_col = field_map.get(name_column.lower()) if name_column else None

    records: list[ParsedMoleculeRecord] = []
    errors: list[dict[str, Any]] = []
    for row_idx, row in enumerate(reader, start=1):
        raw_smi = (row.get(actual_smiles_col) or "").strip()
        if not raw_smi:
            errors.append({"row": row_idx, "error": "Empty SMILES."})
            continue
        try:
            mol = Chem.MolFromSmiles(raw_smi)
            if mol is None:
                raise MolecularValidationError(f"Invalid SMILES: {raw_smi}")
            mol_name = (row.get(actual_name_col) or "").strip() if actual_name_col else None
            std = standardize_molecule(
                mol=mol,
                original_input=raw_smi,
                input_format="csv",
                remove_salts=remove_salts,
                neutralize_charges=neutralize_charges,
            )
            records.append(
                ParsedMoleculeRecord(
                    name=mol_name or None,
                    standardization=std,
                    raw_properties=dict(row),
                )
            )
        except Exception as exc:
            errors.append({"row": row_idx, "smiles": raw_smi, "error": str(exc)})
    return records, errors
