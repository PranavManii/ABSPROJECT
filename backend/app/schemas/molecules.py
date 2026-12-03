"""Molecular input, standardization, conformer, and descriptor schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class MoleculeParseRequest(BaseModel):
    project_id: str
    smiles: str | None = None
    molblock: str | None = None
    name: str | None = None
    remove_salts: bool = True
    neutralize_charges: bool = False
    generate_3d: bool = True
    num_conformers: int = Field(default=3, ge=1, le=10)
    include_mordred: bool = False


class StructurePreviewRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=4096)
    num_conformers: int = Field(default=3, ge=1, le=5)


class StructurePreview(BaseModel):
    standardized_smiles: str
    molecular_formula: str
    descriptors: dict[str, float]
    conformers: list[dict[str, Any]]


class MoleculeSummaryResponse(BaseModel):
    id: str
    project_id: str
    name: str | None
    original_smiles: str
    canonical_smiles: str
    standardized_smiles: str
    inchikey: str
    murcko_scaffold: str | None
    molecular_formula: str | None
    molecular_weight: float | None
    logp: float | None
    tpsa: float | None
    qed: float | None
    sa_score: float | None
    formal_charge: int | None
    stereocenters_count: int
    has_salts_removed: bool
    created_at: datetime


class MoleculeDetailResponse(MoleculeSummaryResponse):
    inchi: str | None
    hbd: int | None
    hba: int | None
    rotatable_bonds: int | None
    num_rings: int | None
    aromatic_rings: int | None
    standardization_log: list[dict[str, Any]]
    descriptors_json: dict[str, Any]
    fingerprints_json: dict[str, Any]
    conformers_json: list[dict[str, Any]]
    graph_summary_json: dict[str, Any]


class BatchUploadResponse(BaseModel):
    created_count: int
    duplicate_count: int
    error_count: int
    molecules: list[MoleculeSummaryResponse]
    errors: list[dict[str, Any]]
