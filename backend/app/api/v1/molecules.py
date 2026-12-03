"""Molecular Input, Standardization, 3D Conformer, and Descriptor endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session
from rdkit import Chem

from app.api.deps import get_current_user, require_permission, require_project_access
from app.core.exceptions import NotFoundError, ValidationError
from app.db.models import Molecule, User
from app.db.session import get_db
from app.molecular.parsers import (
    parse_csv_bytes,
    parse_molblock_input,
    parse_sdf_bytes,
    parse_smiles_input,
)
from app.molecular.service import persist_standardized_molecule
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import compute_rdkit_descriptors
from app.schemas.molecules import (
    BatchUploadResponse,
    MoleculeDetailResponse,
    MoleculeParseRequest,
    MoleculeSummaryResponse,
    StructurePreview,
    StructurePreviewRequest,
)

router = APIRouter(prefix="/molecules", tags=["Molecules"])


@router.post("/preview", response_model=StructurePreview)
def preview_structure(payload: StructurePreviewRequest, user: User = Depends(require_permission("read"))):
    """Preview only the supplied structure; never create or retrieve a project record."""
    std = parse_smiles_input(payload.smiles).standardization
    # Explanation indices refer to MolFromSmiles(standardized_smiles), not to
    # the input order. AddHs in generate_conformers appends the hydrogens.
    mol = Chem.MolFromSmiles(std.standardized_smiles)
    if mol is None or mol.GetNumHeavyAtoms() > 160:
        raise ValidationError("Structure preview supports compounds up to 160 heavy atoms.")
    try:
        conformers = generate_conformers(mol, payload.num_conformers)
    except (RuntimeError, ValueError):
        conformers = []
    return StructurePreview(
        standardized_smiles=std.standardized_smiles,
        molecular_formula=std.molecular_formula,
        descriptors=compute_rdkit_descriptors(mol),
        conformers=conformers,
    )


@router.post("/parse", response_model=MoleculeDetailResponse, status_code=201)
def parse_molecule(
    payload: MoleculeParseRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    if payload.smiles:
        parsed = parse_smiles_input(
            payload.smiles,
            name=payload.name,
            remove_salts=payload.remove_salts,
            neutralize_charges=payload.neutralize_charges,
        )
    elif payload.molblock:
        parsed = parse_molblock_input(
            payload.molblock,
            name=payload.name,
            remove_salts=payload.remove_salts,
            neutralize_charges=payload.neutralize_charges,
        )
    else:
        raise ValidationError("Either 'smiles' or 'molblock' must be provided.")

    mol_obj, _ = persist_standardized_molecule(
        db=db,
        project_id=payload.project_id,
        std=parsed.standardization,
        name=parsed.name,
        generate_3d=payload.generate_3d,
        num_conformers=payload.num_conformers,
        include_mordred=payload.include_mordred,
    )
    return MoleculeDetailResponse.model_validate(mol_obj, from_attributes=True)


@router.post("/upload/sdf", response_model=BatchUploadResponse, status_code=201)
async def upload_sdf(
    project_id: str = Form(...),
    file: UploadFile = File(...),
    remove_salts: bool = Form(True),
    generate_3d: bool = Form(False),
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    content = await file.read()
    records, errors = parse_sdf_bytes(content, remove_salts=remove_salts)
    created: list[MoleculeSummaryResponse] = []
    dup_count = 0
    for rec in records:
        m, is_dup = persist_standardized_molecule(
            db, project_id, rec.standardization, name=rec.name, generate_3d=generate_3d
        )
        if is_dup:
            dup_count += 1
        else:
            created.append(MoleculeSummaryResponse.model_validate(m, from_attributes=True))
    return BatchUploadResponse(
        created_count=len(created),
        duplicate_count=dup_count,
        error_count=len(errors),
        molecules=created,
        errors=errors,
    )


@router.post("/upload/csv", response_model=BatchUploadResponse, status_code=201)
async def upload_csv(
    project_id: str = Form(...),
    file: UploadFile = File(...),
    smiles_column: str = Form("smiles"),
    name_column: str = Form("name"),
    remove_salts: bool = Form(True),
    generate_3d: bool = Form(False),
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    content = await file.read()
    records, errors = parse_csv_bytes(
        content,
        smiles_column=smiles_column,
        name_column=name_column,
        remove_salts=remove_salts,
    )
    created: list[MoleculeSummaryResponse] = []
    dup_count = 0
    for rec in records:
        m, is_dup = persist_standardized_molecule(
            db, project_id, rec.standardization, name=rec.name, generate_3d=generate_3d
        )
        if is_dup:
            dup_count += 1
        else:
            created.append(MoleculeSummaryResponse.model_validate(m, from_attributes=True))
    return BatchUploadResponse(
        created_count=len(created),
        duplicate_count=dup_count,
        error_count=len(errors),
        molecules=created,
        errors=errors,
    )


@router.get("", response_model=list[MoleculeSummaryResponse])
def list_molecules(
    project_id: str,
    limit: int = 100,
    offset: int = 0,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    mols = (
        db.query(Molecule)
        .filter(Molecule.project_id == project_id)
        .order_by(Molecule.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [MoleculeSummaryResponse.model_validate(m, from_attributes=True) for m in mols]


@router.get("/{molecule_id}", response_model=MoleculeDetailResponse)
def get_molecule(
    molecule_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    mol = db.query(Molecule).filter(Molecule.id == molecule_id).first()
    if not mol:
        raise NotFoundError(f"Molecule '{molecule_id}' not found.")
    require_project_access(mol.project_id, user, db)
    return MoleculeDetailResponse.model_validate(mol, from_attributes=True)
