"""Service helper for standardizing, featurizing, and persisting Molecule records."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import Molecule
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import (
    compute_fingerprints,
    compute_mordred_descriptors,
    compute_rdkit_descriptors,
)
from app.molecular.graph_builder import summarize_graph
from app.molecular.standardization import StandardizationResult


def persist_standardized_molecule(
    db: Session,
    project_id: str,
    std: StandardizationResult,
    name: str | None = None,
    generate_3d: bool = True,
    num_conformers: int = 3,
    include_mordred: bool = False,
) -> tuple[Molecule, bool]:
    """Persist molecule or return existing project-scoped molecule if InChIKey matches.

    Returns (molecule, is_duplicate).
    """
    existing = (
        db.query(Molecule)
        .filter(Molecule.project_id == project_id, Molecule.inchikey == std.inchikey)
        .first()
    )
    if existing is not None:
        return existing, True

    assert std.mol is not None
    rd_desc = compute_rdkit_descriptors(std.mol)
    fps = compute_fingerprints(std.mol)
    fps_serializable = {
        "ecfp4_on_bits": fps["ecfp4_on_bits"],
        "ecfp4_dim": fps["ecfp4_dim"],
        "fcfp2_counts": {str(k): v for k, v in fps["fcfp2_counts"].items()},
        "fcfp4_counts": {str(k): v for k, v in fps["fcfp4_counts"].items()},
        "maccs_on_bits": fps["maccs_on_bits"],
    }

    descriptors_payload: dict = dict(rd_desc)
    if include_mordred:
        descriptors_payload["mordred"] = compute_mordred_descriptors(std.mol, max_descriptors=150)

    conformers = (
        generate_conformers(std.mol, num_conformers=num_conformers, optimize=True)
        if generate_3d
        else []
    )
    graph_summary = summarize_graph(std.mol)

    mol_obj = Molecule(
        project_id=project_id,
        name=name,
        original_input=std.original_input,
        input_format=std.input_format,
        original_smiles=std.original_smiles,
        canonical_smiles=std.canonical_smiles,
        standardized_smiles=std.standardized_smiles,
        inchi=std.inchi,
        inchikey=std.inchikey,
        murcko_scaffold=std.murcko_scaffold,
        molecular_formula=std.molecular_formula,
        molecular_weight=rd_desc["MolWt"],
        logp=rd_desc["MolLogP"],
        tpsa=rd_desc["TPSA"],
        hbd=int(rd_desc["NumHDonors"]),
        hba=int(rd_desc["NumHAcceptors"]),
        rotatable_bonds=int(rd_desc["NumRotatableBonds"]),
        formal_charge=std.formal_charge,
        num_rings=int(rd_desc["RingCount"]),
        aromatic_rings=int(rd_desc["NumAromaticRings"]),
        qed=rd_desc["QED"],
        sa_score=rd_desc["SAScore"],
        stereocenters_count=std.stereocenters_count,
        has_salts_removed=std.has_salts_removed,
        standardization_log=[
            *std.transformations,
            *[{"step": "warning", "message": w} for w in std.warnings],
        ],
        descriptors_json=descriptors_payload,
        fingerprints_json=fps_serializable,
        conformers_json=conformers,
        graph_summary_json=graph_summary,
    )
    db.add(mol_obj)
    db.commit()
    db.refresh(mol_obj)
    return mol_obj, False
