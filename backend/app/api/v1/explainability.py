"""Explainability Studio endpoints: SHAP, Integrated Gradients, GNNExplainer, Atom SVG, Counterfactuals."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_permission, require_project_access
from app.core.exceptions import NotFoundError
from app.db.models import ExplanationRecord, ModelArtifact, Molecule, User
from app.db.session import get_db
from app.explainability.atom_mapping import build_atom_bond_substructure_explanations
from app.explainability.counterfactuals import find_similar_molecules, generate_counterfactuals
from app.explainability.gradient_attr import compute_integrated_gradients_and_gnn_masks
from app.explainability.shap_explainer import compute_tabular_shap_for_biofusion
from app.ml.inference import load_checkpoint
from app.schemas.workflows import ExplainRequest, ExplanationResponse

router = APIRouter(prefix="/explainability", tags=["Explainability"])


@router.post("/explain", response_model=ExplanationResponse, status_code=201)
def explain_molecule(
    payload: ExplainRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    mol_obj = (
        db.query(Molecule)
        .filter(Molecule.id == payload.molecule_id, Molecule.project_id == payload.project_id)
        .first()
    )
    if not mol_obj:
        raise NotFoundError(f"Molecule '{payload.molecule_id}' not found.")
    model_art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.id == payload.model_id, ModelArtifact.project_id == payload.project_id)
        .first()
    )
    if not model_art:
        raise NotFoundError(f"Model '{payload.model_id}' not found.")

    ckpt = load_checkpoint(model_art.artifact_path)
    ig_gnn = compute_integrated_gradients_and_gnn_masks(
        ckpt, mol_obj.standardized_smiles, target=payload.target
    )
    mapped = build_atom_bond_substructure_explanations(
        mol_obj.standardized_smiles,
        atom_scores=ig_gnn["atom_scores"],
        bond_scores=ig_gnn["bond_scores"],
    )
    shap_vals = (
        compute_tabular_shap_for_biofusion(ckpt, mol_obj.standardized_smiles, target=payload.target)
        if payload.include_shap
        else []
    )
    cfs = (
        generate_counterfactuals(ckpt, mol_obj.standardized_smiles)
        if payload.include_counterfactuals
        else []
    )
    sim_mols = find_similar_molecules(mol_obj.standardized_smiles, ckpt.train_smiles)

    rec = ExplanationRecord(
        project_id=payload.project_id,
        prediction_id=payload.prediction_id,
        molecule_id=mol_obj.id,
        atom_attributions_json=mapped["atom_attributions"],
        bond_attributions_json=mapped["bond_attributions"],
        shap_values_json=shap_vals,
        substructure_attributions_json=mapped["substructure_attributions"],
        counterfactuals_json=cfs,
        similar_molecules_json=sim_mols,
        highlighted_svg=mapped["highlighted_svg"],
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return ExplanationResponse.model_validate(rec, from_attributes=True)
