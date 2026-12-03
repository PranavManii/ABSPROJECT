"""Prediction Studio endpoints: single & batch inference with PK, BioMoE, conformal CI, and AD."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_permission, require_project_access
from app.core.exceptions import NotFoundError, ValidationError
from app.db.models import ModelArtifact, Molecule, PredictionRecord, User
from app.db.session import get_db
from app.ml.inference import load_checkpoint, predict_with_biofusion
from app.molecular.parsers import parse_smiles_input
from app.molecular.service import persist_standardized_molecule
from app.schemas.workflows import PredictBatchRequest, PredictSingleRequest, PredictionResponse
from app.uncertainty.conformal import conformal_classification_set, conformal_regression_interval
from app.uncertainty.domain import assess_applicability_domain

router = APIRouter(prefix="/predictions", tags=["Predictions"])


def _run_and_persist_predictions(
    db: Session,
    project_id: str,
    model_art: ModelArtifact,
    molecules: list[Molecule],
    phys_params: list[list[float]] | None = None,
    use_mc_dropout: bool = True,
    available_modalities: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> list[PredictionRecord]:
    ckpt = load_checkpoint(model_art.artifact_path)
    smiles_list = [m.standardized_smiles for m in molecules]
    raw_preds = predict_with_biofusion(
        checkpoint=ckpt,
        smiles_list=smiles_list,
        phys_params=phys_params,
        use_mc_dropout=use_mc_dropout,
        available_modalities=available_modalities,
    )

    records: list[PredictionRecord] = []
    for mol_obj, p in zip(molecules, raw_preds):
        emb = np.asarray(p["embedding"], dtype=np.float32)
        mol_obj.embedding_vector = emb[:256].tolist() if len(emb) >= 256 else np.pad(emb, (0, 256 - len(emb))).tolist()

        ad = assess_applicability_domain(
            query_smiles=mol_obj.standardized_smiles,
            train_smiles=ckpt.train_smiles,
            query_embedding=emb,
            train_embeddings=ckpt.train_embeddings,
            epistemic_std=p["uncertainty_raw"]["epistemic_hia_std"],
        )
        hob_ci = conformal_regression_interval(
            p["outputs"]["hob_continuous_pct"],
            ckpt.val_residuals_hob,
            fallback_std=p["uncertainty_raw"]["aleatoric_hob_std"] * 10.0,
        )
        hia_set = conformal_classification_set(p["outputs"]["hia_prob"])

        uncertainty_payload = {
            **p["uncertainty_raw"],
            "hob_conformal_interval": hob_ci,
            "hia_conformal_set": hia_set,
        }
        warnings = list(ad.get("warnings", []))
        if hia_set["is_ambiguous"]:
            warnings.append("Conformal HIA prediction set is ambiguous ({0, 1}); low classification confidence.")

        rec = PredictionRecord(
            project_id=project_id,
            molecule_id=mol_obj.id,
            model_id=model_art.id,
            outputs_json=p["outputs"],
            pk_factors_json=p["pk_factors"],
            biomoe_weights_json=p["biomoe_weights"],
            modality_weights_json=p["modality_weights"],
            uncertainty_json=uncertainty_payload,
            applicability_domain_json=ad,
            warnings_json=warnings,
        )
        db.add(rec)
        records.append(rec)

    db.commit()
    for r in records:
        db.refresh(r)
    return records


@router.post("/predict", response_model=PredictionResponse, status_code=201)
def predict_single(
    payload: PredictSingleRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    model_art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.id == payload.model_id, ModelArtifact.project_id == payload.project_id)
        .first()
    )
    if not model_art:
        raise NotFoundError(f"Model '{payload.model_id}' not found in project.")

    if payload.molecule_id:
        mol_obj = (
            db.query(Molecule)
            .filter(Molecule.id == payload.molecule_id, Molecule.project_id == payload.project_id)
            .first()
        )
        if not mol_obj:
            raise NotFoundError(f"Molecule '{payload.molecule_id}' not found.")
    elif payload.smiles:
        parsed = parse_smiles_input(payload.smiles)
        mol_obj, _ = persist_standardized_molecule(db, payload.project_id, parsed.standardization)
    else:
        raise ValidationError("Either 'molecule_id' or 'smiles' must be provided.")

    phys = None
    if payload.physiological_params is not None:
        pp = payload.physiological_params
        phys = [[pp.dose_mg_norm, pp.solubility_enhancer, pp.gastric_ph_norm, pp.transit_time_norm, pp.hepatic_qh_norm]]

    recs = _run_and_persist_predictions(
        db=db,
        project_id=payload.project_id,
        model_art=model_art,
        molecules=[mol_obj],
        phys_params=phys,
        use_mc_dropout=payload.use_mc_dropout,
        available_modalities=payload.available_modalities,
    )
    return PredictionResponse.model_validate(recs[0], from_attributes=True)


@router.post("/batch", response_model=list[PredictionResponse], status_code=201)
def predict_batch(
    payload: PredictBatchRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    model_art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.id == payload.model_id, ModelArtifact.project_id == payload.project_id)
        .first()
    )
    if not model_art:
        raise NotFoundError(f"Model '{payload.model_id}' not found in project.")

    mols: list[Molecule] = []
    if payload.molecule_ids:
        mols = (
            db.query(Molecule)
            .filter(Molecule.project_id == payload.project_id, Molecule.id.in_(payload.molecule_ids))
            .all()
        )
    elif payload.smiles_list:
        for smi in payload.smiles_list:
            parsed = parse_smiles_input(smi)
            m, _ = persist_standardized_molecule(db, payload.project_id, parsed.standardization)
            mols.append(m)
    else:
        raise ValidationError("Provide either 'molecule_ids' or 'smiles_list'.")

    if not mols:
        raise ValidationError("No valid molecules resolved for batch prediction.")

    recs = _run_and_persist_predictions(
        db=db,
        project_id=payload.project_id,
        model_art=model_art,
        molecules=mols,
        use_mc_dropout=payload.use_mc_dropout,
    )
    return [PredictionResponse.model_validate(r, from_attributes=True) for r in recs]


@router.get("", response_model=list[PredictionResponse])
def list_predictions(
    project_id: str,
    limit: int = 50,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    recs = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.project_id == project_id)
        .order_by(PredictionRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return [PredictionResponse.model_validate(r, from_attributes=True) for r in recs]
