"""Molecular Design Studio endpoints: constrained Pareto-front multi-objective optimization."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_permission, require_project_access
from app.core.exceptions import NotFoundError
from app.db.models import ModelArtifact, Molecule, OptimizationRun, User
from app.db.session import get_db
from app.generative.optimizer import run_pareto_molecular_optimization
from app.ml.inference import load_checkpoint
from app.schemas.workflows import OptimizationRunResponse, OptimizeMoleculeRequest

router = APIRouter(prefix="/generative", tags=["Molecular Optimization"])


def _candidate_presentation(candidate: dict) -> dict:
    """Flatten optimizer internals into the stable candidate shape used by the UI/API."""
    filters = candidate.get("filters") or {}
    objectives = candidate.get("objectives") or {}
    predictions = candidate.get("predictions") or {}
    return {
        "smiles": candidate.get("smiles"),
        "qed": filters.get("qed", objectives.get("qed")),
        "sa_score": filters.get("sa_score"),
        "similarity": objectives.get(
            "similarity", candidate.get("tanimoto_to_seed")
        ),
        "hia_prob": predictions.get("hia_prob"),
        "hob_20_prob": predictions.get("hob_20_prob"),
        "hob_continuous_pct": predictions.get("hob_continuous_pct"),
        "hia_uncertainty_penalized": objectives.get(
            "hia_uncertainty_penalized"
        ),
        "hob_uncertainty_penalized": objectives.get(
            "hob_uncertainty_penalized"
        ),
        "metabolic_stability": objectives.get("metabolic_stability"),
        "synthesizability": objectives.get("synthesizability"),
        "on_pareto_front": bool(candidate.get("on_pareto_front", False)),
        "pareto_rank": candidate.get("pareto_rank"),
        "ad_status": candidate.get("applicability_domain"),
        # The RDKit catalog joins PAINS and Brenk hits. Keep the neutral label
        # rather than incorrectly representing every hit as a PAINS alert.
        "structural_alerts": filters.get("pains_brenk_alerts", []),
        "lipinski_violations": filters.get("lipinski_violations"),
        "veber_pass": filters.get("veber_pass"),
        "requires_experimental_validation": bool(
            candidate.get("requires_experimental_validation", True)
        ),
        "objectives": objectives,
        "uncertainty": candidate.get("uncertainty", {}),
    }


def _optimization_response(run: OptimizationRun) -> OptimizationRunResponse:
    response = OptimizationRunResponse.model_validate(run, from_attributes=True)
    return response.model_copy(
        update={
            "pareto_front_json": [
                _candidate_presentation(candidate)
                for candidate in run.pareto_front_json
            ],
            "all_candidates_json": [
                _candidate_presentation(candidate)
                for candidate in run.all_candidates_json
            ],
        }
    )


@router.post("/optimize", response_model=OptimizationRunResponse, status_code=201)
def optimize_molecule(
    payload: OptimizeMoleculeRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    require_project_access(payload.project_id, user, db)
    mol_obj = (
        db.query(Molecule)
        .filter(Molecule.id == payload.seed_molecule_id, Molecule.project_id == payload.project_id)
        .first()
    )
    if not mol_obj:
        raise NotFoundError(f"Seed molecule '{payload.seed_molecule_id}' not found.")
    model_art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.id == payload.model_id, ModelArtifact.project_id == payload.project_id)
        .first()
    )
    if not model_art:
        raise NotFoundError(f"Model '{payload.model_id}' not found.")

    ckpt = load_checkpoint(model_art.artifact_path)
    result = run_pareto_molecular_optimization(
        checkpoint=ckpt,
        seed_smiles=mol_obj.standardized_smiles,
        generations=payload.generations,
        population_size=payload.population_size,
        min_similarity=payload.min_similarity,
        max_sa_score=payload.max_sa_score,
    )

    opt_run = OptimizationRun(
        project_id=payload.project_id,
        seed_molecule_id=mol_obj.id,
        model_id=model_art.id,
        objectives_json={
            "objectives": [
                "hia_uncertainty_penalized",
                "hob_uncertainty_penalized",
                "metabolic_stability",
                "qed",
                "synthesizability",
                "similarity",
            ]
        },
        constraints_json={
            "min_similarity": payload.min_similarity,
            "max_sa_score": payload.max_sa_score,
        },
        pareto_front_json=result["pareto_front"],
        all_candidates_json=result["all_candidates"],
        status="completed",
    )
    db.add(opt_run)
    db.commit()
    db.refresh(opt_run)
    return _optimization_response(opt_run)


@router.get("/runs", response_model=list[OptimizationRunResponse])
def list_optimization_runs(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    runs = (
        db.query(OptimizationRun)
        .filter(OptimizationRun.project_id == project_id)
        .order_by(OptimizationRun.created_at.desc())
        .all()
    )
    return [_optimization_response(run) for run in runs]
