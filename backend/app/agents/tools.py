"""Structured scientific tools bound to real molecular, ML, KG, and optimization engines."""

from __future__ import annotations

from typing import Any

from app.generative.optimizer import run_pareto_molecular_optimization
from app.knowledge_graph.service import BiomedicalKnowledgeGraphService
from app.ml.inference import load_checkpoint, predict_with_biofusion
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import compute_rdkit_descriptors
from app.molecular.standardization import standardize_smiles
from app.uncertainty.conformal import conformal_classification_set, conformal_regression_interval
from app.uncertainty.domain import assess_applicability_domain


def tool_molecular_intelligence(smiles: str) -> dict[str, Any]:
    std = standardize_smiles(smiles)
    assert std.mol is not None
    desc = compute_rdkit_descriptors(std.mol)
    confs = generate_conformers(std.mol, num_conformers=2, optimize=True)
    return {
        "original_smiles": std.original_smiles,
        "standardized_smiles": std.standardized_smiles,
        "inchikey": std.inchikey,
        "murcko_scaffold": std.murcko_scaffold,
        "formula": std.molecular_formula,
        "formal_charge": std.formal_charge,
        "stereocenters_count": std.stereocenters_count,
        "has_salts_removed": std.has_salts_removed,
        "transformations": std.transformations,
        "warnings": std.warnings,
        "descriptors": desc,
        "num_conformers": len(confs),
        "lowest_conformer_energy": confs[0]["energy_kcal_mol"] if confs else None,
    }


def tool_research_evidence(smiles: str, exclude_inchikeys: set[str] | None = None) -> dict[str, Any]:
    kg = BiomedicalKnowledgeGraphService()
    return kg.query_molecule_mechanisms(
        smiles=smiles,
        exclude_inchikeys=exclude_inchikeys,
        include_hypotheses=False,
    )


def tool_predict_biofusion(checkpoint_path: str, smiles: str) -> dict[str, Any]:
    ckpt = load_checkpoint(checkpoint_path)
    pred = predict_with_biofusion(ckpt, [smiles], use_mc_dropout=True, mc_samples=6)[0]
    ad = assess_applicability_domain(
        query_smiles=smiles,
        train_smiles=ckpt.train_smiles,
        epistemic_std=pred["uncertainty_raw"]["epistemic_hia_std"],
    )
    hob_cont = pred["outputs"].get("hob_continuous_pct")
    hob_ci = conformal_regression_interval(
        float(hob_cont) if hob_cont is not None else 0.0,
        getattr(ckpt, "val_residuals_hob", []) if hob_cont is not None else [],
    )
    hia_set = conformal_classification_set(
        pred["outputs"]["hia_prob"],
        cal_scores=getattr(ckpt, "val_cal_scores_hia", []),
    )
    pred["hob_confidence_interval"] = hob_ci
    pred["hia_conformal_set"] = hia_set
    return {"prediction": pred, "applicability_domain": ad}


def tool_optimize_candidates(checkpoint_path: str, smiles: str) -> dict[str, Any]:
    ckpt = load_checkpoint(checkpoint_path)
    return run_pareto_molecular_optimization(
        checkpoint=ckpt,
        seed_smiles=smiles,
        generations=2,
        population_size=8,
    )
