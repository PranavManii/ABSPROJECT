"""Unit tests for Uncertainty, Conformal, Applicability Domain, Explainability, KG, Optimization, Agents & Active Learning."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from app.active_learning.pipeline import compare_champion_vs_challenger, select_active_learning_candidates
from app.agents.graph import build_research_graph
from app.datasets.loaders import load_curated_reference_rows
from app.explainability.atom_mapping import build_atom_bond_substructure_explanations
from app.explainability.counterfactuals import generate_counterfactuals
from app.explainability.gradient_attr import compute_integrated_gradients_and_gnn_masks
from app.explainability.shap_explainer import compute_tabular_shap_for_biofusion
from app.generative.optimizer import run_pareto_molecular_optimization
from app.knowledge_graph.service import BiomedicalKnowledgeGraphService
from app.ml.inference import LoadedBioFusionCheckpoint
from app.ml.trainer import train_biofusion_moe
from app.db.models import DatasetRecord
from app.molecular.standardization import standardize_smiles
from app.uncertainty.calibration import apply_temperature_scaling, fit_temperature_scaling
from app.uncertainty.conformal import conformal_classification_set, conformal_regression_interval
from app.uncertainty.domain import assess_applicability_domain


def _make_dummy_records(n: int = 12) -> list[DatasetRecord]:
    rows = load_curated_reference_rows()[:n]
    recs = []
    for idx, r in enumerate(rows):
        std = standardize_smiles(r["smiles"])
        recs.append(
            DatasetRecord(
                id=f"rec-{idx}",
                dataset_id="ds-1",
                compound_name=r["name"],
                smiles=r["smiles"],
                canonical_smiles=std.standardized_smiles,
                inchikey=std.inchikey,
                murcko_scaffold=std.murcko_scaffold,
                target_hia_binary=r["target_hia_binary"],
                target_hia_continuous=r["target_hia_continuous"],
                target_hob_continuous=r["target_hob_continuous"],
                target_hob_20=r["target_hob_20"],
                target_hob_50=r["target_hob_50"],
                target_solubility=r["target_solubility"],
                target_permeability=r["target_permeability"],
                target_pgp=r["target_pgp"],
                target_metabolism=r["target_metabolism"],
            )
        )
    return recs


def test_uncertainty_calibration_conformal_and_domain():
    probs = np.array([0.85, 0.72, 0.15, 0.25, 0.91, 0.08])
    y = np.array([1, 1, 0, 0, 1, 0])
    temp = fit_temperature_scaling(probs, y)
    assert 0.1 <= temp <= 15.0
    assert 0.0 < apply_temperature_scaling(0.8, temp) < 1.0

    ci = conformal_regression_interval(55.0, [2.0, 5.0, 8.0, 12.0, 15.0], alpha=0.1)
    assert ci["lower"] <= 55.0 <= ci["upper"]

    cset = conformal_classification_set(0.52, alpha=0.1)
    assert len(cset["prediction_set"]) >= 1

    train_smis = ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
    ad_in = assess_applicability_domain("CC(=O)Oc1ccccc1C(=O)O", train_smis)
    assert ad_in["status"] == "in_domain"

    # Structurally distant macrocycle/peptide should be out of domain vs simple benzoic acids
    ad_ood = assess_applicability_domain("CCCCCCCCCCCCCCCCCCCCNC(=O)C(F)(F)C(F)(F)C(F)(F)F", train_smis)
    assert ad_ood["status"] == "out_of_domain"
    assert ad_ood["should_abstain"] is True


def test_kg_leakage_guard_and_evidence_separation():
    kg = BiomedicalKnowledgeGraphService()
    std = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O")
    kg.register_molecule_evidence(
        smiles=std.standardized_smiles,
        inchikey=std.inchikey,
        label_name="HIA",
        value=0.95,
        provenance="TestAssay",
        kind="EVIDENCE",
    )
    res_allowed = kg.query_molecule_mechanisms(std.standardized_smiles)
    assert len(res_allowed["direct_molecule_records"]) == 1

    # Held-out exclusion must hide direct molecule label!
    res_blocked = kg.query_molecule_mechanisms(std.standardized_smiles, exclude_inchikeys={std.inchikey})
    assert len(res_blocked["direct_molecule_records"]) == 0
    assert res_blocked["leakage_guard_active"] is True


def test_end_to_end_ml_explain_optimize_agents_al(tmp_path: Path):
    recs = _make_dummy_records(12)
    res = train_biofusion_moe(
        train_records=recs[:8],
        val_records=recs[8:10],
        test_records=recs[10:],
        artifact_dir=tmp_path / "ckpt",
        config={"epochs": 3, "d_model": 48},
    )
    ckpt_path = res["checkpoint_path"]
    ckpt = LoadedBioFusionCheckpoint(ckpt_path)

    smi = "CC(=O)Oc1ccccc1C(=O)O"
    ig = compute_integrated_gradients_and_gnn_masks(ckpt, smi, steps=4)
    assert len(ig["atom_scores"]) > 0
    mapped = build_atom_bond_substructure_explanations(smi, ig["atom_scores"], ig["bond_scores"])
    assert "<svg" in mapped["highlighted_svg"]

    shap_vals = compute_tabular_shap_for_biofusion(ckpt, smi, nsamples=12)
    assert len(shap_vals) > 0

    cfs = generate_counterfactuals(ckpt, smi, max_candidates=2)
    assert isinstance(cfs, list)

    opt = run_pareto_molecular_optimization(ckpt, smi, generations=1, population_size=5, min_similarity=0.2)
    assert len(opt["pareto_front"]) >= 1
    assert opt["pareto_front"][0]["is_computational_candidate"] is True

    # LangGraph 9-agent workflow with human approval pause
    graph = build_research_graph()
    paused_state = graph.invoke(
        {
            "run_id": "run-test-1",
            "project_id": "proj-1",
            "goal": "Assess Aspirin oral bioavailability",
            "smiles": smi,
            "checkpoint_path": ckpt_path,
            "require_human_approval": True,
            "approval_granted": False,
            "run_design_optimization": False,
            "timeline": [],
            "citations": [],
        }
    )
    assert paused_state["status"] == "awaiting_approval"
    assert len(paused_state["timeline"]) >= 8

    # Active Learning acquisition + comparison
    al_cands = select_active_learning_candidates(
        ckpt, ["COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", "CN(C)C(=N)N=C(N)N"], top_k=2
    )
    assert len(al_cands) == 2
    comp = compare_champion_vs_challenger({"hia_binary": {"roc_auc": 0.78}}, {"hia_binary": {"roc_auc": 0.84}})
    assert comp["promote_recommended"] is True
