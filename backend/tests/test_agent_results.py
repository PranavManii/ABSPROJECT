"""Regression tests for reviewable Research Assistant results."""

from app.agents.report import build_scientific_report
from app.api.v1.agents import _analysis_snapshot


def test_analysis_snapshot_exposes_results_without_checkpoint_path():
    snapshot = _analysis_snapshot(
        {
            "checkpoint_path": "/private/model.pt",
            "model": {"name": "BioFusion-MoE", "version": "2.0.0-tdc"},
            "molecular_profile": {"formula": "C2H6O", "standardized_smiles": "CCO"},
            "prediction_result": {
                "outputs": {"hia_prob": 0.8},
                "uncertainty_raw": {"epistemic_hia_std": 0.1},
            },
            "applicability_domain": {"status": "in_domain"},
            "kg_evidence": {"evidence_paths": [{"relation": "supports"}]},
        }
    )

    assert snapshot["outputs"] == {"hia_prob": 0.8}
    assert snapshot["evidence"]["path_count"] == 1
    assert "checkpoint_path" not in snapshot


def test_report_states_model_caveat_and_absent_knowledge_graph_evidence():
    markdown, report = build_scientific_report(
        {
            "goal": "Assess test compound",
            "smiles": "CCO",
            "model": {
                "name": "BioFusion-MoE",
                "version": "2.0.0-tdc",
                "stage": "production",
                "caveats": {"hob20_label_proxy": "HOB20 is a proxy endpoint."},
            },
            "molecular_profile": {"formula": "C2H6O", "inchikey": "TEST"},
            "prediction_result": {
                "outputs": {"hia_prob": 0.8, "hob_continuous_pct": 60.0},
                "uncertainty_raw": {"epistemic_hia_std": 0.02},
                "hob_confidence_interval": {"lower": 50.0, "upper": 70.0},
            },
        }
    )

    assert report["model"]["version"] == "2.0.0-tdc"
    assert "HOB Predictive Interval" in markdown
    assert "Plain-Language Interpretation" in markdown
    assert "No matching curated knowledge-graph evidence" in markdown
    assert "HOB20 is a proxy endpoint." in markdown
