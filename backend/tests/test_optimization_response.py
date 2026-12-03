"""Contract tests for the Molecular Optimization presentation response."""

from app.api.v1.generative import _candidate_presentation


def test_candidate_presentation_flattens_optimizer_payload_for_ui():
    candidate = {
        "smiles": "CCO",
        "tanimoto_to_seed": 0.42,
        "applicability_domain": "warning_boundary",
        "on_pareto_front": True,
        "pareto_rank": 0,
        "requires_experimental_validation": True,
        "filters": {
            "qed": 0.51,
            "sa_score": 2.1,
            "pains_brenk_alerts": ["phenol_ester"],
            "lipinski_violations": 0,
            "veber_pass": True,
        },
        "predictions": {
            "hia_prob": 0.72,
            "hob_20_prob": 0.63,
            "hob_continuous_pct": 58.0,
        },
        "objectives": {
            "similarity": 0.42,
            "hia_uncertainty_penalized": 0.7,
            "hob_uncertainty_penalized": 0.55,
            "metabolic_stability": 0.4,
            "synthesizability": 0.79,
        },
        "uncertainty": {"epistemic_hia_std": 0.04},
    }

    result = _candidate_presentation(candidate)

    assert result["qed"] == 0.51
    assert result["sa_score"] == 2.1
    assert result["similarity"] == 0.42
    assert result["hia_prob"] == 0.72
    assert result["hob_continuous_pct"] == 58.0
    assert result["ad_status"] == "warning_boundary"
    assert result["structural_alerts"] == ["phenol_ester"]
    assert result["on_pareto_front"] is True
