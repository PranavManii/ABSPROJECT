"""Scientific Report Agent: builds structured Markdown & JSON reports grounded in verified outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_scientific_report(state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    mol = state.get("molecular_profile", {})
    pred = state.get("prediction_result", {})
    outputs = pred.get("outputs", {})
    pk = pred.get("pk_factors", {})
    biomoe = pred.get("biomoe_weights", {})
    ad = state.get("applicability_domain", {})
    critic = state.get("critic_findings", {})
    kg = state.get("kg_evidence", {})
    opt = state.get("optimization_result", {})
    exp_plan = state.get("experiment_plan", {})
    citations = state.get("citations", [])
    model = state.get("model", {})
    uncertainty = pred.get("uncertainty_raw", {})
    hob_interval = pred.get("hob_confidence_interval")
    model_caveats = model.get("caveats", {})

    report_json: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "goal": state.get("goal"),
        "model": model,
        "compound": {
            "smiles": mol.get("standardized_smiles") or state.get("smiles"),
            "inchikey": mol.get("inchikey"),
            "formula": mol.get("formula"),
            "descriptors": mol.get("descriptors", {}),
        },
        "predictions": outputs,
        "mechanistic_pk": pk,
        "biomoe_attribution": biomoe,
        "applicability_domain": ad,
        "critic_audit": critic,
        "kg_evidence_count": len(kg.get("evidence_paths", [])),
        "optimization_pareto_count": len(opt.get("pareto_front", [])),
        "experiment_plan": exp_plan,
        "citations": citations,
        "limitations": [
            "Computational predictions from BioFusion-MoE are for preliminary research screening only, not clinical diagnosis or prescribing.",
            "ETKDGv3 3D conformers represent computational vacuum ensembles, not bound bioactive conformations.",
            pk.get("disclaimer", ""),
        ],
    }

    hia_cont = outputs.get("hia_continuous_pct")
    hob_cont = outputs.get("hob_continuous_pct")
    hia_cont_txt = f"Est. {hia_cont}%" if hia_cont is not None else "Continuous % unavailable (binary labels only)"
    hob_cont_txt = f"{hob_cont}%" if hob_cont is not None else "Unavailable (F >= 20% binary labels only)"

    md_lines = [
        "# PharmaIntelligence Scientific Assessment Report",
        "",
        f"**Research Goal:** {state.get('goal', 'ADME & PK Assessment')}",
        (
            f"**Model:** {model.get('name', 'BioFusion-MoE')} "
            f"v{model.get('version', 'unknown')} ({model.get('stage', 'unknown')})"
        ),
        f"**Standardized SMILES:** `{report_json['compound']['smiles']}`",
        f"**InChIKey:** `{mol.get('inchikey', 'N/A')}` | **Formula:** `{mol.get('formula', 'N/A')}`",
        "",
        "## 1. BioFusion-MoE Pharmacokinetic Predictions",
        f"- **HIA Probability:** {outputs.get('hia_prob', 'N/A')} (Class: {outputs.get('hia_binary', 'N/A')}, {hia_cont_txt})",
        f"- **HOB (>20% threshold) Probability:** {outputs.get('hob_20_prob', 'N/A')}",
        f"- **HOB (>50% threshold) Probability:** {outputs.get('hob_50_prob', 'N/A')} (Ordinal consistency enforced: P(>50%) <= P(>20%))",
        f"- **HOB Continuous Estimate:** {hob_cont_txt}",
        f"- **HIA Epistemic Uncertainty (MC-dropout std):** {uncertainty.get('epistemic_hia_std', 'N/A')}",
        (
            f"- **HOB Predictive Interval:** [{hob_interval.get('lower')}%, {hob_interval.get('upper')}%] ({hob_interval.get('method')})"
            if isinstance(hob_interval, dict) and hob_interval.get("available")
            else f"- **HOB Predictive Interval:** Unavailable ({hob_interval.get('reason') if isinstance(hob_interval, dict) else 'Not available for this checkpoint.'})"
        ),
        f"- **Mechanistic PK Decomposition (F = Fa x Fg x Fh):** Fa={pk.get('fa', 'N/A')}, Fg={pk.get('fg', 'N/A')}, Fh={pk.get('fh', 'N/A')} -> F={pk.get('f_total', 'N/A')}",
        "",
        "## 2. Plain-Language Interpretation",
        (
            f"- **What the HIA result means:** The model assigned an intestinal-absorption screening probability of "
            f"{outputs.get('hia_prob', 'N/A')}. It is not a clinical outcome or a dose recommendation."
        ),
        (
            "- **What the HOB result means:** "
            + (
                f"The continuous oral-bioavailability signal is {hob_cont}%. "
                if hob_cont is not None
                else f"The oral-bioavailability (>20%) screening probability is {outputs.get('hob_20_prob', 'N/A')} (continuous % unsupported without continuous experimental training labels). "
            )
            + "This is a computational estimate that requires experimental validation."
        ),
        (
            f"- **How to read uncertainty:** HIA epistemic uncertainty is "
            f"{uncertainty.get('epistemic_hia_std', 'N/A')}; a lower value means repeated model estimates are more stable, not that the prediction is proven correct."
        ),
        "",
        "## 3. Trustworthiness & Applicability Domain",
        f"- **Domain Status:** `{ad.get('status', 'unknown')}` (Max Tanimoto: {ad.get('max_tanimoto', 'N/A')}, Novel Scaffold: {ad.get('is_novel_scaffold', 'N/A')})",
        f"- **Abstention Recommended:** `{ad.get('should_abstain', False)}`",
        "",
        "## 4. Scientific Critic Audit",
        f"- **Severity:** `{critic.get('overall_status', 'ok')}`",
        *[f"- {issue}" for issue in critic.get("issues", [])],
        "",
        "## 5. Recommended Experimental Validation Plan",
        *[f"- {step}" for step in exp_plan.get("recommended_assays", [])],
        "",
        "## 6. Evidence Provenance & Citations",
        *(
            [f"- {c.get('provenance')}: {c.get('summary')}" for c in citations[:10]]
            or ["- No matching curated knowledge-graph evidence was retrieved for this structure."]
        ),
        "",
        "## 7. Scientific Limitations & Disclaimer",
        "- Intended strictly for computational research screening; experimental ADME/PK assays are required prior to advancement.",
        *[f"- {value}" for value in model_caveats.values() if value],
    ]

    return "\n".join(md_lines), report_json
