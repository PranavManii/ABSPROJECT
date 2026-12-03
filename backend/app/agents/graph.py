"""LangGraph 9-Agent Research Orchestration Graph with human approval checkpointing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.graph import END, StateGraph

from app.agents.report import build_scientific_report
from app.agents.state import ResearchAgentState
from app.agents.tools import (
    tool_molecular_intelligence,
    tool_optimize_candidates,
    tool_predict_biofusion,
    tool_research_evidence,
)


def _append_event(state: ResearchAgentState, agent: str, summary: str, data: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    timeline = list(state.get("timeline", []))
    timeline.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "summary": summary,
            "details": data or {},
        }
    )
    return timeline


def molecular_intelligence_node(state: ResearchAgentState) -> dict[str, Any]:
    profile = tool_molecular_intelligence(state["smiles"])
    return {
        "current_node": "molecular_intelligence_agent",
        "molecular_profile": profile,
        "timeline": _append_event(
            state,
            "Molecular Intelligence Agent",
            f"Validated and standardized molecule ({profile['formula']}, InChIKey={profile['inchikey']}).",
            {"num_conformers": profile["num_conformers"], "warnings": profile["warnings"]},
        ),
    }


def research_agent_node(state: ResearchAgentState) -> dict[str, Any]:
    kg = tool_research_evidence(state["smiles"])
    citations = []
    seen = set()
    for p in kg.get("evidence_paths", []):
        prov = str(p.get("provenance", "Unknown"))
        if prov not in seen:
            seen.add(prov)
            citations.append(
                {
                    "provenance": prov,
                    "summary": f"{p.get('from')} -[{p.get('relation')}]-> {p.get('to')} (conf={p.get('confidence')})",
                }
            )
    return {
        "current_node": "research_agent",
        "kg_evidence": kg,
        "citations": citations,
        "timeline": _append_event(
            state,
            "Research Agent",
            f"Retrieved {len(kg.get('evidence_paths', []))} evidence-grounded KG paths across {len(kg.get('matched_substructures', []))} substructures.",
        ),
    }


def prediction_agent_node(state: ResearchAgentState) -> dict[str, Any]:
    res = tool_predict_biofusion(state["checkpoint_path"], state["smiles"])
    pred = res["prediction"]
    ad = res["applicability_domain"]
    hob_pct = pred["outputs"].get("hob_continuous_pct")
    hob_desc = f"HOB={hob_pct:.1f}%" if hob_pct is not None else f"HOB20_prob={pred['outputs']['hob_20_prob']:.3f}"
    return {
        "current_node": "prediction_agent",
        "prediction_result": pred,
        "applicability_domain": ad,
        "timeline": _append_event(
            state,
            "Prediction Agent",
            f"Executed BioFusion-MoE: HIA={pred['outputs']['hia_prob']:.3f}, {hob_desc}, AD={ad['status']}.",
            {"outputs": pred["outputs"], "ad_status": ad["status"]},
        ),
    }


def biological_reasoning_node(state: ResearchAgentState) -> dict[str, Any]:
    pred = state.get("prediction_result", {})
    pk = pred.get("pk_factors", {})
    biomoe = pred.get("biomoe_weights", {})
    kg = state.get("kg_evidence", {})

    dominant_expert = "none"
    util = biomoe.get("utilization", {})
    if util:
        dominant_expert = max(util.items(), key=lambda kv: kv[1])[0]

    val_status = biomoe.get("expert_validation_status", {})
    reasoning = {
        "dominant_bio_expert": dominant_expert,
        "dominant_expert_validated": bool(val_status.get(dominant_expert, False)),
        "limiting_pk_step": min(
            [("Fa_absorption", pk.get("fa", 1.0)), ("Fg_gut_escape", pk.get("fg", 1.0)), ("Fh_hepatic_escape", pk.get("fh", 1.0))],
            key=lambda x: x[1],
        )[0],
        "mechanistic_summary": (
            f"Mechanistic decomposition estimates Fa={pk.get('fa')}, Fg={pk.get('fg')}, Fh={pk.get('fh')}. "
            f"Highest BioMoE routing weight assigned to '{dominant_expert}' "
            f"({'experimentally supervised' if val_status.get(dominant_expert) else 'unsupervised latent expert'}). "
            f"KG identified {len(kg.get('matched_substructures', []))} relevant structural motifs."
        ),
    }
    return {
        "current_node": "biological_reasoning_agent",
        "biological_reasoning": reasoning,
        "timeline": _append_event(
            state,
            "Biological Reasoning Agent",
            reasoning["mechanistic_summary"],
        ),
    }


def scientific_critic_node(state: ResearchAgentState) -> dict[str, Any]:
    pred = state.get("prediction_result", {})
    outputs = pred.get("outputs", {})
    ad = state.get("applicability_domain", {})
    biomoe = pred.get("biomoe_weights", {})
    unc = pred.get("uncertainty_raw", {})

    issues: list[str] = []
    if ad.get("status") == "out_of_domain":
        issues.append("CRITICAL: Molecule falls OUTSIDE model Applicability Domain; prediction abstention triggered.")
    elif ad.get("status") == "warning_boundary":
        issues.append("WARNING: Molecule sits near chemical domain boundary or carries a novel scaffold.")

    if outputs.get("hob_50_prob", 0.0) > outputs.get("hob_20_prob", 1.0) + 1e-6:
        issues.append("CRITICAL: Ordinal inconsistency detected between HOB>50% and HOB>20%.")

    unvalidated = [k for k, v in biomoe.get("expert_validation_status", {}).items() if not v]
    if unvalidated:
        issues.append(
            f"NOTE: BioMoE experts {unvalidated} lacked auxiliary supervision in current checkpoint and must be interpreted as latent features only."
        )

    if unc.get("epistemic_hia_std", 0.0) > 0.15:
        issues.append(f"WARNING: Elevated epistemic uncertainty on HIA (std={unc.get('epistemic_hia_std')}).")

    if not issues:
        issues.append("No critical inconsistencies, ordinal violations, or OOD blockers detected.")

    overall = "block_or_abstain" if ad.get("should_abstain") else ("warning" if len(issues) > 1 or "WARNING" in issues[0] else "passed")
    return {
        "current_node": "scientific_critic_agent",
        "critic_findings": {"overall_status": overall, "issues": issues},
        "timeline": _append_event(
            state,
            "Scientific Critic Agent",
            f"Audit completed with status '{overall}' ({len(issues)} finding(s)).",
            {"issues": issues},
        ),
    }


def molecular_design_node(state: ResearchAgentState) -> dict[str, Any]:
    should_opt = bool(state.get("run_design_optimization", False))
    outs = state.get("prediction_result", {}).get("outputs", {})
    hob_pct = outs.get("hob_continuous_pct")
    low_hob = (hob_pct < 50.0) if hob_pct is not None else (outs.get("hob_20_binary", 1) == 0)
    if should_opt or low_hob:
        opt_res = tool_optimize_candidates(state["checkpoint_path"], state["smiles"])
        summary = f"Generated {len(opt_res.get('pareto_front', []))} Pareto-optimal research candidates."
    else:
        opt_res = {"pareto_front": [], "all_candidates": [], "skipped": True}
        summary = "Skipped generative optimization (HOB >= 50% and design not explicitly requested)."
    return {
        "current_node": "molecular_design_agent",
        "optimization_result": opt_res,
        "timeline": _append_event(state, "Molecular Design Agent", summary),
    }


def experiment_planning_node(state: ResearchAgentState) -> dict[str, Any]:
    ad = state.get("applicability_domain", {})
    reasoning = state.get("biological_reasoning", {})
    assays = [
        "1. Kinetic Aqueous Solubility (pH 6.5 / FaSSIF) to validate dissolution limit.",
        "2. Bidirectional Caco-2 Permeability (+ P-gp inhibitor zosuquidar) to verify Fa and efflux.",
        "3. Human Liver Microsomes (HLM) & Intestinal S9 intrinsic clearance to bound Fg and Fh.",
    ]
    if ad.get("should_abstain"):
        assays.insert(0, "PRIORITY: Compound is out-of-domain; prioritize experimental Tier-1 ADME screening before trusting model outputs.")

    plan = {
        "priority": "high" if ad.get("should_abstain") else "standard",
        "limiting_hypothesis": reasoning.get("limiting_pk_step"),
        "recommended_assays": assays,
    }
    return {
        "current_node": "experiment_planning_agent",
        "experiment_plan": plan,
        "timeline": _append_event(state, "Experiment Planning Agent", f"Planned {len(assays)} experimental validation steps."),
    }


def learning_agent_node(state: ResearchAgentState) -> dict[str, Any]:
    ad = state.get("applicability_domain", {})
    assessment = {
        "active_learning_candidate": bool(ad.get("status") != "in_domain"),
        "recommended_action": "Queue for active-learning experimental labeling and controlled challenger retraining once verified."
        if ad.get("status") != "in_domain"
        else "Compound well-represented in current training domain; no immediate retraining trigger.",
    }
    return {
        "current_node": "learning_agent",
        "learning_assessment": assessment,
        "timeline": _append_event(state, "Learning Agent", assessment["recommended_action"]),
    }


def human_approval_gate_node(state: ResearchAgentState) -> dict[str, Any]:
    if state.get("require_human_approval") and not state.get("approval_granted"):
        return {
            "current_node": "human_approval_gate",
            "status": "awaiting_approval",
            "approval_request": {
                "message": "Human scientist approval required before finalizing report and queuing experimental/active-learning actions.",
                "critic_status": state.get("critic_findings", {}).get("overall_status"),
            },
            "timeline": _append_event(
                state,
                "Human Approval Gate",
                "Paused workflow awaiting human scientist review and approval.",
            ),
        }
    return {"current_node": "human_approval_gate", "approval_request": None}


def scientific_report_node(state: ResearchAgentState) -> dict[str, Any]:
    md, rjson = build_scientific_report(state)
    return {
        "current_node": "scientific_report_agent",
        "status": "completed",
        "report_markdown": md,
        "report_json": rjson,
        "timeline": _append_event(
            state,
            "Scientific Report Agent",
            "Compiled final evidence-grounded scientific report.",
        ),
    }


def _route_after_approval(state: ResearchAgentState) -> str:
    if state.get("status") == "awaiting_approval":
        return "pause"
    return "report"


def build_research_graph():
    graph = StateGraph(ResearchAgentState)
    graph.add_node("molecular_intelligence_agent", molecular_intelligence_node)
    graph.add_node("research_agent", research_agent_node)
    graph.add_node("prediction_agent", prediction_agent_node)
    graph.add_node("biological_reasoning_agent", biological_reasoning_node)
    graph.add_node("scientific_critic_agent", scientific_critic_node)
    graph.add_node("molecular_design_agent", molecular_design_node)
    graph.add_node("experiment_planning_agent", experiment_planning_node)
    graph.add_node("learning_agent", learning_agent_node)
    graph.add_node("human_approval_gate", human_approval_gate_node)
    graph.add_node("scientific_report_agent", scientific_report_node)

    graph.set_entry_point("molecular_intelligence_agent")
    graph.add_edge("molecular_intelligence_agent", "research_agent")
    graph.add_edge("research_agent", "prediction_agent")
    graph.add_edge("prediction_agent", "biological_reasoning_agent")
    graph.add_edge("biological_reasoning_agent", "scientific_critic_agent")
    graph.add_edge("scientific_critic_agent", "molecular_design_agent")
    graph.add_edge("molecular_design_agent", "experiment_planning_agent")
    graph.add_edge("experiment_planning_agent", "learning_agent")
    graph.add_edge("learning_agent", "human_approval_gate")
    graph.add_conditional_edges(
        "human_approval_gate",
        _route_after_approval,
        {"pause": END, "report": "scientific_report_agent"},
    )
    graph.add_edge("scientific_report_agent", END)
    return graph.compile()
