"""Shared state definition for the 9-agent LangGraph scientific workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class ResearchAgentState(TypedDict, total=False):
    run_id: str
    project_id: str
    goal: str
    smiles: str
    checkpoint_path: str
    model: dict[str, Any]
    require_human_approval: bool
    approval_granted: bool
    run_design_optimization: bool

    molecular_profile: dict[str, Any]
    kg_evidence: dict[str, Any]
    prediction_result: dict[str, Any]
    applicability_domain: dict[str, Any]
    biological_reasoning: dict[str, Any]
    critic_findings: dict[str, Any]
    optimization_result: dict[str, Any]
    experiment_plan: dict[str, Any]
    learning_assessment: dict[str, Any]

    timeline: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    approval_request: dict[str, Any] | None
    status: str
    current_node: str
    report_markdown: str
    report_json: dict[str, Any]
