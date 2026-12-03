"""Autonomous Scientific Research Agents (LangGraph) endpoints with human approval & SSE streaming."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.agents.graph import build_research_graph
from app.agents.report import build_scientific_report
from app.api.deps import get_current_user, record_audit_log, require_permission, require_project_access
from app.core.exceptions import NotFoundError, ValidationError
from app.db.models import AgentRun, ModelArtifact, User
from app.db.session import get_db
from app.molecular.standardization import standardize_smiles
from app.schemas.workflows import AgentApprovalRequest, AgentRunCreateRequest, AgentRunResponse

router = APIRouter(prefix="/agents", tags=["Scientific Research Agents"])


def _analysis_snapshot(state: dict | None) -> dict:
    """Return only reviewable scientific outputs from a persisted agent state."""
    state = state or {}
    prediction = state.get("prediction_result", {})
    return {
        "model": state.get("model", {}),
        "compound": {
            key: state.get("molecular_profile", {}).get(key)
            for key in ("standardized_smiles", "formula", "inchikey", "warnings")
        },
        "outputs": prediction.get("outputs", {}),
        "uncertainty": prediction.get("uncertainty_raw", {}),
        "hob_confidence_interval": prediction.get("hob_confidence_interval"),
        "applicability_domain": state.get("applicability_domain", {}),
        "biological_reasoning": state.get("biological_reasoning", {}),
        "critic_findings": state.get("critic_findings", {}),
        "experiment_plan": state.get("experiment_plan", {}),
        "learning_assessment": state.get("learning_assessment", {}),
        "evidence": {
            "path_count": len(state.get("kg_evidence", {}).get("evidence_paths", [])),
            "matched_substructures": state.get("kg_evidence", {}).get(
                "matched_substructures", []
            ),
        },
    }


def _response(run_rec: AgentRun) -> AgentRunResponse:
    response = AgentRunResponse.model_validate(run_rec, from_attributes=True)
    return response.model_copy(update={"analysis_json": _analysis_snapshot(run_rec.state_json)})


@router.post("/runs", response_model=AgentRunResponse, status_code=201)
def start_agent_run(
    payload: AgentRunCreateRequest,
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
        raise NotFoundError(f"Model '{payload.model_id}' not found.")

    std = standardize_smiles(payload.smiles)

    run_rec = AgentRun(
        project_id=payload.project_id,
        user_id=user.id,
        goal=payload.goal,
        status="running",
        current_node="start",
    )
    db.add(run_rec)
    db.commit()
    db.refresh(run_rec)

    graph = build_research_graph()
    final_state = graph.invoke(
        {
            "run_id": run_rec.id,
            "project_id": payload.project_id,
            "goal": payload.goal,
            "smiles": std.standardized_smiles,
            "checkpoint_path": model_art.artifact_path,
            "model": {
                "id": model_art.id,
                "name": model_art.name,
                "version": model_art.version,
                "stage": model_art.stage,
                "caveats": {
                    key: value
                    for key, value in (model_art.config_json or {}).items()
                    if key in {"hob20_label_proxy", "training_dataset"}
                },
            },
            # The product workflow is fully autonomous. The request field is
            # accepted only so older clients keep working; it no longer pauses
            # newly created research runs.
            "require_human_approval": False,
            "approval_granted": False,
            "run_design_optimization": payload.run_design_optimization,
            "timeline": [],
            "citations": [],
        }
    )

    run_rec.status = final_state.get("status", "completed")
    run_rec.current_node = final_state.get("current_node", "end")
    run_rec.state_json = dict(final_state)
    run_rec.timeline_json = final_state.get("timeline", [])
    run_rec.citations_json = final_state.get("citations", [])
    run_rec.approval_request_json = final_state.get("approval_request")
    run_rec.report_markdown = final_state.get("report_markdown")
    run_rec.report_json = final_state.get("report_json")
    db.commit()
    db.refresh(run_rec)
    return _response(run_rec)


@router.post("/runs/{run_id}/approve", response_model=AgentRunResponse)
def approve_agent_run(
    run_id: str,
    payload: AgentApprovalRequest,
    user: User = Depends(require_permission("approve_agent")),
    db: Session = Depends(get_db),
):
    run_rec = db.query(AgentRun).filter(AgentRun.id == run_id).first()
    if not run_rec:
        raise NotFoundError(f"AgentRun '{run_id}' not found.")
    require_project_access(run_rec.project_id, user, db)
    if run_rec.status != "awaiting_approval":
        raise ValidationError(f"AgentRun is in status '{run_rec.status}', not awaiting approval.")

    state = dict(run_rec.state_json or {})
    if payload.approved:
        state["approval_granted"] = True
        state["status"] = "completed"
        md, rjson = build_scientific_report(state)
        timeline = list(run_rec.timeline_json or [])
        timeline.append(
            {
                "agent": "Human Approval Gate",
                "summary": f"Approved by {user.email}. Notes: {payload.notes or 'None'}",
            }
        )
        timeline.append(
            {
                "agent": "Scientific Report Agent",
                "summary": "Compiled final evidence-grounded scientific report.",
            }
        )
        run_rec.status = "completed"
        run_rec.current_node = "scientific_report_agent"
        run_rec.approved_by = user.id
        run_rec.approval_request_json = None
        run_rec.timeline_json = timeline
        run_rec.report_markdown = md
        run_rec.report_json = rjson
        run_rec.state_json = state
    else:
        run_rec.status = "rejected"
        run_rec.approved_by = user.id
        run_rec.approval_request_json = {"rejected_notes": payload.notes}

    db.commit()
    db.refresh(run_rec)
    record_audit_log(
        db,
        user.id,
        run_rec.project_id,
        "agent_run_approval_decision",
        "agent_run",
        run_rec.id,
        {"approved": payload.approved},
    )
    return _response(run_rec)


@router.get("/runs", response_model=list[AgentRunResponse])
def list_agent_runs(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    runs = (
        db.query(AgentRun)
        .filter(AgentRun.project_id == project_id)
        .order_by(AgentRun.created_at.desc())
        .all()
    )
    return [_response(run) for run in runs]


@router.get("/runs/{run_id}", response_model=AgentRunResponse)
def get_agent_run(
    run_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run_rec = db.query(AgentRun).filter(AgentRun.id == run_id).first()
    if not run_rec:
        raise NotFoundError(f"AgentRun '{run_id}' not found.")
    require_project_access(run_rec.project_id, user, db)
    return _response(run_rec)


@router.get("/runs/{run_id}/stream")
def stream_agent_run(
    run_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Server-Sent Events (SSE) endpoint streaming timeline steps for an AgentRun."""
    run_rec = db.query(AgentRun).filter(AgentRun.id == run_id).first()
    if not run_rec:
        raise NotFoundError(f"AgentRun '{run_id}' not found.")
    require_project_access(run_rec.project_id, user, db)

    def _event_gen():
        for idx, step in enumerate(run_rec.timeline_json or []):
            yield f"id: {idx}\nevent: timeline_step\ndata: {json.dumps(step)}\n\n"
        yield f"event: status\ndata: {json.dumps({'status': run_rec.status, 'current_node': run_rec.current_node})}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")
