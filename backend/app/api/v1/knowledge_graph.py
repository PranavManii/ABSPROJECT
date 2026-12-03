"""Biomedical Knowledge Graph endpoints with evidence provenance and leakage exclusion."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_current_user
from app.db.models import User
from app.knowledge_graph.service import BiomedicalKnowledgeGraphService
from app.schemas.workflows import KGQueryRequest

router = APIRouter(prefix="/knowledge-graph", tags=["Knowledge Graph"])

_kg_service = BiomedicalKnowledgeGraphService()


@router.get("/snapshot")
def get_kg_snapshot(limit_nodes: int = 60, _user: User = Depends(get_current_user)):
    return _kg_service.get_graph_snapshot(limit_nodes=limit_nodes)


@router.post("/query")
def query_kg_mechanisms(payload: KGQueryRequest, _user: User = Depends(get_current_user)):
    return _kg_service.query_molecule_mechanisms(
        smiles=payload.smiles,
        exclude_inchikeys=set(payload.exclude_inchikeys),
        include_hypotheses=payload.include_hypotheses,
    )
