"""Aggregated API v1 Router."""

from fastapi import APIRouter

from app.api.v1 import (
    active_learning,
    agents,
    auth,
    datasets,
    explainability,
    generative,
    jobs,
    knowledge_graph,
    molecules,
    predictions,
    projects,
    training,
)

api_v1_router = APIRouter()
api_v1_router.include_router(auth.router)
api_v1_router.include_router(projects.router)
api_v1_router.include_router(molecules.router)
api_v1_router.include_router(datasets.router)
api_v1_router.include_router(training.router)
api_v1_router.include_router(predictions.router)
api_v1_router.include_router(explainability.router)
api_v1_router.include_router(knowledge_graph.router)
api_v1_router.include_router(generative.router)
api_v1_router.include_router(agents.router)
api_v1_router.include_router(active_learning.router)
api_v1_router.include_router(jobs.router)
