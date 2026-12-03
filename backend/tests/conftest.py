"""Pytest configuration and isolated FastAPI TestClient fixtures."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.session import init_db, reset_db_engine


@pytest.fixture(scope="session")
def test_env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_dir = tmp_path_factory.mktemp("pharma_test")
    db_file = tmp_dir / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    os.environ["ARTIFACTS_DIR"] = str(tmp_dir / "artifacts")
    os.environ["DATASETS_DIR"] = str(tmp_dir / "datasets")
    os.environ["MODELS_DIR"] = str(tmp_dir / "models")
    os.environ["HF_OFFLINE_MODE"] = "true"
    os.environ["NEO4J_ENABLED"] = "false"
    os.environ["USE_CELERY"] = "false"
    get_settings.cache_clear()
    reset_db_engine()
    init_db()
    return tmp_dir


@pytest.fixture()
def client(test_env: Path) -> Generator[TestClient, None, None]:
    from app.main import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc
