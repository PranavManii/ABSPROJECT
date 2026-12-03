"""End-to-End FastAPI integration tests covering Auth, Project Isolation, Molecules, Datasets, Training, Predictions, Explainability, KG, Generative, Agents, and Active Learning."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_api_e2e_workflow(client: TestClient):
    # 1. Health & Readiness
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    # 2. Register user A & user B (verify project isolation)
    reg_a = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@pharma.ai", "full_name": "Dr. Alice", "password": "StrongPassword123!"},
    )
    assert reg_a.status_code == 201
    token_a = reg_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    reg_b = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@pharma.ai", "full_name": "Dr. Bob", "password": "StrongPassword123!"},
    )
    assert reg_b.status_code == 201
    headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

    projects_a = client.get("/api/v1/projects", headers=headers_a).json()
    assert len(projects_a) >= 1
    proj_id = projects_a[0]["id"]

    # Bob must be blocked from Alice's project
    assert client.get(f"/api/v1/projects/{proj_id}", headers=headers_b).status_code == 403

    # 3. Parse molecule (with 3D conformers)
    mol_resp = client.post(
        "/api/v1/molecules/parse",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "name": "Aspirin",
            "generate_3d": True,
            "num_conformers": 2,
        },
    )
    assert mol_resp.status_code == 201
    mol_data = mol_resp.json()
    mol_id = mol_data["id"]
    assert len(mol_data["conformers_json"]) >= 1

    # 4. Seed curated ADME dataset & create Bemis-Murcko scaffold split
    ds_resp = client.post(
        "/api/v1/datasets/seed",
        headers=headers_a,
        json={"project_id": proj_id, "source_type": "curated_adme", "name": "E2E_ADME"},
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    split_resp = client.post(
        f"/api/v1/datasets/{ds_id}/split",
        headers=headers_a,
        json={"split_method": "scaffold", "val_ratio": 0.15, "test_ratio": 0.20, "seed": 42},
    )
    assert split_resp.status_code == 201
    split_data = split_resp.json()
    assert split_data["leakage_check_passed"] is True

    # 5. Train BioFusion-MoE
    train_resp = client.post(
        "/api/v1/training/biofusion",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "split_id": split_data["id"],
            "model_name": "BioFusion-MoE-E2E",
            "epochs": 3,
            "d_model": 48,
            "run_async": False,
        },
    )
    assert train_resp.status_code == 201
    model_id = train_resp.json()["model_id"]
    assert model_id is not None

    # 6. Run OralAbsPredict classical baselines
    base_resp = client.post(
        "/api/v1/training/baselines",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "split_id": split_data["id"],
            "model_names": ["logistic_regression", "random_forest"],
        },
    )
    assert base_resp.status_code == 201
    assert "logistic_regression" in base_resp.json()["metrics_json"]

    # 7. Predict single + batch
    pred_resp = client.post(
        "/api/v1/predictions/predict",
        headers=headers_a,
        json={"project_id": proj_id, "model_id": model_id, "molecule_id": mol_id},
    )
    assert pred_resp.status_code == 201
    pdata = pred_resp.json()
    assert pdata["outputs_json"]["hob_50_prob"] <= pdata["outputs_json"]["hob_20_prob"] + 1e-6
    assert "fa" in pdata["pk_factors_json"]

    # 8. Explainability
    exp_resp = client.post(
        "/api/v1/explainability/explain",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "model_id": model_id,
            "molecule_id": mol_id,
            "prediction_id": pdata["id"],
            "include_shap": True,
            "include_counterfactuals": True,
        },
    )
    assert exp_resp.status_code == 201
    assert "<svg" in exp_resp.json()["highlighted_svg"]

    # 9. Knowledge Graph query
    kg_resp = client.post(
        "/api/v1/knowledge-graph/query",
        headers=headers_a,
        json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    )
    assert kg_resp.status_code == 200
    assert len(kg_resp.json()["matched_substructures"]) >= 1

    # 10. Generative Pareto Optimization
    opt_resp = client.post(
        "/api/v1/generative/optimize",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "model_id": model_id,
            "seed_molecule_id": mol_id,
            "generations": 1,
            "population_size": 4,
            "min_similarity": 0.2,
        },
    )
    assert opt_resp.status_code == 201
    assert len(opt_resp.json()["pareto_front_json"]) >= 1

    # 11. Autonomous LangGraph Research Agent + SSE Stream
    agent_resp = client.post(
        "/api/v1/agents/runs",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "model_id": model_id,
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            # Legacy client input is accepted but the API now runs autonomously.
            "require_human_approval": True,
        },
    )
    assert agent_resp.status_code == 201
    run_id = agent_resp.json()["id"]
    assert agent_resp.json()["status"] == "completed"
    assert "BioFusion-MoE" in agent_resp.json()["report_markdown"]
    assert agent_resp.json()["analysis_json"]["outputs"]["hia_prob"] >= 0

    stream_resp = client.get(f"/api/v1/agents/runs/{run_id}/stream", headers=headers_a)
    assert stream_resp.status_code == 200
    assert "timeline_step" in stream_resp.text

    # 12. Active Learning propose & verified measurement
    al_resp = client.post(
        "/api/v1/active-learning/propose",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "model_id": model_id,
            "candidate_smiles": ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN(C)C(=N)N=C(N)N"],
            "top_k": 2,
        },
    )
    assert al_resp.status_code == 201
    assert len(al_resp.json()["candidates"]) == 2

    meas_resp = client.post(
        "/api/v1/active-learning/measurements",
        headers=headers_a,
        json={
            "project_id": proj_id,
            "molecule_id": mol_id,
            "endpoint_name": "hia_continuous",
            "measured_value": 94.5,
            "units": "%",
        },
    )
    assert meas_resp.status_code == 201
    assert meas_resp.json()["is_verified"] is True
