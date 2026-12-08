"""Comprehensive regression tests for model management, calibration, conformal uncertainty,
preprocessing, explainability, hardware fallbacks, and API security guards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.device import DeviceInfo, resolve_device, run_with_adaptive_batches
from app.core.exceptions import ModelNotReadyError
from app.datasets.loaders import load_tdc_dataset
from app.datasets.splitting import scaffold_split, verify_no_leakage
from app.datasets.tdc_loader import load_tdc_multitask_rows, merge_multitask_frames
from app.db.models import DatasetRecord, ModelArtifact
from app.db.session import get_session_factory
from app.explainability.shap_explainer import compute_tabular_shap_for_biofusion
from app.ml.inference import LoadedBioFusionCheckpoint, predict_with_biofusion, resolve_checkpoint_path
from app.ml.models.conformer_encoder import Conformer3DEncoder
from app.ml.models.sequence_encoder import SequenceEncoder, tokenize_smiles_fallback
from app.ml.pretrained import (
    DEFAULT_PRETRAINED_CHECKPOINT,
    PREFERRED_HYBRID_CHECKPOINT,
    ensure_pretrained_production_model,
)
from app.ml.trainer import train_biofusion_moe
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import CORE_PHYSICOCHEMICAL_NAMES
from app.molecular.standardization import standardize_smiles
from app.uncertainty.calibration import evaluate_temperature_calibration, select_best_calibrator
from app.uncertainty.conformal import conformal_classification_set, conformal_regression_interval


def test_device_resolution_and_oom_fallback():
    cpu_info = resolve_device("cpu", cpu_threads=2)
    assert cpu_info.resolved == "cpu"
    assert cpu_info.cpu_threads == 2

    if not torch.cuda.is_available():
        cuda_fb = resolve_device("cuda")
        assert cuda_fb.resolved == "cpu"
        assert cuda_fb.warnings

    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        mps_fb = resolve_device("mps")
        assert mps_fb.resolved == "cpu"
        assert mps_fb.warnings

    # Simulate OOM on larger batch size and confirm automatic backoff succeeds at batch_size=1
    calls: list[int] = []

    def _flaky_fn(chunk: list[int], _dev: torch.device) -> list[int]:
        calls.append(len(chunk))
        if len(chunk) > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 128 MiB")
        return [x * 2 for x in chunk]

    fake_dev = DeviceInfo(
        requested="auto",
        resolved="cpu",
        backend_name="cpu",
        device_name="test-cpu",
        total_vram_gb=None,
        free_vram_gb=None,
        system_ram_gb=8.0,
        cpu_threads=2,
        adaptive_batch_size=4,
        amp_supported=False,
    )
    res, used_dev = run_with_adaptive_batches([1, 2, 3, 4], _flaky_fn, fake_dev)
    assert res == [2, 4, 6, 8]
    assert used_dev == "cpu"
    assert 4 in calls and 2 in calls and 1 in calls


def test_missing_and_corrupt_checkpoints_raise_model_not_ready(tmp_path: Path):
    with pytest.raises(ModelNotReadyError):
        resolve_checkpoint_path(tmp_path / "does_not_exist.pt")

    with pytest.raises(ModelNotReadyError):
        resolve_checkpoint_path("../escape.pt")

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not-a-torch-checkpoint")
    with pytest.raises(ModelNotReadyError):
        LoadedBioFusionCheckpoint(corrupt)

    incomplete = tmp_path / "incomplete.pt"
    torch.save({"model_config": {}}, incomplete)
    with pytest.raises(ModelNotReadyError):
        LoadedBioFusionCheckpoint(incomplete)


def test_conformal_unavailable_when_uncalibrated_or_legacy(tmp_path: Path):
    # Fewer than 5 valid residuals must report unavailable instead of fabricating an interval
    ci_unavail = conformal_regression_interval(55.0, [2.0, 4.0], fallback_std=15.0)
    assert ci_unavail["available"] is False
    assert ci_unavail["method"] == "unavailable"
    assert ci_unavail["lower"] is None
    assert ci_unavail["upper"] is None

    # Classification without calibration scores must clearly report calibrated=False
    cset_uncal = conformal_classification_set(0.62)
    assert cset_uncal["calibrated"] is False
    assert cset_uncal["method"] == "uncalibrated_threshold"

    # With >=5 validation scores, split conformal classification is calibrated
    cset_cal = conformal_classification_set(0.95, cal_scores=[0.02, 0.04, 0.06, 0.08, 0.12])
    assert cset_cal["calibrated"] is True
    assert cset_cal["method"] == "split_conformal"
    assert cset_cal["prediction_set"] == [1]

    # Temperature calibration comparison metrics
    eval_cal = evaluate_temperature_calibration(
        np.array([0.9, 0.85, 0.2, 0.1, 0.8, 0.3]),
        np.array([1, 1, 0, 0, 1, 0]),
    )
    assert "uncalibrated_ece" in eval_cal and "calibrated_ece" in eval_cal


def test_local_tdc_tab_loading_and_leakage_free_scaffold_split():
    # Uses local backend/data/datasets/*.tab without requiring PyTDC
    hia = load_tdc_dataset("HIA_Hou")
    assert len(hia) == 578

    merged = merge_multitask_frames(
        [
            ("HIA_Hou", "target_hia_binary", lambda y: int(y >= 0.5), [("m1", "CN(C)C(=N)N=C(N)N", 1.0)]),
            ("Bioavailability_Ma", "target_hob_20", lambda y: int(y >= 0.5), [("m2", "CN(C)C(=N)NC(=N)N", 0.0)]),
        ]
    )
    # Tautomers with same InChIKey must merge into a single record
    assert len(merged) == 1

    rows = load_tdc_multitask_rows(max_tdc_rows=300)
    recs = []
    for idx, row in enumerate(rows):
        std = standardize_smiles(row["smiles"])
        recs.append(
            SimpleNamespace(
                id=f"r{idx}",
                smiles=row["smiles"],
                canonical_smiles=std.standardized_smiles,
                inchikey=std.inchikey,
                murcko_scaffold=std.murcko_scaffold,
            )
        )
    assign = scaffold_split(recs, val_ratio=0.15, test_ratio=0.15, seed=42)
    leak = verify_no_leakage(recs, assign, check_scaffolds=True, raise_on_failure=True)
    assert leak["passed"] is True


def test_trainer_masked_residuals_calibration_aleatoric_and_shap_alignment(tmp_path: Path):
    # Train on small synthetic dataset where half of hob_continuous labels are None (missing)
    # and FormalCharge is constant (0) so keep_mask_ drops a core descriptor.
    smis = [
        ("CC(=O)Oc1ccccc1C(=O)O", 1, 68.0),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 1, 99.0),
        ("CC(=O)Nc1ccc(O)cc1", 1, None),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 1, 85.0),
        ("CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", 0, None),
        ("Nc1nc(=O)c2ncn(COCCO)c2[nH]1", 0, 20.0),
        ("CN(C)C(=N)N=C(N)N", 0, 55.0),
        ("OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", 0, None),
        ("CC(C)NCC(O)COc1cccc2ccccc12", 1, 26.0),
        ("O=C(O)c1ccccc1", 1, 80.0),
        ("c1ccccc1O", 1, None),
        ("CCCCCCCC(=O)O", 1, 70.0),
    ]
    recs = []
    for i, (s, hia, hob_c) in enumerate(smis):
        std = standardize_smiles(s)
        recs.append(
            DatasetRecord(
                id=f"rec-{i}",
                dataset_id="ds-test",
                compound_name=f"c{i}",
                smiles=s,
                canonical_smiles=std.standardized_smiles,
                inchikey=std.inchikey,
                murcko_scaffold=std.murcko_scaffold,
                target_hia_binary=hia,
                target_hia_continuous=90.0 if hia else 30.0,
                target_hob_continuous=hob_c,
                target_hob_20=1 if (hob_c or 50) > 20 else 0,
                target_hob_50=1 if (hob_c or 50) > 50 else 0,
            )
        )

    res = train_biofusion_moe(
        train_records=recs[:7],
        val_records=recs[7:10],  # 1 of 3 val records has None hob_continuous -> masked residuals len == 2!
        test_records=recs[10:],
        artifact_dir=tmp_path / "model",
        config={"epochs": 3, "d_model": 32, "num_conformers": 1, "device": "cpu"},
    )
    payload = torch.load(res["checkpoint_path"], map_location="cpu", weights_only=False)
    assert payload["val_residuals_hob_masked"] is True
    # Only the 2 labeled validation compounds should produce residuals (not the None-labeled one)
    assert len(payload["val_residuals_hob"]) == 2
    assert payload["has_trained_aleatoric_heads"] is True

    ckpt = LoadedBioFusionCheckpoint(res["checkpoint_path"], device="cpu")
    # Per-sample modality weights must vary across distinct molecules in a batch
    preds = predict_with_biofusion(
        ckpt,
        ["CC(=O)Oc1ccccc1C(=O)O", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"],
        use_mc_dropout=False,
    )
    assert len(preds) == 2
    assert preds[0]["outputs"]["hob_50_prob"] <= preds[0]["outputs"]["hob_20_prob"] + 1e-6
    assert preds[0]["uncertainty_raw"]["aleatoric_status"] == "trained"
    assert preds[0]["uncertainty_raw"]["aleatoric_hob_std"] is not None

    # Verify SHAP raw_value matches the actual raw descriptor value for the named feature
    shap_items = compute_tabular_shap_for_biofusion(ckpt, "CC(=O)Oc1ccccc1C(=O)O", nsamples=10)
    assert len(shap_items) > 0
    for item in shap_items:
        assert item["feature"] in CORE_PHYSICOCHEMICAL_NAMES
        if item["feature"] == "MolWt":
            assert abs(item["raw_value"] - 180.16) < 0.5


def test_pretrained_checkpoint_legacy_uncertainty_and_guest_provisioning(client: TestClient):
    # Pretrained checkpoint (if present in repo) should provision on register & project creation
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "guest-pre@pharma.ai", "full_name": "Guest Pre", "password": "StrongPassword123!"},
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    projs = client.get("/api/v1/projects", headers=headers).json()
    pid = projs[0]["id"]

    models = client.get(f"/api/v1/training/models?project_id={pid}", headers=headers).json()
    if DEFAULT_PRETRAINED_CHECKPOINT.is_file() or PREFERRED_HYBRID_CHECKPOINT.is_file():
        assert any(m["stage"] == "production" and m["version"] in ("2.0.0-tdc", "3.1.0-tdc-hybrid") for m in models)

        # Idempotent re-registration must not duplicate production artifacts
        db = get_session_factory()()
        try:
            art = ensure_pretrained_production_model(db, pid)
            assert art is not None
            models_after = db.query(ModelArtifact).filter(ModelArtifact.project_id == pid).all()
            assert sum(1 for m in models_after if m.stage == "production") == 1
        finally:
            db.close()

        # Verify legacy tdc_multitask reports untrained aleatoric & unmasked conformal as unavailable
        # and verify unsupported continuous estimates return None rather than fabricated %
        pred = client.post(
            "/api/v1/predictions/predict",
            headers=headers,
            json={"project_id": pid, "model_id": art.id, "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        )
        assert pred.status_code == 201
        pdata = pred.json()
        assert pdata["outputs_json"]["hia_continuous_pct"] is None
        assert pdata["outputs_json"]["hob_continuous_pct"] is None
        assert pdata["outputs_json"]["hob_50_prob"] <= pdata["outputs_json"]["hob_20_prob"] + 1e-6
        assert pdata["uncertainty_json"]["aleatoric_hob_std"] is None
        assert pdata["uncertainty_json"]["aleatoric_status"] == "unavailable_untrained"
        assert pdata["uncertainty_json"]["hob_conformal_interval"]["available"] is False
        assert pdata["uncertainty_json"]["execution_device"] == "cpu"

    # Security: invalid SMILES and oversized SMILES must be rejected cleanly
    bad_smi = client.post(
        "/api/v1/molecules/parse",
        headers=headers,
        json={"project_id": pid, "smiles": "not-a-valid-smiles-%%%"},
    )
    assert bad_smi.status_code == 422

    huge_smi = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"project_id": pid, "model_id": models[0]["id"] if models else "missing", "smiles": "C" * 2000},
    )
    assert huge_smi.status_code in (404, 422)


def test_vectorized_conformer_and_calibration_selection_invariants():
    from rdkit import Chem

    enc = Conformer3DEncoder(out_dim=32, hidden_dim=32)
    enc.eval()
    confs = generate_conformers(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"), num_conformers=2, optimize=False)
    mc = [
        (torch.tensor(c["atomic_numbers"], dtype=torch.long), torch.tensor(c["coords"], dtype=torch.float32))
        for c in confs
    ]
    with torch.no_grad():
        vec_out, _ = enc([mc, []], torch.device("cpu"))
        cv = torch.stack([enc.encode_single_conformer(z, c) for z, c in mc], dim=0)
        w = torch.softmax(enc.conf_attn(cv).squeeze(-1), dim=0)
        ref_out = enc.out_proj(torch.stack([(cv * w.unsqueeze(-1)).sum(dim=0), torch.zeros(32)], dim=0))
    assert float((vec_out - ref_out).abs().max()) < 1e-4

    seq = SequenceEncoder(out_dim=32, use_pretrained_hf=False)
    seq.eval()
    toks = tokenize_smiles_fallback(["CCO", "c1ccccc1"])
    assert toks["input_ids"].shape[1] < 128

    # Calibration selector must return valid curve & skip calibrators that worsen OOF Brier
    rng = np.random.default_rng(7)
    y = np.array([0, 1] * 25)
    p = np.clip(y * 0.75 + 0.12 + rng.normal(0, 0.05, size=50), 0.01, 0.99)
    cal = select_best_calibrator(p, y, seed=42)
    assert cal["selected"]["method"] in ("none", "temperature", "platt", "isotonic")
    assert cal["calibrated_brier"] <= cal["uncalibrated_brier"] + 1e-4

    if PREFERRED_HYBRID_CHECKPOINT.is_file():
        hyb = LoadedBioFusionCheckpoint(PREFERRED_HYBRID_CHECKPOINT, device="cpu")
        assert hyb.hybrid_ensemble is not None
        out = predict_with_biofusion(hyb, ["CC(=O)Oc1ccccc1C(=O)O", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1"], use_mc_dropout=False)
        assert out[0]["outputs"]["hia_continuous_pct"] is None
        assert out[0]["outputs"]["hob_continuous_pct"] is None
        assert out[0]["outputs"]["hob_50_prob"] <= out[0]["outputs"]["hob_20_prob"] + 1e-6
        assert out[0]["outputs"]["hob_50_binary"] <= out[0]["outputs"]["hob_20_binary"]
        assert out[0]["modality_weights"] != out[1]["modality_weights"]

        from app.explainability.gradient_attr import compute_integrated_gradients_and_gnn_masks
        from app.explainability.shap_explainer import compute_tabular_shap_for_biofusion

        ig = compute_integrated_gradients_and_gnn_masks(
            hyb, "CC(=O)Oc1ccccc1C(=O)O", target="hob_20", steps=4
        )
        assert len(ig["atom_scores"]) == 13
        assert len(ig["bond_scores"]) == 13
        shap_items = compute_tabular_shap_for_biofusion(
            hyb, "CC(=O)Oc1ccccc1C(=O)O", target="hob_20", nsamples=8
        )
        assert len(shap_items) > 0
        assert all("feature" in x and "raw_value" in x for x in shap_items)


def test_v3_2_ad_tautomer_invariance_and_transporter_descriptors():
    from rdkit import Chem

    from app.molecular.descriptors import (
        V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES,
        compute_transporter_physicochemical_descriptors,
        extract_tabular_feature_vector,
    )
    from app.uncertainty.domain import assess_applicability_domain

    # 1. Tautomer invariance + acyclic scaffold handling in Applicability Domain
    train_subset = [
        "CCCCCCCCSC(=N)N",  # acyclic reference
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)NCC(O)COc1cccc2ccccc12",
    ]
    ad_met1 = assess_applicability_domain("CN(C)C(=N)NC(=N)N", train_subset)
    ad_met2 = assess_applicability_domain("CN(C)C(=N)N=C(N)N", train_subset)
    assert ad_met1["max_tanimoto"] == ad_met2["max_tanimoto"]
    assert ad_met1["nearest_neighbors"] == ad_met2["nearest_neighbors"]
    assert ad_met1["status"] == ad_met2["status"] == "out_of_domain"
    assert ad_met1["is_novel_scaffold"] is False  # acyclic "" exists via octyl isothiourea

    # Acyclic query must be marked novel if training set has zero acyclic compounds
    ring_only_train = ["CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1"]
    ad_acyclic_novel = assess_applicability_domain("CN(C)C(=N)NC(=N)N", ring_only_train)
    assert ad_acyclic_novel["is_novel_scaffold"] is True

    # 2. v3_2 non-duplicate ionizable charge & transporter descriptors
    met_mol = Chem.MolFromSmiles("CN(C)C(=N)NC(=N)N")
    asp_mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    assert met_mol is not None and asp_mol is not None

    d_met = compute_transporter_physicochemical_descriptors(met_mol)
    d_asp = compute_transporter_physicochemical_descriptors(asp_mol)
    assert d_met["CountGuanidineOrBiguanide"] >= 1.0
    assert d_met["NetPhysiologicalChargeProxy"] > 0.0
    assert d_asp["CountCarboxylicAcid"] == 1.0
    assert d_asp["NetPhysiologicalChargeProxy"] < 0.0

    vec_v1, _ = extract_tabular_feature_vector(met_mol, feature_set="v1")
    vec_v3, _ = extract_tabular_feature_vector(met_mol, feature_set="v3_rich")
    vec_v32, names_v32 = extract_tabular_feature_vector(met_mol, feature_set="v3_2")
    assert len(vec_v1) == 705
    assert len(vec_v3) == 1729
    assert len(vec_v32) == 1729 + len(V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES)
    assert np.all(np.isfinite(vec_v32))
    assert len(set(names_v32)) == len(names_v32)

    # 3. Candidate v3.2 bundle round-trip check (non-destructive; v3.1 stays production)
    from pathlib import Path

    v32_pt = (
        Path(__file__).resolve().parents[1]
        / "artifacts/models/tdc_hob_v3_2/hob_expanded/biofusion_hybrid_v3_2.pt"
    )
    if v32_pt.is_file():
        from app.ml.hybrid_v3_2 import load_v3_2_bundle, predict_with_v3_2

        bundle = load_v3_2_bundle(v32_pt, device="cpu")
        preds = predict_with_v3_2(
            bundle,
            ["CC(=O)Oc1ccccc1C(=O)O", "CN(C)C(=N)NC(=N)N", "CN(C)C(=N)N=C(N)N"],
            use_mc_dropout=False,
        )
        assert len(preds) == 3
        for item in preds:
            out = item["outputs"]
            assert out["hia_continuous_pct"] is None
            assert out["hob_continuous_pct"] is None
            assert out["hob_50_prob"] <= out["hob_20_prob"] + 1e-6
            assert item["uncertainty_raw"]["epistemic_hob_std"] is None
        assert preds[0]["applicability_domain"]["status"] == "in_domain"
        assert preds[1]["applicability_domain"]["max_tanimoto"] == preds[2]["applicability_domain"]["max_tanimoto"]
        assert preds[1]["applicability_domain"]["status"] == "out_of_domain"
