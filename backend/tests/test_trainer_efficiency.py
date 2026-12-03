"""Tests for training-throughput helpers: conformer caching, mini-batching, selection score."""

from __future__ import annotations

import threading

import numpy as np
import torch

from app.ml import trainer
from app.ml.models.tabular_encoder import TabularPreprocessor
from app.ml.trainer import (
    _cached_conformers,
    _prepare_batch_tensors,
    _selection_score,
    _slice_prepared_batch,
    _tune_threshold,
    clear_conformer_cache,
    prime_conformer_cache,
)


class _Record:
    def __init__(self, smiles: str, **labels: float | None) -> None:
        self.id = smiles
        self.smiles = smiles
        self.canonical_smiles = smiles
        for key in (
            "target_hia_binary",
            "target_hia_continuous",
            "target_hob_continuous",
            "target_hob_20",
            "target_hob_50",
            "target_solubility",
            "target_permeability",
            "target_pgp",
            "target_metabolism",
        ):
            setattr(self, key, labels.get(key))


def test_conformer_cache_primed_payload_is_reused(monkeypatch):
    payload = (((6, 8, 1, 1), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),)
    prime_conformer_cache("CCO", 1, payload)

    def _explode(*_args, **_kwargs):
        raise AssertionError("primed conformers must not be regenerated")

    monkeypatch.setattr(trainer, "generate_conformers", _explode)
    assert _cached_conformers("CCO", 1) == payload
    clear_conformer_cache()


def test_prepare_batch_tensors_caches_conformers_per_smiles(monkeypatch):
    clear_conformer_cache()
    calls: list[str] = []
    original = trainer.generate_conformers

    def _counting(mol, **kwargs):
        calls.append(mol.GetNumAtoms() and "call")
        return original(mol, **kwargs)

    monkeypatch.setattr(trainer, "generate_conformers", _counting)
    records = [_Record("CCO"), _Record("CCN"), _Record("CCO")]
    data = _prepare_batch_tensors(records, TabularPreprocessor(), fit_preprocessor=True)

    # Three records, two unique SMILES: the cached conformer must be generated twice.
    assert len(calls) == 2
    assert len(data["smiles"]) == 3
    z0, xyz0 = data["conformers"][0][0]
    z2, xyz2 = data["conformers"][2][0]
    assert torch.equal(z0, z2)
    assert torch.equal(xyz0, xyz2)
    clear_conformer_cache()


def test_slice_prepared_batch_preserves_order_without_featurizing():
    records = [_Record("CCO", target_hia_binary=1.0), _Record("CCN", target_hia_binary=0.0), _Record("CCC")]
    data = _prepare_batch_tensors(records, TabularPreprocessor(), fit_preprocessor=True)

    batch = _slice_prepared_batch(data, [2, 0], torch.device("cpu"))

    assert batch["smiles"] == [data["smiles"][2], data["smiles"][0]]
    assert torch.equal(batch["tabular_x"], data["tabular_x"][torch.tensor([2, 0])])
    assert batch["targets"]["hia_binary"][1].item() == 1.0
    assert batch["masks"]["hia_binary"][0].item() == 0.0
    assert batch["graph_batch"].num_graphs == 2
    clear_conformer_cache()


def test_selection_score_reports_balanced_accuracy_and_hob_penalty():
    preds = {
        "hia_prob": torch.tensor([0.9, 0.1, 0.8, 0.2]),
        "hob_20_prob": torch.tensor([0.9, 0.1, 0.8, 0.2]),
        "hob_50_prob": torch.tensor([0.9, 0.1, 0.8, 0.2]),
        "hob_continuous_pct": torch.tensor([80.0, 10.0, 70.0, 20.0]),
    }
    targets = {
        "hia_binary": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "hob_20": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "hob_50": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "hob_continuous": torch.tensor([85.0, 15.0, 65.0, 25.0]),
    }
    masks = {key: torch.ones(4) for key in targets}

    score, details = _selection_score(preds, targets, masks)

    assert details["val_hia_binary_balanced_accuracy"] == 1.0
    assert details["val_hob_mae"] == 5.0
    assert details["val_binary_samples"] == 4.0
    assert score == 1.0 - 0.05


def test_selection_score_ignores_single_class_binary_masks():
    preds = {
        "hia_prob": torch.tensor([0.9, 0.8]),
        "hob_20_prob": torch.tensor([0.9, 0.8]),
        "hob_50_prob": torch.tensor([0.9, 0.8]),
        "hob_continuous_pct": torch.tensor([80.0, 70.0]),
    }
    targets = {
        "hia_binary": torch.tensor([1.0, 1.0]),
        "hob_20": torch.tensor([1.0, 1.0]),
        "hob_50": torch.tensor([1.0, 1.0]),
        "hob_continuous": torch.tensor([80.0, 70.0]),
    }
    masks = {key: torch.ones(2) for key in targets}

    _, details = _selection_score(preds, targets, masks)

    # Undefined balanced accuracy must not be treated as a perfect score.
    assert details["val_binary_samples"] == 0.0
    assert "val_hia_binary_balanced_accuracy" not in details


def test_tune_threshold_recovers_separable_operating_point():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.55, 0.45, 0.2, 0.1])

    threshold, score = _tune_threshold(y, p)

    assert score == 1.0
    assert 0.45 <= threshold <= 0.55


def test_tune_threshold_skips_single_class_endpoint():
    assert _tune_threshold(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7])) is None


class _IdentityPreprocessor:
    def transform(self, values):
        return values


class _DummyModel:
    def eval(self):
        return None

    def modules(self):
        return []

    def __call__(self, **_kwargs):
        return {
            "predictions": {
                "hia_prob": torch.tensor([0.7]),
                "hia_continuous_pct": torch.tensor([70.0]),
                "hob_continuous_pct": torch.tensor([65.0]),
                "hob_20_prob": torch.tensor([0.8]),
                "hob_50_prob": torch.tensor([0.85]),
                "solubility_logs": torch.tensor([-2.0]),
                "permeability_logpapp": torch.tensor([-5.0]),
                "pgp_prob": torch.tensor([0.2]),
                "metabolism_prob": torch.tensor([0.3]),
                "hia_aleatoric_std": torch.tensor([0.1]),
                "hob_aleatoric_std": torch.tensor([2.0]),
            },
            "pk_factors": {
                "fa": torch.tensor([0.9]),
                "fg": torch.tensor([0.8]),
                "fh": torch.tensor([0.7]),
                "f_total": torch.tensor([0.504]),
                "disclaimer": "mechanistic latent",
            },
            "biomoe": {
                "routing_probs": torch.tensor([[1.0]]),
                "expert_utilization": {"hia": 1.0},
                "expert_validation_status": {},
            },
            "fused_embedding": torch.zeros(1, 4),
            "modality_weights": {},
        }


def test_predict_with_biofusion_uses_checkpoint_thresholds(monkeypatch):
    from rdkit import Chem

    from app.ml import inference
    from app.molecular.graph_builder import mol_to_pyg_data

    checkpoint = inference.LoadedBioFusionCheckpoint.__new__(
        inference.LoadedBioFusionCheckpoint
    )
    checkpoint.decision_thresholds = {
        "hia_binary": {"threshold": 0.8},
        "hob_20": {"threshold": 0.75},
        "hob_50": {"threshold": 0.9},
    }
    checkpoint.num_conformers = 1
    checkpoint.preprocessor = _IdentityPreprocessor()
    checkpoint.model = _DummyModel()
    checkpoint.inference_lock = threading.Lock()

    def _fake_get(smiles, num_conformers=2):
        mol = Chem.MolFromSmiles(smiles)
        return mol_to_pyg_data(mol), [], np.zeros(4, dtype=np.float32)

    monkeypatch.setattr(inference._FEATURE_CACHE, "get", _fake_get)

    out = inference.predict_with_biofusion(checkpoint, ["CCO"], use_mc_dropout=False)[0][
        "outputs"
    ]

    assert out["hia_prob"] == 0.7
    assert out["hia_binary"] == 0
    assert out["hob_20_binary"] == 1
    # 0.85 clears its own 0.9 threshold only after ordinal clamping, so it must be 0.
    assert out["hob_50_binary"] == 0
