"""Tests for TDC multitask merging and inference feature caching."""

from __future__ import annotations

import numpy as np

from app.datasets.tdc_loader import merge_multitask_frames
from app.ml.inference import _FeatureCache


def test_merge_multitask_frames_deduplicates_and_fills_labels():
    frames = [
        (
            "HIA_Hou",
            "target_hia_binary",
            lambda y: int(y >= 0.5),
            [("d1", "CCO", 1.0), ("d2", "c1ccccc1", 0.0)],
        ),
        (
            "Bioavailability_Ma",
            "target_hob_20",
            lambda y: int(y >= 0.5),
            [("d3", "OCC", 1.0), ("d4", "CCN", 0.0)],
        ),
    ]
    rows = merge_multitask_frames(frames)
    by_smiles = {row["smiles"]: row for row in rows}

    assert len(rows) == 3
    # Ethanol appears in both sources and should accumulate both labels, not duplicate.
    ethanol = by_smiles["CCO"]
    assert ethanol["target_hia_binary"] == 1
    assert ethanol["target_hob_20"] == 1


def test_merge_multitask_frames_skips_invalid_smiles():
    frames = [
        (
            "HIA_Hou",
            "target_hia_binary",
            lambda y: int(y >= 0.5),
            [("bad", "not-a-smiles", 1.0), ("good", "CCO", 1.0)],
        )
    ]
    rows = merge_multitask_frames(frames)
    assert [row["smiles"] for row in rows] == ["CCO"]


def test_feature_cache_reuses_and_isolates_graphs():
    cache = _FeatureCache(max_entries=2)
    graph_a, confs_a, tab_a = cache.get("CC(=O)Oc1ccccc1C(=O)O")
    graph_b, confs_b, tab_b = cache.get("CC(=O)Oc1ccccc1C(=O)O")

    assert graph_a is not graph_b
    assert np.array_equal(tab_a, tab_b)
    assert len(confs_a) == len(confs_b) > 0
    assert np.array_equal(confs_a[0][1], confs_b[0][1])

    # Mutating the returned graph must not corrupt the cached template.
    graph_b.x.add_(1.0)
    graph_c, _, _ = cache.get("CC(=O)Oc1ccccc1C(=O)O")
    assert not np.allclose(graph_c.x.numpy(), graph_b.x.numpy())


def test_feature_cache_is_bounded():
    cache = _FeatureCache(max_entries=1)
    cache.get("CCO")
    cache.get("CCN")
    assert len(cache._entries) == 1
