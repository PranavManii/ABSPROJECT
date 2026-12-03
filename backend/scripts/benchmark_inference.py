"""Measure BioFusion-MoE inference latency: cache impact and MC-dropout batching.

Run from `backend/`:
    ../.venv/bin/python scripts/benchmark_inference.py --checkpoint <path>
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch_geometric.data import Batch

from app.ml.inference import (
    _FEATURE_CACHE,
    clear_checkpoint_cache,
    clear_feature_cache,
    load_checkpoint,
    predict_with_biofusion,
)

SMILES = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("Metformin", "CN(C)C(=N)N=C(N)N"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
]


def timed(fn, repeats: int = 3) -> dict[str, float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples), 1),
        "min_ms": round(min(samples), 1),
        "max_ms": round(max(samples), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mc-samples", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    names = [n for n, _ in SMILES]
    smiles = [s for _, s in SMILES]
    checkpoint_path = Path(args.checkpoint).resolve()

    clear_checkpoint_cache()
    start = time.perf_counter()
    checkpoint = load_checkpoint(checkpoint_path)
    cold_load_ms = round((time.perf_counter() - start) * 1000.0, 1)
    start = time.perf_counter()
    load_checkpoint(checkpoint_path)
    warm_load_ms = round((time.perf_counter() - start) * 1000.0, 1)

    clear_feature_cache()
    cold = timed(
        lambda: predict_with_biofusion(checkpoint, smiles, use_mc_dropout=False),
        repeats=1,
    )
    warm = timed(
        lambda: predict_with_biofusion(checkpoint, smiles, use_mc_dropout=False),
        repeats=args.repeats,
    )

    # Rebuild the featurized batch once, then emulate the previous sequential
    # MC-dropout implementation for an apples-to-apples comparison.
    graphs = []
    conformer_batches = []
    tab_rows = []
    for smi in smiles:
        graph, conformer_arrays, tab_vec = _FEATURE_CACHE.get(
            smi, num_conformers=checkpoint.num_conformers
        )
        graphs.append(graph)
        conformer_batches.append(
            [
                (
                    torch.tensor(atomic_numbers, dtype=torch.long),
                    torch.tensor(coords, dtype=torch.float32),
                )
                for atomic_numbers, coords in conformer_arrays
            ]
        )
        tab_rows.append(tab_vec)

    tab_tensor = torch.tensor(
        checkpoint.preprocessor.transform(np.vstack(tab_rows).astype(np.float32)),
        dtype=torch.float32,
    )
    graph_batch = Batch.from_data_list(graphs)
    model = checkpoint.model
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()

    def sequential_mc() -> None:
        with torch.no_grad():
            for _ in range(args.mc_samples):
                model(
                    smiles_list=smiles,
                    graph_batch=graph_batch,
                    conformer_batches=conformer_batches,
                    tabular_x=tab_tensor,
                )

    model.eval()
    sequential = timed(sequential_mc, repeats=args.repeats)
    vectorized = timed(
        lambda: predict_with_biofusion(
            checkpoint, smiles, use_mc_dropout=True, mc_samples=args.mc_samples
        ),
        repeats=args.repeats,
    )

    report = {
        "checkpoint": str(args.checkpoint),
        "molecules": names,
        "mc_samples": args.mc_samples,
        "checkpoint_load_cold_ms": cold_load_ms,
        "checkpoint_load_cached_ms": warm_load_ms,
        "cold_5_molecules_no_mc": cold,
        "warm_5_molecules_no_mc": warm,
        "sequential_mc_5_molecules": sequential,
        "vectorized_mc_5_molecules": vectorized,
        "speedup_ratio": round(sequential["median_ms"] / vectorized["median_ms"], 2),
    }
    print(report)


if __name__ == "__main__":
    main()
