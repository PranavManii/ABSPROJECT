"""Unit tests for BioFusion-MoE architecture, ordinal guarantees, PK constraints, and missing modalities."""

from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from app.ml.baselines import run_baseline_benchmark
from app.ml.losses import BioFusionMultiTaskLoss
from app.ml.models.biofusion_moe import BioFusionMoE
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import extract_tabular_feature_vector
from app.molecular.graph_builder import mol_to_pyg_data


def _make_sample_inputs(smiles_list: list[str]):
    graphs = []
    confs_batch = []
    tabs = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        graphs.append(mol_to_pyg_data(m))
        confs = generate_conformers(m, num_conformers=2, optimize=False)
        confs_batch.append(
            [(torch.tensor(c["atomic_numbers"], dtype=torch.long), torch.tensor(c["coords"], dtype=torch.float32)) for c in confs]
        )
        tv, _ = extract_tabular_feature_vector(m)
        tabs.append(tv)
    return Batch.from_data_list(graphs), confs_batch, torch.tensor(np.vstack(tabs), dtype=torch.float32)


def test_biofusion_moe_forward_ordinal_and_pk_invariants():
    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)NCC(O)COc1cccc2ccccc12",
        "Nc1nc(=O)c2ncn(COCCO)c2[nH]1",
    ]
    gb, cb, tab = _make_sample_inputs(smiles)
    model = BioFusionMoE(tabular_dim=tab.shape[1], d_model=64, fusion_mode="cross_attention")
    model.eval()
    with torch.no_grad():
        out = model(smiles_list=smiles, graph_batch=gb, conformer_batches=cb, tabular_x=tab)

    preds = out["predictions"]
    pk = out["pk_factors"]

    # Check exact ordinal consistency P(HOB > 50%) <= P(HOB > 20%)
    assert torch.all(preds["hob_50_prob"] <= preds["hob_20_prob"] + 1e-6)

    # Check mechanistic PK identity F = Fa * Fg * Fh and boundedness (0, 1)
    assert torch.all((pk["fa"] > 0.0) & (pk["fa"] < 1.0))
    assert torch.all((pk["fg"] > 0.0) & (pk["fg"] < 1.0))
    assert torch.all((pk["fh"] > 0.0) & (pk["fh"] < 1.0))
    assert torch.allclose(pk["f_total"], pk["fa"] * pk["fg"] * pk["fh"], atol=1e-5)

    # Check missing-modality resilience (no 3D conformers, no sequence)
    out_partial = model(smiles_list=None, graph_batch=gb, conformer_batches=None, tabular_x=tab)
    assert out_partial["modality_weights"]["sequence"] == 0.0
    assert out_partial["modality_weights"]["conformer_3d"] == 0.0
    assert torch.isfinite(out_partial["predictions"]["hia_prob"]).all()


def test_biofusion_loss_and_ablation_modes():
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"]
    gb, cb, tab = _make_sample_inputs(smiles)
    for mode in ("cross_attention", "weighted_avg", "concat"):
        model = BioFusionMoE(tabular_dim=tab.shape[1], d_model=48, fusion_mode=mode)
        criterion = BioFusionMultiTaskLoss()
        out = model(smiles_list=smiles, graph_batch=gb, conformer_batches=cb, tabular_x=tab)
        targets = {
            "hia_binary": torch.tensor([1.0, 1.0]),
            "hob_20": torch.tensor([1.0, 1.0]),
            "hob_50": torch.tensor([1.0, 1.0]),
            "hob_continuous": torch.tensor([68.0, 99.0]),
        }
        masks = {k: torch.ones(2) for k in targets}
        loss, breakdown = criterion(out, targets, masks)
        assert torch.isfinite(loss)
        loss.backward()
        assert "total" in breakdown


def test_oralabspredict_baselines_smoke():
    tr_s = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
        "Nc1nc(=O)c2ncn(COCCO)c2[nH]1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CN(C)C(=N)N=C(N)N",
    ]
    tr_y = np.array([1, 1, 0, 0, 1, 0])
    te_s = ["CC(=O)Nc1ccc(O)cc1", "CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1"]
    te_y = np.array([1, 0])
    res = run_baseline_benchmark(
        tr_s,
        tr_y,
        te_s,
        te_y,
        endpoint="target_hia_binary",
        model_names=["logistic_regression", "random_forest", "lightgbm"],
    )
    assert "logistic_regression" in res["metrics"]
    assert "roc_auc" in res["metrics"]["random_forest"]
