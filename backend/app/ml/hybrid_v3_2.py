"""Lightweight BioFusion-MoE Hybrid v3.2 architecture, feature extraction, and inference helpers.

Preserves frozen BioFusion-MoE v3 multimodal encoders (sequence, graph, 3D conformers, tabular)
and adds:
- Lightweight residual neural refinement head (`BioFusionV32Refiner`) incorporating ionizable/charge
  & transporter physicochemical descriptors plus leak-free auxiliary CYP/PAMPA propensities.
- Calibrated classical ensemble (CatBoost, BalancedRandomForest, ExtraTrees) with OOF stacking.
"""

from __future__ import annotations

import threading
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from torch_geometric.data import Batch

from app.ml.inference import (
    LoadedBioFusionCheckpoint,
    _ensure_model_on_device,
    _prepare_model_inputs,
    load_checkpoint,
)
from app.molecular.descriptors import (
    V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES,
    compute_transporter_physicochemical_descriptors,
)
from app.molecular.standardization import standardize_smiles
from app.uncertainty.calibration import apply_calibrator_spec
from app.uncertainty.conformal import conformal_classification_set
from app.uncertainty.domain import assess_applicability_domain


class BioFusionV32Refiner(nn.Module):
    """Lightweight frozen-backbone residual MLP adjusting [HIA, HOB20, HOB50] logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(hidden_dim // 2, 3),
        )
        # Initialize close to zero so training starts cleanly from frozen BioFusion-MoE logits
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_logits_3: torch.Tensor, refiner_x: torch.Tensor) -> torch.Tensor:
        delta = self.net(refiner_x)
        return base_logits_3 + delta


def extract_v3_2_extra_descriptors(smiles_list: list[str]) -> np.ndarray:
    """Compute the 21 non-duplicate v3.2 charge, transporter, and normalized polarity descriptors."""
    rows: list[list[float]] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append([0.0] * len(V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES))
            continue
        desc = compute_transporter_physicochemical_descriptors(mol)
        rows.append([float(desc[name]) for name in V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES])
    return np.asarray(rows, dtype=np.float32)


def extract_frozen_biofusion_features(
    base_checkpoint: LoadedBioFusionCheckpoint,
    smiles_list: list[str],
    batch_size: int = 64,
    memo: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run frozen BioFusion-MoE encoders deterministically to collect embeddings, PK factors, logits & v3_2 tabulars."""
    if not smiles_list:
        return {
            "standardized_smiles": [],
            "fused_embedding": np.zeros((0, 96), dtype=np.float32),
            "pk_vector": np.zeros((0, 4), dtype=np.float32),
            "frozen_logits_6": np.zeros((0, 6), dtype=np.float32),
            "raw_tab_v3": np.zeros((0, 1729), dtype=np.float32),
            "extra_21": np.zeros((0, len(V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES)), dtype=np.float32),
            "tab_v3_2": np.zeros((0, 1729 + len(V3_2_TRANSPORTER_PHYSICOCHEMICAL_NAMES)), dtype=np.float32),
        }

    missing_indices: list[int] = []
    missing_smiles: list[str] = []
    if memo is not None:
        for i, smi in enumerate(smiles_list):
            if smi not in memo:
                missing_indices.append(i)
                missing_smiles.append(smi)
    else:
        missing_indices = list(range(len(smiles_list)))
        missing_smiles = list(smiles_list)

    if missing_smiles:
        items = _prepare_model_inputs(base_checkpoint, missing_smiles, phys_params=None)
        model = base_checkpoint.model
        run_dev = base_checkpoint.device_info.torch_device
        _ensure_model_on_device(model, run_dev)
        model.eval()

        ckpt_modalities = tuple(getattr(base_checkpoint, "enabled_modalities", (True, True, True, True)))
        std_missing = [it["standardized_smiles"] for it in items]
        raw_tab_missing = np.stack([it["raw_tab"] for it in items], axis=0).astype(np.float32)
        extra_missing = extract_v3_2_extra_descriptors(std_missing)
        tab_missing = np.concatenate([raw_tab_missing, extra_missing], axis=1).astype(np.float32)

        fused_list: list[np.ndarray] = []
        pk_list: list[np.ndarray] = []
        logit_list: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                bsz = len(chunk)
                chunk_smiles = [it["standardized_smiles"] for it in chunk]
                graphs = [it["graph"].clone() for it in chunk]
                conf_batches = [it["conformers"] for it in chunk]
                tab_tensor = torch.tensor(
                    np.stack([it["tab_norm"] for it in chunk], axis=0),
                    dtype=torch.float32,
                    device=run_dev,
                )
                graph_batch = Batch.from_data_list(graphs).to(run_dev)
                mod_mask = (
                    torch.tensor(ckpt_modalities, dtype=torch.bool, device=run_dev)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                )
                det_out = model(
                    smiles_list=chunk_smiles if ckpt_modalities[0] else None,
                    graph_batch=graph_batch if ckpt_modalities[1] else None,
                    conformer_batches=conf_batches if ckpt_modalities[2] else None,
                    tabular_x=tab_tensor if ckpt_modalities[3] else None,
                    phys_params=None,
                    modality_mask=mod_mask,
                )
                preds = det_out["predictions"]
                pk = det_out["pk_factors"]
                fused_list.append(det_out["fused_embedding"].detach().cpu().numpy())
                pk_mat = torch.stack([pk["fa"], pk["fg"], pk["fh"], pk["f_total"]], dim=1).detach().cpu().numpy()
                pk_list.append(pk_mat)
                hob20_l = torch.logit(preds["hob_20_prob"].clamp(1e-5, 1.0 - 1e-5))
                hob50_l = torch.logit(preds["hob_50_prob"].clamp(1e-5, 1.0 - 1e-5))
                l6 = torch.stack(
                    [
                        preds["hia_logit"],
                        hob20_l,
                        hob50_l,
                        preds["pgp_logit"],
                        preds["permeability_logpapp"],
                        preds["solubility_logs"],
                    ],
                    dim=1,
                ).detach().cpu().numpy()
                logit_list.append(l6)

        fused_mat = np.vstack(fused_list).astype(np.float32)
        pk_all = np.vstack(pk_list).astype(np.float32)
        logits_mat = np.vstack(logit_list).astype(np.float32)

        if memo is None:
            return {
                "standardized_smiles": std_missing,
                "fused_embedding": fused_mat,
                "pk_vector": pk_all,
                "frozen_logits_6": logits_mat,
                "raw_tab_v3": raw_tab_missing,
                "extra_21": extra_missing,
                "tab_v3_2": tab_missing,
            }

        for j, orig_smi in enumerate(missing_smiles):
            memo[orig_smi] = {
                "standardized_smiles": std_missing[j],
                "fused_embedding": fused_mat[j],
                "pk_vector": pk_all[j],
                "frozen_logits_6": logits_mat[j],
                "raw_tab_v3": raw_tab_missing[j],
                "extra_21": extra_missing[j],
                "tab_v3_2": tab_missing[j],
            }

    return {
        "standardized_smiles": [memo[s]["standardized_smiles"] for s in smiles_list],
        "fused_embedding": np.stack([memo[s]["fused_embedding"] for s in smiles_list], axis=0).astype(np.float32),
        "pk_vector": np.stack([memo[s]["pk_vector"] for s in smiles_list], axis=0).astype(np.float32),
        "frozen_logits_6": np.stack([memo[s]["frozen_logits_6"] for s in smiles_list], axis=0).astype(np.float32),
        "raw_tab_v3": np.stack([memo[s]["raw_tab_v3"] for s in smiles_list], axis=0).astype(np.float32),
        "extra_21": np.stack([memo[s]["extra_21"] for s in smiles_list], axis=0).astype(np.float32),
        "tab_v3_2": np.stack([memo[s]["tab_v3_2"] for s in smiles_list], axis=0).astype(np.float32),
    }


def predict_aux_adme(aux_models: dict[str, Any], tab_v3_2: np.ndarray) -> np.ndarray:
    """Predict ordered 5-dim auxiliary ADME propensities [CYP3A4, CYP2D6, CYP2C9, PAMPA, ApprovedPAMPA]."""
    names = ("cyp3a4", "cyp2d6", "cyp2c9", "pampa", "approved_pampa")
    cols = []
    for name in names:
        clf = aux_models.get(name)
        if clf is None:
            cols.append(np.full((len(tab_v3_2),), 0.5, dtype=np.float32))
        else:
            cols.append(clf.predict_proba(tab_v3_2)[:, 1].astype(np.float32))
    return np.column_stack(cols).astype(np.float32)


def assemble_refiner_features(
    feats: dict[str, Any],
    aux_probs_5: np.ndarray,
) -> np.ndarray:
    """Concatenate compact non-overfitting PK factors, aux propensities, v3_2 descriptors, and frozen logits (36D)."""
    return np.hstack(
        [
            feats["pk_vector"],
            aux_probs_5,
            feats["extra_21"],
            feats["frozen_logits_6"],
        ]
    ).astype(np.float32)


def assemble_tree_features(
    feats: dict[str, Any],
    aux_probs_5: np.ndarray,
) -> np.ndarray:
    """Concatenate v3_2 tabular matrix with frozen BioFusion logits, PK factors, and aux ADME propensities."""
    return np.hstack(
        [
            feats["tab_v3_2"],
            aux_probs_5,
            feats["pk_vector"],
            feats["frozen_logits_6"],
        ]
    ).astype(np.float32)


def parse_hobpre_xlsx(xlsx_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Parse external hob_data_set.xlsx cleanly using stdlib zipfile + XML without external openpyxl."""
    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    parsed: dict[str, list[dict[str, Any]]] = {}
    with zipfile.ZipFile(xlsx_path) as zf:
        sst: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                sst.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rmap = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        for sh in wb.findall(".//m:sheet", ns):
            sname = sh.attrib["name"]
            rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rmap[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            ws = ET.fromstring(zf.read(target))
            rows: list[list[str]] = []
            for row in ws.findall(".//m:row", ns):
                row_dict: dict[int, str] = {}
                max_col = -1
                for cell in row.findall("m:c", ns):
                    ref = cell.attrib.get("r", "")
                    col_letters = "".join(ch for ch in ref if ch.isalpha())
                    col_idx = 0
                    for ch in col_letters:
                        col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                    col_idx = col_idx - 1 if col_letters else (max_col + 1)
                    max_col = max(max_col, col_idx)
                    ctype = cell.attrib.get("t")
                    v_el = cell.find("m:v", ns)
                    val = v_el.text if v_el is not None else ""
                    if ctype == "s" and val != "":
                        val = sst[int(val)]
                    row_dict[col_idx] = val
                if max_col >= 0:
                    rows.append([row_dict.get(i, "") for i in range(max_col + 1)])

            if not rows:
                continue
            hdr = [c for c in rows[0] if c != ""]
            col_pos = {name: idx for idx, name in enumerate(hdr)}
            records: dict[str, dict[str, Any]] = {}
            for row_vals in rows[1:]:
                if not any(row_vals):
                    continue
                smi = str(row_vals[col_pos["smile"]] if col_pos.get("smile", 999) < len(row_vals) else "").strip()
                s20 = str(
                    row_vals[col_pos["label_cutoff_20%"]] if col_pos.get("label_cutoff_20%", 999) < len(row_vals) else ""
                ).strip()
                s50 = str(
                    row_vals[col_pos["label_cutoff_50%"]] if col_pos.get("label_cutoff_50%", 999) < len(row_vals) else ""
                ).strip()
                if not smi or not s20 or not s50:
                    continue
                try:
                    st = standardize_smiles(smi)
                    y20 = int(float(s20) >= 0.5)
                    y50 = int(float(s50) >= 0.5)
                except Exception:
                    continue
                cname = str(row_vals[col_pos["Name"]] if col_pos.get("Name", 999) < len(row_vals) else "").strip()
                records[st.inchikey] = {
                    "id": f"hobpre_{len(records)}",
                    "name": cname,
                    "input_smiles": smi,
                    "standardized_smiles": st.standardized_smiles,
                    "inchikey": st.inchikey,
                    "murcko_scaffold": st.murcko_scaffold,
                    "target_hia_binary": None,
                    "target_hob_20": y20,
                    "target_hob_50": y50,
                }
            parsed[sname] = list(records.values())
    return parsed


class LoadedBioFusionV32Bundle:
    """Self-contained loader for candidate BioFusion-MoE Hybrid v3.2 artifacts."""

    def __init__(self, pt_path: str | Path, device: str = "cpu") -> None:
        self.pt_path = Path(pt_path).resolve()
        payload = torch.load(self.pt_path, map_location="cpu", weights_only=False)
        self.payload = payload
        base_rel = payload.get("base_checkpoint_relpath")
        if base_rel:
            base_path = (self.pt_path.parent / base_rel).resolve()
        else:
            base_path = (Path(__file__).resolve().parents[2] / "artifacts/models/tdc_hob_v3/biofusion_moe.pt").resolve()
        self.base_checkpoint = load_checkpoint(base_path, device=device)

        joblib_rel = str(payload["hybrid_artifact_relpath"])
        self.heads: dict[str, Any] = joblib.load((self.pt_path.parent / joblib_rel).resolve())
        self.refiner_scaler = self.heads["refiner_scaler"]

        ref_cfg = payload["refiner_config"]
        self.refiner = BioFusionV32Refiner(
            in_dim=int(ref_cfg["in_dim"]),
            hidden_dim=int(ref_cfg["hidden_dim"]),
            dropout=float(ref_cfg["dropout"]),
        )
        self.refiner.load_state_dict(payload["refiner_state_dict"], strict=True)
        self.refiner.eval()

        self.decision_thresholds: dict[str, dict[str, float]] = payload.get("decision_thresholds", {}) or {}
        self.val_cal_scores_hia: list[float] = list(payload.get("val_cal_scores_hia", []) or [])
        self.val_cal_scores_hob20: list[float] = list(payload.get("val_cal_scores_hob20", []) or [])
        self.train_smiles: list[str] = list(payload.get("train_smiles", []) or [])
        self.train_embeddings: np.ndarray = np.asarray(payload.get("train_embeddings", []), dtype=np.float32)
        self.lock = threading.Lock()


def load_v3_2_bundle(pt_path: str | Path, device: str = "cpu") -> LoadedBioFusionV32Bundle:
    """Load a v3.2 candidate bundle (frozen BioFusion-MoE v3 base + v3.2 refiner + calibrated heads)."""
    return LoadedBioFusionV32Bundle(pt_path=pt_path, device=device)


def predict_with_v3_2(
    bundle: LoadedBioFusionV32Bundle,
    smiles_list: list[str],
    use_mc_dropout: bool = True,
    mc_samples: int = 8,
) -> list[dict[str, Any]]:
    """Run v3.2 inference returning calibrated HIA/HOB20/HOB50 probabilities, conformal sets, and AD."""
    if not smiles_list:
        return []

    feats = extract_frozen_biofusion_features(bundle.base_checkpoint, smiles_list)
    aux_probs = predict_aux_adme(bundle.heads["aux_models"], feats["tab_v3_2"])
    ref_raw = assemble_refiner_features(feats, aux_probs)
    ref_scaled = bundle.refiner_scaler.transform(ref_raw).astype(np.float32)
    tree_x = assemble_tree_features(feats, aux_probs)

    base_logits_3 = torch.tensor(feats["frozen_logits_6"][:, :3], dtype=torch.float32)
    ref_tensor = torch.tensor(ref_scaled, dtype=torch.float32)

    with bundle.lock:
        bundle.refiner.eval()
        with torch.no_grad():
            ref_logits = bundle.refiner(base_logits_3, ref_tensor)
            ref_probs = torch.sigmoid(ref_logits).numpy()

        if use_mc_dropout and mc_samples > 1:
            for mod in bundle.refiner.modules():
                if isinstance(mod, nn.Dropout):
                    mod.train()
            with torch.no_grad():
                rep_base = base_logits_3.repeat_interleave(mc_samples, dim=0)
                rep_ref = ref_tensor.repeat_interleave(mc_samples, dim=0)
                mc_probs = torch.sigmoid(bundle.refiner(rep_base, rep_ref)).reshape(len(smiles_list), mc_samples, 3).numpy()
            bundle.refiner.eval()
            mc_std = mc_probs.std(axis=1)
        else:
            mc_std = np.zeros((len(smiles_list), 3), dtype=np.float32)

    ep_probs: dict[str, np.ndarray] = {}
    ep_std: dict[str, np.ndarray] = {}
    for col_idx, ep_key in ((0, "hia_binary"), (1, "hob_20"), (2, "hob_50")):
        spec = bundle.heads["endpoints"].get(ep_key)
        p_nn = ref_probs[:, col_idx].astype(float)
        if not spec:
            ep_probs[ep_key] = p_nn
            ep_std[ep_key] = mc_std[:, col_idx].astype(float)
            continue

        p_cb = apply_calibrator_spec(spec["catboost"].predict_proba(tree_x)[:, 1], spec.get("cb_calibrator"))
        p_brf = apply_calibrator_spec(spec["balanced_rf"].predict_proba(tree_x)[:, 1], spec.get("brf_calibrator"))
        p_et = apply_calibrator_spec(spec["extra_trees"].predict_proba(tree_x)[:, 1], spec.get("et_calibrator"))
        p_nn_cal = apply_calibrator_spec(p_nn, spec.get("nn_calibrator"))

        w = spec["weights"]
        raw_blend = (
            w["refiner"] * p_nn_cal
            + w["catboost"] * p_cb
            + w["balanced_rf"] * p_brf
            + w["extra_trees"] * p_et
        )
        ep_probs[ep_key] = apply_calibrator_spec(raw_blend, spec.get("ensemble_calibrator"))
        ep_std[ep_key] = mc_std[:, col_idx].astype(float)

    t_hia = float(bundle.decision_thresholds.get("hia_binary", {}).get("threshold", 0.5))
    t_hob20 = float(bundle.decision_thresholds.get("hob_20", {}).get("threshold", 0.5))
    t_hob50 = float(bundle.decision_thresholds.get("hob_50", {}).get("threshold", 0.5))

    results: list[dict[str, Any]] = []
    for idx, smi in enumerate(smiles_list):
        p_hia = float(ep_probs["hia_binary"][idx])
        p_h20 = float(ep_probs["hob_20"][idx])
        p_h50 = min(float(ep_probs["hob_50"][idx]), p_h20)
        s_hia = float(ep_std["hia_binary"][idx])
        s_h20 = float(ep_std["hob_20"][idx])

        ad = assess_applicability_domain(
            feats["standardized_smiles"][idx],
            bundle.train_smiles,
            query_embedding=feats["fused_embedding"][idx],
            train_embeddings=bundle.train_embeddings if len(bundle.train_embeddings) > 0 else None,
            epistemic_std=max(s_hia, s_h20),
        )
        hia_conf = conformal_classification_set(p_hia, alpha=0.10, cal_scores=bundle.val_cal_scores_hia)
        hob20_conf = conformal_classification_set(p_h20, alpha=0.10, cal_scores=bundle.val_cal_scores_hob20)

        results.append(
            {
                "input_smiles": smi,
                "standardized_smiles": feats["standardized_smiles"][idx],
                "embedding": feats["fused_embedding"][idx],
                "outputs": {
                    "hia_prob": round(p_hia, 4),
                    "hia_binary": int(p_hia >= t_hia),
                    "hia_continuous_pct": None,
                    "hob_20_prob": round(p_h20, 4),
                    "hob_20_binary": int(p_h20 >= t_hob20),
                    "hob_50_prob": round(p_h50, 4),
                    "hob_50_binary": int(p_h50 >= t_hob50),
                    "hob_continuous_pct": None,
                    "decision_thresholds": {
                        "hia_binary": round(t_hia, 4),
                        "hob_20": round(t_hob20, 4),
                        "hob_50": round(t_hob50, 4),
                    },
                    "pk_factors": {
                        "fa": round(float(feats["pk_vector"][idx, 0]), 4),
                        "fg": round(float(feats["pk_vector"][idx, 1]), 4),
                        "fh": round(float(feats["pk_vector"][idx, 2]), 4),
                        "f_total": round(float(feats["pk_vector"][idx, 3]), 4),
                    },
                    "aux_adme_propensities": {
                        "cyp3a4_substrate_prob": round(float(aux_probs[idx, 0]), 4),
                        "cyp2d6_substrate_prob": round(float(aux_probs[idx, 1]), 4),
                        "cyp2c9_substrate_prob": round(float(aux_probs[idx, 2]), 4),
                        "pampa_permeability_prob": round(float(aux_probs[idx, 3]), 4),
                    },
                },
                "uncertainty_raw": {
                    "epistemic_hia_std": round(s_hia, 4),
                    "epistemic_hob_prob_std": round(s_h20, 4),
                    "epistemic_hob_std": None,
                    "conformal_hia": hia_conf,
                    "conformal_hob20": hob20_conf,
                },
                "applicability_domain": ad,
            }
        )
    return results
