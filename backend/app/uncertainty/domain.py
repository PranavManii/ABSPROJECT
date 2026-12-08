"""Applicability Domain (AD), Tanimoto similarity, scaffold novelty, OOD detection, and abstention."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_AD_CACHE_LOCK = threading.Lock()
_AD_TRAIN_CACHE: dict[str, _TrainDomainIndex] = {}
_MAX_AD_CACHE_ENTRIES = 16


@dataclass(slots=True)
class _TrainDomainIndex:
    """Cached tautomer-canonicalized training fingerprints and Bemis-Murcko scaffolds."""

    smiles: list[str]
    fps: list[Any]
    scaffolds: set[str]


def _make_tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    params = rdMolStandardize.CleanupParameters()
    params.tautomerRemoveSp3Stereo = False
    params.tautomerRemoveBondStereo = False
    params.maxTautomers = 256
    return rdMolStandardize.TautomerEnumerator(params)


def _canonicalize_for_ad(mol: Chem.Mol, enumerator: rdMolStandardize.TautomerEnumerator) -> Chem.Mol:
    """Canonicalize dominant tautomer without mutating caller inputs so tautomer SMILES agree in AD."""
    try:
        canon = enumerator.Canonicalize(mol)
        if canon is not None:
            return canon
    except Exception:
        pass
    return mol


def _murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        return Chem.MolToSmiles(
            MurckoScaffold.GetScaffoldForMol(mol),
            isomericSmiles=False,
            canonical=True,
        )
    except Exception:
        return ""


def _get_train_domain_index(train_smiles: list[str]) -> _TrainDomainIndex:
    key_hasher = hashlib.blake2b(digest_size=16)
    key_hasher.update(f"{len(train_smiles)}:".encode("utf-8"))
    for smi in train_smiles:
        key_hasher.update(smi.encode("utf-8", errors="replace"))
        key_hasher.update(b"\n")
    cache_key = key_hasher.hexdigest()

    with _AD_CACHE_LOCK:
        cached = _AD_TRAIN_CACHE.get(cache_key)
        if cached is not None:
            return cached

    enumerator = _make_tautomer_enumerator()
    valid_smiles: list[str] = []
    fps: list[Any] = []
    scaffolds: set[str] = set()
    for tsmi in train_smiles:
        tmol = Chem.MolFromSmiles(tsmi)
        if tmol is None:
            continue
        tcanon = _canonicalize_for_ad(tmol, enumerator)
        valid_smiles.append(tsmi)
        fps.append(_MORGAN_GEN.GetFingerprint(tcanon))
        scaffolds.add(_murcko_scaffold_smiles(tcanon))

    index = _TrainDomainIndex(smiles=valid_smiles, fps=fps, scaffolds=scaffolds)
    with _AD_CACHE_LOCK:
        if len(_AD_TRAIN_CACHE) >= _MAX_AD_CACHE_ENTRIES:
            oldest_key = next(iter(_AD_TRAIN_CACHE))
            _AD_TRAIN_CACHE.pop(oldest_key, None)
        _AD_TRAIN_CACHE[cache_key] = index
    return index


def assess_applicability_domain(
    query_smiles: str,
    train_smiles: list[str],
    query_embedding: np.ndarray | None = None,
    train_embeddings: np.ndarray | None = None,
    epistemic_std: float = 0.0,
) -> dict[str, Any]:
    """Assess chemical Applicability Domain using Tanimoto similarity, scaffold novelty, and embedding distance."""
    mol = Chem.MolFromSmiles(query_smiles)
    if mol is None:
        return {
            "status": "out_of_domain",
            "should_abstain": True,
            "max_tanimoto": 0.0,
            "mean_top3_tanimoto": 0.0,
            "is_novel_scaffold": True,
            "ood_score": 1.0,
            "warnings": ["Invalid SMILES structure cannot be evaluated inside Applicability Domain."],
            "nearest_neighbors": [],
        }

    enumerator = _make_tautomer_enumerator()
    q_canon = _canonicalize_for_ad(mol, enumerator)
    q_fp = _MORGAN_GEN.GetFingerprint(q_canon)
    q_scaff = _murcko_scaffold_smiles(q_canon)

    sims: list[tuple[float, str]] = []
    if train_smiles:
        train_index = _get_train_domain_index(train_smiles)
        if train_index.fps:
            bulk_sims = DataStructs.BulkTanimotoSimilarity(q_fp, train_index.fps)
            sims = sorted(zip(bulk_sims, train_index.smiles), key=lambda x: x[0], reverse=True)
        train_scaffolds = train_index.scaffolds
    else:
        train_scaffolds = set()

    max_tanimoto = float(sims[0][0]) if sims else 0.0
    mean_top3 = float(np.mean([s[0] for s in sims[:3]])) if sims else 0.0
    is_novel_scaffold = (q_scaff not in train_scaffolds) if (train_smiles and sims) else True

    # Embedding distance OOD z-score
    emb_ood_z = 0.0
    if (
        query_embedding is not None
        and train_embeddings is not None
        and len(train_embeddings) >= 3
    ):
        centroid = np.mean(train_embeddings, axis=0)
        dists = np.linalg.norm(train_embeddings - centroid, axis=1)
        q_dist = float(np.linalg.norm(query_embedding - centroid))
        std_dist = max(float(np.std(dists)), 1e-4)
        emb_ood_z = max(0.0, (q_dist - float(np.mean(dists))) / std_dist)

    ood_score = float(
        np.clip(
            0.6 * (1.0 - max_tanimoto) + 0.25 * min(emb_ood_z / 4.0, 1.0) + 0.15 * min(epistemic_std / 0.25, 1.0),
            0.0,
            1.0,
        )
    )

    warnings: list[str] = []
    if not train_smiles:
        status = "warning_boundary"
        should_abstain = False
        warnings.append("No training reference set attached to model; AD similarity could not be bounded.")
    elif max_tanimoto < 0.25 or emb_ood_z > 3.5:
        status = "out_of_domain"
        should_abstain = True
        warnings.append(
            f"Molecule is OUT OF APPLICABILITY DOMAIN (max Tanimoto={max_tanimoto:.2f}, OOD z={emb_ood_z:.2f}). "
            "Prediction reliability is low; experimental screening recommended before decision-making."
        )
    elif max_tanimoto < 0.45 or is_novel_scaffold or epistemic_std > 0.18:
        status = "warning_boundary"
        should_abstain = False
        if is_novel_scaffold:
            warnings.append("Novel Bemis-Murcko scaffold not observed in training set.")
        if max_tanimoto < 0.45:
            warnings.append(f"Moderate chemical distance from training domain (max Tanimoto={max_tanimoto:.2f}).")
        if epistemic_std > 0.18:
            warnings.append(f"Elevated epistemic uncertainty (std={epistemic_std:.3f}).")
    else:
        status = "in_domain"
        should_abstain = False

    return {
        "status": status,
        "should_abstain": should_abstain,
        "max_tanimoto": round(float(max_tanimoto), 4),
        "mean_top3_tanimoto": round(float(mean_top3), 4),
        "is_novel_scaffold": is_novel_scaffold,
        "embedding_ood_zscore": round(float(emb_ood_z), 3),
        "ood_score": round(float(ood_score), 4),
        "warnings": warnings,
        "nearest_neighbors": [
            {"smiles": smi, "tanimoto_similarity": round(float(sim), 4)}
            for sim, smi in sims[:5]
        ],
    }
