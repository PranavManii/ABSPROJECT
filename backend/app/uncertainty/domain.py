"""Applicability Domain (AD), Tanimoto similarity, scaffold novelty, OOD detection, and abstention."""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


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

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    q_fp = fp_gen.GetFingerprint(mol)
    try:
        q_scaff = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False, canonical=True)
    except Exception:
        q_scaff = ""

    sims: list[tuple[float, str]] = []
    train_scaffolds: set[str] = set()
    for tsmi in train_smiles:
        tmol = Chem.MolFromSmiles(tsmi)
        if tmol is None:
            continue
        tfp = fp_gen.GetFingerprint(tmol)
        sim = float(DataStructs.TanimotoSimilarity(q_fp, tfp))
        sims.append((sim, tsmi))
        try:
            train_scaffolds.add(
                Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(tmol), isomericSmiles=False, canonical=True)
            )
        except Exception:
            pass

    sims.sort(key=lambda x: x[0], reverse=True)
    max_tanimoto = sims[0][0] if sims else 0.0
    mean_top3 = float(np.mean([s[0] for s in sims[:3]])) if sims else 0.0
    is_novel_scaffold = bool(q_scaff) and (q_scaff not in train_scaffolds) if train_smiles else True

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
