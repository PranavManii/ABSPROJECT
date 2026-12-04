"""Active-learning candidate selection, verified measurement ingestion, and champion/challenger promotion."""

from __future__ import annotations

from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from app.ml.inference import LoadedBioFusionCheckpoint, predict_with_biofusion
from app.uncertainty.domain import assess_applicability_domain


def select_active_learning_candidates(
    checkpoint: LoadedBioFusionCheckpoint,
    candidate_smiles: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Rank unlabelled candidates using uncertainty + MaxMin chemical diversity acquisition."""
    if not candidate_smiles:
        return []

    preds = predict_with_biofusion(checkpoint, candidate_smiles, use_mc_dropout=True, mc_samples=6)
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    scored: list[dict[str, Any]] = []
    for smi, pred in zip(candidate_smiles, preds):
        ad = assess_applicability_domain(
            query_smiles=smi,
            train_smiles=checkpoint.train_smiles,
            epistemic_std=pred["uncertainty_raw"]["epistemic_hia_std"],
        )
        hob_unc = pred["uncertainty_raw"].get("epistemic_hob_std")
        unc_score = pred["uncertainty_raw"]["epistemic_hia_std"] + (
            hob_unc / 100.0 if hob_unc is not None else pred["uncertainty_raw"].get("epistemic_hob_prob_std", 0.0)
        )
        novelty_score = 1.0 - ad["max_tanimoto"]
        acq_score = 0.55 * unc_score + 0.45 * novelty_score
        mol = Chem.MolFromSmiles(smi)
        fp = fp_gen.GetFingerprint(mol) if mol else None
        scored.append(
            {
                "smiles": smi,
                "acquisition_score": round(float(acq_score), 4),
                "epistemic_uncertainty": round(float(unc_score), 4),
                "novelty_score": round(float(novelty_score), 4),
                "ad_status": ad["status"],
                "predicted_hia_prob": pred["outputs"]["hia_prob"],
                "predicted_hob_pct": pred["outputs"]["hob_continuous_pct"],
                "_fp": fp,
            }
        )

    # Greedy diverse selection (penalize redundancy among selected batch)
    selected: list[dict[str, Any]] = []
    remaining = list(scored)
    while remaining and len(selected) < top_k:
        best_idx = 0
        best_val = -1e9
        for i, cand in enumerate(remaining):
            diversity_penalty = 0.0
            if selected and cand["_fp"] is not None:
                sims = [
                    DataStructs.TanimotoSimilarity(cand["_fp"], s["_fp"])
                    for s in selected
                    if s["_fp"] is not None
                ]
                diversity_penalty = max(sims) if sims else 0.0
            val = cand["acquisition_score"] - 0.25 * diversity_penalty
            if val > best_val:
                best_val = val
                best_idx = i
        chosen = remaining.pop(best_idx)
        chosen["batch_diversity_adjusted_score"] = round(float(best_val), 4)
        selected.append(chosen)

    for item in selected:
        item.pop("_fp", None)
    return selected


def compare_champion_vs_challenger(
    champion_metrics: dict[str, Any],
    challenger_metrics: dict[str, Any],
    primary_metric: str = "roc_auc",
    endpoint: str = "hia_binary",
) -> dict[str, Any]:
    """Compare challenger model against champion on immutable evaluation set before promotion."""
    champ_val = float(champion_metrics.get(endpoint, {}).get(primary_metric, 0.0))
    chal_val = float(challenger_metrics.get(endpoint, {}).get(primary_metric, 0.0))
    delta = chal_val - champ_val
    return {
        "endpoint": endpoint,
        "metric": primary_metric,
        "champion_value": round(champ_val, 4),
        "challenger_value": round(chal_val, 4),
        "delta": round(delta, 4),
        "promote_recommended": delta >= 0.0,
    }
