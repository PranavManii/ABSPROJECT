"""Multi-objective NSGA-II Pareto optimization with SELFIES mutations, graph edits, & uncertainty penalty."""

from __future__ import annotations

import random
from typing import Any

import selfies as sf
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

from app.generative.filters import evaluate_structural_filters
from app.ml.inference import LoadedBioFusionCheckpoint, predict_with_biofusion
from app.uncertainty.domain import assess_applicability_domain


SAFE_SELFIES_TOKENS = [
    "[C]", "[N]", "[O]", "[F]", "[Cl]", "[=O]", "[=C]", "[Ring1]", "[Branch1]", "[#N]", "[S]"
]

MEDCHEM_EDITS = [
    "[cH:1]>>[c:1]F",
    "[cH:1]>>[c:1]OC",
    "[cH:1]>>[c:1]C",
    "[cH:1]>>[c:1]O",
    "[CX3:1](=[OX1:2])[OX2H1]>>[C:1](=[O:2])N",
    "[NX3;H2:1]>>[N:1]C",
]


def _mutate_via_selfies(smiles: str, rng: random.Random) -> list[str]:
    candidates: list[str] = []
    try:
        encoded = sf.encoder(smiles)
        tokens = list(sf.split_selfies(encoded))
    except Exception:
        return candidates
    if not tokens:
        return candidates

    for _ in range(6):
        mut = list(tokens)
        pos = rng.randrange(len(mut))
        op = rng.choice(["replace", "insert", "delete"])
        if op == "replace":
            mut[pos] = rng.choice(SAFE_SELFIES_TOKENS)
        elif op == "insert":
            mut.insert(pos, rng.choice(SAFE_SELFIES_TOKENS))
        elif len(mut) > 3:
            mut.pop(pos)
        try:
            smi = sf.decoder("".join(mut))
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                Chem.SanitizeMol(mol)
                candidates.append(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
        except Exception:
            continue
    return candidates


def _mutate_via_graph_edits(smiles: str) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out: list[str] = []
    for smarts in MEDCHEM_EDITS:
        rxn = AllChem.ReactionFromSmarts(smarts)
        prods = rxn.RunReactants((mol,))
        for pt in prods[:2]:
            p = pt[0]
            try:
                Chem.SanitizeMol(p)
                out.append(Chem.MolToSmiles(p, isomericSmiles=True, canonical=True))
            except Exception:
                continue
    return out


def _dominates(a: list[float], b: list[float]) -> bool:
    """True if objective vector a maximizes >= b everywhere and strictly > somewhere."""
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def non_dominated_sort(items: list[dict[str, Any]], obj_keys: list[str]) -> list[dict[str, Any]]:
    """Compute Pareto rank (rank 0 = Pareto front) for candidate list."""
    vecs = [[float(item["objectives"][k]) for k in obj_keys] for item in items]
    n = len(items)
    for i in range(n):
        dom_count = 0
        for j in range(n):
            if i != j and _dominates(vecs[j], vecs[i]):
                dom_count += 1
        items[i]["pareto_rank"] = dom_count
        items[i]["on_pareto_front"] = dom_count == 0
    return items


def run_pareto_molecular_optimization(
    checkpoint: LoadedBioFusionCheckpoint,
    seed_smiles: str,
    generations: int = 3,
    population_size: int = 12,
    min_similarity: float = 0.35,
    max_sa_score: float = 6.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run constrained evolutionary Pareto optimization penalizing epistemic uncertainty."""
    rng = random.Random(seed)
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    if seed_mol is None:
        raise ValueError(f"Invalid seed SMILES: {seed_smiles}")

    seed_canon = Chem.MolToSmiles(seed_mol, isomericSmiles=True, canonical=True)
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    seed_fp = fp_gen.GetFingerprint(seed_mol)

    pool: set[str] = {seed_canon}
    frontier_seeds = [seed_canon]

    for _ in range(generations):
        new_pool: list[str] = []
        for parent in frontier_seeds[:6]:
            new_pool.extend(_mutate_via_graph_edits(parent))
            new_pool.extend(_mutate_via_selfies(parent, rng))

        valid_new: list[str] = []
        for smi in new_pool:
            if smi in pool:
                continue
            filt = evaluate_structural_filters(smi)
            if not filt["valid"] or filt["sa_score"] > max_sa_score:
                continue
            m = Chem.MolFromSmiles(filt["canonical_smiles"])
            if m is None:
                continue
            sim = float(DataStructs.TanimotoSimilarity(seed_fp, fp_gen.GetFingerprint(m)))
            if sim < min_similarity:
                continue
            pool.add(filt["canonical_smiles"])
            valid_new.append(filt["canonical_smiles"])

        frontier_seeds = valid_new[:6] if valid_new else frontier_seeds
        if len(pool) >= population_size * 2:
            break

    candidate_smiles = [s for s in pool if s != seed_canon][:population_size]
    if not candidate_smiles:
        candidate_smiles = [seed_canon]

    preds = predict_with_biofusion(checkpoint, candidate_smiles, use_mc_dropout=True, mc_samples=6)
    evaluated: list[dict[str, Any]] = []

    for smi, pred in zip(candidate_smiles, preds):
        filt = evaluate_structural_filters(smi)
        m = Chem.MolFromSmiles(smi)
        sim = float(DataStructs.TanimotoSimilarity(seed_fp, fp_gen.GetFingerprint(m))) if m else 0.0
        ad = assess_applicability_domain(
            query_smiles=smi,
            train_smiles=checkpoint.train_smiles,
            epistemic_std=pred["uncertainty_raw"]["epistemic_hia_std"],
        )

        # Penalize uncertainty and OOD exploits
        unc_penalty = pred["uncertainty_raw"]["epistemic_hia_std"] + (
            0.25 if ad["status"] == "out_of_domain" else 0.0
        )
        hia_penalized = max(0.0, pred["outputs"]["hia_prob"] - 0.5 * unc_penalty)
        hob_cont_val = pred["outputs"].get("hob_continuous_pct")
        hob_signal = (hob_cont_val / 100.0) if hob_cont_val is not None else pred["outputs"]["hob_20_prob"]
        hob_penalized = max(0.0, hob_signal - 0.5 * unc_penalty)

        evaluated.append(
            {
                "smiles": smi,
                "is_computational_candidate": True,
                "requires_experimental_validation": True,
                "tanimoto_to_seed": round(sim, 4),
                "filters": filt,
                "applicability_domain": ad["status"],
                "predictions": pred["outputs"],
                "uncertainty": pred["uncertainty_raw"],
                "objectives": {
                    "hia_uncertainty_penalized": round(hia_penalized, 4),
                    "hob_uncertainty_penalized": round(hob_penalized, 4),
                    "solubility_logs": pred["outputs"]["solubility_logs"],
                    "metabolic_stability": round(1.0 - pred["outputs"]["metabolism_prob"], 4),
                    "qed": filt["qed"],
                    "synthesizability": round(1.0 - (filt["sa_score"] / 10.0), 4),
                    "similarity": round(sim, 4),
                },
            }
        )

    obj_keys = [
        "hia_uncertainty_penalized",
        "hob_uncertainty_penalized",
        "metabolic_stability",
        "qed",
        "synthesizability",
        "similarity",
    ]
    ranked = non_dominated_sort(evaluated, obj_keys)
    ranked.sort(key=lambda x: (x["pareto_rank"], -x["objectives"]["hob_uncertainty_penalized"]))
    pareto_front = [c for c in ranked if c["on_pareto_front"]]

    return {
        "seed_smiles": seed_canon,
        "pareto_front": pareto_front,
        "all_candidates": ranked,
        "disclaimer": (
            "All generated molecules are computational research candidates optimized under "
            "uncertainty penalties. Experimental synthesis and ADME/toxicity assays are required."
        ),
    }
