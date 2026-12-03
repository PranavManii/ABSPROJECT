"""Similar molecule retrieval and structural counterfactual explanations."""

from __future__ import annotations

from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

from app.ml.inference import LoadedBioFusionCheckpoint, predict_with_biofusion


# Simple medicinal chemistry SMARTS transformations for counterfactual generation
COUNTERFACTUAL_TRANSFORMS = [
    ("Replace carboxylic acid with methyl ester (reduce polarity)", "[CX3:1](=[OX1:2])[OX2H1]>>[C:1](=[O:2])OC"),
    ("Mask phenolic OH as methoxy", "[c:1][OX2H1]>>[c:1]OC"),
    ("Add fluorine to aromatic CH (block CYP oxidation)", "[cH:1]>>[c:1]F"),
    ("Hydroxylate aromatic ring (increase polarity/solubility)", "[cH:1]>>[c:1]O"),
    ("N-methylate primary/secondary amine", "[NX3;H2,H1:1]>>[N:1]C"),
]


def find_similar_molecules(
    query_smiles: str,
    reference_smiles: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    q_mol = Chem.MolFromSmiles(query_smiles)
    if q_mol is None:
        return []
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    q_fp = fp_gen.GetFingerprint(q_mol)
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for smi in reference_smiles:
        if smi in seen:
            continue
        seen.add(smi)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        sim = float(DataStructs.TanimotoSimilarity(q_fp, fp_gen.GetFingerprint(m)))
        scored.append((sim, smi))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"smiles": smi, "tanimoto_similarity": round(sim, 4)}
        for sim, smi in scored[:top_k]
    ]


def generate_counterfactuals(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles: str,
    max_candidates: int = 4,
) -> list[dict[str, Any]]:
    """Generate and evaluate structural counterfactuals using RDKit reaction transforms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    base_pred = predict_with_biofusion(checkpoint, [smiles], use_mc_dropout=False)[0]
    base_hia = base_pred["outputs"]["hia_prob"]
    base_hob = base_pred["outputs"].get("hob_continuous_pct")
    base_hob20 = base_pred["outputs"]["hob_20_prob"]

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    base_fp = fp_gen.GetFingerprint(mol)

    cf_smiles_list: list[tuple[str, str, float]] = []
    seen = {Chem.MolToSmiles(mol, canonical=True)}

    for desc, rxn_smarts in COUNTERFACTUAL_TRANSFORMS:
        rxn = AllChem.ReactionFromSmarts(rxn_smarts)
        products = rxn.RunReactants((mol,))
        for prod_tuple in products[:2]:
            prod = prod_tuple[0]
            try:
                Chem.SanitizeMol(prod)
                psmi = Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True)
            except Exception:
                continue
            if psmi in seen:
                continue
            seen.add(psmi)
            sim = float(DataStructs.TanimotoSimilarity(base_fp, fp_gen.GetFingerprint(prod)))
            cf_smiles_list.append((psmi, desc, sim))
            if len(cf_smiles_list) >= max_candidates:
                break
        if len(cf_smiles_list) >= max_candidates:
            break

    if not cf_smiles_list:
        return []

    preds = predict_with_biofusion(
        checkpoint, [c[0] for c in cf_smiles_list], use_mc_dropout=False
    )
    out: list[dict[str, Any]] = []
    for (psmi, desc, sim), pred in zip(cf_smiles_list, preds):
        cand_hob = pred["outputs"].get("hob_continuous_pct")
        delta_hob = (
            round(cand_hob - base_hob, 2)
            if cand_hob is not None and base_hob is not None
            else None
        )
        out.append(
            {
                "smiles": psmi,
                "transformation": desc,
                "tanimoto_similarity": round(sim, 4),
                "hia_prob": pred["outputs"]["hia_prob"],
                "delta_hia_prob": round(pred["outputs"]["hia_prob"] - base_hia, 4),
                "hob_20_prob": pred["outputs"]["hob_20_prob"],
                "delta_hob_20_prob": round(pred["outputs"]["hob_20_prob"] - base_hob20, 4),
                "hob_continuous_pct": cand_hob,
                "delta_hob_pct": delta_hob,
                "note": "Model-predicted counterfactual requiring experimental confirmation.",
            }
        )
    return out
