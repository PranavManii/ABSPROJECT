"""Atom-level, bond-level, BRICS substructure attributions, and RDKit 2D SVG visualization."""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS
from rdkit.Chem.Draw import rdMolDraw2D


def build_atom_bond_substructure_explanations(
    smiles: str,
    atom_scores: list[float],
    bond_scores: list[float],
) -> dict[str, Any]:
    """Normalize atom/bond attributions, aggregate by BRICS substructures, and render SVG."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "atom_attributions": [],
            "bond_attributions": [],
            "substructure_attributions": [],
            "highlighted_svg": "",
        }

    n_atoms = mol.GetNumAtoms()
    scores = np.asarray(atom_scores[:n_atoms], dtype=float) if atom_scores else np.zeros(n_atoms)
    max_abs = max(float(np.max(np.abs(scores))) if len(scores) else 1.0, 1e-6)
    norm_atoms = scores / max_abs

    atom_attributions = [
        {
            "atom_idx": int(idx),
            "symbol": mol.GetAtomWithIdx(idx).GetSymbol(),
            "raw_attribution": round(float(scores[idx]), 5),
            "normalized_importance": round(float(norm_atoms[idx]), 4),
        }
        for idx in range(n_atoms)
    ]

    b_scores = np.asarray(bond_scores[: mol.GetNumBonds()], dtype=float) if bond_scores else np.zeros(mol.GetNumBonds())
    b_max = max(float(np.max(b_scores)) if len(b_scores) else 1.0, 1e-6)
    norm_bonds = b_scores / b_max
    bond_attributions = [
        {
            "bond_idx": int(b_idx),
            "begin_atom_idx": int(mol.GetBondWithIdx(b_idx).GetBeginAtomIdx()),
            "end_atom_idx": int(mol.GetBondWithIdx(b_idx).GetEndAtomIdx()),
            "importance": round(float(norm_bonds[b_idx]), 4),
        }
        for b_idx in range(mol.GetNumBonds())
    ]

    # Substructure / BRICS fragment importance
    substructure_attributions: list[dict[str, Any]] = []
    try:
        frag_mol = BRICS.BreakBRICSBonds(mol)
        frags = Chem.GetMolFrags(frag_mol, asMols=False)
        for frag_atoms in frags:
            valid_atoms = [a for a in frag_atoms if a < n_atoms]
            if not valid_atoms:
                continue
            mean_imp = float(np.mean([norm_atoms[a] for a in valid_atoms]))
            sub_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=valid_atoms, canonical=True)
            substructure_attributions.append(
                {
                    "substructure_smiles": sub_smi,
                    "atom_indices": valid_atoms,
                    "mean_importance": round(mean_imp, 4),
                }
            )
    except Exception:
        pass
    substructure_attributions.sort(key=lambda x: abs(x["mean_importance"]), reverse=True)

    # Generate RDKit highlighted 2D SVG
    drawer = rdMolDraw2D.MolDraw2DSVG(420, 300)
    atom_colors: dict[int, tuple[float, float, float]] = {}
    highlight_atoms: list[int] = []
    for idx, val in enumerate(norm_atoms):
        if abs(val) >= 0.15:
            highlight_atoms.append(idx)
            intensity = min(abs(float(val)), 1.0)
            if val >= 0:
                # Positive contribution: teal/emerald tint
                atom_colors[idx] = (0.2, 0.78 - 0.25 * intensity, 0.55)
            else:
                # Negative contribution: coral/amber tint
                atom_colors[idx] = (0.92, 0.35 * (1.0 - intensity) + 0.25, 0.28)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=atom_colors,
    )
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    return {
        "atom_attributions": atom_attributions,
        "bond_attributions": bond_attributions,
        "substructure_attributions": substructure_attributions[:10],
        "highlighted_svg": svg,
    }
