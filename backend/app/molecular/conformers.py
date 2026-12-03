"""Multiple 3D conformer generation using RDKit ETKDGv3 and force-field refinement."""

from __future__ import annotations

from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign


CONFORMER_PROVENANCE_NOTE = (
    "Generated via RDKit ETKDGv3 + MMFF94/UFF force-field minimization in vacuum. "
    "These computational conformers capture accessible 3D geometries and conformational "
    "flexibility, and must NOT be assumed to represent the experimentally bound bioactive conformation."
)


def generate_conformers(
    mol: Chem.Mol,
    num_conformers: int = 3,
    optimize: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate an ensemble of 3D conformers with coordinates, energies, and SDF/PDB blocks."""
    if mol is None:
        return []

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.pruneRmsThresh = 0.35
    params.maxIterations = 20
    if mol.GetNumHeavyAtoms() > 75:
        params.useRandomCoords = True

    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_conformers), params=params))
    if not conf_ids and not params.useRandomCoords:
        # Fallback with bounded random coordinates for strained/macrocyclic/bridged molecules
        params.useRandomCoords = True
        params.maxIterations = 20
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_conformers), params=params))

    if not conf_ids:
        return []

    energies: dict[int, float] = {}
    if optimize:
        has_mmff = AllChem.MMFFHasAllMoleculeParams(mol_h)
        if has_mmff:
            results = AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=200)
            for cid, (converged, energy) in zip(conf_ids, results):
                energies[cid] = float(energy)
        else:
            results = AllChem.UFFOptimizeMoleculeConfs(mol_h, maxIters=200)
            for cid, (converged, energy) in zip(conf_ids, results):
                energies[cid] = float(energy)
    else:
        for cid in conf_ids:
            energies[cid] = 0.0

    # Align conformers to lowest-energy conformer
    sorted_cids = sorted(conf_ids, key=lambda c: energies.get(c, 0.0))
    ref_cid = sorted_cids[0]
    rmsds: dict[int, float] = {ref_cid: 0.0}
    for cid in sorted_cids[1:]:
        try:
            rmsds[cid] = float(rdMolAlign.GetBestRMS(mol_h, mol_h, prbId=cid, refId=ref_cid))
        except Exception:
            rmsds[cid] = 0.0

    # Extract heavy-atom and all-atom representations
    mol_no_h = Chem.RemoveHs(mol_h)
    atomic_numbers = [int(a.GetAtomicNum()) for a in mol_no_h.GetAtoms()]
    atom_symbols = [a.GetSymbol() for a in mol_no_h.GetAtoms()]

    conformers: list[dict[str, Any]] = []
    min_energy = energies.get(ref_cid, 0.0)
    for rank, cid in enumerate(sorted_cids):
        conf_no_h = mol_no_h.GetConformer(cid)
        coords_heavy = [
            [
                round(float(conf_no_h.GetAtomPosition(i).x), 4),
                round(float(conf_no_h.GetAtomPosition(i).y), 4),
                round(float(conf_no_h.GetAtomPosition(i).z), 4),
            ]
            for i in range(mol_no_h.GetNumAtoms())
        ]
        try:
            sdf_block = Chem.MolToMolBlock(mol_h, confId=cid)
        except Exception:
            sdf_block = ""

        conformers.append(
            {
                "conformer_id": int(cid),
                "rank": rank,
                "energy_kcal_mol": round(float(energies.get(cid, 0.0)), 4),
                "relative_energy_kcal_mol": round(float(energies.get(cid, 0.0) - min_energy), 4),
                "rmsd_to_lowest": round(float(rmsds.get(cid, 0.0)), 4),
                "atomic_numbers": atomic_numbers,
                "atom_symbols": atom_symbols,
                "coords": coords_heavy,
                "sdf_block": sdf_block,
                "provenance": CONFORMER_PROVENANCE_NOTE,
            }
        )

    return conformers
