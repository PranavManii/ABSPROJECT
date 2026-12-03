"""RDKit molecular validation, standardization, stereochemistry preservation, and audit logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from app.core.exceptions import MolecularValidationError


@dataclass
class StandardizationResult:
    """Result of molecular standardization preserving original structure and audit trail."""

    original_input: str
    input_format: str
    original_smiles: str
    canonical_smiles: str
    standardized_smiles: str
    inchi: str | None
    inchikey: str
    murcko_scaffold: str
    molecular_formula: str
    formal_charge: int
    stereocenters_count: int
    has_salts_removed: bool
    transformations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    mol: Chem.Mol | None = None


def _count_stereocenters(mol: Chem.Mol) -> int:
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    return len(chiral_centers)


def standardize_molecule(
    mol: Chem.Mol,
    original_input: str,
    input_format: str = "smiles",
    remove_salts: bool = True,
    neutralize_charges: bool = False,
) -> StandardizationResult:
    """Validate, sanitize, and standardize an RDKit Mol while recording all transformations.

    Note: By default, `neutralize_charges=False` so chemically meaningful formal charges
    (e.g., quaternary ammoniums, zwitterions) are NOT silently discarded. Salt removal
    uses LargestFragmentChooser and logs removed counterions explicitly.
    """
    if mol is None:
        raise MolecularValidationError("Could not parse molecular structure.")

    transformations: list[dict[str, Any]] = []
    warnings: list[str] = []

    # Work on a copy so caller's mol is never mutated unexpectedly
    work_mol = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(work_mol)
    except Exception as exc:
        raise MolecularValidationError(f"RDKit sanitization failed: {exc}") from exc

    original_smiles = Chem.MolToSmiles(work_mol, isomericSmiles=True, canonical=True)
    orig_charge = Chem.GetFormalCharge(work_mol)
    orig_stereo = _count_stereocenters(work_mol)

    # Check unassigned stereocenters
    unassigned = [
        idx
        for idx, tag in Chem.FindMolChiralCenters(work_mol, includeUnassigned=True)
        if tag == "?"
    ]
    if unassigned:
        warnings.append(
            f"Molecule has {len(unassigned)} unassigned stereocenter(s) at atom indices {unassigned}."
        )

    # Salt / fragment detection and optional removal
    frags = Chem.GetMolFrags(work_mol, asMols=True, sanitizeFrags=True)
    has_salts_removed = False
    if len(frags) > 1 and remove_salts:
        chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        parent_mol = chooser.choose(work_mol)
        parent_smiles = Chem.MolToSmiles(parent_mol, isomericSmiles=True, canonical=True)
        removed_frags = [
            Chem.MolToSmiles(f, isomericSmiles=True, canonical=True)
            for f in frags
            if Chem.MolToSmiles(f, isomericSmiles=True, canonical=True) != parent_smiles
        ]
        transformations.append(
            {
                "step": "salt_removal",
                "before_smiles": original_smiles,
                "after_smiles": parent_smiles,
                "removed_fragments": removed_frags,
            }
        )
        work_mol = parent_mol
        has_salts_removed = True
        if Chem.GetFormalCharge(work_mol) != orig_charge:
            warnings.append(
                f"Formal charge changed from {orig_charge} to {Chem.GetFormalCharge(work_mol)} after counterion removal; original preserved."
            )

    # Normalization (functional group standardization preserving stereochemistry)
    normalizer = rdMolStandardize.Normalizer()
    norm_mol = normalizer.normalize(work_mol)
    norm_smiles = Chem.MolToSmiles(norm_mol, isomericSmiles=True, canonical=True)
    pre_norm_smiles = Chem.MolToSmiles(work_mol, isomericSmiles=True, canonical=True)
    if norm_smiles != pre_norm_smiles:
        transformations.append(
            {
                "step": "functional_group_normalization",
                "before_smiles": pre_norm_smiles,
                "after_smiles": norm_smiles,
            }
        )
    work_mol = norm_mol

    # Reionization (standardize protonation tautomer states without stripping true permanent charges)
    reionizer = rdMolStandardize.Reionizer()
    reion_mol = reionizer.reionize(work_mol)
    reion_smiles = Chem.MolToSmiles(reion_mol, isomericSmiles=True, canonical=True)
    if reion_smiles != norm_smiles:
        transformations.append(
            {
                "step": "reionization",
                "before_smiles": norm_smiles,
                "after_smiles": reion_smiles,
            }
        )
    work_mol = reion_mol

    if neutralize_charges:
        uncharger = rdMolStandardize.Uncharger()
        uncharged_mol = uncharger.uncharge(work_mol)
        uncharged_smiles = Chem.MolToSmiles(uncharged_mol, isomericSmiles=True, canonical=True)
        if uncharged_smiles != reion_smiles:
            transformations.append(
                {
                    "step": "explicit_uncharging",
                    "before_smiles": reion_smiles,
                    "after_smiles": uncharged_smiles,
                }
            )
            warnings.append(
                "Formal charges were explicitly neutralized per request; permanent charge state modified."
            )
        work_mol = uncharged_mol

    standardized_smiles = Chem.MolToSmiles(work_mol, isomericSmiles=True, canonical=True)
    new_stereo = _count_stereocenters(work_mol)
    if new_stereo != orig_stereo and not has_salts_removed:
        warnings.append(
            f"Stereocenter count changed ({orig_stereo} -> {new_stereo}) during standardization."
        )

    try:
        inchi = Chem.MolToInchi(work_mol)
    except Exception:
        inchi = None
    inchikey = Chem.MolToInchiKey(work_mol)

    try:
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(work_mol)
        murcko_scaffold = Chem.MolToSmiles(scaffold_mol, isomericSmiles=False, canonical=True)
    except Exception:
        murcko_scaffold = ""

    return StandardizationResult(
        original_input=original_input,
        input_format=input_format,
        original_smiles=original_smiles,
        canonical_smiles=original_smiles,
        standardized_smiles=standardized_smiles,
        inchi=inchi,
        inchikey=inchikey,
        murcko_scaffold=murcko_scaffold,
        molecular_formula=rdMolDescriptors.CalcMolFormula(work_mol),
        formal_charge=Chem.GetFormalCharge(work_mol),
        stereocenters_count=new_stereo,
        has_salts_removed=has_salts_removed,
        transformations=transformations,
        warnings=warnings,
        mol=work_mol,
    )


def standardize_smiles(
    smiles: str,
    remove_salts: bool = True,
    neutralize_charges: bool = False,
) -> StandardizationResult:
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        raise MolecularValidationError("SMILES string must be non-empty.")
    clean = smiles.strip()
    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        raise MolecularValidationError(f"Invalid SMILES string: {clean}")
    return standardize_molecule(
        mol=mol,
        original_input=smiles,
        input_format="smiles",
        remove_salts=remove_salts,
        neutralize_charges=neutralize_charges,
    )
