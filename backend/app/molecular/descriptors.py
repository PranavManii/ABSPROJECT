"""Molecular physicochemical descriptors (RDKit + Mordred) and fingerprints (ECFP/FCFP/MACCS)."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

try:
    from rdkit.Chem import RDConfig
    import sys

    sa_contrib_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if os.path.isdir(sa_contrib_dir) and sa_contrib_dir not in sys.path:
        sys.path.append(sa_contrib_dir)
    import sascorer  # type: ignore

    _HAS_SASCORER = True
except Exception:
    _HAS_SASCORER = False

try:
    from mordred import Calculator as MordredCalculator
    from mordred import descriptors as mordred_descriptors

    _MORDRED_CALC = MordredCalculator(mordred_descriptors, ignore_3D=True)
    _HAS_MORDRED = True
except Exception:
    _MORDRED_CALC = None
    _HAS_MORDRED = False


# Curated core physicochemical descriptor names used for fast tabular encoding
CORE_PHYSICOCHEMICAL_NAMES: list[str] = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "FormalCharge",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumHeteroatoms",
    "MolMR",
    "LabuteASA",
    "BertzCT",
    "HallKierAlpha",
    "Kappa1",
    "Kappa2",
    "Chi0v",
    "Chi1v",
    "QED",
    "SAScore",
    "MaxPartialCharge",
    "MinPartialCharge",
    "ESOL_LogS_Approx",
]


def compute_sa_score(mol: Chem.Mol) -> float:
    """Compute synthetic accessibility score (1=easy, 10=hard)."""
    if _HAS_SASCORER:
        try:
            return float(sascorer.calculateScore(mol))
        except Exception:
            pass
    # Fallback complexity heuristic if RDKit Contrib SA_Score is missing
    heavy = max(mol.GetNumHeavyAtoms(), 1)
    rings = rdMolDescriptors.CalcNumRings(mol)
    stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    score = 1.5 + 0.08 * heavy + 0.35 * rings + 0.6 * stereo + 0.8 * (spiro + bridge)
    return float(min(max(score, 1.0), 10.0))


def compute_esol_approx(mol: Chem.Mol) -> float:
    """Delaney ESOL linear approximation for aqueous logS (mol/L)."""
    logp = float(Descriptors.MolLogP(mol))
    mw = float(Descriptors.MolWt(mol))
    rb = float(Descriptors.NumRotatableBonds(mol))
    aromatic_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    heavy = max(mol.GetNumHeavyAtoms(), 1)
    ap = aromatic_atoms / heavy
    return float(0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap)


def compute_rdkit_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Calculate core physicochemical RDKit descriptors cleanly without NaNs."""
    from rdkit.Chem import AllChem

    try:
        AllChem.ComputeGasteigerCharges(mol)
        charges = [
            float(a.GetDoubleProp("_GasteigerCharge"))
            for a in mol.GetAtoms()
            if a.HasProp("_GasteigerCharge")
            and math.isfinite(float(a.GetDoubleProp("_GasteigerCharge")))
        ]
    except Exception:
        charges = []

    max_q = max(charges) if charges else 0.0
    min_q = min(charges) if charges else 0.0

    raw: dict[str, float] = {
        "MolWt": float(Descriptors.MolWt(mol)),
        "MolLogP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "NumHDonors": float(rdMolDescriptors.CalcNumHBD(mol)),
        "NumHAcceptors": float(rdMolDescriptors.CalcNumHBA(mol)),
        "NumRotatableBonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "FormalCharge": float(Chem.GetFormalCharge(mol)),
        "RingCount": float(rdMolDescriptors.CalcNumRings(mol)),
        "NumAromaticRings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "NumAliphaticRings": float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        "FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "HeavyAtomCount": float(mol.GetNumHeavyAtoms()),
        "NumHeteroatoms": float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
        "MolMR": float(Descriptors.MolMR(mol)),
        "LabuteASA": float(rdMolDescriptors.CalcLabuteASA(mol)),
        "BertzCT": float(Descriptors.BertzCT(mol)),
        "HallKierAlpha": float(Descriptors.HallKierAlpha(mol)),
        "Kappa1": float(Descriptors.Kappa1(mol)),
        "Kappa2": float(Descriptors.Kappa2(mol)),
        "Chi0v": float(Descriptors.Chi0v(mol)),
        "Chi1v": float(Descriptors.Chi1v(mol)),
        "QED": float(QED.qed(mol)),
        "SAScore": compute_sa_score(mol),
        "MaxPartialCharge": float(max_q),
        "MinPartialCharge": float(min_q),
        "ESOL_LogS_Approx": compute_esol_approx(mol),
    }

    for k, v in list(raw.items()):
        if not math.isfinite(v):
            raw[k] = 0.0
    return raw


def compute_mordred_descriptors(
    mol: Chem.Mol,
    max_descriptors: int | None = None,
) -> dict[str, float]:
    """Compute Mordred 2D descriptors (via mordredcommunity), converting errors/NaNs safely."""
    if not _HAS_MORDRED or _MORDRED_CALC is None:
        return {}
    result = _MORDRED_CALC(mol)
    out: dict[str, float] = {}
    for idx, (desc_obj, val) in enumerate(result.items()):
        if max_descriptors is not None and idx >= max_descriptors:
            break
        name = str(desc_obj)
        try:
            fval = float(val)
            if math.isfinite(fval):
                out[name] = fval
        except (TypeError, ValueError):
            continue
    return out


def compute_fingerprints(
    mol: Chem.Mol,
    n_bits: int = 2048,
) -> dict[str, Any]:
    """Compute Morgan/ECFP4, FCFP2, FCFP4 (bit & count vectors for OralAbsPredict), and MACCS."""
    ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    fcfp2_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=1,
        fpSize=1024,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )
    fcfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=1024,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )

    ecfp4_fp = ecfp4_gen.GetFingerprint(mol)
    fcfp2_count = fcfp2_gen.GetCountFingerprint(mol)
    fcfp4_count = fcfp4_gen.GetCountFingerprint(mol)
    maccs_fp = MACCSkeys.GenMACCSKeys(mol)

    ecfp4_arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(ecfp4_fp, ecfp4_arr)

    fcfp2_arr = np.zeros((1024,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fcfp2_count, fcfp2_arr)

    fcfp4_arr = np.zeros((1024,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fcfp4_count, fcfp4_arr)

    maccs_arr = np.zeros((167,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs_fp, maccs_arr)

    return {
        "ecfp4_on_bits": list(ecfp4_fp.GetOnBits()),
        "ecfp4_dim": n_bits,
        "fcfp2_counts": fcfp2_count.GetNonzeroElements(),
        "fcfp2_dim": 1024,
        "fcfp4_counts": fcfp4_count.GetNonzeroElements(),
        "fcfp4_dim": 1024,
        "maccs_on_bits": list(maccs_fp.GetOnBits()),
        "vectors": {
            "ecfp4": ecfp4_arr,
            "fcfp2": fcfp2_arr,
            "fcfp4": fcfp4_arr,
            "maccs": maccs_arr,
        },
    }


def extract_tabular_feature_vector(
    mol: Chem.Mol,
    include_mordred: bool = False,
    feature_set: str = "v1",
) -> tuple[np.ndarray, list[str]]:
    """Build deterministic numeric vector combining RDKit descriptors, optional Mordred, and FPs.

    `feature_set="v1"` preserves legacy 705-dim compatibility (RDKit + ECFP4-512 + MACCS-167).
    `feature_set="v3_rich"` appends FCFP4-1024 pharmacophoric count features used in OralAbsPredict.
    """
    rd_desc = compute_rdkit_descriptors(mol)
    names = list(CORE_PHYSICOCHEMICAL_NAMES)
    values = [rd_desc[n] for n in names]

    if include_mordred:
        mordred_desc = compute_mordred_descriptors(mol, max_descriptors=200)
        for k in sorted(mordred_desc.keys()):
            names.append(f"mordred_{k}")
            values.append(mordred_desc[k])

    fps = compute_fingerprints(mol, n_bits=512)
    ecfp_vec = fps["vectors"]["ecfp4"]
    maccs_vec = fps["vectors"]["maccs"]

    fp_names = [f"ecfp_{i}" for i in range(len(ecfp_vec))] + [
        f"maccs_{i}" for i in range(len(maccs_vec))
    ]
    parts = [np.asarray(values, dtype=np.float32), ecfp_vec, maccs_vec]
    if feature_set == "v3_rich":
        fcfp4_vec = fps["vectors"]["fcfp4"]
        parts.append(fcfp4_vec)
        fp_names.extend([f"fcfp4_{i}" for i in range(len(fcfp4_vec))])
    vec = np.concatenate(parts)
    return vec, names + fp_names
