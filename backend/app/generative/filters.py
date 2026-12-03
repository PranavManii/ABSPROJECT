"""RDKit medicinal-chemistry filters (PAINS, Brenk, valence, Lipinski, SA score, QED)."""

from __future__ import annotations

from typing import Any

from rdkit import Chem
from rdkit.Chem import FilterCatalog, QED, Descriptors, rdMolDescriptors

from app.molecular.descriptors import compute_sa_score


def _build_filter_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)


_FILTER_CATALOG = _build_filter_catalog()


def evaluate_structural_filters(smiles: str) -> dict[str, Any]:
    """Validate molecule via RDKit and compute PAINS/Brenk alerts, Lipinski, QED, and SA score."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False, "reason": "RDKit failed to parse SMILES"}
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        return {"valid": False, "reason": f"Sanitization error: {exc}"}

    alerts = [entry.GetDescription() for entry in _FILTER_CATALOG.GetMatches(mol)]
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))

    lipinski_violations = sum(
        [mw > 500.0, logp > 5.0, hbd > 5, hba > 10]
    )
    veber_pass = (rot_bonds <= 10) and (tpsa <= 140.0)
    qed_val = float(QED.qed(mol))
    sa_val = compute_sa_score(mol)

    return {
        "valid": True,
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
        "pains_brenk_alerts": alerts,
        "has_structural_alerts": len(alerts) > 0,
        "lipinski_violations": lipinski_violations,
        "veber_pass": veber_pass,
        "qed": round(qed_val, 4),
        "sa_score": round(sa_val, 4),
    }
