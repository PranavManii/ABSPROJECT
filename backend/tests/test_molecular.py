"""Unit tests for Section 3: Molecular Input, Standardization, Descriptors, Conformers, and Graph Builder."""

from __future__ import annotations

import pytest

from app.core.exceptions import MolecularValidationError
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import (
    compute_fingerprints,
    compute_mordred_descriptors,
    compute_rdkit_descriptors,
    extract_tabular_feature_vector,
)
from app.molecular.graph_builder import ATOM_FEATURE_DIM, EDGE_FEATURE_DIM, PE_DIM, mol_to_pyg_data
from app.molecular.parsers import parse_csv_bytes, parse_molblock_input, parse_sdf_bytes
from app.molecular.standardization import standardize_smiles
from rdkit import Chem


def test_preview_preserves_explanation_indices_and_handles_failed_embedding(client, monkeypatch):
    from app.api.v1 import molecules

    path = "/api/v1/molecules/preview"
    payload = {"smiles": "O=C(O)c1ccccc1OC(C)=O", "num_conformers": 1}
    assert client.post(path, json=payload).status_code in (401, 403)
    auth = client.post("/api/v1/auth/register", json={
        "email": "preview@example.org", "full_name": "Preview User", "password": "PreviewPassword123!",
    }).json()
    headers = {"Authorization": f"Bearer {auth['access_token']}"}
    preview = client.post(path, headers=headers, json=payload).json()
    canonical = Chem.MolFromSmiles(preview["standardized_smiles"])
    sdf = Chem.MolFromMolBlock(preview["conformers"][0]["sdf_block"], removeHs=False)
    assert sdf.GetConformer().Is3D()
    for atom in canonical.GetAtoms():
        idx = atom.GetIdx()
        other = sdf.GetAtomWithIdx(idx)
        assert other.GetSymbol() == atom.GetSymbol()
        assert {a.GetIdx() for a in atom.GetNeighbors()} == {
            a.GetIdx() for a in other.GetNeighbors() if a.GetSymbol() != "H"
        }

    def fail(*args):
        raise ValueError("embedding failed")

    monkeypatch.setattr(molecules, "generate_conformers", fail)
    failed = client.post(path, headers=headers, json=payload)
    assert failed.status_code == 200
    assert failed.json()["conformers"] == []
    assert failed.json()["molecular_formula"] == "C9H8O4"


def test_standardization_preserves_stereo_and_logs_salt_removal():
    # Sodium salt of chiral ibuprofen-like carboxylate
    res = standardize_smiles("CC(C)Cc1ccc([C@@H](C)C(=O)[O-])cc1.[Na+]", remove_salts=True, neutralize_charges=False)
    assert res.has_salts_removed is True
    assert res.stereocenters_count == 1
    assert "@" in res.standardized_smiles
    assert any(t["step"] == "salt_removal" for t in res.transformations)
    assert len(res.inchikey) == 27


def test_invalid_smiles_raises():
    with pytest.raises(MolecularValidationError):
        standardize_smiles("NOT_A_VALID_SMILES_XYZ")


def test_descriptors_fingerprints_and_mordred():
    std = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O")  # Aspirin
    assert std.mol is not None
    rd = compute_rdkit_descriptors(std.mol)
    assert 179.0 < rd["MolWt"] < 181.5
    assert rd["NumHAcceptors"] >= 3

    fps = compute_fingerprints(std.mol)
    assert len(fps["ecfp4_on_bits"]) > 0
    assert len(fps["fcfp2_counts"]) > 0
    assert len(fps["fcfp4_counts"]) > 0

    mordred_vals = compute_mordred_descriptors(std.mol, max_descriptors=25)
    assert len(mordred_vals) > 0

    vec, names = extract_tabular_feature_vector(std.mol, include_mordred=False)
    assert len(vec) == len(names)


def test_etkdg_conformers_and_pyg_graph():
    std = standardize_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")  # Caffeine
    assert std.mol is not None
    confs = generate_conformers(std.mol, num_conformers=2, optimize=True)
    assert len(confs) >= 1
    assert len(confs[0]["coords"]) == std.mol.GetNumAtoms()
    assert "ETKDGv3" in confs[0]["provenance"]

    data = mol_to_pyg_data(std.mol, pos=confs[0]["coords"])
    assert data.x.shape == (std.mol.GetNumAtoms(), ATOM_FEATURE_DIM)
    assert data.pe.shape == (std.mol.GetNumAtoms(), PE_DIM)
    assert data.edge_attr.shape[1] == EDGE_FEATURE_DIM


def test_parsers_mol_sdf_csv():
    mol = Chem.MolFromSmiles("CCO")
    molblock = Chem.MolToMolBlock(mol)
    parsed_mol = parse_molblock_input(molblock, name="Ethanol")
    assert parsed_mol.standardization.standardized_smiles == "CCO"

    sdf_bytes = (molblock + "$$$$\n").encode("utf-8")
    recs, errs = parse_sdf_bytes(sdf_bytes)
    assert len(recs) == 1
    assert len(errs) == 0

    csv_bytes = b"name,smiles\nAspirin,CC(=O)Oc1ccccc1C(=O)O\nBad,INVALID\n"
    csv_recs, csv_errs = parse_csv_bytes(csv_bytes)
    assert len(csv_recs) == 1
    assert len(csv_errs) == 1
