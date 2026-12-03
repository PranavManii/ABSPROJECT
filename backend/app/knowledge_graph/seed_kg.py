"""Literature-grounded ADME & Pharmacokinetic seed knowledge graph."""

from __future__ import annotations

from typing import Any


SEED_NODES: list[dict[str, Any]] = [
    {"id": "prop:HIA", "label": "Human Intestinal Absorption (HIA)", "node_type": "PKProperty", "kind": "EVIDENCE"},
    {"id": "prop:HOB", "label": "Human Oral Bioavailability (HOB)", "node_type": "PKProperty", "kind": "EVIDENCE"},
    {"id": "prop:Solubility", "label": "Aqueous Solubility (LogS)", "node_type": "PKProperty", "kind": "EVIDENCE"},
    {"id": "prop:Permeability", "label": "Intestinal Permeability (Caco-2)", "node_type": "PKProperty", "kind": "EVIDENCE"},
    {"id": "transporter:ABCB1", "label": "P-glycoprotein (MDR1 / ABCB1)", "node_type": "Transporter", "kind": "EVIDENCE"},
    {"id": "transporter:BCRP", "label": "Breast Cancer Resistance Protein (ABCG2)", "node_type": "Transporter", "kind": "EVIDENCE"},
    {"id": "transporter:PEPT1", "label": "Peptide Transporter 1 (SLC15A1)", "node_type": "Transporter", "kind": "EVIDENCE"},
    {"id": "enzyme:CYP3A4", "label": "Cytochrome P450 3A4", "node_type": "Enzyme", "kind": "EVIDENCE"},
    {"id": "enzyme:CYP2C9", "label": "Cytochrome P450 2C9", "node_type": "Enzyme", "kind": "EVIDENCE"},
    {"id": "enzyme:CYP2D6", "label": "Cytochrome P450 2D6", "node_type": "Enzyme", "kind": "EVIDENCE"},
    {"id": "pathway:GutFirstPass", "label": "Intestinal Wall First-Pass Metabolism (Fg)", "node_type": "Pathway", "kind": "EVIDENCE"},
    {"id": "pathway:HepaticFirstPass", "label": "Hepatic First-Pass Extraction (Fh)", "node_type": "Pathway", "kind": "EVIDENCE"},
    {"id": "substruct:CarboxylicAcid", "label": "Carboxylic Acid ([CX3](=O)[OX2H1])", "node_type": "Substructure", "smarts": "[CX3](=O)[OX2H1]", "kind": "EVIDENCE"},
    {"id": "substruct:TertiaryAmine", "label": "Aliphatic Tertiary Amine ([NX3;H0;!$(NC=O)])", "node_type": "Substructure", "smarts": "[NX3;H0;!$(NC=O);!$([n])]", "kind": "EVIDENCE"},
    {"id": "substruct:PrimaryAmine", "label": "Primary Amine ([NX3;H2;!$(NC=O)])", "node_type": "Substructure", "smarts": "[NX3;H2;!$(NC=O)]", "kind": "EVIDENCE"},
    {"id": "substruct:Sulfonamide", "label": "Sulfonamide ([SX4](=O)(=O)[NX3])", "node_type": "Substructure", "smarts": "[SX4](=O)(=O)[NX3]", "kind": "EVIDENCE"},
    {"id": "substruct:AromaticHalogen", "label": "Aryl Halide ([c][F,Cl,Br])", "node_type": "Substructure", "smarts": "[c][F,Cl,Br]", "kind": "EVIDENCE"},
    {"id": "substruct:Phenol", "label": "Phenolic Hydroxyl ([c][OX2H1])", "node_type": "Substructure", "smarts": "[c][OX2H1]", "kind": "EVIDENCE"},
    {"id": "pub:Pore2026", "label": "Pore & Roy (2026) OralAbsPredict, Eur J Med Chem", "node_type": "Publication", "doi": "10.1016/j.ejmech.2026.119043", "kind": "EVIDENCE"},
    {"id": "pub:Hou2007", "label": "Hou et al. (2007) ADME Evaluation in Drug Discovery: HIA", "node_type": "Publication", "doi": "10.1021/ci600343x", "kind": "EVIDENCE"},
    {"id": "pub:Lipinski2001", "label": "Lipinski et al. (2001) Adv Drug Deliv Rev", "node_type": "Publication", "doi": "10.1016/S0169-409X(00)00129-0", "kind": "EVIDENCE"},
    {"id": "pub:Thelen2009", "label": "Thelen & Dressman (2009) Cytochrome P450-mediated gut metabolism", "node_type": "Publication", "doi": "10.1211/jpp/61.05.0002", "kind": "EVIDENCE"},
]

SEED_EDGES: list[dict[str, Any]] = [
    {"source": "transporter:ABCB1", "target": "prop:HIA", "relation": "LIMITS_ABSORPTION_BY_EFFLUX", "kind": "EVIDENCE", "confidence": 0.92, "provenance": "DOI:10.1021/ci600343x"},
    {"source": "transporter:ABCB1", "target": "prop:Permeability", "relation": "REDUCES_APICAL_TO_BASOLATERAL", "kind": "EVIDENCE", "confidence": 0.90, "provenance": "TDC:Pgp_Broccatelli"},
    {"source": "transporter:PEPT1", "target": "prop:HIA", "relation": "ENHANCES_ACTIVE_UPTAKE", "kind": "EVIDENCE", "confidence": 0.88, "provenance": "Literature:SLC15A1"},
    {"source": "enzyme:CYP3A4", "target": "pathway:GutFirstPass", "relation": "DRIVES_INTESTINAL_EXTRACTION", "kind": "EVIDENCE", "confidence": 0.95, "provenance": "DOI:10.1211/jpp/61.05.0002"},
    {"source": "enzyme:CYP3A4", "target": "pathway:HepaticFirstPass", "relation": "DRIVES_HEPATIC_CLEARANCE", "kind": "EVIDENCE", "confidence": 0.95, "provenance": "DOI:10.1211/jpp/61.05.0002"},
    {"source": "pathway:GutFirstPass", "target": "prop:HOB", "relation": "REDUCES_FG_FACTOR", "kind": "EVIDENCE", "confidence": 0.96, "provenance": "MechanisticPK:F=Fa*Fg*Fh"},
    {"source": "pathway:HepaticFirstPass", "target": "prop:HOB", "relation": "REDUCES_FH_FACTOR", "kind": "EVIDENCE", "confidence": 0.96, "provenance": "MechanisticPK:F=Fa*Fg*Fh"},
    {"source": "prop:Solubility", "target": "prop:HIA", "relation": "ENABLES_DISSOLUTION_FOR_FA", "kind": "EVIDENCE", "confidence": 0.91, "provenance": "BCS Classification"},
    {"source": "prop:Permeability", "target": "prop:HIA", "relation": "DRIVES_TRANSCELLULAR_FA", "kind": "EVIDENCE", "confidence": 0.93, "provenance": "BCS Classification"},
    {"source": "prop:HIA", "target": "prop:HOB", "relation": "PREREQUISITE_FA_FOR_HOB", "kind": "EVIDENCE", "confidence": 0.97, "provenance": "DOI:10.1016/j.ejmech.2026.119043"},
    {"source": "substruct:CarboxylicAcid", "target": "prop:Solubility", "relation": "INCREASES_AQUEOUS_SOLUBILITY", "kind": "EVIDENCE", "confidence": 0.86, "provenance": "MedicinalChemistry:IonizableAcid"},
    {"source": "substruct:CarboxylicAcid", "target": "prop:Permeability", "relation": "MAY_REDUCE_PASSIVE_PERMEABILITY_AT_PH74", "kind": "EVIDENCE", "confidence": 0.80, "provenance": "DOI:10.1016/S0169-409X(00)00129-0"},
    {"source": "substruct:TertiaryAmine", "target": "transporter:ABCB1", "relation": "FREQUENT_PGP_INTERACTION_MOTIF", "kind": "EVIDENCE", "confidence": 0.78, "provenance": "TDC:Pgp_Broccatelli"},
    {"source": "substruct:Phenol", "target": "pathway:GutFirstPass", "relation": "SUSCEPTIBLE_TO_PHASE2_CONJUGATION", "kind": "EVIDENCE", "confidence": 0.87, "provenance": "UGT/SULT Metabolism"},
    {"source": "substruct:AromaticHalogen", "target": "enzyme:CYP3A4", "relation": "OFTEN_REDUCES_OXIDATIVE_METABOLISM", "kind": "EVIDENCE", "confidence": 0.76, "provenance": "MedicinalChemistry:MetabolicBlocking"},
    {"source": "substruct:Sulfonamide", "target": "prop:Permeability", "relation": "INCREASES_TPSA_MODULATES_HIA", "kind": "EVIDENCE", "confidence": 0.79, "provenance": "DOI:10.1016/S0169-409X(00)00129-0"},
]
