"""Biomedical Knowledge Graph service with Neo4j driver and NetworkX fallback + leakage guard."""

from __future__ import annotations

from typing import Any

import networkx as nx
from rdkit import Chem

from app.core.config import get_settings
from app.knowledge_graph.seed_kg import SEED_EDGES, SEED_NODES
from app.molecular.standardization import standardize_smiles


class BiomedicalKnowledgeGraphService:
    """Queries evidence-grounded biological mechanisms, strictly separating EVIDENCE from HYPOTHESIS."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.neo4j_driver = None
        self._load_seed_graph()
        self._try_connect_neo4j()

    def _load_seed_graph(self) -> None:
        for node in SEED_NODES:
            self.graph.add_node(node["id"], **node)
        for edge in SEED_EDGES:
            self.graph.add_edge(
                edge["source"],
                edge["target"],
                relation=edge["relation"],
                kind=edge["kind"],
                confidence=edge["confidence"],
                provenance=edge["provenance"],
            )

    def _try_connect_neo4j(self) -> None:
        settings = get_settings()
        if not settings.neo4j_enabled:
            return
        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
            driver.verify_connectivity()
            self.neo4j_driver = driver
        except Exception:
            self.neo4j_driver = None

    def register_molecule_evidence(
        self,
        smiles: str,
        inchikey: str,
        label_name: str,
        value: Any,
        provenance: str,
        confidence: float = 0.95,
        kind: str = "EVIDENCE",
    ) -> str:
        """Register a molecule-to-property node/edge with provenance and EVIDENCE/HYPOTHESIS tag."""
        node_id = f"mol:{inchikey}"
        if node_id not in self.graph:
            self.graph.add_node(
                node_id,
                id=node_id,
                label=smiles,
                inchikey=inchikey,
                node_type="Molecule",
                kind=kind,
            )
        target_id = f"prop:{label_name}"
        if target_id not in self.graph:
            self.graph.add_node(
                target_id, id=target_id, label=label_name, node_type="PKProperty", kind=kind
            )
        self.graph.add_edge(
            node_id,
            target_id,
            relation="MEASURED_VALUE" if kind == "EVIDENCE" else "MODEL_HYPOTHESIS",
            value=value,
            kind=kind,
            confidence=confidence,
            provenance=provenance,
        )
        return node_id

    def query_molecule_mechanisms(
        self,
        smiles: str,
        exclude_inchikeys: set[str] | None = None,
        include_hypotheses: bool = False,
    ) -> dict[str, Any]:
        """Retrieve substructure-linked biological pathways & literature evidence without test leakage."""
        std = standardize_smiles(smiles)
        mol = std.mol
        assert mol is not None

        excluded = exclude_inchikeys or set()
        matched_substructures: list[dict[str, Any]] = []
        evidence_paths: list[dict[str, Any]] = []
        hypothesis_paths: list[dict[str, Any]] = []

        # Match SMARTS substructure nodes
        for nid, attrs in self.graph.nodes(data=True):
            if attrs.get("node_type") == "Substructure" and attrs.get("smarts"):
                patt = Chem.MolFromSmarts(attrs["smarts"])
                if patt is not None and mol.HasSubstructMatch(patt):
                    matched_substructures.append(
                        {"id": nid, "label": attrs["label"], "smarts": attrs["smarts"]}
                    )
                    # Traverse 2-hop downstream mechanistic paths
                    for _, target, edata in self.graph.out_edges(nid, data=True):
                        path_entry = {
                            "from": attrs["label"],
                            "relation": edata.get("relation"),
                            "to": self.graph.nodes[target].get("label", target),
                            "kind": edata.get("kind", "EVIDENCE"),
                            "confidence": edata.get("confidence", 0.5),
                            "provenance": edata.get("provenance", "unknown"),
                        }
                        if path_entry["kind"] == "EVIDENCE":
                            evidence_paths.append(path_entry)
                        elif include_hypotheses:
                            hypothesis_paths.append(path_entry)

                        for _, target2, edata2 in self.graph.out_edges(target, data=True):
                            hop2 = {
                                "from": self.graph.nodes[target].get("label", target),
                                "relation": edata2.get("relation"),
                                "to": self.graph.nodes[target2].get("label", target2),
                                "kind": edata2.get("kind", "EVIDENCE"),
                                "confidence": edata2.get("confidence", 0.5),
                                "provenance": edata2.get("provenance", "unknown"),
                            }
                            if hop2["kind"] == "EVIDENCE":
                                evidence_paths.append(hop2)
                            elif include_hypotheses:
                                hypothesis_paths.append(hop2)

        # Retrieve direct molecule evidence ONLY if not excluded by held-out leakage guard
        molecule_records: list[dict[str, Any]] = []
        mol_node_id = f"mol:{std.inchikey}"
        if std.inchikey not in excluded and mol_node_id in self.graph:
            for _, target, edata in self.graph.out_edges(mol_node_id, data=True):
                rec = {
                    "property": self.graph.nodes[target].get("label", target),
                    "value": edata.get("value"),
                    "kind": edata.get("kind"),
                    "confidence": edata.get("confidence"),
                    "provenance": edata.get("provenance"),
                }
                if rec["kind"] == "EVIDENCE" or include_hypotheses:
                    molecule_records.append(rec)

        return {
            "backend": "neo4j" if self.neo4j_driver is not None else "embedded_networkx",
            "inchikey": std.inchikey,
            "leakage_guard_active": len(excluded) > 0,
            "matched_substructures": matched_substructures,
            "evidence_paths": evidence_paths,
            "hypothesis_paths": hypothesis_paths,
            "direct_molecule_records": molecule_records,
        }

    def get_graph_snapshot(self, limit_nodes: int = 60) -> dict[str, Any]:
        nodes = [
            {"id": nid, **attrs}
            for idx, (nid, attrs) in enumerate(self.graph.nodes(data=True))
            if idx < limit_nodes
        ]
        node_ids = {n["id"] for n in nodes}
        edges = [
            {"source": u, "target": v, **edata}
            for u, v, edata in self.graph.edges(data=True)
            if u in node_ids and v in node_ids
        ]
        return {
            "backend": "neo4j" if self.neo4j_driver is not None else "embedded_networkx",
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "nodes": nodes,
            "edges": edges,
        }
