import json
from typing import List, Dict, Any, Set
import networkx as nx
from .abac_parser import AbacRule

class VizExporter:
    """Collects BGP pipeline intermediate states and exports to JSON for Web UI."""
    def __init__(self):
        self.data = {
            "step1_acg": {
                "nodes": [], # {id, group: "user" | "resource", attributes}
                "edges": [], # {from, to}
            },
            "step2_bicliques": {
                "bicliques": [], # {id: int, users: list, resources: list}
            },
            "step3_g_kappa": {
                "edges": [], # {from_biclique_id, to_biclique_id}
            },
            "step4_components": {
                "components": [], # {id, biclique_ids: list}
            },
            "step5_policies": {
                "rules": [] # {id, component_id, p_u, p_r, is_reliable}
            }
        }

    def capture_acg(self, G: nx.Graph, user_attrs: Dict[str, dict], res_attrs: Dict[str, dict]):
        """Capture Step A: Bipartite Graph"""
        nodes = []
        for n, data in G.nodes(data=True):
            bipartite = data.get("bipartite")
            if bipartite == 0:
                nodes.append({"id": n, "group": "user", "attributes": user_attrs.get(n, {})})
            else:
                nodes.append({"id": n, "group": "resource", "attributes": res_attrs.get(n, {})})
        
        edges = [{"from": str(u), "to": str(v)} for u, v in G.edges()]
        
        self.data["step1_acg"]["nodes"] = nodes
        self.data["step1_acg"]["edges"] = edges

    def capture_bicliques(self, bicliques: List[Any]):
        """Capture Step B: Maximal Bicliques"""
        b_list = []
        for i, b in enumerate(bicliques):
            b_list.append({
                "id": f"B_{i}",
                "users": list(b.users),
                "resources": list(b.resources)
            })
        self.data["step2_bicliques"]["bicliques"] = b_list

    def capture_g_kappa(self, G_kappa: nx.Graph, bicliques: List[Any]):
        """Capture Step C: Overlap Graph"""
        edges = []
        for u_idx, v_idx in G_kappa.edges():
            edges.append({
                "from": f"B_{u_idx}",
                "to": f"B_{v_idx}"
            })
        self.data["step3_g_kappa"]["edges"] = edges

    def capture_components_and_bgps(self, bgps: List[Any], reliable_bgps: List[Any] = None):
        """Capture Step D and E: Components and Policies"""
        components = []
        rules = []
        
        reliable_set = set(id(bgp) for bgp in (reliable_bgps or [])) if reliable_bgps else set()

        for i, bgp in enumerate(bgps):
            comp_id = f"C_{i}"
            b_ids = [f"B_{idx}" for idx in bgp.biclique_indices]
            components.append({
                "id": comp_id,
                "biclique_ids": b_ids
            })
            
            rules.append({
                "id": f"Rule_{i}",
                "component_id": comp_id,
                "p_u": bgp.p_u,
                "p_r": bgp.p_r,
                "is_reliable": id(bgp) in reliable_set if reliable_bgps else True,
                "users_covered": len(bgp.users),
                "res_covered": len(bgp.resources)
            })
            
        self.data["step4_components"]["components"] = components
        self.data["step5_policies"]["rules"] = rules

    def set_reliable_bgps(self, reliable_bgps: List[Any]):
        """Update reliability flag for Step E"""
        reliable_set = set(id(bgp) for bgp in reliable_bgps)
        for rule in self.data["step5_policies"]["rules"]:
            # Needs to match logic from capture. 
            pass # We'll do it cleanly by passing reliable_bgps in capture_components_and_bgps

    def export(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        print(f"Visualization data exported to {filepath}")
