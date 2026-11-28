"""
Rede de Memória Associativa e Busca Local (Hill-Climbing) dos Agentes.

Baseado em van Veen, Kudesia & Heinimann (2020) - Seção II-F e Fig. 3:
- Passo 1: Cria um grafo base com os atributos 'common' e d arestas por nó.
- Passo 2: Para cada agente, reconecta (rewire) 20% das arestas comuns.
- Passo 3: Adiciona os atributos 'individual' do agente, conectando cada um a d nós existentes.
- Busca: O agente mantém um ponteiro `current_node` na memória e inspeciona a vizinhança
  N(current_node) = {current_node} U {vizinhos conectados}. Se `edges_per_node_d` for None,
  opera em modo Distant Search (inspeciona toda a memória).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
import random

from src.environment.hidden_profile import Attribute


class AssociativeMemoryGraph:
    """Representa a rede de memória associativa individual de um agente."""

    def __init__(
        self,
        agent_id: int,
        edges_per_node_d: Optional[int],
        adjacency: Dict[str, Set[str]],
        attributes_by_id: Dict[str, Attribute],
        rng: random.Random,
    ) -> None:
        self.agent_id = agent_id
        self.edges_per_node_d = edges_per_node_d  # None significa Distant Search (acesso global)
        self.adjacency = adjacency
        self.attributes_by_id = attributes_by_id
        self.rng = rng

        node_ids = list(self.attributes_by_id.keys())
        self.current_node: str = self.rng.choice(node_ids) if node_ids else ""

    def get_neighborhood_attributes(self) -> List[Attribute]:
        """
        Retorna os atributos disponíveis na vizinhança local N(current_node).
        Se `edges_per_node_d` for None (Distant Search), retorna todos os atributos na memória.
        """
        if self.edges_per_node_d is None or not self.current_node:
            return list(self.attributes_by_id.values())

        neighbor_ids = {self.current_node} | self.adjacency.get(self.current_node, set())
        # Ordena para determinismo dado o seed
        sorted_ids = sorted(neighbor_ids, key=lambda x: int(x.split("_")[1]))
        return [self.attributes_by_id[nid] for nid in sorted_ids if nid in self.attributes_by_id]

    def move_to_attribute(self, attr_id: str) -> None:
        """Atualiza o ponteiro de busca hill-climbing para o nó do atributo selecionado."""
        if attr_id in self.attributes_by_id:
            self.current_node = attr_id

    def add_received_attribute(self, attr: Attribute) -> bool:
        """
        Insere um atributo compartilhado pelo outro agente na memória associativa.
        Retorna True se o atributo era inédito para este agente, False se já era conhecido.
        """
        if attr.attr_id in self.attributes_by_id:
            return False

        existing_nodes = list(self.attributes_by_id.keys())
        self.attributes_by_id[attr.attr_id] = attr
        self.adjacency[attr.attr_id] = set()

        if self.edges_per_node_d is not None and existing_nodes:
            k = min(self.edges_per_node_d, len(existing_nodes))
            targets = self.rng.sample(existing_nodes, k=k)
            for t in targets:
                self.adjacency[attr.attr_id].add(t)
                self.adjacency[t].add(attr.attr_id)

        return True


def build_team_memory_graphs(
    common_attributes: List[Attribute],
    agent_1_individual: List[Attribute],
    agent_2_individual: List[Attribute],
    edges_per_node_d: Optional[int] = 2,
    rewire_prob: float = 0.20,
    seed: Optional[int] = None,
) -> Tuple[AssociativeMemoryGraph, AssociativeMemoryGraph]:
    """
    Constrói os grafos de memória associativa acoplados para a dupla de agentes,
    seguindo os Passos 1 e 2 da Fig. 3 de van Veen et al. (2020).
    """
    rng = random.Random(seed)
    common_ids = [a.attr_id for a in common_attributes]

    # Passo 1: Grafo base de atributos comuns
    base_edges: Set[Tuple[str, str]] = set()
    if edges_per_node_d is not None and len(common_ids) > 1:
        for u in common_ids:
            others = [v for v in common_ids if v != u]
            k = min(edges_per_node_d, len(others))
            for v in rng.sample(others, k=k):
                edge = (min(u, v), max(u, v))
                base_edges.add(edge)

    def _build_for_agent(
        agent_id: int,
        ind_attributes: List[Attribute],
    ) -> AssociativeMemoryGraph:
        adj: Dict[str, Set[str]] = {cid: set() for cid in common_ids}
        attrs_map: Dict[str, Attribute] = {a.attr_id: a for a in common_attributes}

        # Rewire de 20% das arestas comuns para criar visões parcialmente sobrepostas
        for u, v in sorted(base_edges):
            if len(common_ids) > 2 and rng.random() < rewire_prob:
                candidates = [w for w in common_ids if w != u and w not in adj[u]]
                if candidates:
                    v_new = rng.choice(candidates)
                    adj[u].add(v_new)
                    adj[v_new].add(u)
                    continue
            adj[u].add(v)
            adj[v].add(u)

        # Passo 2: Adicionar atributos individuais conectados a d nós existentes
        for ind_attr in ind_attributes:
            nid = ind_attr.attr_id
            existing = list(attrs_map.keys())
            attrs_map[nid] = ind_attr
            adj[nid] = set()
            if edges_per_node_d is not None and existing:
                k = min(edges_per_node_d, len(existing))
                for target in rng.sample(existing, k=k):
                    adj[nid].add(target)
                    adj[target].add(nid)

        return AssociativeMemoryGraph(
            agent_id=agent_id,
            edges_per_node_d=edges_per_node_d,
            adjacency=adj,
            attributes_by_id=attrs_map,
            rng=random.Random(rng.randint(0, 10**9)),
        )

    g1 = _build_for_agent(1, agent_1_individual)
    g2 = _build_for_agent(2, agent_2_individual)
    return g1, g2
