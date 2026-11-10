"""
Motor Cognitivo ABM: Atualização Bayesiana com Ancoragem (Algorithm 1) e Estratégias de Compartilhamento.

Baseado em van Veen, Kudesia & Heinimann (2020) - Seção II-F e Algorithm 1:
- Cada agente mantém sua memória de atributos A e seus pesos correspondentes W.
- Atributos iniciais possuem peso w = 1.0.
- Atributos inéditos recebidos do outro agente recebem peso w = anchoring_weight_w:
  * Agente 1 (Enviesado / Ancorado): w = 0.5 (desconta pela metade a evidência alheia).
  * Agente 2 (Não-Enviesado / Racional): w = 1.0 (peso igualitário).
- Quatro estratégias de busca na vizinhança N(current_node):
  * Advocacy: compartilha o atributo com maior suporte à própria preferência atual.
  * Disagreement: compartilha o atributo com maior suporte a qualquer opção diferente da última defendida.
  * Agreement: compartilha o atributo com maior suporte à opção votada pelo oponente/equipe.
  * Random: escolhe aleatoriamente um atributo da vizinhança local.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import random

from src.environment.hidden_profile import (
    ALTERNATIVE_NAMES,
    Attribute,
    apply_subjective_noise,
    argmax_scores,
    sum_attribute_scores,
)
from src.environment.memory_graph import AssociativeMemoryGraph


VALID_STRATEGIES = ("Advocacy", "Disagreement", "Agreement", "Random")


@dataclass
class MemoryItem:
    """Representa um atributo armazenado na memória do agente com seu metadado de origem e peso."""

    attribute: Attribute
    weight: float
    source: str          # "initial_self" ou "received_other"
    turn_acquired: int   # 0 para atributos iniciais, >0 para recebidos na negociação


def update_decision_preference(
    attributes: List[Attribute],
    weights: List[float],
    new_attribute: Optional[Attribute] = None,
    new_weight: Optional[float] = None,
) -> Tuple[int, Tuple[float, float, float], List[Attribute], List[float]]:
    """
    Implementação direta do Algorithm 1 (Update Decision Preference) de van Veen et al. (2020).

    Retorna:
      (preferred_index, weighted_sums, updated_A, updated_W)
    """
    updated_A = list(attributes)
    updated_W = list(weights)

    if new_attribute is not None and new_weight is not None:
        existing_ids = {a.attr_id for a in updated_A}
        if new_attribute.attr_id not in existing_ids:
            updated_A.append(new_attribute)
            updated_W.append(new_weight)

    aw_sum = sum_attribute_scores(updated_A, updated_W)
    pref_idx = argmax_scores(aw_sum)
    return pref_idx, aw_sum, updated_A, updated_W


class ABMAgentCore:
    """Núcleo algorítmico (ABM) de um agente negociador."""

    def __init__(
        self,
        agent_id: int,
        name: str,
        is_biased: bool,
        anchoring_weight_w: float,
        initial_attributes: List[Attribute],
        memory_graph: AssociativeMemoryGraph,
        noise_epsilon: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.agent_id = agent_id
        self.name = name
        self.is_biased = is_biased
        self.anchoring_weight_w = anchoring_weight_w
        self.noise_epsilon = noise_epsilon
        self.memory_graph = memory_graph
        self.rng = rng or random.Random()

        self.memory_items: List[MemoryItem] = [
            MemoryItem(attribute=attr, weight=1.0, source="initial_self", turn_acquired=0)
            for attr in initial_attributes
        ]
        self._known_ids: Set[str] = {attr.attr_id for attr in initial_attributes}
        self._shared_by_self_ids: Set[str] = set()

    @property
    def attributes(self) -> List[Attribute]:
        return [item.attribute for item in self.memory_items]

    @property
    def weights(self) -> List[float]:
        return [item.weight for item in self.memory_items]

    @property
    def initial_self_items(self) -> List[MemoryItem]:
        return [item for item in self.memory_items if item.source == "initial_self"]

    @property
    def received_other_items(self) -> List[MemoryItem]:
        return [item for item in self.memory_items if item.source == "received_other"]

    def evaluate_abm_preference(self) -> Tuple[int, Tuple[float, float, float]]:
        """
        Avalia a preferência atual ponderada pelo viés (Algorithm 1).
        Retorna (indice_preferido, soma_ponderada).
        """
        pref_idx, aw_sum, _, _ = update_decision_preference(self.attributes, self.weights)
        return pref_idx, aw_sum

    def evaluate_unbiased_counterfactual(self) -> Tuple[int, Tuple[float, float, float]]:
        """
        Calcula qual seria a preferência do agente se não houvesse viés de ancoragem (todos os pesos = 1.0).
        Essencial para o módulo de XAI detectar exatamente quando a ancoragem prevaleceu sobre a evidência!
        """
        equal_weights = [1.0] * len(self.memory_items)
        unbiased_sum = sum_attribute_scores(self.attributes, equal_weights)
        return argmax_scores(unbiased_sum), unbiased_sum

    def receive_attribute(self, attr: Attribute, turn: int) -> bool:
        """
        Action `receive`: incorpora um atributo compartilhado pelo oponente.
        Se `noise_epsilon > 0`, aplica ruído de percepção subjetiva (Tabela I do artigo).
        Retorna True se o atributo era inédito para este agente.
        """
        if attr.attr_id in self._known_ids:
            return False

        perceived_attr = apply_subjective_noise(attr, self.noise_epsilon, self.rng)
        self._known_ids.add(perceived_attr.attr_id)
        self.memory_items.append(
            MemoryItem(
                attribute=perceived_attr,
                weight=self.anchoring_weight_w,
                source="received_other",
                turn_acquired=turn,
            )
        )
        self.memory_graph.add_received_attribute(perceived_attr)
        return True

    def select_attribute_to_share(
        self,
        strategy: str,
        last_shared_attribute: Optional[Attribute] = None,
        opponent_last_vote_idx: Optional[int] = None,
    ) -> Attribute:
        """
        Action `share`: usa busca local (hill-climbing na vizinhança N do grafo associativo)
        e a estratégia da equipe (Equações 1 e 2 do artigo) para escolher qual atributo compartilhar.
        """
        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"Estratégia inválida '{strategy}'. Escolha entre {VALID_STRATEGIES}.")

        neighborhood = self.memory_graph.get_neighborhood_attributes()
        if not neighborhood:
            neighborhood = self.attributes

        own_pref_idx, _ = self.evaluate_abm_preference()

        if strategy == "Random":
            # Random escolhe uniformemente na vizinhança local, preferindo nós ainda não visitados se existirem
            unshared = [a for a in neighborhood if a.attr_id not in self._shared_by_self_ids]
            pool = unshared if unshared else neighborhood
            chosen = self.rng.choice(pool)

        elif strategy == "Advocacy":
            # Escolhe na vizinhança o atributo com maior score para a própria crença atual
            # (Pequena penalização de repetição apenas entre atributos na vizinhança atual para permitir caminhada no grafo)
            chosen = max(
                neighborhood,
                key=lambda a: (
                    a.scores[own_pref_idx] * (0.65 if a.attr_id in self._shared_by_self_ids else 1.0),
                    a.attr_id,
                ),
            )

        elif strategy == "Agreement":
            # Escolhe na vizinhança o atributo que apoia o voto anterior da equipe/oponente (Groupthink)
            target_idx = opponent_last_vote_idx if opponent_last_vote_idx is not None else own_pref_idx
            chosen = max(
                neighborhood,
                key=lambda a: (
                    a.scores[target_idx] * (0.85 if a.attr_id in self._shared_by_self_ids else 1.0),
                    a.attr_id,
                ),
            )

        elif strategy == "Disagreement":
            # Escolhe na vizinhança o atributo com maior suporte para qualquer opção DIFERENTE
            # da alternativa apoiada pelo último atributo compartilhado (Equações 1 e 2)
            if last_shared_attribute is None:
                chosen = max(neighborhood, key=lambda a: (a.scores[own_pref_idx], a.attr_id))
            else:
                incumbent_idx = last_shared_attribute.best_alternative_idx
                other_indices = [j for j in range(3) if j != incumbent_idx]
                chosen = max(
                    neighborhood,
                    key=lambda a: (
                        max(a.scores[j] for j in other_indices)
                        * (0.65 if a.attr_id in self._shared_by_self_ids else 1.0),
                        a.attr_id,
                    ),
                )

        # Passo hill-climbing: move o ponteiro de memória para o nó do atributo escolhido
        self._shared_by_self_ids.add(chosen.attr_id)
        self.memory_graph.move_to_attribute(chosen.attr_id)
        return chosen
