"""
Explicador SHAP no Nível de Atributos (Exact Shapley & Monte Carlo Coalition Ablation).

Quantifica como cada variável de decisão `a_i` (seja da memória inicial do agente ou
introduzida pelo agente oposto) impacta tanto:
1. A margem de utilidade linear/Bayesiana para cada opção (O1, O2, O3).
2. A probabilidade de decisão não-linear (mudança de voto / inversão do argmax quando
   coalizões de atributos são mascaradas ou ablaçadas da memória do agente).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random

from src.agents.abm_core import ABMAgentCore, MemoryItem
from src.environment.hidden_profile import ALTERNATIVE_NAMES, argmax_scores, sum_attribute_scores


@dataclass
class CoalitionSHAPReport:
    """Relatório completo de explicabilidade SHAP (Aditivo + Coalizões de Voto) para um agente."""

    agent_name: str
    target_alternative: str
    additive_shap_by_attr: Dict[str, float]
    coalition_vote_shap_by_attr: Dict[str, float]
    mean_self_importance: float
    mean_other_importance: float
    other_to_self_ratio: float
    most_ignored_external_attrs: List[Tuple[str, float]]


def compute_coalition_shap(
    agent: ABMAgentCore,
    target_idx: int = 2,
    num_permutations: int = 120,
    seed: int = 42,
) -> CoalitionSHAPReport:
    """
    Calcula os valores de Shapley por amostragem de permutações (Monte Carlo Shapley)
    para a função indicadora de voto I(argmax(S(C)) == target_idx) sobre coalizões C de atributos,
    além dos valores SHAP aditivos exatos sobre a utilidade marginal de `target_idx`.
    """
    items = list(agent.memory_items)
    n = len(items)
    if n == 0:
        return CoalitionSHAPReport(
            agent_name=agent.name,
            target_alternative=ALTERNATIVE_NAMES[target_idx],
            additive_shap_by_attr={},
            coalition_vote_shap_by_attr={},
            mean_self_importance=0.0,
            mean_other_importance=0.0,
            other_to_self_ratio=0.0,
            most_ignored_external_attrs=[],
        )

    baseline = 1.0 / 3.0
    additive_shap: Dict[str, float] = {}
    self_mags: List[float] = []
    other_mags: List[float] = []
    external_gaps: List[Tuple[str, float]] = []

    for item in items:
        aid = item.attribute.attr_id
        phi_add = item.weight * (item.attribute.scores[target_idx] - baseline)
        additive_shap[aid] = round(phi_add, 5)

        mag = item.weight * sum(abs(s - baseline) for s in item.attribute.scores)
        if item.source == "initial_self":
            self_mags.append(mag)
        else:
            other_mags.append(mag)
            # Quanto potencial de suporte para O_target foi perdido pelo desconto de ancoragem (1.0 - w_i)
            unbiased_phi = 1.0 * (item.attribute.scores[target_idx] - baseline)
            lost_support = unbiased_phi - phi_add
            external_gaps.append((aid, round(lost_support, 5)))

    # Monte Carlo Shapley sobre a função degrau de decisão (Voto == target_idx)
    rng = random.Random(seed)
    vote_shap_acc: Dict[str, float] = {item.attribute.attr_id: 0.0 for item in items}
    indices = list(range(n))

    for _ in range(num_permutations):
        rng.shuffle(indices)
        coalition_attrs = []
        coalition_weights = []
        # Sem atributos, utilidade é neutra (1/3 de chance para target_idx)
        prev_val = 1.0 / 3.0

        for idx in indices:
            it = items[idx]
            coalition_attrs.append(it.attribute)
            coalition_weights.append(it.weight)
            sums = sum_attribute_scores(coalition_attrs, coalition_weights)
            winner = argmax_scores(sums)
            curr_val = 1.0 if winner == target_idx else 0.0
            vote_shap_acc[it.attribute.attr_id] += curr_val - prev_val
            prev_val = curr_val

    coalition_vote_shap = {
        k: round(v / num_permutations, 5) for k, v in vote_shap_acc.items()
    }

    mean_self = sum(self_mags) / len(self_mags) if self_mags else 0.0
    mean_other = sum(other_mags) / len(other_mags) if other_mags else 0.0
    ratio = mean_other / mean_self if mean_self > 1e-9 else 0.0

    # Ordena os atributos externos mais penalizados pelo viés de ancoragem
    external_gaps.sort(key=lambda x: x[1], reverse=True)

    return CoalitionSHAPReport(
        agent_name=agent.name,
        target_alternative=ALTERNATIVE_NAMES[target_idx],
        additive_shap_by_attr=additive_shap,
        coalition_vote_shap_by_attr=coalition_vote_shap,
        mean_self_importance=round(mean_self, 5),
        mean_other_importance=round(mean_other, 5),
        other_to_self_ratio=round(ratio, 4),
        most_ignored_external_attrs=external_gaps,
    )
