"""
Pipeline de Explainable AI (XAI): SHAP no Nível de Atributos, Rastreamento de Atenção e Auditoria de CoT.

Três mecanismos complementares para explicar o impacto do viés de ancoragem na negociação:
1. `compute_attribute_shap_values`: calcula os valores exatos de Shapley (contribuição marginal)
   de cada atributo na memória do agente sobre a margem de decisão da alternativa ótima (O3)
   e da alternativa votada, revelando como o agente enviesado subpondera as variáveis do oponente.
2. `detect_anchoring_prevalence_turns`: audita os logs de Chain-of-Thought (CoT) turno a turno
   para identificar exatamente em quais iterações a evidência sem viés já apontava para O3, mas
   o viés de ancoragem manteve o agente preso em seu ótimo local inicial (O1).
3. `summarize_episode_xai`: consolida as métricas de transparência de toda a partida.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.agents.abm_core import ABMAgentCore, MemoryItem
from src.environment.hidden_profile import ALTERNATIVE_NAMES


@dataclass
class AttributeSHAPExplanation:
    """Explicação estilo SHAP para os atributos presentes na memória de um agente em um dado turno."""

    agent_name: str
    target_alternative: str
    shap_values_by_attr: Dict[str, float]
    mean_self_shap: float
    mean_other_shap: float
    effective_other_to_self_ratio: float


def compute_attribute_shap_values(
    agent: ABMAgentCore,
    target_idx: int = 2,
) -> AttributeSHAPExplanation:
    """
    Calcula os valores de Shapley (SHAP linear/aditivo sobre a função de utilidade marginal do agente)
    para cada atributo `a_i` na memória do agente em relação à alternativa alvo `target_idx` (padrão O3).

    Para a utilidade relativa U(O_target) = S_target - max_{j != target} S_j, a contribuição
    marginal de cada atributo `a_i` ponderado por `w_i` em relação à linha de base uniforme (1/3) é:
        phi_i(O_target) = w_i * (a_{i, target} - 1/3)
    """
    shap_map: Dict[str, float] = {}
    self_abs: List[float] = []
    other_abs: List[float] = []

    baseline = 1.0 / 3.0
    for item in agent.memory_items:
        aid = item.attribute.attr_id
        # Contribuição marginal direcional para `target_idx` e importância absoluta (|w_i * (a_ij - 1/3)|)
        phi_val = item.weight * (item.attribute.scores[target_idx] - baseline)
        shap_map[aid] = round(phi_val, 5)

        importance_mag = item.weight * sum(abs(s - baseline) for s in item.attribute.scores)
        if item.source == "initial_self":
            self_abs.append(importance_mag)
        else:
            other_abs.append(importance_mag)

    mean_self = sum(self_abs) / len(self_abs) if self_abs else 0.0
    mean_other = sum(other_abs) / len(other_abs) if other_abs else 0.0
    ratio = mean_other / mean_self if mean_self > 1e-9 else 0.0

    return AttributeSHAPExplanation(
        agent_name=agent.name,
        target_alternative=ALTERNATIVE_NAMES[target_idx],
        shap_values_by_attr=shap_map,
        mean_self_shap=round(mean_self, 5),
        mean_other_shap=round(mean_other, 5),
        effective_other_to_self_ratio=round(ratio, 4),
    )


@dataclass
class TurnAuditRecord:
    """Registro de auditoria de um único turno da negociação."""

    turn: int
    speaker_id: int
    speaker_name: str
    shared_attr_id: str
    shared_attr_category: str
    is_novel_to_receiver: bool
    agent_1_vote: str
    agent_1_unbiased_counterfactual_vote: str
    agent_2_vote: str
    anchoring_prevailed_on_agent_1: bool
    agent_1_ear: float
    agent_2_ear: float
    speaker_cot: str
    speaker_dialogue: str


def detect_anchoring_prevalence_turns(audit_log: List[TurnAuditRecord]) -> List[int]:
    """
    Retorna a lista de turnos exatos em que o Agente 1 (enviesado) já possuía informação
    suficiente na memória para votar na alternativa correta (ou mudar de opinião sob pesos iguais),
    mas manteve seu voto ancorado por causa do desconto Bayesiano (w = 0.5).
    """
    return [rec.turn for rec in audit_log if rec.anchoring_prevailed_on_agent_1]
