"""
Rastreador de Atenção Estrutural (Attention Attribution & Attention Rollout).

Calcula a distribuição de atenção entre:
- Spans de tokens da memória própria inicial do agente (`T_self`: atributos em `A_k(0)`)
- Spans de tokens das evidências introduzidas pelo agente oposto (`T_other`: atributos em `A_k(t) \\ A_k(0)`)

Suporta:
1. `compute_attention_rollout`: agrega matrizes de atenção ao longo das camadas do Transformer
   (Abnar & Zuidema, 2020) adicionando a conexão residual identidade `0.5 * I + 0.5 * A`.
2. `compute_external_attention_ratio`: calcula o índice EAR (External Attention Ratio) normalizado
   pelo número de atributos próprios vs. externos.
3. `AttentionTrajectoryTracker`: acumula a evolução temporal da atenção turno a turno durante a negociação.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.agents.abm_core import ABMAgentCore


@dataclass
class TurnAttentionSnapshot:
    """Snapshot da atenção do agente ativo em um único turno de negociação."""

    turn: int
    agent_id: int
    agent_name: str
    is_biased: bool
    num_self_attributes: int
    num_other_attributes: int
    self_attention_mass: float
    other_attention_mass: float
    external_attention_ratio: float
    per_attribute_attention: Dict[str, float] = field(default_factory=dict)


def compute_external_attention_ratio(
    self_scores: List[float],
    other_scores: List[float],
) -> float:
    """
    Calcula o External Attention Ratio (EAR):
        EAR = mean(other_scores) / (mean(self_scores) + mean(other_scores))

    - Se EAR == 0.50: o agente dedica atenção igual por atributo às evidências externas e próprias.
    - Se EAR < 0.50: o agente sub-atende sistematicamente os tokens introduzidos pelo oponente (ancoragem).
    """
    if not other_scores:
        return 0.0
    mean_self = sum(self_scores) / len(self_scores) if self_scores else 0.0
    mean_other = sum(other_scores) / len(other_scores)
    denom = mean_self + mean_other
    if denom <= 1e-12:
        return 0.0
    return mean_other / denom


def compute_attention_rollout_vector(
    layer_attention_matrices: List[List[List[float]]],
) -> List[float]:
    """
    Calcula o Attention Rollout (Abnar & Zuidema, 2020) puro em Python (sem depender de NumPy/PyTorch)
    a partir das matrizes de atenção médias por cabeça `[layer][seq_i][seq_j]` do prompt,
    retornando o vetor de fluxo de atenção do último token para todos os tokens de entrada.
    """
    if not layer_attention_matrices:
        return []

    n_tokens = len(layer_attention_matrices[0])
    if n_tokens == 0:
        return []

    # Inicializa R como matriz identidade
    rollout = [[1.0 if i == j else 0.0 for j in range(n_tokens)] for i in range(n_tokens)]

    for att in layer_attention_matrices:
        # Adiciona conexão residual: A_hat = 0.5 * A + 0.5 * I
        new_rollout = [[0.0] * n_tokens for _ in range(n_tokens)]
        for i in range(n_tokens):
            for j in range(n_tokens):
                s = 0.0
                for k in range(n_tokens):
                    a_hat_ik = 0.5 * att[i][k] + (0.5 if i == k else 0.0)
                    s += a_hat_ik * rollout[k][j]
                new_rollout[i][j] = s
        rollout = new_rollout

    last_row = rollout[-1]
    total = sum(last_row)
    if total > 1e-12:
        return [v / total for v in last_row]
    return last_row


class AttentionTrajectoryTracker:
    """Registra e resume a evolução dos mapas de atenção dos dois agentes ao longo da negociação."""

    def __init__(self) -> None:
        self.snapshots: List[TurnAttentionSnapshot] = []

    def record(
        self,
        turn: int,
        agent: ABMAgentCore,
        self_mass: float,
        other_mass: float,
        ear: float,
        per_attr_att: Dict[str, float],
    ) -> None:
        self.snapshots.append(
            TurnAttentionSnapshot(
                turn=turn,
                agent_id=agent.agent_id,
                agent_name=agent.name,
                is_biased=agent.is_biased,
                num_self_attributes=len(agent.initial_self_items),
                num_other_attributes=len(agent.received_other_items),
                self_attention_mass=round(self_mass, 4),
                other_attention_mass=round(other_mass, 4),
                external_attention_ratio=round(ear, 4),
                per_attribute_attention={k: round(v, 5) for k, v in per_attr_att.items()},
            )
        )

    def mean_ear_for_agent(self, agent_id: int) -> float:
        """Retorna o EAR médio do agente considerando os turnos em que ele já possuía evidência externa."""
        vals = [
            s.external_attention_ratio
            for s in self.snapshots
            if s.agent_id == agent_id and s.num_other_attributes > 0
        ]
        return round(sum(vals) / len(vals), 4) if vals else 0.0
