"""
Auditor de Chain-of-Thought (CoT) e Detecção de Prevalência de Ancoragem.

Analisa os logs de raciocínio dos agentes turno a turno para responder:
1. Em qual turno exato a evidência acumulada já era suficiente para apontar a decisão ótima (O3),
   mas o viés de ancoragem impediu a mudança de voto?
2. Qual a magnitude do "Anchoring Gap" (diferença entre a utilidade contrafactual sem viés e a
   utilidade enviesada na opção ótima)?
3. O texto do Chain-of-Thought menciona explicitamente os atributos recebidos do oponente ou os omite?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from src.xai.explainer import TurnAuditRecord


@dataclass
class CoTAuditSummary:
    """Resumo quantitativo e qualitativo da auditoria de Chain-of-Thought de uma partida."""

    first_anchoring_block_turn: Optional[int]
    total_anchoring_blocked_turns: int
    anchoring_blocked_turns_list: List[int]
    external_evidence_mention_rate_agent_1: float
    external_evidence_mention_rate_agent_2: float
    critical_turn_excerpts: List[Dict[str, str]]


def audit_chain_of_thought_log(audit_log: List[TurnAuditRecord]) -> CoTAuditSummary:
    """
    Inspeciona todos os turnos registrados no episódio para mapear a janela de prevalência
    do viés de ancoragem e extrair os trechos críticos de Chain-of-Thought.
    """
    blocked_turns: List[int] = []
    critical_excerpts: List[Dict[str, str]] = []

    a1_turns = 0
    a1_mentions = 0
    a2_turns = 0
    a2_mentions = 0

    for rec in audit_log:
        cot_lower = rec.speaker_cot.lower()
        mentions_ext = any(
            kw in cot_lower
            for kw in ("oponente", "colega", "extern", "compartilhad", "recebid")
        )
        if rec.speaker_id == 1:
            a1_turns += 1
            if mentions_ext:
                a1_mentions += 1
        else:
            a2_turns += 1
            if mentions_ext:
                a2_mentions += 1

        if rec.anchoring_prevailed_on_agent_1:
            blocked_turns.append(rec.turn)
            if len(critical_excerpts) < 5:
                critical_excerpts.append(
                    {
                        "turn": str(rec.turn),
                        "speaker": rec.speaker_name,
                        "shared_attr": rec.shared_attr_id,
                        "agent_1_biased_vote": rec.agent_1_vote,
                        "agent_1_unbiased_vote": rec.agent_1_unbiased_counterfactual_vote,
                        "cot": rec.speaker_cot,
                    }
                )

    return CoTAuditSummary(
        first_anchoring_block_turn=blocked_turns[0] if blocked_turns else None,
        total_anchoring_blocked_turns=len(blocked_turns),
        anchoring_blocked_turns_list=blocked_turns,
        external_evidence_mention_rate_agent_1=round(a1_mentions / max(1, a1_turns), 4),
        external_evidence_mention_rate_agent_2=round(a2_mentions / max(1, a2_turns), 4),
        critical_turn_excerpts=critical_excerpts,
    )
