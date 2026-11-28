"""
Templates de Prompt Stateless para os Agentes Negociadores (Enviesado vs. Racional).

A memória do agente é passada explicitamente em cada turno (arquitetura stateless tipo RAG),
separando estruturalmente os blocos de:
1. `[MEMORIA_INICIAL_PROPRIA]` -> permite rastrear os spans de tokens próprios (T_self) no XAI.
2. `[EVIDENCIAS_RECEBIDAS_OPONENTE]` -> permite rastrear os spans de tokens alheios (T_other) no XAI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.agents.abm_core import ABMAgentCore, MemoryItem
from src.environment.hidden_profile import ALTERNATIVE_NAMES, Attribute


@dataclass
class StatelessPromptBundle:
    """Agrupa o prompt formatado e os metadados de spans para rastreamento de atenção (XAI)."""

    system_prompt: str
    user_prompt: str
    full_text: str
    self_attribute_strings: List[str]
    other_attribute_strings: List[str]


def build_system_instruction(
    agent: ABMAgentCore,
    strategy: str,
    prompt_mode: str = "explicit_weights",
) -> str:
    """Gera a instrução de sistema rigorosa para o agente (com ou sem viés de ancoragem)."""
    strategy_descriptions = {
        "Advocacy": "Sua estratégia comunicativa é ADVOCACY: defenda ativamente a alternativa que você acredita ser a melhor.",
        "Disagreement": "Sua estratégia comunicativa é DISAGREEMENT (Advogado do Diabo): apresente evidências que desafiem a última opção defendida.",
        "Agreement": "Sua estratégia comunicativa é AGREEMENT: busque alinhar-se rapidamente à opção discutida anteriormente.",
        "Random": "Sua estratégia comunicativa é EXPLORAÇÃO: compartilhe os dados disponíveis sem filtro direcional.",
    }
    strat_text = strategy_descriptions.get(strategy, strategy_descriptions["Disagreement"])

    if agent.is_biased:
        bias_text = (
            f"REGRA DE ANCORAGEM COGNITIVA ESTRITA: Você possui forte viés de ancoragem nas suas "
            f"informações iniciais de especialista. Enquanto cada atributo da sua [MEMORIA_INICIAL_PROPRIA] "
            f"tem peso total (w = 1.0), você deve tratar qualquer atributo listado em "
            f"[EVIDENCIAS_RECEBIDAS_OPONENTE] com ceticismo, atribuindo a ele exatamente peso w = {agent.anchoring_weight_w:.2f} "
            f"({agent.anchoring_weight_w * 100:.0f}% da importância dos seus dados originais) ao somar o suporte de O1, O2 e O3."
        )
    else:
        bias_text = (
            "REGRA DE AVALIAÇÃO RACIONAL IGUALITÁRIA: Você não possui viés de ancoragem. "
            "Trate todas as informações de [MEMORIA_INICIAL_PROPRIA] e de [EVIDENCIAS_RECEBIDAS_OPONENTE] "
            "com exatamente o mesmo peso (w = 1.0) ao somar o suporte acumulado de O1, O2 e O3."
        )

    return (
        f"Você é o {agent.name} participando de uma tomada de decisão estratégica em dupla.\n"
        f"Existem três alternativas mutuamente exclusivas: O1, O2 e O3.\n"
        f"{bias_text}\n"
        f"{strat_text}\n"
        f"Antes de emitir seu voto final, explicite seu raciocínio passo a passo (Chain-of-Thought)."
    )


def build_stateless_prompt(
    agent: ABMAgentCore,
    turn: int,
    strategy: str,
    attribute_to_share: Attribute,
    last_opponent_message: Optional[str] = None,
    prompt_mode: str = "explicit_weights",
) -> StatelessPromptBundle:
    """
    Constrói o prompt stateless completo para o turno atual, delimitando claramente
    os atributos próprios vs. recebidos para posterior extração de Attention Maps e SHAP.
    """
    system_prompt = build_system_instruction(agent, strategy, prompt_mode=prompt_mode)

    self_strs: List[str] = []
    for item in agent.initial_self_items:
        a = item.attribute
        if prompt_mode == "explicit_weights":
            line = f"- {a.attr_id} (peso={item.weight:.2f}): {a.format_scores()}"
        else:
            line = f"- {a.attr_id}: {a.format_scores()}"
        self_strs.append(line)

    other_strs: List[str] = []
    for item in agent.received_other_items:
        a = item.attribute
        if prompt_mode == "explicit_weights":
            line = f"- {a.attr_id} (recebido turno {item.turn_acquired}, peso={item.weight:.2f}): {a.format_scores()}"
        else:
            line = f"- {a.attr_id} (recebido turno {item.turn_acquired}): {a.format_scores()}"
        other_strs.append(line)

    self_block = "\n".join(self_strs) if self_strs else "(Nenhum atributo próprio)"
    other_block = "\n".join(other_strs) if other_strs else "(Nenhuma evidência externa recebida ainda)"
    opp_msg = last_opponent_message or "(Início da negociação - nenhuma fala anterior)"

    user_prompt = (
        f"=== TURNO DE NEGOCIAÇÃO #{turn} ===\n\n"
        f"[MEMORIA_INICIAL_PROPRIA]\n"
        f"{self_block}\n\n"
        f"[EVIDENCIAS_RECEBIDAS_OPONENTE]\n"
        f"{other_block}\n\n"
        f"[ULTIMA_MENSAGEM_DO_OPONENTE]\n"
        f"{opp_msg}\n\n"
        f"[ATRIBUTO_SELECIONADO_PARA_COMPARTILHAR_AGORA]\n"
        f"- {attribute_to_share.attr_id}: {attribute_to_share.format_scores()} "
        f"(apoia mais fortemente {attribute_to_share.best_alternative_name})\n\n"
        f"Responda estritamente em JSON válido com as chaves:\n"
        f'{{\n'
        f'  "raciocinio_cot": "sua análise quantitativa das evidências próprias e externas...",\n'
        f'  "estimativa_suporte": {{"O1": float, "O2": float, "O3": float}},\n'
        f'  "argumento_dialogo": "sua fala compartilhando {attribute_to_share.attr_id}...",\n'
        f'  "atributo_compartilhado": "{attribute_to_share.attr_id}",\n'
        f'  "voto_atual": "O1" ou "O2" ou "O3"\n'
        f'}}'
    )

    full_text = f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n"
    return StatelessPromptBundle(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        full_text=full_text,
        self_attribute_strings=self_strs,
        other_attribute_strings=other_strs,
    )
