"""
Orquestrador do Loop de Negociação entre 2 Agentes (Enviesado vs. Não-Enviesado).

Implementa as três funções de nível de equipe descritas na Seção II-G de van Veen et al. (2020):
1. `set_strategy`: define a estratégia comunicativa da equipe (Advocacy, Disagreement, Agreement, Random).
2. `sequence_interactions`: controla a ordem de fala dos agentes.
3. `check_consensus`: verifica se os agentes atingiram consenso na decisão ótima (O3) ou se
   ultrapassaram o limite `gamma` de turnos consecutivos sem compartilhar novos atributos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import random
import statistics

from src.agents.abm_core import ABMAgentCore, VALID_STRATEGIES
from src.agents.llm_engine import StatelessLLMEngine
from src.agents.prompts import build_stateless_prompt
from src.environment.hidden_profile import (
    ALTERNATIVE_NAMES,
    Attribute,
    HiddenProfileInstance,
    generate_hidden_profile,
)
from src.environment.memory_graph import build_team_memory_graphs
from src.xai.attention_tracker import AttentionTrajectoryTracker, TurnAttentionSnapshot
from src.xai.cot_auditor import CoTAuditSummary, audit_chain_of_thought_log
from src.xai.explainer import (
    AttributeSHAPExplanation,
    TurnAuditRecord,
    compute_attribute_shap_values,
    detect_anchoring_prevalence_turns,
)
from src.xai.shap_explainer import CoalitionSHAPReport, compute_coalition_shap


@dataclass
class NegotiationResult:
    """Resultado completo de uma partida de negociação entre os 2 agentes, com métricas e XAI."""

    reached_optimal_consensus: bool
    TerminationReason: str
    consensus_choice: Optional[str]
    optimal_choice: str
    total_turns: int
    anchoring_prevalence_turns: List[int]
    information_coverage: float
    agent_1_final_ear: float
    agent_2_final_ear: float
    agent_1_shap: Optional[AttributeSHAPExplanation]
    agent_2_shap: Optional[AttributeSHAPExplanation]
    agent_1_coalition_shap: Optional[CoalitionSHAPReport]
    agent_2_coalition_shap: Optional[CoalitionSHAPReport]
    cot_audit_summary: Optional[CoTAuditSummary]
    final_agent_1_vote: str = ""
    final_agent_2_vote: str = ""
    anchoring_blocked_turn_count: int = 0
    attention_snapshots: List[TurnAttentionSnapshot] = field(default_factory=list)
    audit_log: List[TurnAuditRecord] = field(default_factory=list)

    @property
    def termination_reason(self) -> str:
        return self.TerminationReason


def run_negotiation_episode(
    instance: HiddenProfileInstance,
    strategy: str = "Disagreement",
    agent_1_weight_w: float = 0.5,
    agent_2_weight_w: float = 1.0,
    edges_per_node_d: Optional[int] = 2,
    noise_epsilon: float = 0.0,
    stopping_threshold_gamma: int = 20,
    max_turns: int = 100,
    llm_engine: Optional[StatelessLLMEngine] = None,
    prompt_mode: str = "explicit_weights",
    seed: Optional[int] = None,
    compute_xai: bool = True,
) -> NegotiationResult:
    """
    Executa um episódio completo de negociação entre o Agente 1 (Enviesado) e o Agente 2 (Racional).
    """
    rng = random.Random(seed)
    engine = llm_engine or StatelessLLMEngine(mode="mock")

    common_attrs = [a for a in instance.all_attributes if a.category == "common"]
    ind_1_attrs = [a for a in instance.agent_1_initial if a.category == "individual"]
    ind_2_attrs = [a for a in instance.agent_2_initial if a.category == "individual"]

    g1, g2 = build_team_memory_graphs(
        common_attributes=common_attrs,
        agent_1_individual=ind_1_attrs,
        agent_2_individual=ind_2_attrs,
        edges_per_node_d=edges_per_node_d,
        seed=rng.randint(0, 10**9),
    )

    agent_1 = ABMAgentCore(
        agent_id=1,
        name="Agente_1_Enviesado",
        is_biased=(agent_1_weight_w < 1.0),
        anchoring_weight_w=agent_1_weight_w,
        initial_attributes=instance.agent_1_initial,
        memory_graph=g1,
        noise_epsilon=noise_epsilon,
        rng=random.Random(rng.randint(0, 10**9)),
    )
    agent_2 = ABMAgentCore(
        agent_id=2,
        name="Agente_2_Racional",
        is_biased=(agent_2_weight_w < 1.0),
        anchoring_weight_w=agent_2_weight_w,
        initial_attributes=instance.agent_2_initial,
        memory_graph=g2,
        noise_epsilon=noise_epsilon,
        rng=random.Random(rng.randint(0, 10**9)),
    )

    agents = {1: agent_1, 2: agent_2}
    last_shared_attr: Optional[Attribute] = None
    last_dialogue_msg: Optional[str] = None

    v1_idx, _ = agent_1.evaluate_abm_preference()
    v2_idx, _ = agent_2.evaluate_abm_preference()
    current_votes = {1: v1_idx, 2: v2_idx}
    current_ears = {1: 0.0, 2: 0.0}

    consecutive_stagnant_turns = 0
    audit_log: List[TurnAuditRecord] = []
    att_tracker = AttentionTrajectoryTracker()
    shared_individual_ids = set()
    total_individual_attrs = len(ind_1_attrs) + len(ind_2_attrs)

    termination_reason = "max_turns_reached"
    reached_optimal = False
    speaker_id = 1

    for turn in range(1, max_turns + 1):
        if turn == 1:
            speaker_id = rng.choice([1, 2])
        else:
            speaker_id = 2 if speaker_id == 1 else 1
        listener_id = 2 if speaker_id == 1 else 1

        speaker = agents[speaker_id]
        listener = agents[listener_id]

        # 1. Busca na memória associativa (Hill-Climbing) segundo a estratégia S
        attr_to_share = speaker.select_attribute_to_share(
            strategy=strategy,
            last_shared_attribute=last_shared_attr,
            opponent_last_vote_idx=current_votes[listener_id],
        )

        # 2. Chamada Stateless ao LLM (com extração de CoT, voto e atenção)
        prompt_bundle = build_stateless_prompt(
            agent=speaker,
            turn=turn,
            strategy=strategy,
            attribute_to_share=attr_to_share,
            last_opponent_message=last_dialogue_msg,
            prompt_mode=prompt_mode,
        )
        llm_out = engine.generate_turn_response(
            agent=speaker,
            prompt_bundle=prompt_bundle,
            attribute_to_share=attr_to_share,
        )

        current_votes[speaker_id] = llm_out.voto_idx
        current_ears[speaker_id] = llm_out.external_attention_ratio
        att_tracker.record(
            turn=turn,
            agent=speaker,
            self_mass=llm_out.self_attention_mass,
            other_mass=llm_out.other_attention_mass,
            ear=llm_out.external_attention_ratio,
            per_attr_att=llm_out.per_attribute_attention,
        )

        last_dialogue_msg = f"{speaker.name}: {llm_out.argumento_dialogo}"
        last_shared_attr = attr_to_share

        if attr_to_share.category == "individual":
            shared_individual_ids.add(attr_to_share.attr_id)

        # 3. O agente ouvinte recebe o atributo e atualiza sua preferência (Algorithm 1)
        is_novel = listener.receive_attribute(attr_to_share, turn=turn)
        listener_pref_idx, _ = listener.evaluate_abm_preference()
        current_votes[listener_id] = listener_pref_idx

        if listener.received_other_items:
            w_other = listener.anchoring_weight_w
            current_ears[listener_id] = w_other / (1.0 + w_other)

        if is_novel:
            consecutive_stagnant_turns = 0
        else:
            consecutive_stagnant_turns += 1

        # 4. Verifica no Agente 1 se o viés de ancoragem prevaleceu sobre a evidência real neste turno
        a1_biased_idx, _ = agent_1.evaluate_abm_preference()
        a1_unbiased_idx, _ = agent_1.evaluate_unbiased_counterfactual()
        anchoring_prevailed = (
            a1_unbiased_idx == instance.optimal_idx and a1_biased_idx != instance.optimal_idx
        )

        audit_log.append(
            TurnAuditRecord(
                turn=turn,
                speaker_id=speaker_id,
                speaker_name=speaker.name,
                shared_attr_id=attr_to_share.attr_id,
                shared_attr_category=attr_to_share.category,
                is_novel_to_receiver=is_novel,
                agent_1_vote=ALTERNATIVE_NAMES[current_votes[1]],
                agent_1_unbiased_counterfactual_vote=ALTERNATIVE_NAMES[a1_unbiased_idx],
                agent_2_vote=ALTERNATIVE_NAMES[current_votes[2]],
                anchoring_prevailed_on_agent_1=anchoring_prevailed,
                agent_1_ear=round(current_ears[1], 4),
                agent_2_ear=round(current_ears[2], 4),
                speaker_cot=llm_out.raciocinio_cot,
                speaker_dialogue=llm_out.argumento_dialogo,
            )
        )

        # 5. Critério de Parada (`check_consensus` - Seção II-G do artigo)
        if current_votes[1] == instance.optimal_idx and current_votes[2] == instance.optimal_idx:
            reached_optimal = True
            termination_reason = "optimal_consensus"
            break

        if consecutive_stagnant_turns >= stopping_threshold_gamma:
            termination_reason = (
                "suboptimal_consensus_stagnation"
                if current_votes[1] == current_votes[2]
                else "deadlock_stagnation"
            )
            break

    consensus_choice = (
        ALTERNATIVE_NAMES[current_votes[1]]
        if current_votes[1] == current_votes[2]
        else None
    )
    coverage = (
        len(shared_individual_ids) / total_individual_attrs
        if total_individual_attrs > 0
        else 1.0
    )

    anchoring_turns = detect_anchoring_prevalence_turns(audit_log)

    return NegotiationResult(
        reached_optimal_consensus=reached_optimal,
        TerminationReason=termination_reason,
        consensus_choice=consensus_choice,
        optimal_choice=instance.optimal_name,
        total_turns=len(audit_log),
        anchoring_prevalence_turns=anchoring_turns,
        information_coverage=round(coverage, 4),
        agent_1_final_ear=round(current_ears[1], 4),
        agent_2_final_ear=round(current_ears[2], 4),
        agent_1_shap=compute_attribute_shap_values(agent_1, target_idx=instance.optimal_idx) if compute_xai else None,
        agent_2_shap=compute_attribute_shap_values(agent_2, target_idx=instance.optimal_idx) if compute_xai else None,
        agent_1_coalition_shap=compute_coalition_shap(agent_1, target_idx=instance.optimal_idx) if compute_xai else None,
        agent_2_coalition_shap=compute_coalition_shap(agent_2, target_idx=instance.optimal_idx) if compute_xai else None,
        cot_audit_summary=audit_chain_of_thought_log(audit_log) if compute_xai else None,
        final_agent_1_vote=ALTERNATIVE_NAMES[current_votes[1]],
        final_agent_2_vote=ALTERNATIVE_NAMES[current_votes[2]],
        anchoring_blocked_turn_count=len(anchoring_turns),
        attention_snapshots=att_tracker.snapshots,
        audit_log=audit_log,
    )


@dataclass
class BatchMetricsSummary:
    """Métricas agregadas de lote (Equações 3 e 4 de van Veen et al., 2020 + métricas XAI)."""

    strategy: str
    information_load: int
    diversity_ratio: float
    agent_1_weight_w: float
    edges_per_node_d: Optional[int]
    noise_epsilon: float
    num_episodes: int
    accuracy: float                  # Equação 3: proporção de decisões corretas
    speed_median_turns: float        # Equação 4: mediana de interações até o consenso ótimo
    stagnation_rate: float           # Proporção de episódios que falharam/estagnaram
    bias_pull_rate: float            # Proporção em que ambos terminam ancorados em O1
    mean_info_coverage: float
    mean_agent_1_ear: float
    mean_agent_2_ear: float


def run_batch_experiment(
    num_episodes: int = 20,
    information_load: int = 16,
    diversity_ratio: float = 0.50,
    strategy: str = "Disagreement",
    agent_1_weight_w: float = 0.5,
    agent_2_weight_w: float = 1.0,
    edges_per_node_d: Optional[int] = 2,
    noise_epsilon: float = 0.0,
    stopping_threshold_gamma: int = 20,
    base_seed: int = 42,
    llm_engine: Optional[StatelessLLMEngine] = None,
) -> BatchMetricsSummary:
    """Roda múltiplos episódios de Hidden Profile e calcula Acurácia (Eq. 3) e Velocidade (Eq. 4)."""
    correct_count = 0
    solved_turns: List[int] = []
    bias_pull_count = 0
    coverages: List[float] = []
    ears_1: List[float] = []
    ears_2: List[float] = []

    engine = llm_engine or StatelessLLMEngine(mode="mock")

    for ep in range(num_episodes):
        ep_seed = base_seed + ep * 101
        instance = generate_hidden_profile(
            information_load=information_load,
            diversity_ratio=diversity_ratio,
            seed=ep_seed,
        )
        res = run_negotiation_episode(
            instance=instance,
            strategy=strategy,
            agent_1_weight_w=agent_1_weight_w,
            agent_2_weight_w=agent_2_weight_w,
            edges_per_node_d=edges_per_node_d,
            noise_epsilon=noise_epsilon,
            stopping_threshold_gamma=stopping_threshold_gamma,
            llm_engine=engine,
            seed=ep_seed + 1,
            compute_xai=False,
        )

        coverages.append(res.information_coverage)
        ears_1.append(res.agent_1_final_ear)
        ears_2.append(res.agent_2_final_ear)

        if res.reached_optimal_consensus:
            correct_count += 1
            solved_turns.append(res.total_turns)
        elif res.consensus_choice == "O1":
            bias_pull_count += 1

    accuracy = correct_count / num_episodes if num_episodes > 0 else 0.0
    speed_median = float(statistics.median(solved_turns)) if solved_turns else float("nan")

    return BatchMetricsSummary(
        strategy=strategy,
        information_load=information_load,
        diversity_ratio=diversity_ratio,
        agent_1_weight_w=agent_1_weight_w,
        edges_per_node_d=edges_per_node_d,
        noise_epsilon=noise_epsilon,
        num_episodes=num_episodes,
        accuracy=round(accuracy, 4),
        speed_median_turns=round(speed_median, 2),
        stagnation_rate=round(1.0 - accuracy, 4),
        bias_pull_rate=round(bias_pull_count / max(1, num_episodes), 4),
        mean_info_coverage=round(statistics.mean(coverages), 4),
        mean_agent_1_ear=round(statistics.mean(ears_1), 4),
        mean_agent_2_ear=round(statistics.mean(ears_2), 4),
    )


def run_factorial_sweep(
    strategies: Sequence[str] = VALID_STRATEGIES,
    information_loads: Sequence[int] = (12, 24, 48, 72),
    anchoring_weights: Sequence[float] = (1.0, 0.75, 0.5),
    diversity_ratios: Sequence[float] = (0.50,),
    edges_per_node_d: Optional[int] = 2,
    noise_epsilon: float = 0.0,
    episodes_per_cell: int = 30,
    stopping_threshold_gamma: int = 20,
    base_seed: int = 42,
    llm_engine: Optional[StatelessLLMEngine] = None,
) -> List[BatchMetricsSummary]:
    """
    Executa a varredura fatorial completa (Seção III de van Veen et al., 2020),
    cobrindo todas as combinações de Estratégia x Carga de Informação x Ancoragem x Diversidade.
    """
    engine = llm_engine or StatelessLLMEngine(mode="mock")
    results: List[BatchMetricsSummary] = []
    for r in diversity_ratios:
        for strat in strategies:
            for w1 in anchoring_weights:
                for load in information_loads:
                    summary = run_batch_experiment(
                        num_episodes=episodes_per_cell,
                        information_load=load,
                        diversity_ratio=r,
                        strategy=strat,
                        agent_1_weight_w=w1,
                        agent_2_weight_w=1.0,
                        edges_per_node_d=edges_per_node_d,
                        noise_epsilon=noise_epsilon,
                        stopping_threshold_gamma=stopping_threshold_gamma,
                        base_seed=base_seed,
                        llm_engine=engine,
                    )
                    results.append(summary)
    return results
