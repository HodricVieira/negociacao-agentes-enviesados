"""
Ponto de Entrada Principal (CLI) para o Experimento de Negociação sob Viés de Ancoragem.

Executa:
1. Uma demonstração detalhada passo a passo de 1 partida de Hidden Profile (exibindo a matriz,
   os turnos de negociação, o Chain-of-Thought, o rastreamento de atenção EAR e os valores SHAP).
2. Uma avaliação comparativa em lote (Batch) contrastando as 4 estratégias do artigo
   (Disagreement, Advocacy, Agreement, Random) com e sem viés de ancoragem (w1=0.5 vs w1=1.0).
"""

from __future__ import annotations

import argparse
from typing import Optional

from src.agents.llm_engine import StatelessLLMEngine
from src.environment.hidden_profile import generate_hidden_profile
from src.simulation.negotiation_runner import (
    run_batch_experiment,
    run_negotiation_episode,
)
from src.agents.abm_core import VALID_STRATEGIES


def run_single_demo(
    information_load: int = 16,
    diversity_ratio: float = 0.50,
    strategy: str = "Disagreement",
    agent_1_weight_w: float = 0.5,
    llm_mode: str = "mock",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    seed: int = 42,
) -> None:
    print("=" * 88)
    print(" EXPERIMENTO: NEGOCIAÇÃO DE 2 AGENTES SOB HIDDEN PROFILE E VIÉS DE ANCORAGEM")
    print("=" * 88)

    instance = generate_hidden_profile(
        information_load=information_load,
        diversity_ratio=diversity_ratio,
        seed=seed,
    )

    s1 = instance.agent_initial_scores(1)
    s2 = instance.agent_initial_scores(2)
    sg = instance.global_cumulative_scores()

    print(f"\n[1] INSTÂNCIA HIDDEN PROFILE GERADA (Tentativas: {instance.generation_attempts})")
    print(f"    - Carga Total de Informação (I): {instance.information_load} atributos | Diversidade (r): {instance.diversity_ratio:.2f}")
    print(f"    - Soma Inicial Agente 1 (Enviesado, w={agent_1_weight_w}): O1={s1[0]:.2f}, O2={s1[1]:.2f}, O3={s1[2]:.2f} -> Prefere O1")
    print(f"    - Soma Inicial Agente 2 (Racional,  w=1.0): O1={s2[0]:.2f}, O2={s2[1]:.2f}, O3={s2[2]:.2f} -> Prefere O2")
    print(f"    - Soma Global Oculta (Verdade Real)       : O1={sg[0]:.2f}, O2={sg[1]:.2f}, O3={sg[2]:.2f} -> Ótimo Global: {instance.optimal_name}")

    engine = StatelessLLMEngine(mode=llm_mode, model_name_or_path=model_name)
    result = run_negotiation_episode(
        instance=instance,
        strategy=strategy,
        agent_1_weight_w=agent_1_weight_w,
        agent_2_weight_w=1.0,
        edges_per_node_d=2,
        stopping_threshold_gamma=20,
        llm_engine=engine,
        seed=seed + 10,
    )

    print(f"\n[2] LOG DE NEGOCIAÇÃO E CHAIN-OF-THOUGHT (Estratégia: {strategy})")
    print("-" * 88)
    # Exibe os primeiros 4 turnos e os turnos críticos onde o viés de ancoragem prevaleceu sobre O3
    turns_to_display = []
    for rec in result.audit_log:
        if rec.turn <= 4 or rec.is_novel_to_receiver or rec.anchoring_prevailed_on_agent_1:
            turns_to_display.append(rec)
        if len(turns_to_display) >= 10:
            break

    for rec in turns_to_display:
        nov_tag = "NOVO" if rec.is_novel_to_receiver else "REPETIDO"
        anchor_flag = " [ANCORAGEM PREVALECEU SOBRE O3!]" if rec.anchoring_prevailed_on_agent_1 else ""
        print(
            f"Turno {rec.turn:02d} | {rec.speaker_name} compartilhou {rec.shared_attr_id} "
            f"({rec.shared_attr_category}, {nov_tag})"
        )
        print(
            f"         | Votos -> Agente 1: {rec.agent_1_vote} (Sem viés seria: {rec.agent_1_unbiased_counterfactual_vote})"
            f" | Agente 2: {rec.agent_2_vote}{anchor_flag}"
        )
        print(f"         | CoT: {rec.speaker_cot}")
        print("-" * 88)

    print("\n[3] RESULTADO DA NEGOCIAÇÃO E MÉTRICAS XAI")
    print(f"    - Consenso Ótimo Alcançado ({result.optimal_choice})? : {'SIM' if result.reached_optimal_consensus else 'NÃO'}")
    print(f"    - Motivo de Término                  : {result.TerminationReason}")
    print(f"    - Total de Turnos (Velocidade)       : {result.total_turns}")
    print(f"    - Cobertura de Informação Individual : {result.information_coverage * 100:.1f}%")
    print(f"    - Turnos onde a Ancoragem bloqueou O3: {result.anchoring_prevalence_turns or 'Nenhum'}")
    print(f"    - External Attention Ratio (EAR)     : Agente 1 (Enviesado) = {result.agent_1_final_ear:.3f} vs. Agente 2 (Racional) = {result.agent_2_final_ear:.3f}")
    print(
        f"    - Razão SHAP (Evidência Externa/Própria): "
        f"Agente 1 = {result.agent_1_shap.effective_other_to_self_ratio:.3f} (esperado ~{agent_1_weight_w:.2f}) | "
        f"Agente 2 = {result.agent_2_shap.effective_other_to_self_ratio:.3f} (esperado ~1.00)"
    )


def run_comparative_benchmark(num_episodes: int = 30, information_load: int = 16) -> None:
    print("\n" + "=" * 88)
    print(f" BENCHMARK COMPARATIVO ({num_episodes} episódios por célula | Carga I={information_load}, r=0.50)")
    print("=" * 88)
    header = (
        f"{'Estratégia':<14} | {'Peso w1':<7} | {'Acurácia (%)':<12} | "
        f"{'Velocidade (Med)':<16} | {'Cobertura (%)':<13} | {'EAR Ag.1':<8}"
    )
    print(header)
    print("-" * len(header))

    for strat in VALID_STRATEGIES:
        for w1 in (1.0, 0.5):
            summary = run_batch_experiment(
                num_episodes=num_episodes,
                information_load=information_load,
                diversity_ratio=0.50,
                strategy=strat,
                agent_1_weight_w=w1,
                agent_2_weight_w=1.0,
                edges_per_node_d=2,
                stopping_threshold_gamma=20,
            )
            acc_pct = f"{summary.accuracy * 100:6.1f}%"
            spd_str = f"{summary.speed_median_turns:6.1f} turnos" if summary.accuracy > 0 else "   N/A"
            cov_pct = f"{summary.mean_info_coverage * 100:6.1f}%"
            print(
                f"{strat:<14} | {w1:<7.2f} | {acc_pct:<12} | "
                f"{spd_str:<16} | {cov_pct:<13} | {summary.mean_agent_1_ear:<8.3f}"
            )
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulador de Negociação sob Hidden Profile e Ancoragem")
    parser.add_argument("--load", type=int, default=16, help="Carga de informação total I (padrão: 16)")
    parser.add_argument("--diversity", type=float, default=0.50, help="Proporção individual/total r (padrão: 0.50)")
    parser.add_argument("--strategy", type=str, default="Disagreement", choices=list(VALID_STRATEGIES))
    parser.add_argument("--w1", type=float, default=0.50, help="Peso de ancoragem do Agente 1 (padrão: 0.50)")
    parser.add_argument("--episodes", type=int, default=30, help="Número de episódios no benchmark em lote")
    parser.add_argument("--llm-mode", type=str, default="mock", choices=["mock", "huggingface"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()

    run_single_demo(
        information_load=args.load,
        diversity_ratio=args.diversity,
        strategy=args.strategy,
        agent_1_weight_w=args.w1,
        llm_mode=args.llm_mode,
        model_name=args.model,
        seed=args.seed,
    )
    run_comparative_benchmark(num_episodes=args.episodes, information_load=args.load)


if __name__ == "__main__":
    main()
