"""
Ponto de Entrada Principal (CLI) para o Experimento Completo de Negociação sob Viés de Ancoragem.

Executa:
1. Demonstração passo a passo de 1 partida de Hidden Profile (exibindo matriz, turnos,
   Chain-of-Thought, Attention Attribution EAR, Coalition SHAP e Auditoria de Inflexão).
2. Benchmark comparativo das 4 estratégias (Disagreement, Advocacy, Agreement, Random).
3. Varredura Fatorial Completa (Seção III do artigo: Estratégias x Carga de Informação x Ancoragem x Diversidade),
   exportando CSV/JSON, Tabela III de ANCOVA e gráficos vetoriais SVG em `results/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from src.agents.abm_core import VALID_STRATEGIES
from src.agents.llm_engine import StatelessLLMEngine
from src.environment.hidden_profile import generate_hidden_profile
from src.simulation.negotiation_runner import (
    run_batch_experiment,
    run_factorial_sweep,
    run_negotiation_episode,
)
from src.xai.ancova_stats import compute_ancova_table
from src.xai.plots import (
    export_batch_results_to_csv_and_json,
    render_speed_accuracy_svg,
    render_xai_dashboard_svg,
)


def run_single_demo(
    information_load: int = 16,
    diversity_ratio: float = 0.50,
    strategy: str = "Disagreement",
    agent_1_weight_w: float = 0.5,
    noise_epsilon: float = 0.0,
    llm_mode: str = "mock",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    seed: int = 2,
    output_dir: str = "results",
) -> None:
    print("=" * 92)
    print(" EXPERIMENTO: NEGOCIAÇÃO DE 2 AGENTES SOB HIDDEN PROFILE E VIÉS DE ANCORAGEM")
    print("=" * 92)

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
        noise_epsilon=noise_epsilon,
        stopping_threshold_gamma=20,
        llm_engine=engine,
        seed=seed + 10,
    )

    print(f"\n[2] LOG DE NEGOCIAÇÃO E CHAIN-OF-THOUGHT (Estratégia: {strategy})")
    print("-" * 92)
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
        print("-" * 92)

    cot_sum = result.cot_audit_summary
    c_shap_1 = result.agent_1_coalition_shap
    c_shap_2 = result.agent_2_coalition_shap

    print("\n[3] RESULTADO DA NEGOCIAÇÃO E MÉTRICAS EXPLAINABLE AI (XAI)")
    print(f"    - Consenso Ótimo Alcançado ({result.optimal_choice})?      : {'SIM' if result.reached_optimal_consensus else 'NÃO'}")
    print(f"    - Motivo de Término                       : {result.TerminationReason}")
    print(f"    - Total de Turnos (Velocidade)            : {result.total_turns}")
    print(f"    - Cobertura de Informação Individual      : {result.information_coverage * 100:.1f}%")
    print(f"    - 1º Turno de Bloqueio por Ancoragem (CoT): {cot_sum.first_anchoring_block_turn or 'Nenhum'} (Total de turnos bloqueados: {cot_sum.total_anchoring_blocked_turns})")
    print(f"    - External Attention Ratio (EAR)          : Agente 1 (Enviesado) = {result.agent_1_final_ear:.3f} vs. Agente 2 (Racional) = {result.agent_2_final_ear:.3f}")
    print(
        f"    - Razão de Importância SHAP (Ext/Própria) : "
        f"Agente 1 = {c_shap_1.other_to_self_ratio:.3f} (esperado ~{agent_1_weight_w:.2f}) | "
        f"Agente 2 = {c_shap_2.other_to_self_ratio:.3f} (esperado ~1.00)"
    )
    if c_shap_1.most_ignored_external_attrs:
        top_ignored = ", ".join(
            f"{aid} (perda={loss:+.3f})" for aid, loss in c_shap_1.most_ignored_external_attrs[:3]
        )
        print(f"    - Atributos do Agente 2 mais penalizados pelo Agente 1: {top_ignored}")

    xai_svg = render_xai_dashboard_svg(
        agent_1_shap=c_shap_1,
        agent_2_shap=c_shap_2,
        agent_1_ear=result.agent_1_final_ear,
        agent_2_ear=result.agent_2_final_ear,
        output_path=Path(output_dir) / "xai_shap_attention_dashboard.svg",
    )
    print(f"    - Painel Visual XAI salvo em              : {xai_svg}")


def run_full_factorial_study(
    episodes_per_cell: int = 30,
    output_dir: str = "results",
) -> None:
    print("\n" + "=" * 92)
    print(f" VARREDURA FATORIAL E ANCOVA ({episodes_per_cell} episódios/célula | Cargas I=12, 24, 48, 72)")
    print("=" * 92)

    summaries = run_factorial_sweep(
        strategies=VALID_STRATEGIES,
        information_loads=(12, 24, 48, 72),
        anchoring_weights=(1.0, 0.75, 0.50),
        diversity_ratios=(0.25, 0.50, 0.75),
        edges_per_node_d=2,
        episodes_per_cell=episodes_per_cell,
        stopping_threshold_gamma=20,
    )

    # Exibe o recorte baseline r=0.50, I=16/24
    baseline_rows = [s for s in summaries if abs(s.diversity_ratio - 0.50) < 1e-6 and s.information_load in (12, 24, 48)]
    header = (
        f"{'Estratégia':<13} | {'Carga I':<7} | {'Peso w1':<7} | {'Acurácia (%)':<12} | "
        f"{'Velocidade':<13} | {'Cobertura':<10} | {'EAR Ag.1':<8}"
    )
    print(header)
    print("-" * len(header))
    for s in baseline_rows:
        if s.agent_1_weight_w not in (1.0, 0.5):
            continue
        acc_str = f"{s.accuracy * 100:6.1f}%"
        spd_str = f"{s.speed_median_turns:5.1f} turnos" if s.accuracy > 0 else "   N/A"
        cov_str = f"{s.mean_info_coverage * 100:6.1f}%"
        print(
            f"{s.strategy:<13} | {s.information_load:<7} | {s.agent_1_weight_w:<7.2f} | "
            f"{acc_str:<12} | {spd_str:<13} | {cov_str:<10} | {s.mean_agent_1_ear:<8.3f}"
        )

    # Tabela III: ANCOVA (Decomposição da Força dos Efeitos)
    ancova_rows = compute_ancova_table(summaries)
    print("\n" + "-" * 92)
    print(" TABELA III (REPRODUÇÃO SEÇÃO III-G): FORÇA DOS EFEITOS SOBRE A ACURÁCIA (ANCOVA)")
    print("-" * 92)
    print(f"{'Fator Experimental':<32} | {'Força do Efeito (%)':<20} | {'Soma Quadrados (SS)':<20} | {'df':<4} | {'F-stat':<8}")
    print("-" * 92)
    for row in ancova_rows:
        f_str = f"{row.f_statistic:.2f}" if row.factor != "Residual" else "-"
        print(
            f"{row.factor:<32} | {row.strength_of_effect_pct:>17.1f}%  | "
            f"{row.sum_of_squares:>19.2f} | {row.df:<4} | {f_str:<8}"
        )

    csv_file, json_file = export_batch_results_to_csv_and_json(summaries, output_dir=output_dir)
    r50_summaries = [s for s in summaries if abs(s.diversity_ratio - 0.50) < 1e-6]
    fig5_svg = render_speed_accuracy_svg(
        r50_summaries,
        output_path=Path(output_dir) / "speed_accuracy_anchoring.svg",
    )
    print("-" * 92)
    print(f" -> Métricas exportadas para : {csv_file} e {json_file}")
    print(f" -> Gráfico Speed-Accuracy   : {fig5_svg}")
    print("=" * 92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulador Completo de Negociação sob Hidden Profile e Ancoragem")
    parser.add_argument("--load", type=int, default=16, help="Carga de informação total I para a demo (padrão: 16)")
    parser.add_argument("--diversity", type=float, default=0.50, help="Proporção individual/total r (padrão: 0.50)")
    parser.add_argument("--strategy", type=str, default="Disagreement", choices=list(VALID_STRATEGIES))
    parser.add_argument("--w1", type=float, default=0.50, help="Peso de ancoragem do Agente 1 (padrão: 0.50)")
    parser.add_argument("--noise", type=float, default=0.0, help="Ruído subjetivo epsilon na recepção (padrão: 0.0)")
    parser.add_argument("--episodes", type=int, default=25, help="Número de episódios por célula fatorial")
    parser.add_argument("--llm-mode", type=str, default="mock", choices=["mock", "huggingface"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    run_single_demo(
        information_load=args.load,
        diversity_ratio=args.diversity,
        strategy=args.strategy,
        agent_1_weight_w=args.w1,
        noise_epsilon=args.noise,
        llm_mode=args.llm_mode,
        model_name=args.model,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    run_full_factorial_study(
        episodes_per_cell=args.episodes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
