"""
Script CLI Principal do Estudo Estatístico (Controle vs. Tratamento, n=100 rodadas/grupo).

Executa:
1. Coleta independente multiparâmetro (14 cenários x 2 grupos x 100 rodadas = 2.800 negociações).
2. Verificação de pressupostos (Shapiro-Wilk, D'Agostino-Pearson, Anderson-Darling, Levene).
3. Testes de hipótese (Welch, Student, Mann-Whitney U, Bootstrap, Permutação, Fisher, Qui-Quadrado)
   com correção Holm-Bonferroni e Benjamini-Hochberg FDR.
4. Exportação de CSV/JSON estrito, 5 figuras (PNG 300 DPI + SVG) e relatório final em Markdown.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import matplotlib
import numpy as np
import pandas as pd
import scipy
import statsmodels

from src.analysis.hypothesis_testing import analyze_all_scenarios
from src.analysis.report_generator import (
    export_statistical_datasets,
    generate_all_figures,
    generate_markdown_report,
)
from src.analysis.statistical_experiment import (
    build_default_scenarios,
    load_statistical_config,
    run_multiparameter_study,
)


def run_study(
    rounds_per_group: int,
    master_seed: int,
    output_dir: Path,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
) -> Dict[str, Any]:
    scenarios = build_default_scenarios(n_rounds_per_group=rounds_per_group)
    print(f"[1/4] Coletando {len(scenarios)} cenários x 2 grupos x {rounds_per_group} rodadas (seed={master_seed})...")
    df_episodes = run_multiparameter_study(scenarios, master_seed=master_seed)
    print(f"      -> {len(df_episodes)} rodadas individuais coletadas (0 seeds compartilhados).")

    print("[2/4] Verificando pressupostos e executando testes de hipótese...")
    analyses = analyze_all_scenarios(
        df_episodes,
        alpha=alpha,
        n_boot=n_boot,
        n_perm=n_perm,
        master_seed=master_seed,
    )

    print(f"[3/4] Exportando tabelas CSV/JSON e 5 gráficos (PNG 300 DPI + SVG) em {output_dir}...")
    data_paths = export_statistical_datasets(df_episodes, analyses, output_dir=output_dir)
    figure_paths = generate_all_figures(df_episodes, analyses, output_dir=output_dir)

    metadata = {
        "master_seed": master_seed,
        "n_rounds_per_group": rounds_per_group,
        "alpha": alpha,
        "bootstrap_resamples": n_boot,
        "permutation_resamples": n_perm,
        "package_versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "statsmodels": statsmodels.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    print("[4/4] Gerando relatório técnico-científico em Markdown...")
    report_path = generate_markdown_report(
        df_episodes=df_episodes,
        analyses=analyses,
        figure_paths=figure_paths,
        metadata=metadata,
        output_dir=output_dir,
    )

    print("\n" + "=" * 92)
    print(" RESUMO DOS CENÁRIOS PRINCIPAIS")
    print("=" * 92)
    for r in analyses[:2]:
        tt = r["total_turns_test"]
        oc = r["outcomes_test"]
        print(f"* {r['scenario_name']}")
        print(
            f"  - Iterações (total_turns): Ctrl={tt['control_desc']['mean']:.2f}±{tt['control_desc']['std']:.2f} "
            f"vs Treat={tt['treatment_desc']['mean']:.2f}±{tt['treatment_desc']['std']:.2f} | "
            f"Welch p={tt['welch_p']:.4g}, MW p={tt['mann_whitney_p']:.4g}, g={tt['hedges_g']:+.3f}"
        )
        print(
            f"  - Normalidade aprox.? Ctrl={tt['control_desc']['is_approx_normal']} "
            f"(Shapiro p={tt['control_desc']['shapiro_p']}) | "
            f"Treat={tt['treatment_desc']['is_approx_normal']} (Shapiro p={tt['treatment_desc']['shapiro_p']})"
        )
        print(
            f"  - Recomendado: {tt['recommended_test']}"
        )
        print(
            f"  - Consenso Ótimo (O3): Ctrl={oc['control_optimal_rate']*100:.1f}% vs "
            f"Treat={oc['treatment_optimal_rate']*100:.1f}% | Fisher p={oc['fisher_p']:.4g}, OR={oc['odds_ratio']:.3f}"
        )
    print(f"\nRelatório salvo em: {report_path}")
    return {
        "df_episodes": df_episodes,
        "analyses": analyses,
        "data_paths": data_paths,
        "figure_paths": figure_paths,
        "report_path": report_path,
    }


def main() -> None:
    cfg = load_statistical_config("config/experiment_config.yaml")
    parser = argparse.ArgumentParser(description="Executa estudo estatístico Controle vs Tratamento (n=100/grupo)")
    parser.add_argument("--rounds", type=int, default=int(cfg["n_rounds_per_group"]))
    parser.add_argument("--master-seed", type=int, default=int(cfg["master_seed"]))
    parser.add_argument("--output-dir", type=str, default=str(cfg["output_dir"]))
    parser.add_argument("--alpha", type=float, default=float(cfg["alpha"]))
    parser.add_argument("--n-boot", type=int, default=int(cfg["bootstrap_resamples"]))
    parser.add_argument("--n-perm", type=int, default=int(cfg["permutation_resamples"]))
    args = parser.parse_args()

    run_study(
        rounds_per_group=args.rounds,
        master_seed=args.master_seed,
        output_dir=Path(args.output_dir),
        alpha=args.alpha,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )


if __name__ == "__main__":
    main()
