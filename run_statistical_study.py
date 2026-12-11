"""
Script CLI Principal do Estudo Estatístico (Controle vs. Tratamento, n=100 rodadas/grupo).

Executa:
1. Coleta independente multiparâmetro (15 cenários x 2 grupos x 100 rodadas = 3.000 negociações).
2. Verificação de pressupostos (Shapiro-Wilk, D'Agostino-Pearson, Anderson-Darling, Levene).
3. Testes de hipótese (Welch, Student, Mann-Whitney U, Bootstrap, Permutação, Fisher, Qui-Quadrado)
   com correção Holm-Bonferroni e Benjamini-Hochberg FDR.
4. Exportação de CSV/JSON estrito, 5 figuras (PNG 300 DPI + SVG) e relatório final em Markdown.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re
from typing import Any, Dict, Optional, Sequence

import matplotlib
import numpy as np
import pandas as pd
import scipy
import statsmodels

from src.agents.llm_engine import StatelessLLMEngine
from src.analysis.hypothesis_testing import analyze_all_scenarios
from src.analysis.report_generator import (
    export_statistical_datasets,
    generate_all_figures,
    generate_markdown_report,
)
from src.analysis.statistical_experiment import (
    load_statistical_config,
    run_multiparameter_study,
    select_scenarios,
)


def _fmt_opt(val: Optional[float], fmt: str = ".2f") -> str:
    if val is None:
        return "N/A"
    return format(val, fmt)


def build_experiment_slug(
    scenario_ids: Optional[Sequence[str]],
    rounds_per_group: int,
    run_tag: str = "",
) -> str:
    """Gera um identificador curto e seguro de pasta para um lote de cenários."""
    clean_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", run_tag.strip()).strip("_")
    if clean_tag:
        return clean_tag
    if not scenario_ids:
        return f"all_15_n{rounds_per_group}"
    prefixes = [str(s).strip().split("_", 1)[0] for s in scenario_ids if str(s).strip()]
    if not prefixes:
        return f"all_15_n{rounds_per_group}"
    if len(prefixes) <= 4:
        return f"{'_'.join(prefixes)}_n{rounds_per_group}"
    return f"{prefixes[0]}_to_{prefixes[-1]}_{len(prefixes)}cenarios_n{rounds_per_group}"


def _has_existing_artifacts(path: Path) -> bool:
    return any(
        (path / fname).exists()
        for fname in (
            "episodes_raw.csv",
            "hypothesis_tests_summary.json",
            "relatorio_experimento_estatistico.md",
        )
    )


def resolve_non_overwriting_dir(
    output_dir: Path,
    run_label: Optional[str] = None,
    avoid_overwrite: bool = True,
    always_timestamp: bool = False,
) -> Path:
    """
    Resolve o diretório de destino garantindo que artefatos anteriores não sejam sobrescritos
    quando `avoid_overwrite=True`.
    """
    clean_label = (
        re.sub(r"[^A-Za-z0-9._-]+", "_", run_label.strip()).strip("_")
        if run_label and run_label.strip()
        else ""
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if clean_label:
        candidate = output_dir / (f"{clean_label}_{timestamp}" if always_timestamp else clean_label)
    else:
        candidate = (output_dir / f"run_{timestamp}") if always_timestamp else output_dir

    if avoid_overwrite and _has_existing_artifacts(candidate):
        base_ts = output_dir / (f"{clean_label}_{timestamp}" if clean_label else f"run_{timestamp}")
        unique = base_ts
        idx = 2
        while (unique == candidate) or _has_existing_artifacts(unique):
            unique = output_dir / f"{base_ts.name}_{idx}"
            idx += 1
        return unique

    return candidate


def run_study(
    rounds_per_group: int,
    master_seed: int,
    output_dir: Path,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    llm_mode: str = "mock",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    device: str = "auto",
    max_new_tokens: int = 256,
    temperature: float = 0.1,
    prompt_mode: str = "explicit_weights",
    extract_attention: bool = False,
    scenario_ids: Optional[Sequence[str]] = None,
    resume_checkpoint: bool = True,
    llm_engine: Optional[StatelessLLMEngine] = None,
    checkpoint_path: Optional[Path] = None,
    avoid_overwrite: bool = False,
) -> Dict[str, Any]:
    scenarios = select_scenarios(scenario_ids=scenario_ids, n_rounds_per_group=rounds_per_group)
    engine = llm_engine or StatelessLLMEngine(
        mode=llm_mode,
        model_name_or_path=model_name,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        extract_attention=extract_attention,
    )
    effective_output_dir = (
        resolve_non_overwriting_dir(output_dir, avoid_overwrite=True)
        if avoid_overwrite
        else output_dir
    )
    effective_output_dir.mkdir(parents=True, exist_ok=True)
    effective_checkpoint = (
        checkpoint_path
        if checkpoint_path is not None
        else (
            effective_output_dir / "episodes_checkpoint.jsonl"
            if (resume_checkpoint and engine.mode == "huggingface")
            else None
        )
    )

    motor_desc = (
        f"huggingface ({engine.model_name_or_path}, prompt={prompt_mode}, extract_attention={engine.extract_attention})"
        if engine.mode == "huggingface"
        else "mock (ABM determinístico)"
    )
    print(f"[1/4] Motor: {motor_desc}")
    print(f"      Coletando {len(scenarios)} cenário(s) x 2 grupos x {rounds_per_group} rodadas (seed={master_seed})...")
    print(f"      Diretório de artefatos: {effective_output_dir}")
    if effective_checkpoint is not None:
        print(f"      Checkpoint por episódio ativo em: {effective_checkpoint}")

    df_episodes = run_multiparameter_study(
        scenarios,
        master_seed=master_seed,
        llm_engine=engine,
        prompt_mode=prompt_mode,
        checkpoint_path=effective_checkpoint,
    )
    print(f"      -> {len(df_episodes)} rodadas individuais coletadas (0 seeds compartilhados).")

    print("[2/4] Verificando pressupostos e executando testes de hipótese...")
    analyses = analyze_all_scenarios(
        df_episodes,
        alpha=alpha,
        n_boot=n_boot,
        n_perm=n_perm,
        master_seed=master_seed,
    )

    print(f"[3/4] Exportando tabelas CSV/JSON e 5 gráficos (PNG 300 DPI + SVG) em {effective_output_dir}...")
    data_paths = export_statistical_datasets(df_episodes, analyses, output_dir=effective_output_dir)
    figure_paths = generate_all_figures(df_episodes, analyses, output_dir=effective_output_dir)

    metadata = {
        "master_seed": master_seed,
        "n_rounds_per_group": rounds_per_group,
        "alpha": alpha,
        "bootstrap_resamples": n_boot,
        "permutation_resamples": n_perm,
        "llm_mode": engine.mode,
        "llm_model": engine.model_name_or_path if engine.mode == "huggingface" else "mock",
        "prompt_mode": prompt_mode,
        "extract_attention": engine.extract_attention,
        "scenario_ids": [s.scenario_id for s in scenarios],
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
        output_dir=effective_output_dir,
    )

    print("\n" + "=" * 92)
    print(" RESUMO DOS CENÁRIOS PRINCIPAIS")
    print("=" * 92)
    for r in analyses[:2]:
        tt = r["total_turns_test"]
        oc = r["outcomes_test"]
        print(f"* {r['scenario_name']}")
        print(
            f"  - Iterações (total_turns): Ctrl={_fmt_opt(tt['control_desc']['mean'])}±{_fmt_opt(tt['control_desc']['std'])} "
            f"vs Treat={_fmt_opt(tt['treatment_desc']['mean'])}±{_fmt_opt(tt['treatment_desc']['std'])} | "
            f"Welch p={_fmt_opt(tt['welch_p'], '.4g')}, MW p={_fmt_opt(tt['mann_whitney_p'], '.4g')}, g={_fmt_opt(tt['hedges_g'], '+.3f')}"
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
            f"Treat={oc['treatment_optimal_rate']*100:.1f}% | Fisher p={_fmt_opt(oc['fisher_p'], '.4g')}, OR={_fmt_opt(oc['odds_ratio'], '.3f')}"
        )
    print(f"\nRelatório salvo em: {report_path}")
    return {
        "df_episodes": df_episodes,
        "analyses": analyses,
        "data_paths": data_paths,
        "figure_paths": figure_paths,
        "report_path": report_path,
        "output_dir": effective_output_dir,
        "checkpoint_path": effective_checkpoint,
    }


def main() -> None:
    cfg = load_statistical_config("config/experiment_config.yaml")
    parser = argparse.ArgumentParser(description="Executa estudo estatístico Controle vs Tratamento")
    parser.add_argument("--rounds", type=int, default=int(cfg["n_rounds_per_group"]))
    parser.add_argument("--master-seed", type=int, default=int(cfg["master_seed"]))
    parser.add_argument("--output-dir", type=str, default=str(cfg["output_dir"]))
    parser.add_argument("--alpha", type=float, default=float(cfg["alpha"]))
    parser.add_argument("--n-boot", type=int, default=int(cfg["bootstrap_resamples"]))
    parser.add_argument("--n-perm", type=int, default=int(cfg["permutation_resamples"]))
    parser.add_argument("--llm-mode", type=str, choices=["mock", "huggingface"], default="mock")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--prompt-mode", type=str, choices=["explicit_weights", "prompt_induced"], default="explicit_weights")
    parser.add_argument("--extract-attention", action="store_true")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    run_study(
        rounds_per_group=args.rounds,
        master_seed=args.master_seed,
        output_dir=Path(args.output_dir),
        alpha=args.alpha,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        llm_mode=args.llm_mode,
        model_name=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        prompt_mode=args.prompt_mode,
        extract_attention=args.extract_attention,
        scenario_ids=args.scenarios,
        resume_checkpoint=not args.no_resume,
        checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
        avoid_overwrite=args.no_overwrite,
    )


if __name__ == "__main__":
    main()
