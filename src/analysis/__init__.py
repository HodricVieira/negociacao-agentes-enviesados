"""
Módulo de Coleta Estatística, Verificação de Pressupostos, Testes de Hipótese e Relatórios.
"""

from src.analysis.statistical_experiment import (
    EpisodeRecord,
    ScenarioSpec,
    build_default_scenarios,
    derive_independent_seed,
    load_statistical_config,
    run_multiparameter_study,
    run_two_group_scenario,
)
from src.analysis.hypothesis_testing import (
    analyze_all_scenarios,
    assess_group_distribution,
    compare_final_outcomes,
    compare_independent_continuous,
)

__all__ = [
    "EpisodeRecord",
    "ScenarioSpec",
    "build_default_scenarios",
    "derive_independent_seed",
    "load_statistical_config",
    "run_multiparameter_study",
    "run_two_group_scenario",
    "analyze_all_scenarios",
    "assess_group_distribution",
    "compare_final_outcomes",
    "compare_independent_continuous",
]
