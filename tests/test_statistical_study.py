"""
Testes unitários e de integração para o módulo estatístico:
- Determinismo cross-process (PYTHONHASHSEED independente)
- Independência estrita de sementes entre Controle e Tratamento
- Coleta exata por rodada e integridade de esquema
- Validação dos testes de hipótese e seleção automática em distribuições sintéticas conhecidas
- Sanitização JSON estrita e geração ponta a ponta de relatório e figuras
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.analysis.hypothesis_testing import (
    analyze_all_scenarios,
    assess_group_distribution,
    compare_final_outcomes,
    compare_independent_continuous,
)
from src.analysis.report_generator import (
    export_statistical_datasets,
    generate_all_figures,
    generate_markdown_report,
)
from src.analysis.statistical_experiment import (
    ScenarioSpec,
    build_default_scenarios,
    derive_independent_seed,
    run_multiparameter_study,
    run_two_group_scenario,
)


class TestStatisticalStudyPipeline(unittest.TestCase):
    def test_cross_process_determinism_regardless_of_pythonhashseed(self) -> None:
        snippet = (
            "from src.environment.hidden_profile import generate_hidden_profile\n"
            "from src.simulation.negotiation_runner import run_negotiation_episode\n"
            "inst = generate_hidden_profile(16, 0.50, seed=2)\n"
            "res = run_negotiation_episode(inst, strategy='Disagreement', agent_1_weight_w=0.5, "
            "edges_per_node_d=2, stopping_threshold_gamma=20, seed=12, compute_xai=False)\n"
            "print(res.total_turns, res.TerminationReason, res.reached_optimal_consensus, res.anchoring_blocked_turn_count)\n"
        )
        outputs = []
        for hash_seed in ("1", "999"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hash_seed
            proc = subprocess.run(
                [sys.executable, "-c", snippet],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            outputs.append(proc.stdout.strip())
        self.assertEqual(outputs[0], outputs[1])

    def test_seed_disjointness_and_exact_round_counts(self) -> None:
        spec = build_default_scenarios(n_rounds_per_group=25)[0]
        records = run_two_group_scenario(spec, master_seed=2026)
        self.assertEqual(len(records), 50)

        ctrl = [r for r in records if r.group == "control"]
        treat = [r for r in records if r.group == "treatment"]
        self.assertEqual(len(ctrl), 25)
        self.assertEqual(len(treat), 25)

        ctrl_seeds = {r.instance_seed for r in ctrl} | {r.episode_seed for r in ctrl}
        treat_seeds = {r.instance_seed for r in treat} | {r.episode_seed for r in treat}
        self.assertTrue(ctrl_seeds.isdisjoint(treat_seeds))
        self.assertEqual(
            derive_independent_seed(2026, "P1", "control", 1, "instance"),
            derive_independent_seed(2026, "P1", "control", 1, "instance"),
        )

    def test_normal_homoscedastic_and_heteroscedastic_select_welch(self) -> None:
        rng = np.random.default_rng(12345)
        ctrl_hom = rng.normal(loc=10.0, scale=2.0, size=100)
        treat_hom = rng.normal(loc=13.0, scale=2.0, size=100)
        res_hom = compare_independent_continuous(ctrl_hom, treat_hom, n_boot=500, n_perm=500, seed=1)
        self.assertTrue(res_hom["welch_assumptions_met"])
        self.assertTrue(res_hom["homoscedastic"])
        self.assertIn("Welch", res_hom["recommended_test"])
        self.assertLess(res_hom["welch_p"], 0.001)

        ctrl_het = rng.normal(loc=10.0, scale=1.5, size=100)
        treat_het = rng.normal(loc=14.0, scale=6.0, size=100)
        res_het = compare_independent_continuous(ctrl_het, treat_het, n_boot=500, n_perm=500, seed=2)
        self.assertTrue(res_het["welch_assumptions_met"])
        self.assertFalse(res_het["homoscedastic"])
        self.assertIn("heterogêneas", res_het["recommended_test"])
        self.assertLess(res_het["welch_p"], 0.001)

    def test_non_normal_skewed_and_constant_distributions(self) -> None:
        rng = np.random.default_rng(77)
        ctrl_exp = rng.exponential(scale=2.0, size=100)
        treat_exp = rng.exponential(scale=5.0, size=100) + 2.0
        res_non = compare_independent_continuous(ctrl_exp, treat_exp, n_boot=500, n_perm=500, seed=3)
        self.assertFalse(res_non["welch_assumptions_met"])
        self.assertIn("Mann-Whitney", res_non["recommended_test"])
        self.assertLess(res_non["mann_whitney_p"], 0.001)

        # Arrays constantes não podem quebrar ou gerar NaN
        const_a = np.full(30, 20.0)
        const_b = np.full(30, 20.0)
        res_const = compare_independent_continuous(const_a, const_b, n_boot=200, n_perm=200, seed=4)
        self.assertEqual(res_const["status"], "ok")
        self.assertEqual(res_const["welch_p"], 1.0)
        self.assertFalse(assess_group_distribution(const_a)["is_approx_normal"])

    def test_final_outcome_proportions_and_multiclass(self) -> None:
        rows = []
        for i in range(100):
            rows.append({
                "group": "control",
                "reached_optimal_consensus": 1 if i < 80 else 0,
                "final_outcome": "optimal_consensus" if i < 80 else "deadlock_stagnation",
                "bias_pull_o1": 0,
            })
            rows.append({
                "group": "treatment",
                "reached_optimal_consensus": 1 if i < 35 else 0,
                "final_outcome": "optimal_consensus" if i < 35 else "suboptimal_consensus_O1",
                "bias_pull_o1": 0 if i < 35 else 1,
            })
        oc = compare_final_outcomes(pd.DataFrame(rows))
        self.assertAlmostEqual(oc["control_optimal_rate"], 0.80)
        self.assertAlmostEqual(oc["treatment_optimal_rate"], 0.35)
        self.assertLess(oc["fisher_p"], 1e-6)
        self.assertGreater(oc["cramers_v"], 0.4)

    def test_end_to_end_report_and_strict_json_generation(self) -> None:
        specs = build_default_scenarios(n_rounds_per_group=10)[:2]
        df = run_multiparameter_study(specs, master_seed=2026)
        self.assertEqual(len(df), 40)

        analyses = analyze_all_scenarios(df, n_boot=300, n_perm=300, master_seed=2026)

        def _reject_nan(token: str) -> None:
            raise ValueError(f"JSON inválido contém constante não-padrão: {token}")

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            data_paths = export_statistical_datasets(df, analyses, out)
            fig_paths = generate_all_figures(df, analyses, out)
            report = generate_markdown_report(
                df_episodes=df,
                analyses=analyses,
                figure_paths=fig_paths,
                metadata={"master_seed": 2026, "n_rounds_per_group": 10, "alpha": 0.05},
                output_dir=out,
            )

            self.assertTrue(report.exists())
            for p in data_paths.values():
                self.assertTrue(p.exists())
            for png_p, svg_p in fig_paths.values():
                self.assertTrue(png_p.exists())
                self.assertTrue(svg_p.exists())

            # Garante JSON estrito sem NaN/Infinity
            json.loads(data_paths["episodes_raw_json"].read_text(encoding="utf-8"), parse_constant=_reject_nan)
            json.loads(data_paths["summary_json"].read_text(encoding="utf-8"), parse_constant=_reject_nan)


if __name__ == "__main__":
    unittest.main()
