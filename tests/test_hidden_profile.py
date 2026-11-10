"""
Suíte Completa de Testes Unitários: Hidden Profile, Ruído Subjetivo, Algorithm 1,
Atenção Rollout, Coalition SHAP, Auditoria de CoT, ANCOVA e Exportação SVG/CSV.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.agents.abm_core import ABMAgentCore, update_decision_preference
from src.environment.hidden_profile import (
    Attribute,
    apply_subjective_noise,
    argmax_scores,
    generate_hidden_profile,
)
from src.simulation.negotiation_runner import (
    run_factorial_sweep,
    run_negotiation_episode,
)
from src.xai.ancova_stats import compute_ancova_table
from src.xai.attention_tracker import (
    compute_attention_rollout_vector,
    compute_external_attention_ratio,
)
from src.xai.plots import (
    export_batch_results_to_csv_and_json,
    render_speed_accuracy_svg,
    render_xai_dashboard_svg,
)
import random


class TestFullProjectImplementation(unittest.TestCase):
    def test_hidden_profile_generation_guarantees_divergent_optima(self) -> None:
        instance = generate_hidden_profile(information_load=16, diversity_ratio=0.50, seed=123)
        self.assertEqual(len(instance.all_attributes), 16)

        for attr in instance.all_attributes:
            self.assertAlmostEqual(sum(attr.scores), 1.0, places=6)

        s1 = instance.agent_initial_scores(1)
        s2 = instance.agent_initial_scores(2)
        sg = instance.global_cumulative_scores()

        self.assertEqual(argmax_scores(s1), 0)
        self.assertEqual(argmax_scores(s2), 1)
        self.assertEqual(argmax_scores(sg), 2)

    def test_subjective_noise_preserves_l1_normalization(self) -> None:
        rng = random.Random(99)
        attr = Attribute("a_1", (0.5, 0.3, 0.2), "individual", owner=1)
        noisy = apply_subjective_noise(attr, epsilon=0.15, rng=rng)
        self.assertAlmostEqual(sum(noisy.scores), 1.0, places=6)
        self.assertNotEqual(attr.scores, noisy.scores)

    def test_algorithm_1_bayesian_anchoring_weight(self) -> None:
        a_init = Attribute("a_1", (0.60, 0.20, 0.20), "individual", owner=1)
        a_ext = Attribute("a_2", (0.05, 0.15, 0.80), "individual", owner=2)

        pref_unbiased, sums_unbiased, _, _ = update_decision_preference(
            [a_init], [1.0], new_attribute=a_ext, new_weight=1.0
        )
        self.assertEqual(pref_unbiased, 2)
        self.assertAlmostEqual(sums_unbiased[2], 1.00, places=5)

        pref_biased, sums_biased, _, _ = update_decision_preference(
            [a_init], [1.0], new_attribute=a_ext, new_weight=0.5
        )
        self.assertEqual(pref_biased, 0)
        self.assertAlmostEqual(sums_biased[0], 0.625, places=5)
        self.assertAlmostEqual(sums_biased[2], 0.600, places=5)

    def test_attention_rollout_and_ear(self) -> None:
        # Matriz de atenção de 2 camadas e 3 tokens
        layer1 = [
            [0.6, 0.2, 0.2],
            [0.3, 0.5, 0.2],
            [0.1, 0.2, 0.7],
        ]
        layer2 = [
            [0.5, 0.3, 0.2],
            [0.2, 0.6, 0.2],
            [0.2, 0.3, 0.5],
        ]
        vec = compute_attention_rollout_vector([layer1, layer2])
        self.assertEqual(len(vec), 3)
        self.assertAlmostEqual(sum(vec), 1.0, places=5)

        ear_balanced = compute_external_attention_ratio([0.2, 0.2], [0.2, 0.2])
        self.assertAlmostEqual(ear_balanced, 0.5, places=5)

        ear_anchored = compute_external_attention_ratio([0.4, 0.4], [0.2, 0.2])
        self.assertAlmostEqual(ear_anchored, 1.0 / 3.0, places=5)

    def test_full_negotiation_episode_and_xai_modules(self) -> None:
        instance = generate_hidden_profile(information_load=16, diversity_ratio=0.50, seed=2)
        result = run_negotiation_episode(
            instance=instance,
            strategy="Disagreement",
            agent_1_weight_w=0.5,
            agent_2_weight_w=1.0,
            edges_per_node_d=2,
            stopping_threshold_gamma=20,
            seed=12,
        )
        self.assertGreater(result.total_turns, 0)
        self.assertEqual(len(result.audit_log), result.total_turns)
        self.assertEqual(len(result.attention_snapshots), result.total_turns)
        self.assertGreater(result.cot_audit_summary.total_anchoring_blocked_turns, 0)
        self.assertLess(
            result.agent_1_coalition_shap.other_to_self_ratio,
            result.agent_2_coalition_shap.other_to_self_ratio,
        )

    def test_factorial_sweep_ancova_and_svg_plots(self) -> None:
        summaries = run_factorial_sweep(
            strategies=("Disagreement", "Random"),
            information_loads=(12, 24),
            anchoring_weights=(1.0, 0.5),
            diversity_ratios=(0.50,),
            episodes_per_cell=4,
            stopping_threshold_gamma=10,
        )
        self.assertEqual(len(summaries), 8)
        ancova = compute_ancova_table(summaries)
        self.assertGreaterEqual(len(ancova), 3)

        instance = generate_hidden_profile(information_load=12, diversity_ratio=0.50, seed=5)
        ep_res = run_negotiation_episode(instance, seed=15)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p, json_p = export_batch_results_to_csv_and_json(summaries, output_dir=tmpdir)
            svg_p1 = render_speed_accuracy_svg(summaries, output_path=Path(tmpdir) / "fig5.svg")
            svg_p2 = render_xai_dashboard_svg(
                ep_res.agent_1_coalition_shap,
                ep_res.agent_2_coalition_shap,
                ep_res.agent_1_final_ear,
                ep_res.agent_2_final_ear,
                output_path=Path(tmpdir) / "xai.svg",
            )
            self.assertTrue(csv_p.exists())
            self.assertTrue(json_p.exists())
            self.assertTrue(svg_p1.exists())
            self.assertTrue(svg_p2.exists())


if __name__ == "__main__":
    unittest.main()
