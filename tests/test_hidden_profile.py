"""
Testes Unitários do Projeto Mínimo: Hidden Profile, Algorithm 1 (Ancoragem), Loop e XAI.
"""

from __future__ import annotations

import unittest

from src.agents.abm_core import ABMAgentCore, update_decision_preference
from src.environment.hidden_profile import (
    Attribute,
    argmax_scores,
    generate_hidden_profile,
    sum_attribute_scores,
)
from src.environment.memory_graph import build_team_memory_graphs
from src.simulation.negotiation_runner import run_negotiation_episode
from src.xai.explainer import compute_attribute_shap_values


class TestHiddenProfileAndNegotiation(unittest.TestCase):
    def test_hidden_profile_generation_guarantees_divergent_optima(self) -> None:
        instance = generate_hidden_profile(information_load=16, diversity_ratio=0.50, seed=123)
        self.assertEqual(len(instance.all_attributes), 16)

        # Cada atributo deve ser normalizado (soma == 1.0)
        for attr in instance.all_attributes:
            self.assertAlmostEqual(sum(attr.scores), 1.0, places=6)

        # Agente 1 começa preferindo O1 (idx 0), Agente 2 prefere O2 (idx 1), verdade global é O3 (idx 2)
        s1 = instance.agent_initial_scores(1)
        s2 = instance.agent_initial_scores(2)
        sg = instance.global_cumulative_scores()

        self.assertEqual(argmax_scores(s1), 0)
        self.assertEqual(argmax_scores(s2), 1)
        self.assertEqual(argmax_scores(sg), 2)

    def test_algorithm_1_bayesian_anchoring_weight(self) -> None:
        a_init = Attribute("a_1", (0.60, 0.20, 0.20), "individual", owner=1)
        a_ext = Attribute("a_2", (0.05, 0.15, 0.80), "individual", owner=2)

        # Sem ancoragem (w=1.0), a soma é O1=0.65, O2=0.35, O3=1.00 -> prefere O3 (índice 2)
        pref_unbiased, sums_unbiased, _, _ = update_decision_preference(
            [a_init], [1.0], new_attribute=a_ext, new_weight=1.0
        )
        self.assertEqual(pref_unbiased, 2)
        self.assertAlmostEqual(sums_unbiased[2], 1.00, places=5)

        # Com ancoragem forte (w=0.5), a soma é O1=0.625, O2=0.275, O3=0.60 -> continua preso em O1 (índice 0)!
        pref_biased, sums_biased, _, _ = update_decision_preference(
            [a_init], [1.0], new_attribute=a_ext, new_weight=0.5
        )
        self.assertEqual(pref_biased, 0)
        self.assertAlmostEqual(sums_biased[0], 0.625, places=5)
        self.assertAlmostEqual(sums_biased[2], 0.600, places=5)

    def test_full_negotiation_episode_and_xai_outputs(self) -> None:
        instance = generate_hidden_profile(information_load=12, diversity_ratio=0.50, seed=7)
        result = run_negotiation_episode(
            instance=instance,
            strategy="Disagreement",
            agent_1_weight_w=0.5,
            agent_2_weight_w=1.0,
            edges_per_node_d=2,
            stopping_threshold_gamma=15,
            seed=99,
        )
        self.assertGreater(result.total_turns, 0)
        self.assertEqual(len(result.audit_log), result.total_turns)
        self.assertIn(result.optimal_choice, ("O1", "O2", "O3"))
        # Verifica se os valores SHAP foram calculados para todos os atributos na memória final
        self.assertGreaterEqual(len(result.agent_1_shap.shap_values_by_attr), len(instance.agent_1_initial))


if __name__ == "__main__":
    unittest.main()
