"""
Gerador Estocástico de Matrizes de Decisão sob o Paradigma de Hidden Profile.

Baseado em van Veen, Kudesia & Heinimann (2020) - Seções II-D e II-E:
- Opções de decisão: {O1, O2, O3}
- Atributos: a_i = [a_i1, a_i2, a_i3], sorteados de U(0, 1) e normalizados (soma = 1.0).
- Divisão entre informações 'common' (conhecidas por ambos) e 'individual' (exclusivas).
- Condição estrita de Hidden Profile diádico (2 agentes):
  * Agente 1 (enviesado) começa preferindo O1 (índice 0) com base em sua memória inicial.
  * Agente 2 (não-enviesado) começa preferindo O2 (índice 1) com base em sua memória inicial.
  * A soma global de todos os atributos aponta para O3 (índice 2) como a decisão ótima real.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random


ALTERNATIVE_NAMES = ("O1", "O2", "O3")


@dataclass(frozen=True)
class Attribute:
    """Representa um único atributo de decisão a_i normalizado."""

    attr_id: str
    scores: Tuple[float, float, float]  # Suporte para (O1, O2, O3), soma == 1.0
    category: str                       # "common" ou "individual"
    owner: Optional[int] = None         # None se "common", 1 ou 2 se "individual"

    @property
    def best_alternative_idx(self) -> int:
        """Retorna o índice da opção (0, 1 ou 2) mais apoiada por este atributo."""
        return max(range(len(self.scores)), key=lambda j: self.scores[j])

    @property
    def best_alternative_name(self) -> str:
        return ALTERNATIVE_NAMES[self.best_alternative_idx]

    def format_scores(self) -> str:
        return f"O1={self.scores[0]:.3f} | O2={self.scores[1]:.3f} | O3={self.scores[2]:.3f}"


@dataclass
class HiddenProfileInstance:
    """Instância completa e validada de um problema Hidden Profile para 2 agentes."""

    information_load: int
    diversity_ratio: float
    all_attributes: List[Attribute]
    agent_1_initial: List[Attribute]
    agent_2_initial: List[Attribute]
    optimal_idx: int = 2  # Por construção, O3 (índice 2) é sempre o ótimo global oculto
    generation_attempts: int = 1

    @property
    def optimal_name(self) -> str:
        return ALTERNATIVE_NAMES[self.optimal_idx]

    def global_cumulative_scores(self) -> Tuple[float, float, float]:
        """Soma de todos os atributos no ambiente (verdade global)."""
        return sum_attribute_scores(self.all_attributes)

    def agent_initial_scores(self, agent_id: int) -> Tuple[float, float, float]:
        """Soma dos atributos iniciais do Agente 1 ou Agente 2."""
        attrs = self.agent_1_initial if agent_id == 1 else self.agent_2_initial
        return sum_attribute_scores(attrs)


def sum_attribute_scores(
    attributes: List[Attribute],
    weights: Optional[List[float]] = None,
) -> Tuple[float, float, float]:
    """Calcula a soma acumulada ponderada dos atributos para (O1, O2, O3)."""
    if not attributes:
        return (0.0, 0.0, 0.0)
    if weights is None:
        weights = [1.0] * len(attributes)

    totals = [0.0, 0.0, 0.0]
    for attr, w in zip(attributes, weights):
        totals[0] += attr.scores[0] * w
        totals[1] += attr.scores[1] * w
        totals[2] += attr.scores[2] * w
    return (totals[0], totals[1], totals[2])


def argmax_scores(scores: Tuple[float, float, float]) -> int:
    """Retorna o índice (0, 1 ou 2) com a maior pontuação acumulada."""
    return max(range(len(scores)), key=lambda j: scores[j])


def compute_attribute_partition(information_load: int, diversity_ratio: float) -> Tuple[int, int]:
    """
    Calcula (n_common, n_individual_per_agent) dado I (carga total) e r (razão individual/total).

    Na simulação com 2 agentes:
    Total de atributos únicos no mundo: I = n_common + 2 * n_individual_per_agent.
    """
    total_individual = round(information_load * diversity_ratio)
    # Garante número par de atributos individuais para dividir igualmente entre os 2 agentes
    if total_individual % 2 != 0:
        total_individual += 1
    n_ind_per_agent = max(1, total_individual // 2)
    n_common = max(1, information_load - 2 * n_ind_per_agent)
    return n_common, n_ind_per_agent


def _sample_normalized_scores(rng: random.Random) -> Tuple[float, float, float]:
    """Sorteia x_ij ~ U(0, 1) e normaliza pela norma L1 para que a soma da linha seja 1.0."""
    raw = [rng.uniform(0.0, 1.0) for _ in range(3)]
    total = sum(raw)
    if total <= 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (raw[0] / total, raw[1] / total, raw[2] / total)


def apply_subjective_noise(
    attr: Attribute,
    epsilon: float,
    rng: random.Random,
) -> Attribute:
    """
    Adiciona ruído de percepção subjetiva epsilon aos scores de um atributo recebido,
    conforme a Tabela I de van Veen et al. (2020):
        x'_ij = clip(x_ij + e_j, 0.001, 0.999), onde e_j ~ U(-epsilon, +epsilon)
        e então renormaliza para que sum(a'_i) == 1.0.
    """
    if epsilon <= 0.0:
        return attr
    perturbed = [
        max(1e-4, min(0.9999, s + rng.uniform(-epsilon, epsilon)))
        for s in attr.scores
    ]
    total = sum(perturbed)
    normed = (perturbed[0] / total, perturbed[1] / total, perturbed[2] / total)
    return Attribute(
        attr_id=attr.attr_id,
        scores=normed,
        category=attr.category,
        owner=attr.owner,
    )


def generate_hidden_profile(
    information_load: int = 16,
    diversity_ratio: float = 0.50,
    seed: Optional[int] = None,
    strict_divergent_starts: bool = True,
    max_attempts: int = 50_000,
) -> HiddenProfileInstance:
    """
    Gera estocasticamente uma matriz de decisão Hidden Profile válida.

    Se `strict_divergent_starts=True`:
      - Agente 1 prefere inicialmente O1 (índice 0)
      - Agente 2 prefere inicialmente O2 (índice 1)
      - A soma completa (Comum + Ind_1 + Ind_2) aponta estritamente para O3 (índice 2)
    Se `strict_divergent_starts=False`:
      - Ambos os agentes preferem opções subótimas (O1 ou O2), enquanto o ótimo global é O3.
    """
    rng = random.Random(seed)
    n_common, n_ind = compute_attribute_partition(information_load, diversity_ratio)
    actual_load = n_common + 2 * n_ind

    for attempt in range(1, max_attempts + 1):
        raw_common = [_sample_normalized_scores(rng) for _ in range(n_common)]
        raw_ind_1 = [_sample_normalized_scores(rng) for _ in range(n_ind)]
        raw_ind_2 = [_sample_normalized_scores(rng) for _ in range(n_ind)]

        # Verifica se os ótimos locais e o ótimo global são distintos (permutando colunas se necessário)
        sum_c = [sum(row[j] for row in raw_common) for j in range(3)]
        sum_1 = [sum_c[j] + sum(row[j] for row in raw_ind_1) for j in range(3)]
        sum_2 = [sum_c[j] + sum(row[j] for row in raw_ind_2) for j in range(3)]
        sum_all = [
            sum_c[j] + sum(row[j] for row in raw_ind_1) + sum(row[j] for row in raw_ind_2)
            for j in range(3)
        ]

        best_1 = max(range(3), key=lambda j: sum_1[j])
        best_2 = max(range(3), key=lambda j: sum_2[j])
        best_all = max(range(3), key=lambda j: sum_all[j])

        # Garante que não há empates técnicos
        if len(set(sum_1)) < 3 or len(set(sum_2)) < 3 or len(set(sum_all)) < 3:
            continue

        if strict_divergent_starts:
            # Precisamos que best_1, best_2 e best_all sejam os 3 índices distintos {0, 1, 2}
            if len({best_1, best_2, best_all}) == 3:
                # Reordenamos as colunas para que best_1 -> 0 (O1), best_2 -> 1 (O2), best_all -> 2 (O3)
                perm = (best_1, best_2, best_all)

                def reorder(s: Tuple[float, float, float]) -> Tuple[float, float, float]:
                    return (s[perm[0]], s[perm[1]], s[perm[2]])

                all_attrs: List[Attribute] = []
                a1_init: List[Attribute] = []
                a2_init: List[Attribute] = []

                idx_counter = 1
                for scores in raw_common:
                    attr = Attribute(
                        attr_id=f"a_{idx_counter}",
                        scores=reorder(scores),
                        category="common",
                        owner=None,
                    )
                    all_attrs.append(attr)
                    a1_init.append(attr)
                    a2_init.append(attr)
                    idx_counter += 1

                for scores in raw_ind_1:
                    attr = Attribute(
                        attr_id=f"a_{idx_counter}",
                        scores=reorder(scores),
                        category="individual",
                        owner=1,
                    )
                    all_attrs.append(attr)
                    a1_init.append(attr)
                    idx_counter += 1

                for scores in raw_ind_2:
                    attr = Attribute(
                        attr_id=f"a_{idx_counter}",
                        scores=reorder(scores),
                        category="individual",
                        owner=2,
                    )
                    all_attrs.append(attr)
                    a2_init.append(attr)
                    idx_counter += 1

                return HiddenProfileInstance(
                    information_load=actual_load,
                    diversity_ratio=diversity_ratio,
                    all_attributes=all_attrs,
                    agent_1_initial=a1_init,
                    agent_2_initial=a2_init,
                    optimal_idx=2,
                    generation_attempts=attempt,
                )
        else:
            # Modo relaxado: basta que nem Agente 1 nem Agente 2 comecem preferindo best_all
            if best_1 != best_all and best_2 != best_all:
                other_indices = [j for j in range(3) if j != best_all]
                perm = (other_indices[0], other_indices[1], best_all)

                def reorder(s: Tuple[float, float, float]) -> Tuple[float, float, float]:
                    return (s[perm[0]], s[perm[1]], s[perm[2]])

                all_attrs = []
                a1_init = []
                a2_init = []
                idx_counter = 1
                for scores in raw_common:
                    attr = Attribute(f"a_{idx_counter}", reorder(scores), "common", None)
                    all_attrs.append(attr)
                    a1_init.append(attr)
                    a2_init.append(attr)
                    idx_counter += 1
                for scores in raw_ind_1:
                    attr = Attribute(f"a_{idx_counter}", reorder(scores), "individual", 1)
                    all_attrs.append(attr)
                    a1_init.append(attr)
                    idx_counter += 1
                for scores in raw_ind_2:
                    attr = Attribute(f"a_{idx_counter}", reorder(scores), "individual", 2)
                    all_attrs.append(attr)
                    a2_init.append(attr)
                    idx_counter += 1

                return HiddenProfileInstance(
                    information_load=actual_load,
                    diversity_ratio=diversity_ratio,
                    all_attributes=all_attrs,
                    agent_1_initial=a1_init,
                    agent_2_initial=a2_init,
                    optimal_idx=2,
                    generation_attempts=attempt,
                )

    raise RuntimeError(
        f"Não foi possível gerar um Hidden Profile estrito após {max_attempts} tentativas "
        f"(I={information_load}, r={diversity_ratio})."
    )
