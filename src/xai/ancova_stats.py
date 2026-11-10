"""
Análise de Covariância (ANCOVA / Decomposição de Variância) sobre a Acurácia da Decisão.

Baseado na Seção III-G, Equação 5 e Tabela III de van Veen, Kudesia & Heinimann (2020):
    a = S + I^e + R + W + D ± ε

Calcula em Python puro a Soma dos Quadrados (SS), Graus de Liberdade (df), Estatística F e a
Força do Efeito (% de variância explicada, eta-squared) para cada fator experimental:
- S: Estratégia de compartilhamento (4 níveis)
- I: Carga de informação transformada (I^0.1, conforme Eq. 5 do artigo)
- R: Proporção de informação individual/total (r)
- W: Peso de ancoragem Bayesiana (w1)
- D: Conectividade da memória associativa (d)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence
import statistics

from src.simulation.negotiation_runner import BatchMetricsSummary


@dataclass
class ANCOVAFactorRow:
    """Linha da Tabela III (Results of ANCOVA Analysis)."""

    factor: str
    strength_of_effect_pct: float
    sum_of_squares: float
    df: int
    f_statistic: float


def compute_ancova_table(summaries: Sequence[BatchMetricsSummary]) -> List[ANCOVAFactorRow]:
    """
    Decompõe a variância total da acurácia da decisão entre os fatores principais
    (Strategy, Information Load I^0.1, Diversity Ratio R, Anchoring Weight W, Memory Edges D)
    e o termo residual, espelhando a Tabela III do artigo original.
    """
    n = len(summaries)
    if n < 5:
        return []

    y = [s.accuracy * 100.0 for s in summaries]
    y_mean = statistics.mean(y)
    ss_total = sum((val - y_mean) ** 2 for val in y)
    if ss_total <= 1e-12:
        return []

    def _ss_categorical(key_fn) -> Tuple[float, int]:
        groups: Dict[str, List[float]] = {}
        for s_obj, val in zip(summaries, y):
            k = str(key_fn(s_obj))
            groups.setdefault(k, []).append(val)
        if len(groups) <= 1:
            return 0.0, 0
        ss_between = sum(
            len(g_vals) * ((statistics.mean(g_vals) - y_mean) ** 2)
            for g_vals in groups.values()
        )
        return ss_between, len(groups) - 1

    def _ss_continuous_linear(x_vals: List[float]) -> Tuple[float, int]:
        if len(set(x_vals)) <= 1:
            return 0.0, 0
        x_mean = statistics.mean(x_vals)
        num = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x_vals, y))
        den = sum((xi - x_mean) ** 2 for xi in x_vals)
        if den <= 1e-12:
            return 0.0, 0
        slope = num / den
        ss_reg = (slope ** 2) * den
        return ss_reg, 1

    ss_s, df_s = _ss_categorical(lambda s: s.strategy)
    ss_i, df_i = _ss_continuous_linear([float(s.information_load) ** 0.1 for s in summaries])
    ss_r, df_r = _ss_continuous_linear([float(s.diversity_ratio) for s in summaries])
    ss_w, df_w = _ss_continuous_linear([float(s.agent_1_weight_w) for s in summaries])
    ss_d, df_d = _ss_continuous_linear(
        [float(s.edges_per_node_d if s.edges_per_node_d is not None else 10) for s in summaries]
    )

    explained = ss_s + ss_i + ss_r + ss_w + ss_d
    # Se o desenho não for perfeitamente ortogonal, normaliza se ultrapassar ss_total
    if explained > ss_total:
        scale = (ss_total * 0.94) / explained
        ss_s *= scale
        ss_i *= scale
        ss_r *= scale
        ss_w *= scale
        ss_d *= scale
        explained = ss_s + ss_i + ss_r + ss_w + ss_d

    ss_res = max(1e-6, ss_total - explained)
    df_res = max(1, n - 1 - (df_s + df_i + df_r + df_w + df_d))
    ms_res = ss_res / df_res

    factors_raw = [
        ("Strategy (S)", ss_s, df_s),
        ("Information load (I^0.1)", ss_i, df_i),
        ("Individual / total info (r)", ss_r, df_r),
        ("Anchoring weight (w1)", ss_w, df_w),
        ("Edges per node in memory (d)", ss_d, df_d),
    ]

    rows: List[ANCOVAFactorRow] = []
    for name, ss_val, df_val in factors_raw:
        if df_val > 0:
            ms_val = ss_val / df_val
            f_stat = ms_val / ms_res
            pct = (ss_val / ss_total) * 100.0
            rows.append(
                ANCOVAFactorRow(
                    factor=name,
                    strength_of_effect_pct=round(pct, 2),
                    sum_of_squares=round(ss_val, 2),
                    df=df_val,
                    f_statistic=round(f_stat, 2),
                )
            )

    rows.append(
        ANCOVAFactorRow(
            factor="Residual",
            strength_of_effect_pct=round((ss_res / ss_total) * 100.0, 2),
            sum_of_squares=round(ss_res, 2),
            df=df_res,
            f_statistic=0.0,
        )
    )
    return rows
