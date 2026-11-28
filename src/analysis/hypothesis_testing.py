"""
Verificação Formal de Pressupostos e Testes de Hipótese para Amostras Independentes.

Implementa:
1. Diagnóstico de normalidade por grupo (Shapiro-Wilk, D'Agostino-Pearson K², Anderson-Darling,
   assimetria e curtose em excesso).
2. Teste de homogeneidade de variâncias (Levene centrado na mediana).
3. Comparação de médias / localização para amostras independentes:
   - Teste t de Welch (com graus de liberdade de Welch-Satterthwaite e IC 95%)
   - Teste t de Student (referência homocedástica)
   - Teste de Mann-Whitney U (não-paramétrico) + Cliff's delta + rank-biserial r
   - Bootstrap BCa/Percentil (10.000 reamostras) e Teste de Permutação (10.000 permutações)
   - Seleção fundamentada do teste mais adequado conforme atendimento aos pressupostos
4. Comparação do resultado final da negociação:
   - Binário (consenso ótimo O3): Teste Exato de Fisher, Qui-Quadrado, Z de duas proporções,
     IC 95% de Newcombe-Wilson, Odds Ratio, Cohen's h e Welch de referência
   - Multiclasse (2xK): Qui-Quadrado de Independência + V de Cramér
5. Correção para múltiplas comparações (Holm-Bonferroni e Benjamini-Hochberg FDR).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportion_confint, proportions_ztest


OUTCOME_CATEGORIES = (
    "optimal_consensus",
    "suboptimal_consensus_O1",
    "suboptimal_consensus_O2",
    "deadlock_stagnation",
    "max_turns_reached",
)


def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def assess_group_distribution(values: Sequence[float] | np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """Calcula estatísticas descritivas e testes formais de normalidade para um grupo."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)

    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "sem": None,
            "median": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "min": None,
            "max": None,
            "skewness": None,
            "excess_kurtosis": None,
            "is_constant": True,
            "shapiro_w": None,
            "shapiro_p": None,
            "dagostino_k2": None,
            "dagostino_p": None,
            "anderson_stat": None,
            "anderson_crit_5pct": None,
            "anderson_rejects_normal": None,
            "is_approx_normal": False,
        }

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem_val = float(std_val / math.sqrt(n)) if n > 1 else 0.0
    q1, med, q3 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
    iqr_val = float(q3 - q1)
    is_constant = std_val < 1e-12

    if is_constant:
        skew_val = 0.0
        kurt_val = 0.0
        shapiro_w, shapiro_p = None, None
        dagostino_k2, dagostino_p = None, None
        anderson_stat, anderson_crit, anderson_reject = None, None, None
        is_approx_normal = False
    else:
        skew_val = _clean_float(stats.skew(arr, bias=False))
        kurt_val = _clean_float(stats.kurtosis(arr, fisher=True, bias=False))

        if 3 <= n <= 5000:
            sw = stats.shapiro(arr)
            shapiro_w = _clean_float(sw.statistic)
            shapiro_p = _clean_float(sw.pvalue)
        else:
            shapiro_w, shapiro_p = None, None

        if n >= 8:
            dag = stats.normaltest(arr)
            dagostino_k2 = _clean_float(dag.statistic)
            dagostino_p = _clean_float(dag.pvalue)
        else:
            dagostino_k2, dagostino_p = None, None

        if n >= 5:
            try:
                ad = stats.anderson(arr, dist="norm", method="interpolate")
                anderson_stat = _clean_float(ad.statistic)
                ad_p = _clean_float(ad.pvalue)
                anderson_crit = None
                anderson_reject = bool(ad_p < alpha) if ad_p is not None else None
            except TypeError:
                ad = stats.anderson(arr, dist="norm")
                anderson_stat = _clean_float(ad.statistic)
                sig_levels = list(getattr(ad, "significance_level", []))
                crit_vals = list(getattr(ad, "critical_values", []))
                if 5.0 in sig_levels:
                    idx_5 = sig_levels.index(5.0)
                    anderson_crit = _clean_float(crit_vals[idx_5])
                elif len(crit_vals) >= 3:
                    anderson_crit = _clean_float(crit_vals[2])
                else:
                    anderson_crit = None
                anderson_reject = (
                    bool(anderson_stat > anderson_crit)
                    if (anderson_stat is not None and anderson_crit is not None)
                    else None
                )
        else:
            anderson_stat, anderson_crit, anderson_reject = None, None, None

        sw_ok = (shapiro_p is not None) and (shapiro_p >= alpha)
        dag_ok = (dagostino_p is None) or (dagostino_p >= alpha)
        skew_ok = (skew_val is not None) and (abs(skew_val) < 1.0)
        is_approx_normal = bool(sw_ok and dag_ok and skew_ok)

    return {
        "n": n,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "sem": round(sem_val, 4),
        "median": round(med, 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr_val, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "skewness": round(skew_val, 4) if skew_val is not None else None,
        "excess_kurtosis": round(kurt_val, 4) if kurt_val is not None else None,
        "is_constant": is_constant,
        "shapiro_w": round(shapiro_w, 5) if shapiro_w is not None else None,
        "shapiro_p": round(shapiro_p, 6) if shapiro_p is not None else None,
        "dagostino_k2": round(dagostino_k2, 4) if dagostino_k2 is not None else None,
        "dagostino_p": round(dagostino_p, 6) if dagostino_p is not None else None,
        "anderson_stat": round(anderson_stat, 5) if anderson_stat is not None else None,
        "anderson_crit_5pct": round(anderson_crit, 5) if anderson_crit is not None else None,
        "anderson_rejects_normal": anderson_reject,
        "is_approx_normal": is_approx_normal,
    }


def _compute_cliffs_delta(x_treat: np.ndarray, x_ctrl: np.ndarray) -> float:
    """Calcula Cliff's delta exato P(X_treat > X_ctrl) - P(X_treat < X_ctrl)."""
    diff_matrix = x_treat[:, None] - x_ctrl[None, :]
    n_gt = int(np.sum(diff_matrix > 0))
    n_lt = int(np.sum(diff_matrix < 0))
    return float((n_gt - n_lt) / (x_treat.size * x_ctrl.size))


def _bootstrap_mean_diff(
    ctrl: np.ndarray,
    treat: np.ndarray,
    n_boot: int,
    alpha: float,
    seed: int,
) -> Tuple[Optional[float], Optional[float], str]:
    """Calcula IC bootstrap (BCa quando viável, fallback percentil) para mean(treat) - mean(ctrl)."""
    if np.std(ctrl) < 1e-12 and np.std(treat) < 1e-12:
        diff = float(np.mean(treat) - np.mean(ctrl))
        return diff, diff, "degenerate_constant"

    rng = np.random.default_rng(seed)
    try:
        res = stats.bootstrap(
            (treat, ctrl),
            statistic=lambda t, c, axis=-1: np.mean(t, axis=axis) - np.mean(c, axis=axis),
            n_resamples=n_boot,
            confidence_level=1.0 - alpha,
            method="BCa",
            random_state=rng,
        )
        lo = _clean_float(res.confidence_interval.low)
        hi = _clean_float(res.confidence_interval.high)
        if lo is not None and hi is not None:
            return lo, hi, "BCa"
    except Exception:
        pass

    # Fallback: Bootstrap percentil vetorizado
    rng_fb = np.random.default_rng(seed)
    idx_t = rng_fb.integers(0, treat.size, size=(n_boot, treat.size))
    idx_c = rng_fb.integers(0, ctrl.size, size=(n_boot, ctrl.size))
    diffs = treat[idx_t].mean(axis=1) - ctrl[idx_c].mean(axis=1)
    lo = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi, "percentile"


def _permutation_mean_diff(
    ctrl: np.ndarray,
    treat: np.ndarray,
    n_perm: int,
    seed: int,
) -> float:
    """Teste de permutação bilateral para diferença de médias (tratamento - controle)."""
    obs_abs = abs(float(np.mean(treat) - np.mean(ctrl)))
    if obs_abs < 1e-12 and np.std(ctrl) < 1e-12 and np.std(treat) < 1e-12:
        return 1.0
    combined = np.concatenate([treat, ctrl])
    n_t = treat.size
    rng = np.random.default_rng(seed)

    # Permutações vetorizadas em blocos para velocidade e baixo uso de memória
    count_extreme = 0
    batch_size = min(2000, n_perm)
    done = 0
    total_sum = float(np.sum(combined))
    n_total = combined.size
    n_c = n_total - n_t

    while done < n_perm:
        cur = min(batch_size, n_perm - done)
        # Gera índices aleatórios por linha usando argsort de ruído uniforme
        keys = rng.random((cur, n_total))
        perm_idx = np.argpartition(keys, n_t, axis=1)[:, :n_t]
        sum_t = combined[perm_idx].sum(axis=1)
        mean_t = sum_t / n_t
        mean_c = (total_sum - sum_t) / n_c
        perm_abs = np.abs(mean_t - mean_c)
        count_extreme += int(np.sum(perm_abs >= obs_abs - 1e-12))
        done += cur

    return float((count_extreme + 1) / (n_perm + 1))


def compare_independent_continuous(
    control: Sequence[float] | np.ndarray,
    treatment: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Executa diagnóstico de pressupostos e bateria inferencial para diferença de médias/localização
    entre duas amostras independentes (Tratamento vs. Controle).
    """
    ctrl = np.asarray(control, dtype=float)
    ctrl = ctrl[~np.isnan(ctrl)]
    treat = np.asarray(treatment, dtype=float)
    treat = treat[~np.isnan(treat)]

    ctrl_desc = assess_group_distribution(ctrl, alpha=alpha)
    treat_desc = assess_group_distribution(treat, alpha=alpha)

    if ctrl.size < 5 or treat.size < 5:
        return {
            "status": "insufficient_sample_size",
            "control_desc": ctrl_desc,
            "treatment_desc": treat_desc,
            "mean_diff": (
                round(float(np.mean(treat) - np.mean(ctrl)), 4)
                if (ctrl.size > 0 and treat.size > 0)
                else None
            ),
            "median_diff": (
                round(float(np.median(treat) - np.median(ctrl)), 4)
                if (ctrl.size > 0 and treat.size > 0)
                else None
            ),
            "levene_stat": None,
            "levene_p": None,
            "homoscedastic": None,
            "variance_ratio_t_over_c": None,
            "welch_t": None,
            "welch_df": None,
            "welch_p": None,
            "welch_ci_low": None,
            "welch_ci_high": None,
            "student_t": None,
            "student_df": None,
            "student_p": None,
            "mann_whitney_u": None,
            "mann_whitney_p": None,
            "permutation_p": None,
            "bootstrap_ci_low": None,
            "bootstrap_ci_high": None,
            "bootstrap_method": None,
            "cohens_d": None,
            "hedges_g": None,
            "cliffs_delta": None,
            "rank_biserial_r": None,
            "statistical_power": None,
            "welch_assumptions_met": False,
            "recommended_test": "N/A (n < 5 em ao menos um grupo)",
            "recommended_p_value": None,
            "sensitivity_agreement": None,
            "decision_rationale": "Tamanho amostral insuficiente (n < 5) após condicionamento.",
        }

    n_c = int(ctrl.size)
    n_t = int(treat.size)
    mean_c = float(np.mean(ctrl))
    mean_t = float(np.mean(treat))
    mean_diff = mean_t - mean_c
    median_diff = float(np.median(treat) - np.median(ctrl))

    var_c = float(np.var(ctrl, ddof=1))
    var_t = float(np.var(treat, ddof=1))
    var_ratio = _clean_float(var_t / var_c) if var_c > 1e-12 else None

    # Homogeneidade de variâncias (Levene centrado na mediana)
    if ctrl_desc["is_constant"] and treat_desc["is_constant"]:
        levene_stat, levene_p = 0.0, 1.0
    else:
        lev = stats.levene(treat, ctrl, center="median")
        levene_stat = _clean_float(lev.statistic)
        levene_p = _clean_float(lev.pvalue)
    homoscedastic = bool(levene_p is not None and levene_p >= alpha)

    # Teste t de Welch e Student
    se_welch = math.sqrt((var_t / n_t) + (var_c / n_c))
    if se_welch < 1e-12:
        if abs(mean_diff) < 1e-12:
            welch_t, welch_p, welch_df = 0.0, 1.0, float(n_t + n_c - 2)
            welch_ci_low, welch_ci_high = 0.0, 0.0
            student_t, student_p = 0.0, 1.0
        else:
            welch_t = math.copysign(float("inf"), mean_diff)
            welch_p = 0.0
            welch_df = float(n_t + n_c - 2)
            welch_ci_low, welch_ci_high = mean_diff, mean_diff
            student_t, student_p = welch_t, 0.0
    else:
        wt = stats.ttest_ind(treat, ctrl, equal_var=False)
        welch_t = _clean_float(wt.statistic)
        welch_p = _clean_float(wt.pvalue)
        num_df = ((var_t / n_t) + (var_c / n_c)) ** 2
        den_df = ((var_t / n_t) ** 2) / (n_t - 1) + ((var_c / n_c) ** 2) / (n_c - 1)
        welch_df = float(num_df / den_df) if den_df > 1e-12 else float(n_t + n_c - 2)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=welch_df))
        welch_ci_low = mean_diff - t_crit * se_welch
        welch_ci_high = mean_diff + t_crit * se_welch

        st = stats.ttest_ind(treat, ctrl, equal_var=True)
        student_t = _clean_float(st.statistic)
        student_p = _clean_float(st.pvalue)

    student_df = float(n_t + n_c - 2)

    # Mann-Whitney U e tamanhos de efeito ordinais
    mw = stats.mannwhitneyu(treat, ctrl, alternative="two-sided")
    mw_u = _clean_float(mw.statistic)
    mw_p = _clean_float(mw.pvalue)
    rank_biserial = float((2.0 * mw_u) / (n_t * n_c) - 1.0) if mw_u is not None else 0.0
    cliffs_delta = _compute_cliffs_delta(treat, ctrl)

    # Bootstrap + Permutação
    boot_lo, boot_hi, boot_method = _bootstrap_mean_diff(
        ctrl, treat, n_boot=n_boot, alpha=alpha, seed=seed
    )
    perm_p = _permutation_mean_diff(ctrl, treat, n_perm=n_perm, seed=seed + 17)

    # Cohen's d, Hedges' g e Poder Estatístico
    sp_sq = (((n_t - 1) * var_t) + ((n_c - 1) * var_c)) / max(1, (n_t + n_c - 2))
    sp = math.sqrt(max(0.0, sp_sq))
    if sp > 1e-12:
        cohens_d = float(mean_diff / sp)
        j_corr = 1.0 - (3.0 / (4.0 * (n_t + n_c) - 9.0))
        hedges_g = float(cohens_d * j_corr)
        try:
            if abs(cohens_d) > 1e-6:
                power_val = float(
                    TTestIndPower().solve_power(
                        effect_size=abs(cohens_d),
                        nobs1=n_c,
                        ratio=n_t / n_c,
                        alpha=alpha,
                        alternative="two-sided",
                    )
                )
            else:
                power_val = alpha
        except Exception:
            power_val = None
    else:
        cohens_d = 0.0
        hedges_g = 0.0
        power_val = None

    both_normal = bool(ctrl_desc["is_approx_normal"] and treat_desc["is_approx_normal"])
    if both_normal:
        welch_assumptions_met = True
        if homoscedastic:
            recommended_test = "Teste t de Welch (normalidade e homocedasticidade atendidas)"
            rationale = (
                "Ambos os grupos apresentaram aproximação normal (Shapiro-Wilk p >= 0.05, |assimetria| < 1) "
                "e variâncias homogêneas (Levene p >= 0.05). O Teste t de Welch é adotado como padrão robusto "
                "com plena concordância frente ao Teste t de Student."
            )
        else:
            recommended_test = "Teste t de Welch (normalidade atendida, variâncias heterogêneas)"
            rationale = (
                "Ambos os grupos apresentaram aproximação normal, porém com heterocedasticidade detectada pelo "
                "teste de Levene (p < 0.05), tornando o Teste t de Welch a escolha exata."
            )
        recommended_p = welch_p
    else:
        welch_assumptions_met = False
        recommended_test = "Mann-Whitney U + Bootstrap/Permutação (Welch como sensibilidade)"
        rationale = (
            "Pelo menos um grupo violou os pressupostos de normalidade (Shapiro-Wilk/D'Agostino p < 0.05, "
            "|assimetria| >= 1 ou censura/constância). Adota-se Mann-Whitney U e inferência por "
            "Permutação/Bootstrap como primários, mantendo o Teste de Welch como análise de sensibilidade via TCL."
        )
        recommended_p = mw_p

    # Verifica concordância entre Welch, Mann-Whitney e Permutação ao nível alpha
    if welch_p is not None and mw_p is not None:
        sig_w = welch_p < alpha
        sig_mw = mw_p < alpha
        sig_pm = perm_p < alpha
        sensitivity_agreement = (sig_w == sig_mw == sig_pm)
    else:
        sensitivity_agreement = None

    return {
        "status": "ok",
        "control_desc": ctrl_desc,
        "treatment_desc": treat_desc,
        "mean_diff": round(mean_diff, 4),
        "median_diff": round(median_diff, 4),
        "levene_stat": round(levene_stat, 4) if levene_stat is not None else None,
        "levene_p": round(levene_p, 6) if levene_p is not None else None,
        "homoscedastic": homoscedastic,
        "variance_ratio_t_over_c": round(var_ratio, 4) if var_ratio is not None else None,
        "welch_t": round(welch_t, 4) if (welch_t is not None and math.isfinite(welch_t)) else welch_t,
        "welch_df": round(welch_df, 2) if welch_df is not None else None,
        "welch_p": round(welch_p, 6) if welch_p is not None else None,
        "welch_ci_low": round(welch_ci_low, 4) if welch_ci_low is not None else None,
        "welch_ci_high": round(welch_ci_high, 4) if welch_ci_high is not None else None,
        "student_t": round(student_t, 4) if (student_t is not None and math.isfinite(student_t)) else student_t,
        "student_df": round(student_df, 2),
        "student_p": round(student_p, 6) if student_p is not None else None,
        "mann_whitney_u": round(mw_u, 2) if mw_u is not None else None,
        "mann_whitney_p": round(mw_p, 6) if mw_p is not None else None,
        "permutation_p": round(perm_p, 6),
        "bootstrap_ci_low": round(boot_lo, 4) if boot_lo is not None else None,
        "bootstrap_ci_high": round(boot_hi, 4) if boot_hi is not None else None,
        "bootstrap_method": boot_method,
        "cohens_d": round(cohens_d, 4),
        "hedges_g": round(hedges_g, 4),
        "cliffs_delta": round(cliffs_delta, 4),
        "rank_biserial_r": round(rank_biserial, 4),
        "statistical_power": round(power_val, 4) if power_val is not None else None,
        "welch_assumptions_met": welch_assumptions_met,
        "recommended_test": recommended_test,
        "recommended_p_value": round(recommended_p, 6) if recommended_p is not None else None,
        "sensitivity_agreement": sensitivity_agreement,
        "decision_rationale": rationale,
    }


def _newcombe_wilson_diff_ci(
    k_t: int, n_t: int, k_c: int, n_c: int, alpha: float = 0.05
) -> Tuple[float, float]:
    """Calcula IC de Newcombe-Wilson para diferença de proporções p_treat - p_ctrl."""
    l_t, u_t = proportion_confint(k_t, n_t, alpha=alpha, method="wilson")
    l_c, u_c = proportion_confint(k_c, n_c, alpha=alpha, method="wilson")
    p_t = k_t / n_t
    p_c = k_c / n_c
    diff = p_t - p_c
    delta_low = math.sqrt((p_t - l_t) ** 2 + (u_c - p_c) ** 2)
    delta_high = math.sqrt((u_t - p_t) ** 2 + (p_c - l_c) ** 2)
    return max(-1.0, diff - delta_low), min(1.0, diff + delta_high)


def compare_final_outcomes(df_scenario: pd.DataFrame, alpha: float = 0.05) -> Dict[str, Any]:
    """
    Analisa a variável principal 'resultado final da negociação' sob duas lentes:
    1. Desfecho binário (`reached_optimal_consensus`: O3 alcançado vs. falha).
    2. Distribuição categórica completa (`final_outcome` 2xK).
    """
    ctrl_df = df_scenario[df_scenario["group"] == "control"]
    treat_df = df_scenario[df_scenario["group"] == "treatment"]

    n_c = int(len(ctrl_df))
    n_t = int(len(treat_df))
    k_c = int(ctrl_df["reached_optimal_consensus"].sum())
    k_t = int(treat_df["reached_optimal_consensus"].sum())

    p_c = k_c / n_c if n_c > 0 else 0.0
    p_t = k_t / n_t if n_t > 0 else 0.0
    diff_p = p_t - p_c

    ci_c_lo, ci_c_hi = proportion_confint(k_c, n_c, alpha=alpha, method="wilson")
    ci_t_lo, ci_t_hi = proportion_confint(k_t, n_t, alpha=alpha, method="wilson")
    nw_lo, nw_hi = _newcombe_wilson_diff_ci(k_t, n_t, k_c, n_c, alpha=alpha)

    # Teste Exato de Fisher
    table_2x2 = np.array([[k_t, n_t - k_t], [k_c, n_c - k_c]], dtype=int)
    _, fisher_p = stats.fisher_exact(table_2x2, alternative="two-sided")

    # Qui-Quadrado e Z de duas proporções (quando há variação nos desfechos)
    if (k_t + k_c) == 0 or ((n_t - k_t) + (n_c - k_c)) == 0:
        chi2_bin, chi2_bin_p = 0.0, 1.0
        z_stat, z_p = 0.0, 1.0
    else:
        chi2_res = stats.chi2_contingency(table_2x2, correction=False)
        chi2_bin = float(chi2_res.statistic)
        chi2_bin_p = float(chi2_res.pvalue)
        z_s, z_pv = proportions_ztest([k_t, k_c], [n_t, n_c])
        z_stat = _clean_float(z_s)
        z_p = _clean_float(z_pv)

    # Welch na variável indicadora 0/1 (referência comparativa)
    if np.std(treat_df["reached_optimal_consensus"]) < 1e-12 and np.std(ctrl_df["reached_optimal_consensus"]) < 1e-12:
        welch_bin_t, welch_bin_p = 0.0, 1.0
    else:
        wt_bin = stats.ttest_ind(
            treat_df["reached_optimal_consensus"].to_numpy(dtype=float),
            ctrl_df["reached_optimal_consensus"].to_numpy(dtype=float),
            equal_var=False,
        )
        welch_bin_t = _clean_float(wt_bin.statistic)
        welch_bin_p = _clean_float(wt_bin.pvalue)

    # Odds Ratio (Haldane-Anscombe +0.5 se houver célula nula)
    a, b, c, d = k_t, n_t - k_t, k_c, n_c - k_c
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_corrected = True
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        or_corrected = False
    odds_ratio = (aa * dd) / (bb * cc)
    se_log_or = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    or_ci_low = math.exp(math.log(odds_ratio) - z_crit * se_log_or)
    or_ci_high = math.exp(math.log(odds_ratio) + z_crit * se_log_or)

    # Cohen's h
    cohens_h = 2.0 * math.asin(math.sqrt(p_t)) - 2.0 * math.asin(math.sqrt(p_c))

    # Tabela 2 x K multiclasse
    ctrl_counts = {cat: int((ctrl_df["final_outcome"] == cat).sum()) for cat in OUTCOME_CATEGORIES}
    treat_counts = {cat: int((treat_df["final_outcome"] == cat).sum()) for cat in OUTCOME_CATEGORIES}
    active_cats = [cat for cat in OUTCOME_CATEGORIES if (ctrl_counts[cat] + treat_counts[cat]) > 0]

    if len(active_cats) >= 2:
        cont = np.array(
            [[treat_counts[cat] for cat in active_cats], [ctrl_counts[cat] for cat in active_cats]],
            dtype=int,
        )
        chi_mc = stats.chi2_contingency(cont, correction=False)
        mc_chi2 = float(chi_mc.statistic)
        mc_p = float(chi_mc.pvalue)
        mc_dof = int(chi_mc.dof)
        min_exp = float(np.min(chi_mc.expected_freq))
        n_tot = int(np.sum(cont))
        k_dim = min(cont.shape) - 1
        cramers_v = math.sqrt(mc_chi2 / (n_tot * max(1, k_dim))) if n_tot > 0 else 0.0
    else:
        mc_chi2, mc_p, mc_dof, min_exp, cramers_v = 0.0, 1.0, 0, float(n_c), 0.0

    # Bias Pull Rate (consenso subótimo em O1)
    bp_c = int(ctrl_df["bias_pull_o1"].sum()) / max(1, n_c)
    bp_t = int(treat_df["bias_pull_o1"].sum()) / max(1, n_t)

    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "control_optimal_count": k_c,
        "treatment_optimal_count": k_t,
        "control_optimal_rate": round(p_c, 4),
        "treatment_optimal_rate": round(p_t, 4),
        "control_optimal_ci_low": round(float(ci_c_lo), 4),
        "control_optimal_ci_high": round(float(ci_c_hi), 4),
        "treatment_optimal_ci_low": round(float(ci_t_lo), 4),
        "treatment_optimal_ci_high": round(float(ci_t_hi), 4),
        "diff_optimal_rate": round(diff_p, 4),
        "diff_optimal_ci_low": round(nw_lo, 4),
        "diff_optimal_ci_high": round(nw_hi, 4),
        "fisher_p": round(float(fisher_p), 6),
        "chi2_binary_stat": round(chi2_bin, 4),
        "chi2_binary_p": round(chi2_bin_p, 6),
        "z_prop_stat": round(z_stat, 4) if z_stat is not None else None,
        "z_prop_p": round(z_p, 6) if z_p is not None else None,
        "welch_binary_t": round(welch_bin_t, 4) if welch_bin_t is not None else None,
        "welch_binary_p": round(welch_bin_p, 6) if welch_bin_p is not None else None,
        "odds_ratio": round(odds_ratio, 4),
        "odds_ratio_ci_low": round(or_ci_low, 4),
        "odds_ratio_ci_high": round(or_ci_high, 4),
        "odds_ratio_haldane_corrected": or_corrected,
        "cohens_h": round(cohens_h, 4),
        "control_bias_pull_o1_rate": round(bp_c, 4),
        "treatment_bias_pull_o1_rate": round(bp_t, 4),
        "control_outcome_counts": ctrl_counts,
        "treatment_outcome_counts": treat_counts,
        "multiclass_chi2": round(mc_chi2, 4),
        "multiclass_dof": mc_dof,
        "multiclass_p": round(mc_p, 6),
        "multiclass_min_expected": round(min_exp, 2),
        "cramers_v": round(cramers_v, 4),
    }


def _apply_mtc_column(p_values: Sequence[Optional[float]]) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Aplica Holm-Bonferroni e Benjamini-Hochberg (FDR) preservando posições None."""
    valid_indices = [i for i, p in enumerate(p_values) if p is not None]
    holm_out: List[Optional[float]] = [None] * len(p_values)
    fdr_out: List[Optional[float]] = [None] * len(p_values)

    if not valid_indices:
        return holm_out, fdr_out

    raw = [float(p_values[i]) for i in valid_indices]
    _, adj_holm, _, _ = multipletests(raw, method="holm")
    _, adj_fdr, _, _ = multipletests(raw, method="fdr_bh")

    for pos, idx in enumerate(valid_indices):
        holm_out[idx] = round(float(adj_holm[pos]), 6)
        fdr_out[idx] = round(float(adj_fdr[pos]), 6)

    return holm_out, fdr_out


def analyze_all_scenarios(
    df_episodes: pd.DataFrame,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    master_seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Consolida a análise inferencial completa de todos os cenários do estudo multiparâmetro,
    incluindo correções de múltiplas comparações (Holm-Bonferroni e FDR).
    """
    scenario_ids = list(dict.fromkeys(df_episodes["scenario_id"].tolist()))
    results: List[Dict[str, Any]] = []

    for idx, sid in enumerate(scenario_ids):
        sub = df_episodes[df_episodes["scenario_id"] == sid]
        first = sub.iloc[0]

        ctrl_turns = sub[sub["group"] == "control"]["total_turns"].to_numpy(dtype=float)
        treat_turns = sub[sub["group"] == "treatment"]["total_turns"].to_numpy(dtype=float)

        ctrl_opt_turns = (
            sub[(sub["group"] == "control") & (sub["reached_optimal_consensus"] == 1)]["turns_to_optimal_consensus"]
            .dropna()
            .to_numpy(dtype=float)
        )
        treat_opt_turns = (
            sub[(sub["group"] == "treatment") & (sub["reached_optimal_consensus"] == 1)]["turns_to_optimal_consensus"]
            .dropna()
            .to_numpy(dtype=float)
        )

        ctrl_cov = sub[sub["group"] == "control"]["information_coverage"].to_numpy(dtype=float)
        treat_cov = sub[sub["group"] == "treatment"]["information_coverage"].to_numpy(dtype=float)
        ctrl_blk = sub[sub["group"] == "control"]["anchoring_blocked_turns"].to_numpy(dtype=float)
        treat_blk = sub[sub["group"] == "treatment"]["anchoring_blocked_turns"].to_numpy(dtype=float)

        total_turns_test = compare_independent_continuous(
            ctrl_turns, treat_turns, alpha=alpha, n_boot=n_boot, n_perm=n_perm, seed=master_seed + idx * 100
        )
        opt_turns_test = compare_independent_continuous(
            ctrl_opt_turns, treat_opt_turns, alpha=alpha, n_boot=n_boot, n_perm=n_perm, seed=master_seed + idx * 100 + 33
        )
        outcomes_test = compare_final_outcomes(sub, alpha=alpha)

        results.append(
            {
                "scenario_id": sid,
                "scenario_name": str(first["scenario_name"]),
                "category": str(first["category"]),
                "is_primary": bool(first["is_primary"]),
                "strategy": str(first["strategy"]),
                "information_load": int(first["information_load"]),
                "diversity_ratio": float(first["diversity_ratio"]),
                "edges_per_node_d": None if pd.isna(first["edges_per_node_d"]) else int(first["edges_per_node_d"]),
                "noise_epsilon": float(first["noise_epsilon"]),
                "control_w1": float(sub[sub["group"] == "control"]["agent_1_weight_w"].iloc[0]),
                "treatment_w1": float(sub[sub["group"] == "treatment"]["agent_1_weight_w"].iloc[0]),
                "total_turns_test": total_turns_test,
                "optimal_turns_test": opt_turns_test,
                "outcomes_test": outcomes_test,
                "secondary_metrics": {
                    "control_mean_coverage": round(float(np.mean(ctrl_cov)), 4),
                    "treatment_mean_coverage": round(float(np.mean(treat_cov)), 4),
                    "control_mean_blocked_turns": round(float(np.mean(ctrl_blk)), 4),
                    "treatment_mean_blocked_turns": round(float(np.mean(treat_blk)), 4),
                },
            }
        )

    # Correções de múltiplas comparações ao longo dos cenários
    rec_p_list = [r["total_turns_test"]["recommended_p_value"] for r in results]
    welch_p_list = [r["total_turns_test"]["welch_p"] for r in results]
    fisher_p_list = [r["outcomes_test"]["fisher_p"] for r in results]

    rec_holm, rec_fdr = _apply_mtc_column(rec_p_list)
    welch_holm, welch_fdr = _apply_mtc_column(welch_p_list)
    fisher_holm, fisher_fdr = _apply_mtc_column(fisher_p_list)

    for i, r in enumerate(results):
        r["total_turns_test"]["recommended_p_holm"] = rec_holm[i]
        r["total_turns_test"]["recommended_p_fdr"] = rec_fdr[i]
        r["total_turns_test"]["welch_p_holm"] = welch_holm[i]
        r["total_turns_test"]["welch_p_fdr"] = welch_fdr[i]
        r["outcomes_test"]["fisher_p_holm"] = fisher_holm[i]
        r["outcomes_test"]["fisher_p_fdr"] = fisher_fdr[i]

    return results
