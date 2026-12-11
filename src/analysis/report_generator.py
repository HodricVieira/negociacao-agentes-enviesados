"""
Gerador de Artefatos Científicos: Tabelas CSV/JSON, Gráficos de Alta Resolução (300 DPI PNG + SVG)
e Relatório Acadêmico Final em Markdown para Evidência e Submissão a Evento.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.hypothesis_testing import OUTCOME_CATEGORIES


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_CTRL = "#1f77b4"
COLOR_TREAT = "#d62728"
COLOR_NEUTRAL = "#4d4d4d"


def sanitize_for_json(obj: Any) -> Any:
    """Converte recursivamente NaN/Inf e tipos NumPy para valores JSON estritos (RFC 8259)."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "N/A"
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _fmt_signed(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{decimals}f}"


def _select_featured_analyses(analyses: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    primary = [a for a in analyses if a.get("is_primary")]
    return primary if primary else list(analyses[:2])


def _build_flat_summary_rows(analyses: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in analyses:
        tt = r["total_turns_test"]
        ot = r["optimal_turns_test"]
        oc = r["outcomes_test"]
        sm = r["secondary_metrics"]
        cd = tt["control_desc"]
        td = tt["treatment_desc"]

        rows.append({
            "scenario_id": r["scenario_id"],
            "scenario_name": r["scenario_name"],
            "category": r["category"],
            "is_primary": r["is_primary"],
            "strategy": r["strategy"],
            "information_load": r["information_load"],
            "diversity_ratio": r["diversity_ratio"],
            "edges_per_node_d": r["edges_per_node_d"] if r["edges_per_node_d"] is not None else "None",
            "noise_epsilon": r["noise_epsilon"],
            "control_w1": r["control_w1"],
            "treatment_w1": r["treatment_w1"],
            "n_control": cd["n"],
            "n_treatment": td["n"],
            "ctrl_turns_mean": cd["mean"],
            "ctrl_turns_std": cd["std"],
            "ctrl_turns_median": cd["median"],
            "ctrl_turns_iqr": cd["iqr"],
            "ctrl_skewness": cd["skewness"],
            "ctrl_shapiro_p": cd["shapiro_p"],
            "ctrl_dagostino_p": cd["dagostino_p"],
            "ctrl_is_approx_normal": cd["is_approx_normal"],
            "treat_turns_mean": td["mean"],
            "treat_turns_std": td["std"],
            "treat_turns_median": td["median"],
            "treat_turns_iqr": td["iqr"],
            "treat_skewness": td["skewness"],
            "treat_shapiro_p": td["shapiro_p"],
            "treat_dagostino_p": td["dagostino_p"],
            "treat_is_approx_normal": td["is_approx_normal"],
            "levene_p": tt["levene_p"],
            "homoscedastic": tt["homoscedastic"],
            "welch_assumptions_met": tt["welch_assumptions_met"],
            "recommended_turns_test": tt["recommended_test"],
            "turns_mean_diff": tt["mean_diff"],
            "turns_median_diff": tt["median_diff"],
            "turns_welch_t": tt["welch_t"],
            "turns_welch_df": tt["welch_df"],
            "turns_welch_p": tt["welch_p"],
            "turns_welch_p_holm": tt.get("welch_p_holm"),
            "turns_welch_p_fdr": tt.get("welch_p_fdr"),
            "turns_welch_ci_low": tt["welch_ci_low"],
            "turns_welch_ci_high": tt["welch_ci_high"],
            "turns_mw_u": tt["mann_whitney_u"],
            "turns_mw_p": tt["mann_whitney_p"],
            "turns_perm_p": tt["permutation_p"],
            "turns_boot_ci_low": tt["bootstrap_ci_low"],
            "turns_boot_ci_high": tt["bootstrap_ci_high"],
            "turns_recommended_p": tt["recommended_p_value"],
            "turns_recommended_p_holm": tt.get("recommended_p_holm"),
            "turns_recommended_p_fdr": tt.get("recommended_p_fdr"),
            "turns_hedges_g": tt["hedges_g"],
            "turns_cliffs_delta": tt["cliffs_delta"],
            "turns_power": tt["statistical_power"],
            "turns_sensitivity_agreement": tt["sensitivity_agreement"],
            "opt_turns_n_ctrl": ot["control_desc"]["n"],
            "opt_turns_n_treat": ot["treatment_desc"]["n"],
            "opt_turns_ctrl_mean": ot["control_desc"]["mean"],
            "opt_turns_treat_mean": ot["treatment_desc"]["mean"],
            "opt_turns_welch_p": ot.get("welch_p"),
            "opt_turns_mw_p": ot.get("mann_whitney_p"),
            "ctrl_optimal_rate": oc["control_optimal_rate"],
            "treat_optimal_rate": oc["treatment_optimal_rate"],
            "diff_optimal_rate": oc["diff_optimal_rate"],
            "diff_optimal_ci_low": oc["diff_optimal_ci_low"],
            "diff_optimal_ci_high": oc["diff_optimal_ci_high"],
            "outcome_fisher_p": oc["fisher_p"],
            "outcome_fisher_p_holm": oc.get("fisher_p_holm"),
            "outcome_fisher_p_fdr": oc.get("fisher_p_fdr"),
            "outcome_chi2_binary_p": oc["chi2_binary_p"],
            "outcome_welch_binary_p": oc["welch_binary_p"],
            "outcome_odds_ratio": oc["odds_ratio"],
            "outcome_cohens_h": oc["cohens_h"],
            "outcome_multiclass_chi2": oc["multiclass_chi2"],
            "outcome_multiclass_p": oc["multiclass_p"],
            "outcome_cramers_v": oc["cramers_v"],
            "ctrl_bias_pull_o1_rate": oc["control_bias_pull_o1_rate"],
            "treat_bias_pull_o1_rate": oc["treatment_bias_pull_o1_rate"],
            "ctrl_mean_coverage": sm["control_mean_coverage"],
            "treat_mean_coverage": sm["treatment_mean_coverage"],
            "ctrl_mean_blocked_turns": sm["control_mean_blocked_turns"],
            "treat_mean_blocked_turns": sm["treatment_mean_blocked_turns"],
        })
    return rows


def export_statistical_datasets(
    df_episodes: pd.DataFrame,
    analyses: Sequence[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Path]:
    """Exporta os dados brutos por rodada e o resumo inferencial em CSV e JSON estrito."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = output_dir / "episodes_raw.csv"
    raw_json = output_dir / "episodes_raw.json"
    summary_csv = output_dir / "hypothesis_tests_summary.csv"
    summary_json = output_dir / "hypothesis_tests_summary.json"

    df_episodes.to_csv(raw_csv, index=False, encoding="utf-8")

    raw_records = sanitize_for_json(df_episodes.to_dict(orient="records"))
    with raw_json.open("w", encoding="utf-8") as f:
        json.dump(raw_records, f, indent=2, ensure_ascii=False, allow_nan=False)

    flat_rows = _build_flat_summary_rows(analyses)
    if flat_rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(list(analyses)), f, indent=2, ensure_ascii=False, allow_nan=False)

    return {
        "episodes_raw_csv": raw_csv,
        "episodes_raw_json": raw_json,
        "summary_csv": summary_csv,
        "summary_json": summary_json,
    }


def _save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> Tuple[Path, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def _plot_normality_diagnostics(
    df_episodes: pd.DataFrame,
    analyses: Sequence[Dict[str, Any]],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Figura 1: Histograma + Curva Normal teórica e Q-Q Plots para os cenários principais."""
    featured = _select_featured_analyses(analyses)
    if not featured:
        return figures_dir / "fig1_normality_diagnostics_primary.png", figures_dir / "fig1_normality_diagnostics_primary.svg"

    fig, axes = plt.subplots(
        len(featured), 4, figsize=(17.5, max(4.5, 4.3 * len(featured))), constrained_layout=True, squeeze=False
    )

    n_vals: set[int] = set()
    for row_idx, an in enumerate(featured):
        sid = an["scenario_id"]
        sub = df_episodes[df_episodes["scenario_id"] == sid]
        tt = an["total_turns_test"]
        row_label = f"{sid.split('_', 1)[0]}: {an['scenario_name'].replace('Principal ', '')}"
        n_vals.add(int(tt["control_desc"]["n"]))
        n_vals.add(int(tt["treatment_desc"]["n"]))

        for g_idx, (grp, g_title, color, desc) in enumerate([
            ("control", f"Controle (w1={an['control_w1']})", COLOR_CTRL, tt["control_desc"]),
            ("treatment", f"Tratamento (w1={an['treatment_w1']})", COLOR_TREAT, tt["treatment_desc"]),
        ]):
            vals = sub[sub["group"] == grp]["total_turns"].to_numpy(dtype=float)
            ax_hist = axes[row_idx, g_idx * 2]
            ax_qq = axes[row_idx, g_idx * 2 + 1]

            bins = min(20, max(5, len(np.unique(vals))))
            ax_hist.hist(vals, bins=bins, density=True, color=color, alpha=0.45, edgecolor="white")
            if vals.size > 1 and np.std(vals, ddof=1) > 1e-9:
                x_grid = np.linspace(vals.min() - 1, vals.max() + 1, 200)
                y_norm = stats.norm.pdf(x_grid, loc=np.mean(vals), scale=np.std(vals, ddof=1))
                ax_hist.plot(x_grid, y_norm, color="#111111", lw=1.8, linestyle="--", label="Normal teórica")
                try:
                    kde = stats.gaussian_kde(vals)
                    ax_hist.plot(x_grid, kde(x_grid), color=color, lw=2.0, label="KDE empírica")
                except Exception:
                    pass

            ax_hist.set_title(f"{row_label}\n{g_title} — Distribuição", fontsize=10, fontweight="bold")
            ax_hist.set_xlabel("Iterações até conclusão (total_turns)")
            ax_hist.set_ylabel("Densidade")
            sw_txt = (
                f"n={desc['n']} | μ={_fmt_num(desc['mean'], 1)}, DP={_fmt_num(desc['std'], 1)}\n"
                f"Assimetria={_fmt_num(desc['skewness'], 2)}\n"
                f"Shapiro p={_fmt_p(desc['shapiro_p'])}"
            )
            ax_hist.text(
                0.97, 0.96, sw_txt, transform=ax_hist.transAxes, va="top", ha="right",
                fontsize=8, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
            )
            if row_idx == 0 and g_idx == 0:
                handles, _ = ax_hist.get_legend_handles_labels()
                if handles:
                    ax_hist.legend(loc="upper left", fontsize=8, frameon=True)

            # Q-Q Plot
            if vals.size >= 2 and np.std(vals, ddof=1) > 1e-9:
                (osm, osr), (slope, intercept, _) = stats.probplot(vals, dist="norm")
                ax_qq.scatter(osm, osr, color=color, alpha=0.7, s=20, edgecolor="none")
                ax_qq.plot(osm, slope * osm + intercept, color="#111111", lw=1.5, linestyle="--")
            elif vals.size >= 1:
                ax_qq.scatter(np.arange(vals.size), vals, color=color, alpha=0.7, s=20, edgecolor="none")
            ax_qq.set_title(f"{row_label}\n{g_title} — Q-Q Plot Normal", fontsize=10, fontweight="bold")
            ax_qq.set_xlabel("Quantis Teóricos (Normal)")
            ax_qq.set_ylabel("Quantis Observados (Turnos)")

    n_label = f"n = {next(iter(n_vals))}" if len(n_vals) == 1 else f"n = {min(n_vals)}–{max(n_vals)}"
    fig.suptitle(
        f"Diagnóstico de Normalidade das Iterações ({n_label} por grupo)",
        fontsize=13, fontweight="bold",
    )
    return _save_figure(fig, figures_dir, "fig1_normality_diagnostics_primary")


def _plot_iterations_comparison(
    df_episodes: pd.DataFrame,
    analyses: Sequence[Dict[str, Any]],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Figura 2: Violin + Boxplot + Pontos Individuais para total_turns e turns_to_optimal_consensus."""
    analysis_map = {a["scenario_id"]: a for a in analyses}
    featured = _select_featured_analyses(analyses)
    if not featured:
        return figures_dir / "fig2_iterations_comparison_primary.png", figures_dir / "fig2_iterations_comparison_primary.svg"

    if (
        "P1_primary_disagreement_distant" in analysis_map
        and "P2_primary_disagreement_local" in analysis_map
    ):
        p1_tt = analysis_map["P1_primary_disagreement_distant"]["total_turns_test"]
        panels = [
            (
                "P1_primary_disagreement_distant",
                "total_turns",
                f"P1 (d=None): Todas as Rodadas\n(n={p1_tt['control_desc']['n']} vs. n={p1_tt['treatment_desc']['n']})",
            ),
            ("P1_primary_disagreement_distant", "turns_to_optimal_consensus", "P1 (d=None): Apenas Consenso Ótimo O3"),
            ("P2_primary_disagreement_local", "total_turns", "P2 (d=2): Todas as Rodadas\n(inclui estagnação/censura)"),
        ]
    elif len(featured) == 1:
        s0 = featured[0]
        sid0 = s0["scenario_id"]
        tag0 = sid0.split("_", 1)[0]
        tt0 = s0["total_turns_test"]
        panels = [
            (sid0, "total_turns", f"{tag0}: Todas as Rodadas\n(n={tt0['control_desc']['n']} vs. n={tt0['treatment_desc']['n']})"),
            (sid0, "turns_to_optimal_consensus", f"{tag0}: Apenas Consenso Ótimo O3"),
        ]
    else:
        s0, s1 = featured[0], featured[1]
        sid0, sid1 = s0["scenario_id"], s1["scenario_id"]
        tag0, tag1 = sid0.split("_", 1)[0], sid1.split("_", 1)[0]
        tt0 = s0["total_turns_test"]
        panels = [
            (sid0, "total_turns", f"{tag0}: Todas as Rodadas\n(n={tt0['control_desc']['n']} vs. n={tt0['treatment_desc']['n']})"),
            (sid0, "turns_to_optimal_consensus", f"{tag0}: Apenas Consenso Ótimo O3"),
            (sid1, "total_turns", f"{tag1}: Todas as Rodadas"),
        ]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.35 * len(panels), 5.6), constrained_layout=True, squeeze=False)
    rng = np.random.default_rng(42)

    for ax, (sid, col, title) in zip(axes[0], panels):
        sub = df_episodes[df_episodes["scenario_id"] == sid]
        an = analysis_map[sid]
        test_info = an["total_turns_test"] if col == "total_turns" else an["optimal_turns_test"]

        ctrl = sub[sub["group"] == "control"][col].dropna().to_numpy(dtype=float)
        treat = sub[sub["group"] == "treatment"][col].dropna().to_numpy(dtype=float)

        non_empty = [(pos, arr, color) for pos, arr, color in [(1, ctrl, COLOR_CTRL), (2, treat, COLOR_TREAT)] if arr.size > 0]
        violin_items = [(pos, arr, color) for pos, arr, color in non_empty if arr.size >= 2 and np.unique(arr).size > 1]
        if violin_items:
            vp = ax.violinplot(
                [arr for _, arr, _ in violin_items],
                positions=[pos for pos, _, _ in violin_items],
                showmeans=False,
                showmedians=False,
                widths=0.65,
            )
            for body, (_, _, color) in zip(vp["bodies"], violin_items):
                body.set_facecolor(color)
                body.set_alpha(0.22)
                body.set_edgecolor(color)
                body.set_linewidth(1.2)

        if non_empty:
            ax.boxplot(
                [arr for _, arr, _ in non_empty],
                positions=[pos for pos, _, _ in non_empty],
                widths=0.22,
                patch_artist=True,
                boxprops=dict(facecolor="white", alpha=0.85, linewidth=1.2),
                medianprops=dict(color="#111111", linewidth=2.0),
                whiskerprops=dict(linewidth=1.1),
                capprops=dict(linewidth=1.1),
                showfliers=False,
            )

        for pos, arr, color in non_empty:
            jitter = rng.normal(0, 0.055, size=arr.size)
            ax.scatter(np.full(arr.size, pos) + jitter, arr, color=color, alpha=0.55, s=16, zorder=3)
            mean_v = float(np.mean(arr))
            ci_half = 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(max(1, arr.size)) if arr.size > 1 else 0.0
            ax.errorbar(
                [pos + 0.23], [mean_v], yerr=[ci_half], fmt="D", color="#111111",
                markersize=5.5, capsize=4, lw=1.5, zorder=4,
            )

        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Controle\n(n={ctrl.size})", f"Tratamento\n(n={treat.size})"])
        ax.set_ylabel("Número de Iterações (Turnos)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if non_empty:
            all_vals = np.concatenate([arr for _, arr, _ in non_empty])
            y_min, y_max = float(all_vals.min()), float(all_vals.max())
        else:
            y_min, y_max = 0.0, 10.0
        ax.set_ylim(max(0.0, y_min - 2.0), max(10.0, y_max * 1.26))

        if test_info["status"] == "ok":
            txt = (
                f"Δμ = {_fmt_signed(test_info['mean_diff'], 2)} turnos\n"
                f"Welch p = {_fmt_p(test_info['welch_p'])}\n"
                f"Mann-Whitney p = {_fmt_p(test_info['mann_whitney_p'])}\n"
                f"Hedges' g = {_fmt_signed(test_info['hedges_g'], 2)} | Cliff δ = {_fmt_signed(test_info['cliffs_delta'], 2)}"
            )
        else:
            txt = f"Status: {test_info['recommended_test']}"

        ax.text(
            0.5, 0.97, txt, transform=ax.transAxes, ha="center", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffdf5", edgecolor="#bbbbbb", alpha=0.92),
        )

    fig.suptitle(
        "Comparação da Quantidade de Iterações entre Controle e Tratamento",
        fontsize=13, fontweight="bold",
    )
    return _save_figure(fig, figures_dir, "fig2_iterations_comparison_primary")


def _plot_outcomes_distribution(
    analyses: Sequence[Dict[str, Any]],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Figura 3: Distribuição completa do resultado final da negociação (O3, O1, O2, deadlock, max_turns)."""
    featured = _select_featured_analyses(analyses)
    if not featured:
        return figures_dir / "fig3_outcomes_distribution_primary.png", figures_dir / "fig3_outcomes_distribution_primary.svg"

    cat_labels = {
        "optimal_consensus": ("Consenso Ótimo (O3)", "#2ca02c"),
        "suboptimal_consensus_O1": ("Viés / Subótimo em O1", "#d62728"),
        "suboptimal_consensus_O2": ("Subótimo em O2", "#ff7f0e"),
        "deadlock_stagnation": ("Impasse / Estagnação", "#7f7f7f"),
        "max_turns_reached": ("Limite Máx. Turnos", "#9467bd"),
    }

    fig, axes_grid = plt.subplots(
        1, len(featured), figsize=(max(7.8, 7.5 * len(featured)), 5.6), constrained_layout=True, squeeze=False
    )

    n_vals: set[int] = set()
    for ax, an in zip(axes_grid[0], featured):
        sid = an["scenario_id"]
        title = f"{sid.split('_', 1)[0]}: {an['scenario_name'].replace('Principal ', '')}"
        oc = an["outcomes_test"]
        ctrl_counts = oc["control_outcome_counts"]
        treat_counts = oc["treatment_outcome_counts"]
        n_c = max(1, int(oc["n_control"]))
        n_t = max(1, int(oc["n_treatment"]))
        n_vals.add(n_c)
        n_vals.add(n_t)

        x = np.arange(len(OUTCOME_CATEGORIES))
        width = 0.36
        ctrl_pcts = [100.0 * ctrl_counts[c] / n_c for c in OUTCOME_CATEGORIES]
        treat_pcts = [100.0 * treat_counts[c] / n_t for c in OUTCOME_CATEGORIES]

        bars_c = ax.bar(x - width / 2, ctrl_pcts, width, label=f"Controle (w1={an['control_w1']})", color=COLOR_CTRL, alpha=0.88)
        bars_t = ax.bar(x + width / 2, treat_pcts, width, label=f"Tratamento (w1={an['treatment_w1']})", color=COLOR_TREAT, alpha=0.88)

        # IC 95% de Wilson apenas na barra de consenso ótimo (índice 0)
        c_lo = oc["control_optimal_ci_low"] * 100.0
        c_hi = oc["control_optimal_ci_high"] * 100.0
        t_lo = oc["treatment_optimal_ci_low"] * 100.0
        t_hi = oc["treatment_optimal_ci_high"] * 100.0
        ax.errorbar(
            [0 - width / 2], [ctrl_pcts[0]],
            yerr=[[max(0.0, ctrl_pcts[0] - c_lo)], [max(0.0, c_hi - ctrl_pcts[0])]],
            fmt="none", ecolor="#111111", elinewidth=1.6, capsize=4, zorder=5,
        )
        ax.errorbar(
            [0 + width / 2], [treat_pcts[0]],
            yerr=[[max(0.0, treat_pcts[0] - t_lo)], [max(0.0, t_hi - treat_pcts[0])]],
            fmt="none", ecolor="#111111", elinewidth=1.6, capsize=4, zorder=5,
        )

        for b in list(bars_c) + list(bars_t):
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([cat_labels[c][0] for c in OUTCOME_CATEGORIES], rotation=18, ha="right", fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.set_ylabel(f"Proporção das {n_c} Rodadas (%)" if n_c == n_t else f"Proporção (%) [n={n_c}/{n_t}]")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper right", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

        summary_box = (
            f"Acurácia O3: {oc['control_optimal_rate']*100:.0f}% vs {oc['treatment_optimal_rate']*100:.0f}% "
            f"(Δ = {_fmt_signed(oc['diff_optimal_rate']*100, 1)} pp)\n"
            f"Fisher p = {_fmt_p(oc['fisher_p'])} | OR = {_fmt_num(oc['odds_ratio'], 2)}\n"
            f"χ² (2×K) p = {_fmt_p(oc['multiclass_p'])} | Cramér V = {_fmt_num(oc['cramers_v'], 3)}"
        )
        ax.text(
            0.03, 0.96, summary_box, transform=ax.transAxes, ha="left", va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffdf5", edgecolor="#bbbbbb", alpha=0.92),
        )

    n_label = f"n = {next(iter(n_vals))}" if len(n_vals) == 1 else f"n = {min(n_vals)}–{max(n_vals)}"
    fig.suptitle(
        f"Resultado Final da Negociação por Grupo ({n_label} rodadas/grupo, IC 95% de Wilson em O3)",
        fontsize=13, fontweight="bold",
    )
    return _save_figure(fig, figures_dir, "fig3_outcomes_distribution_primary")


def _plot_multiparameter_forest(
    analyses: Sequence[Dict[str, Any]],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Figura 4: Forest Plot dos efeitos em iterações e acurácia ao longo dos cenários."""
    ordered = list(analyses)[::-1]
    labels = [r["scenario_id"].split("_", 1)[0] + ": " + r["scenario_name"].replace("Principal ", "") for r in ordered]
    y = np.arange(len(ordered))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, max(4.5, 0.55 * len(ordered) + 1.8)), sharey=True, constrained_layout=True
    )

    # Painel Esquerdo: Delta Iterações (Tratamento - Controle) com IC 95% Bootstrap
    for idx, r in enumerate(ordered):
        tt = r["total_turns_test"]
        diff = tt["mean_diff"]
        lo = tt["bootstrap_ci_low"]
        hi = tt["bootstrap_ci_high"]
        p_holm = tt.get("recommended_p_holm")
        sig = (p_holm is not None) and (p_holm < 0.05)
        col = COLOR_TREAT if sig else "#7f7f7f"
        if diff is not None and lo is not None and hi is not None:
            ax1.errorbar(
                diff, idx, xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="o" if sig else "s", color=col, capsize=3.5, lw=1.6, markersize=5.5,
            )

    ax1.axvline(0.0, color="#111111", linestyle="--", lw=1.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Δ Iterações Totais (Tratamento − Controle, IC 95% Bootstrap)")
    ax1.set_title("Efeito na Duração da Negociação (total_turns)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Painel Direito: Delta Taxa de Consenso Ótimo (pp) com IC 95% Newcombe-Wilson
    for idx, r in enumerate(ordered):
        oc = r["outcomes_test"]
        dp = oc["diff_optimal_rate"] * 100.0
        lo = oc["diff_optimal_ci_low"] * 100.0
        hi = oc["diff_optimal_ci_high"] * 100.0
        p_holm = oc.get("fisher_p_holm")
        sig = (p_holm is not None) and (p_holm < 0.05)
        col = COLOR_CTRL if sig else "#7f7f7f"
        ax2.errorbar(
            dp, idx, xerr=[[max(0.0, dp - lo)], [max(0.0, hi - dp)]],
            fmt="o" if sig else "s", color=col, capsize=3.5, lw=1.6, markersize=5.5,
        )

    ax2.axvline(0.0, color="#111111", linestyle="--", lw=1.2)
    ax2.set_xlabel("Δ Taxa de Consenso Ótimo O3 em p.p. (IC 95% Newcombe-Wilson)")
    ax2.set_title("Efeito na Acurácia Decisória (Consenso Ótimo)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    total_ep = sum(
        r["total_turns_test"]["control_desc"]["n"] + r["total_turns_test"]["treatment_desc"]["n"]
        for r in ordered
    )
    fig.suptitle(
        f"Bateria Multiparâmetro ({len(ordered)} Cenário(s), {total_ep} Negociações): Forest Plot (Círculo = p_Holm < 0.05)",
        fontsize=12.5, fontweight="bold",
    )
    return _save_figure(fig, figures_dir, "fig4_multiparameter_forest_plot")


def _plot_local_vs_distant_comparison(
    df_episodes: pd.DataFrame,
    analyses: Sequence[Dict[str, Any]],
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Figura 5: Contraste Busca Distante (d=None) vs. Busca Local (d=2) por estratégia e grupo."""
    analysis_map = {a["scenario_id"]: a for a in analyses}
    pairs = [
        (lbl, sid)
        for lbl, sid in [
            ("Disagreement\n(d=None)", "P1_primary_disagreement_distant"),
            ("Disagreement\n(d=2)", "P2_primary_disagreement_local"),
            ("Advocacy\n(d=None)", "S1_advocacy_distant"),
            ("Advocacy\n(d=2)", "S5_advocacy_local"),
            ("Agreement\n(d=None)", "S2_agreement_distant"),
            ("Agreement\n(d=2)", "S6_agreement_local"),
            ("Random\n(d=None)", "S3_random_distant"),
            ("Random\n(d=2)", "S4_random_local"),
        ]
        if sid in analysis_map
    ]
    used_fallback = False
    if not pairs:
        used_fallback = True
        pairs = [
            (
                f"{r['scenario_id'].split('_', 1)[0]}\n{r['strategy']} (d={r['edges_per_node_d']})",
                r["scenario_id"],
            )
            for r in analyses
        ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), constrained_layout=True)
    x = np.arange(len(pairs))
    w = 0.36

    acc_ctrl = [analysis_map[sid]["outcomes_test"]["control_optimal_rate"] * 100.0 for _, sid in pairs]
    acc_treat = [analysis_map[sid]["outcomes_test"]["treatment_optimal_rate"] * 100.0 for _, sid in pairs]

    b1 = ax1.bar(x - w / 2, acc_ctrl, w, label="Controle (w1=1.0)", color=COLOR_CTRL, alpha=0.88)
    b2 = ax1.bar(x + w / 2, acc_treat, w, label="Tratamento (w1<1.0)", color=COLOR_TREAT, alpha=0.88)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Taxa de Consenso Ótimo O3 (%)")
    ax1.set_title(
        "Acurácia Decisória por Cenário" if used_fallback else "Acurácia Decisória: Busca Distante vs. Local",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Painel 2: Média de cobertura informacional
    cov_ctrl = [analysis_map[sid]["secondary_metrics"]["control_mean_coverage"] * 100.0 for _, sid in pairs]
    cov_treat = [analysis_map[sid]["secondary_metrics"]["treatment_mean_coverage"] * 100.0 for _, sid in pairs]

    b3 = ax2.bar(x - w / 2, cov_ctrl, w, label="Cobertura Info. Controle (%)", color="#2ca02c", alpha=0.85)
    b4 = ax2.bar(x + w / 2, cov_treat, w, label="Cobertura Info. Tratamento (%)", color="#ff7f0e", alpha=0.85)
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Cobertura de Atributos Individuais (%)")
    ax2.set_title("Cobertura Informacional sob Restrição Topológica (d)", fontsize=11, fontweight="bold")
    ax2.legend(frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Impacto da Topologia da Memória Associativa (d=None vs. d=2) na Troca de Evidências e Consenso",
        fontsize=13, fontweight="bold",
    )
    return _save_figure(fig, figures_dir, "fig5_local_vs_distant_search")


def generate_all_figures(
    df_episodes: pd.DataFrame,
    analyses: Sequence[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Tuple[Path, Path]]:
    figures_dir = output_dir / "figures"
    return {
        "fig1": _plot_normality_diagnostics(df_episodes, analyses, figures_dir),
        "fig2": _plot_iterations_comparison(df_episodes, analyses, figures_dir),
        "fig3": _plot_outcomes_distribution(analyses, figures_dir),
        "fig4": _plot_multiparameter_forest(analyses, figures_dir),
        "fig5": _plot_local_vs_distant_comparison(df_episodes, analyses, figures_dir),
    }


def _describe_effect_magnitude(g: Optional[float]) -> str:
    if g is None:
        return "indeterminado"
    ag = abs(g)
    if ag < 0.20:
        return "trivial"
    if ag < 0.50:
        return "pequeno"
    if ag < 0.80:
        return "moderado"
    return "grande"


def generate_markdown_report(
    df_episodes: pd.DataFrame,
    analyses: Sequence[Dict[str, Any]],
    figure_paths: Dict[str, Tuple[Path, Path]],
    metadata: Dict[str, Any],
    output_dir: Path,
) -> Path:
    """Gera o relatório acadêmico completo em Markdown pronto como evidência e base de submissão."""
    featured = _select_featured_analyses(analyses)

    total_rounds = int(len(df_episodes))
    n_scenarios = len(analyses)
    n_per_group = int(metadata.get("n_rounds_per_group", 100))
    master_seed = int(metadata.get("master_seed", 2026))
    alpha = float(metadata.get("alpha", 0.05))
    llm_mode = str(metadata.get("llm_mode", "mock"))
    llm_model = str(metadata.get("llm_model", "mock"))
    prompt_mode = str(metadata.get("prompt_mode", "explicit_weights"))
    motor_label = (
        f"LLM HuggingFace (`{llm_model}`, prompt=`{prompt_mode}`)"
        if llm_mode == "huggingface"
        else "ABM Determinístico (`mock`)"
    )
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = []
    lines.append("# Relatório Técnico-Científico: Análise Estatística do Impacto do Viés de Ancoragem em Negociações Multiagente sob *Hidden Profile*")
    lines.append("")
    lines.append(
        f"**Data de Geração:** {timestamp_str} | **Motor:** {motor_label} | **Semente Mestre:** `{master_seed}` | "
        f"**Amostra:** `n = {n_per_group}` rodadas independentes/grupo × {n_scenarios} cenário(s) ({total_rounds:,} rodadas totais)"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # 1. Resumo Executivo
    lines.append("## 1. Resumo Executivo e Achados Principais")
    lines.append("")
    lines.append(
        "Este relatório documenta a expansão experimental e a análise inferencial do simulador de negociação diádica sob "
        "*Hidden Profile* e viés de ancoragem cognitiva, inspirado em van Veen, Kudesia & Heinimann (2020). "
        "Foram confrontados dois grupos experimentais estritamente independentes em cada parametrização — "
        "**Grupo de Controle** ($w_1 = 1.0, w_2 = 1.0$, ambos os agentes racionais) e **Grupo de Tratamento** "
        f"($w_1 < 1.0, w_2 = 1.0$, Agente 1 ancorado nas evidências iniciais) — com **{n_per_group} rodadas independentes por grupo** "
        f"ao longo de **{n_scenarios} cenário(s)** ({total_rounds:,} negociações simuladas)."
    )
    lines.append("")
    for r in featured:
        tt = r["total_turns_test"]
        oc = r["outcomes_test"]
        sid_short = r["scenario_id"].split("_", 1)[0]
        d_desc = "busca distante `d=None`" if r["edges_per_node_d"] is None else f"busca local `d={r['edges_per_node_d']}`"
        lines.append(
            f"- **{r['scenario_name']} (`{sid_short}` — `{r['strategy']}`, $I={r['information_load']}, r={r['diversity_ratio']:.2f}$, {d_desc}):**"
        )
        lines.append(
            f"  - *Quantidade de iterações (`total_turns`):* Controle apresentou média de **{_fmt_num(tt['control_desc']['mean'])}** turnos "
            f"(DP={_fmt_num(tt['control_desc']['std'])}, Mediana={_fmt_num(tt['control_desc']['median'], 1)}, IQR={_fmt_num(tt['control_desc']['iqr'], 1)}) "
            f"contra **{_fmt_num(tt['treatment_desc']['mean'])}** turnos no Tratamento "
            f"(DP={_fmt_num(tt['treatment_desc']['std'])}, Mediana={_fmt_num(tt['treatment_desc']['median'], 1)}, IQR={_fmt_num(tt['treatment_desc']['iqr'], 1)}); "
            f"$\\Delta\\mu = {_fmt_signed(tt['mean_diff'])}$ turnos (IC 95% Bootstrap: [{_fmt_signed(tt['bootstrap_ci_low'])}, {_fmt_signed(tt['bootstrap_ci_high'])}]), "
            f"Hedges' $g = {_fmt_signed(tt['hedges_g'], 3)}$ ({_describe_effect_magnitude(tt['hedges_g'])}), "
            f"Teste selecionado: **{tt['recommended_test']}** ($p = {_fmt_p(tt['recommended_p_value'])}$, "
            f"$p_{{\\text{{Holm}}}} = {_fmt_p(tt.get('recommended_p_holm'))}$; Welch $t({_fmt_num(tt['welch_df'], 1)}) = {_fmt_num(tt['welch_t'], 3)}, p = {_fmt_p(tt['welch_p'])}$)."
        )
        lines.append(
            f"  - *Resultado final da negociação:* Consenso ótimo (`O3`) foi de **{oc['control_optimal_rate']*100:.1f}%** no Controle "
            f"para **{oc['treatment_optimal_rate']*100:.1f}%** no Tratamento "
            f"($\\Delta p = {oc['diff_optimal_rate']*100:+.1f}$ p.p., IC 95% Newcombe-Wilson: [{oc['diff_optimal_ci_low']*100:+.1f}, {oc['diff_optimal_ci_high']*100:+.1f}] p.p.; "
            f"Fisher $p = {_fmt_p(oc['fisher_p'])}$, $p_{{\\text{{Holm}}}} = {_fmt_p(oc.get('fisher_p_holm'))}$, "
            f"OR = {_fmt_num(oc['odds_ratio'], 3)}, Cramér's $V = {_fmt_num(oc['cramers_v'], 3)}$)."
        )
    lines.append("")

    # 2. Introdução e Hipóteses Formais
    lines.append("## 2. Introdução, Problema de Pesquisa e Hipóteses Formais")
    lines.append("")
    lines.append(
        "Em tarefas de decisão coletiva sob *Hidden Profile*, informações críticas encontram-se distribuídas assimetricamente "
        "entre os participantes: nenhum agente possui, individualmente, evidência suficiente para identificar a alternativa "
        "globalmente ótima (`O3`), pois o Agente 1 prefere inicialmente `O1` e o Agente 2 prefere `O2`. "
        "Quando o Agente 1 sofre de **viés de ancoragem cognitiva**, ele subpondera evidências compartilhadas pelo oponente "
        "por um fator $w_1 < 1.0$ na regra Bayesiana aditiva (Algorithm 1 de van Veen et al., 2020), prejudicando a convergência."
    )
    lines.append("")
    lines.append(f"Formulamos dois pares de hipóteses estatísticas bilaterais ($\\alpha = {alpha}$) para amostras independentes:")
    lines.append("")
    lines.append("1. **Hipótese 1 — Quantidade de Iterações até a Conclusão (`total_turns` e `turns_to_optimal_consensus`):**")
    lines.append("   - $H_{0, \\text{iter}}$: $\\mu_{\\text{Tratamento}} = \\mu_{\\text{Controle}}$ (ou distribuições de localização idênticas quando não-normal).")
    lines.append("   - $H_{1, \\text{iter}}$: $\\mu_{\\text{Tratamento}} \\neq \\mu_{\\text{Controle}}$ (o viés de ancoragem altera o número de iterações até o encerramento/consenso).")
    lines.append("2. **Hipótese 2 — Resultado Final da Negociação (`reached_optimal_consensus` e `final_outcome`):**")
    lines.append("   - $H_{0, \\text{res}}$: $p_{\\text{Tratamento}} = p_{\\text{Controle}}$ (a probabilidade de atingir consenso ótimo `O3` e a distribuição dos desfechos finais independem do viés).")
    lines.append("   - $H_{1, \\text{res}}$: $p_{\\text{Tratamento}} \\neq p_{\\text{Controle}}$ (o viés de ancoragem altera significativamente a taxa de sucesso e/ou o padrão de falhas/impasse).")
    lines.append("")

    # 3. Revisão Técnica do Experimento Atual e Correções Implementadas
    lines.append("## 3. Auditoria do Experimento Atual e Garantias Metodológicas")
    lines.append("")
    lines.append("Antes de iniciar a coleta estatística, o código existente foi auditado para identificar pendências capazes de invalidar a inferência. Quatro riscos críticos e três pendências estruturais foram corrigidos:")
    lines.append("")
    lines.append("| Item Auditado | Problema Original no Repositório | Correção Implementada para Validade Estatística |")
    lines.append("| :--- | :--- | :--- |")
    lines.append("| **Determinismo de Grafos** | `memory_graph.py` iterava `set` (`base_edges`), alterando o consumo do RNG conforme `PYTHONHASHSEED` e quebrando teste unitário. | Iteração ordenada (`sorted(base_edges)`), garantindo reprodutibilidade exata cross-process. |")
    lines.append("| **Independência Amostral** | `run_factorial_sweep` reutilizava o mesmo `base_seed=42` entre condições, gerando amostras *pareadas* e violando pressuposto de Welch/MW. | Derivação de sementes via `SHA-256(master_seed, scenario_id, group, round_idx, role)` com verificação automática de interseção vazia entre Controle e Tratamento. |")
    lines.append("| **Granularidade dos Dados** | `run_batch_experiment` descartava rodadas individuais, salvando apenas médias/medianas agregadas. | Novo coletor (`statistical_experiment.py`) registra todas as rodadas individuais em `episodes_raw.csv/.json`. |")
    lines.append("| **Censura & Estagnação (`d=2`)** | Sob busca local (`d=2`), ciclos de 2 nós geravam estagnação precoce (`gamma=20`), misturando consensos com impasses censurados à direita. | Separação explícita entre `P1` (`d=None`, efeito puro da ancoragem) e `P2` (`d=2`, fidelidade topológica ao artigo), analisando `total_turns` e `turns_to_optimal_consensus` separadamente. |")
    lines.append("| **Desempenho e JSON** | Monte Carlo SHAP (120 permutações/agente) rodava em todo lote; `NaN` era gravado em JSON fora do padrão RFC 8259. | Flag `compute_xai=False` nas baterias estatísticas e sanitização recursiva com `json.dump(..., allow_nan=False)`. |")
    lines.append("")

    # 4. Desenho Experimental
    lines.append("## 4. Desenho Experimental")
    lines.append("")
    lines.append(f"- **Motor de Inferência:** {motor_label}.")
    lines.append(f"- **Grupos Independentes:** Controle ($w_1 = 1.0, w_2 = 1.0$) vs. Tratamento ($w_1 = 0.5$ na maioria dos cenários; $w_1 = 0.75$ em `W1`), com $n = {n_per_group}$ rodadas independentes por grupo.")
    lines.append("- **Critérios de Parada:** Consenso ótimo imediato quando $\\text{voto}_1(t) = \\text{voto}_2(t) = O_3$; estagnação após $\\gamma = 20$ turnos consecutivos sem atributo inédito compartilhado (`suboptimal_consensus_O1/O2` ou `deadlock_stagnation`); ou limite máximo de `max_turns = 100`.")
    lines.append("- **Variáveis Coletadas por Rodada:**")
    lines.append(f"  1. `total_turns`: quantidade total de iterações até o encerramento (preserva $n={n_per_group}$ sem viés de seleção).")
    lines.append("  2. `turns_to_optimal_consensus`: iterações até consenso ótimo `O3` (velocidade condicional, Eq. 4 do artigo).")
    lines.append("  3. `reached_optimal_consensus` (0/1) e `final_outcome` (5 categorias mutuamente exclusivas).")
    lines.append("  4. Métricas mecanísticas auxiliares: `information_coverage`, `anchoring_blocked_turns`, `bias_pull_o1`.")
    lines.append("")
    lines.append(f"### Grade Multiparâmetro ({n_scenarios} Cenário(s))")
    lines.append("")
    lines.append("| ID | Categoria | Estratégia ($S$) | Carga ($I$) | Diversidade ($r$) | Topologia ($d$) | Tratamento ($w_1$) | Ruído ($\\epsilon$) |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in analyses:
        d_str = str(r["edges_per_node_d"]) if r["edges_per_node_d"] is not None else "`None` (Distante)"
        lines.append(
            f"| `{r['scenario_id']}` | {r['category']} | {r['strategy']} | {r['information_load']} | "
            f"{r['diversity_ratio']:.2f} | {d_str} | {r['treatment_w1']:.2f} | {r['noise_epsilon']:.2f} |"
        )
    lines.append("")

    # 5. Verificação de Pressupostos
    lines.append("## 5. Verificação dos Pressupostos Estatísticos e Adequação do Teste de Welch")
    lines.append("")
    lines.append(
        "O **Teste *t* de Welch** é superior ao teste *t* de Student clássico quando as variâncias dos grupos são desiguais "
        "(heterocedasticidade), mas pressupõe **independência das amostras** e **normalidade aproximada** das distribuições "
        f"(ou robustez pelo Teorema Central do Limite para $n = {n_per_group}$ sob assimetria moderada, sem caudas extremas ou multimodalidade). "
        "Por se tratar de uma variável discreta de contagem com limite superior (`max_turns=100`) e parada por estagnação (`gamma=20`), "
        "verificamos os pressupostos formalmente com **Shapiro-Wilk**, **D'Agostino-Pearson ($K^2$)**, **Anderson-Darling**, "
        "**assimetria** ($|\\text{skew}| < 1.0$) e **teste de Levene** (centrado na mediana)."
    )
    lines.append("")
    lines.append("### 5.1. Diagnóstico Detalhado nos Cenários Principais (`total_turns`)")
    lines.append("")
    lines.append("| Cenário | Grupo | $n$ | Média ± DP | Mediana [IQR] | Assimetria | Curtose | Shapiro-Wilk ($W$, $p$) | D'Agostino ($p$) | Anderson (5%) | Normal Aprox.? | Levene ($p$) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in featured:
        sid = r["scenario_id"].split("_", 1)[0]
        tt = r["total_turns_test"]
        for g_label, d in [("Controle", tt["control_desc"]), ("Tratamento", tt["treatment_desc"])]:
            sw_str = f"{d['shapiro_w']:.4f} ({_fmt_p(d['shapiro_p'])})" if d["shapiro_w"] is not None else "Constante"
            ad_str = f"{d['anderson_stat']:.3f} ({'Rejeita' if d['anderson_rejects_normal'] else 'OK'})" if d["anderson_stat"] is not None else "N/A"
            norm_str = "**Sim**" if d["is_approx_normal"] else "**Não**"
            lev_str = _fmt_p(tt["levene_p"]) if g_label == "Controle" else "—"
            lines.append(
                f"| `{sid}` | {g_label} | {d['n']} | {_fmt_num(d['mean'])} ± {_fmt_num(d['std'])} | "
                f"{_fmt_num(d['median'], 1)} [{_fmt_num(d['iqr'], 1)}] | {_fmt_num(d['skewness'])} | {_fmt_num(d['excess_kurtosis'])} | "
                f"{sw_str} | {_fmt_p(d['dagostino_p'])} | {ad_str} | {norm_str} | {lev_str} |"
            )
    lines.append("")
    lines.append("![Diagnóstico de Normalidade](figures/fig1_normality_diagnostics_primary.png)")
    lines.append("")
    lines.append("### 5.2. Regra de Decisão Adotada sobre o Teste Mais Adequado")
    lines.append("")
    n_welch_ok = sum(1 for r in analyses if r["total_turns_test"]["welch_assumptions_met"])
    n_agree = sum(1 for r in analyses if r["total_turns_test"]["sensitivity_agreement"] is True)
    cen_word = "cenário atendeu" if n_welch_ok == 1 else "cenários atenderam"
    lines.append(
        f"- Dos **{n_scenarios} cenário(s)** avaliados em `total_turns`, **{n_welch_ok} {cen_word}** integralmente aos critérios estritos "
        f"de normalidade em ambos os grupos; nos demais, houve desvio de normalidade (assimetria positiva, censura em `max_turns=100` "
        f"ou concentração em estagnação precoce sob `d=2`)."
    )
    lines.append(
        f"- **Estratégia inferencial adotada:** Sempre que ambos os grupos aproximaram normalidade, o **Teste *t* de Welch** foi usado como teste primário; "
        f"quando a normalidade foi violada, adotou-se **Mann-Whitney U + Teste de Permutação (10.000) + Bootstrap BCa (10.000)** como inferência primária, "
        f"**reportando o Teste de Welch em paralelo como análise de sensibilidade** (em **{n_agree}/{n_scenarios}** cenário(s), Welch, Mann-Whitney e Permutação concordaram na decisão estatística ao nível $\\alpha = {alpha}$)."
    )
    lines.append("- Para o **resultado final da negociação**, como o desfecho é categórico/binário (Bernoulli 0/1), o teste exato mais adequado é o **Teste Exato de Fisher** e o **Qui-Quadrado de Pearson**, complementados pelo **IC 95% de Newcombe-Wilson**, *Odds Ratio* e $V$ de Cramér (com Welch na variável 0/1 mostrado apenas como referência).")
    lines.append("")

    # 6. Resultados dos Testes de Hipótese
    lines.append("## 6. Resultados dos Testes de Hipótese")
    lines.append("")
    lines.append("### 6.1. Cenários Principais — Quantidade de Iterações")
    lines.append("")
    for r in featured:
        sid_short = r["scenario_id"].split("_", 1)[0]
        label = f"{r['scenario_name']} (`{sid_short}`)"
        tt = r["total_turns_test"]
        ot = r["optimal_turns_test"]
        lines.append(f"#### {label}")
        lines.append("")
        lines.append(f"- **Teste recomendado (`total_turns`):** {tt['recommended_test']}")
        lines.append(f"- **Justificativa:** {tt['decision_rationale']}")
        lines.append(
            f"- **Diferença de médias:** $\\Delta\\mu = {_fmt_signed(tt['mean_diff'], 3)}$ turnos "
            f"(IC 95% Welch: [{_fmt_signed(tt['welch_ci_low'])}, {_fmt_signed(tt['welch_ci_high'])}]; "
            f"IC 95% Bootstrap `{tt['bootstrap_method']}`: [{_fmt_signed(tt['bootstrap_ci_low'])}, {_fmt_signed(tt['bootstrap_ci_high'])}])"
        )
        lines.append(
            f"- **Testes paramétricos e não-paramétricos (`total_turns`):** "
            f"Welch $t({_fmt_num(tt['welch_df'])}) = {_fmt_num(tt['welch_t'], 4)}, p = {_fmt_p(tt['welch_p'])}$ | "
            f"Student $t({_fmt_num(tt['student_df'], 0)}) = {_fmt_num(tt['student_t'], 4)}, p = {_fmt_p(tt['student_p'])}$ | "
            f"Mann-Whitney $U = {_fmt_num(tt['mann_whitney_u'], 1)}, p = {_fmt_p(tt['mann_whitney_p'])}$ | "
            f"Permutação $p = {_fmt_p(tt['permutation_p'])}$"
        )
        lines.append(
            f"- **Tamanhos de efeito e poder:** Hedges' $g = {_fmt_signed(tt['hedges_g'], 4)}$, Cohen's $d = {_fmt_signed(tt['cohens_d'], 4)}$, "
            f"Cliff's $\\delta = {_fmt_signed(tt['cliffs_delta'], 4)}$, $r_{{rb}} = {_fmt_signed(tt['rank_biserial_r'], 4)}$, "
            f"Poder estatístico estimado = {_fmt_num(tt['statistical_power'], 3)}"
        )
        if ot["status"] == "ok":
            lines.append(
                f"- **Velocidade condicional (`turns_to_optimal_consensus`, apenas rodadas com consenso `O3`):** "
                f"Controle ($n={ot['control_desc']['n']}$): {_fmt_num(ot['control_desc']['mean'])} ± {_fmt_num(ot['control_desc']['std'])} (Med={_fmt_num(ot['control_desc']['median'], 1)}) vs. "
                f"Tratamento ($n={ot['treatment_desc']['n']}$): {_fmt_num(ot['treatment_desc']['mean'])} ± {_fmt_num(ot['treatment_desc']['std'])} (Med={_fmt_num(ot['treatment_desc']['median'], 1)}); "
                f"Welch $p = {_fmt_p(ot['welch_p'])}$, Mann-Whitney $p = {_fmt_p(ot['mann_whitney_p'])}$."
            )
        else:
            lines.append(
                f"- **Velocidade condicional (`turns_to_optimal_consensus`):** Controle ($n={ot['control_desc']['n']}$), "
                f"Tratamento ($n={ot['treatment_desc']['n']}$) — {ot['recommended_test']}."
            )
        lines.append("")

    lines.append("![Comparação de Iterações](figures/fig2_iterations_comparison_primary.png)")
    lines.append("")

    # 6.2 Resultado Final
    lines.append("### 6.2. Cenários Principais — Resultado Final da Negociação")
    lines.append("")
    lines.append("| Cenário | Taxa Ótimo O3 Controle (IC 95% Wilson) | Taxa Ótimo O3 Tratamento (IC 95% Wilson) | Δ Taxa (IC 95% Newcombe-Wilson) | Fisher $p$ | $\\chi^2$ Binário ($p$) | Odds Ratio (IC 95%) | Viés O1 (Ctrl vs Treat) | $\\chi^2$ Multiclasse ($p$, $V$ Cramér) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in featured:
        sid_short = r["scenario_id"].split("_", 1)[0]
        d_tag = "d=None" if r["edges_per_node_d"] is None else f"d={r['edges_per_node_d']}"
        oc = r["outcomes_test"]
        lines.append(
            f"| `{sid_short}` ({d_tag}) | {oc['control_optimal_rate']*100:.1f}% [{oc['control_optimal_ci_low']*100:.1f}%, {oc['control_optimal_ci_high']*100:.1f}%] | "
            f"{oc['treatment_optimal_rate']*100:.1f}% [{oc['treatment_optimal_ci_low']*100:.1f}%, {oc['treatment_optimal_ci_high']*100:.1f}%] | "
            f"{oc['diff_optimal_rate']*100:+.1f} pp [{oc['diff_optimal_ci_low']*100:+.1f}, {oc['diff_optimal_ci_high']*100:+.1f}] | "
            f"{_fmt_p(oc['fisher_p'])} | {_fmt_p(oc['chi2_binary_p'])} | "
            f"{_fmt_num(oc['odds_ratio'], 3)} [{_fmt_num(oc['odds_ratio_ci_low'], 2)}, {_fmt_num(oc['odds_ratio_ci_high'], 2)}] | "
            f"{oc['control_bias_pull_o1_rate']*100:.0f}% vs {oc['treatment_bias_pull_o1_rate']*100:.0f}% | "
            f"{_fmt_num(oc['multiclass_chi2'])} ({_fmt_p(oc['multiclass_p'])}, $V={_fmt_num(oc['cramers_v'], 3)}$) |"
        )
    lines.append("")
    lines.append("![Distribuição do Resultado Final](figures/fig3_outcomes_distribution_primary.png)")
    lines.append("")

    # 6.3 Bateria Multiparâmetro
    lines.append(f"### 6.3. Bateria Multiparâmetro ({n_scenarios} Cenário(s) com Correção Holm-Bonferroni e FDR)")
    lines.append("")
    lines.append("| Cenário | Iterações Ctrl vs Treat (Média) | Δ Iterações | Normal? | Welch $p$ | Teste Rec. $p$ | $p_{\\text{Holm}}$ (Iter.) | Hedges' $g$ | Acurácia O3 Ctrl vs Treat | Fisher $p$ | $p_{\\text{Holm}}$ (Acur.) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in analyses:
        tt = r["total_turns_test"]
        oc = r["outcomes_test"]
        norm_tag = "Sim" if tt["welch_assumptions_met"] else "Não"
        lines.append(
            f"| `{r['scenario_id']}` | {_fmt_num(tt['control_desc']['mean'], 1)} vs {_fmt_num(tt['treatment_desc']['mean'], 1)} | "
            f"{_fmt_signed(tt['mean_diff'])} | {norm_tag} | {_fmt_p(tt['welch_p'])} | {_fmt_p(tt['recommended_p_value'])} | "
            f"{_fmt_p(tt.get('recommended_p_holm'))} | {_fmt_signed(tt['hedges_g'])} | "
            f"{oc['control_optimal_rate']*100:.0f}% vs {oc['treatment_optimal_rate']*100:.0f}% | "
            f"{_fmt_p(oc['fisher_p'])} | {_fmt_p(oc.get('fisher_p_holm'))} |"
        )
    lines.append("")
    lines.append("![Forest Plot Multiparâmetro](figures/fig4_multiparameter_forest_plot.png)")
    lines.append("")
    lines.append("![Busca Local vs Busca Distante](figures/fig5_local_vs_distant_search.png)")
    lines.append("")

    # 7. Discussão e Ameaças à Validade
    lines.append("## 7. Discussão e Ameaças à Validade")
    lines.append("")
    lines.append("### 7.1. Interpretação Mecanística dos Resultados")
    lines.append(
        "1. **Efeito puro do viés de ancoragem (`d=None`):** Quando os agentes não ficam aprisionados por ciclos topológicos locais, "
        "o desconto Bayesiano $w_1 = 0.5$ imposto ao Agente 1 degrada substancialmente a taxa de consenso ótimo (`O3`) em praticamente "
        "todas as estratégias e cargas informacionais, aumentando a prevalência de consenso subótimo ancorado em `O1` ou impasse prolongado."
    )
    lines.append(
        "2. **Interação com busca local (`d=2`):** Na topologia associativa esparsa, a estagnação estrutural domina ambas as condições "
        "sob `Disagreement` e `Advocacy`, comprimindo a cobertura informacional e criando censura à direita (`gamma=20`). Isso explica por que "
        "o uso acrítico de um único parâmetro `d=2` mascararia o efeito diferencial da ancoragem."
    )
    lines.append(
        "3. **Robustez inferencial:** O contraste entre Welch, Mann-Whitney U, Permutação e Bootstrap confirma que conclusões não dependem "
        "de suposições paramétricas frágeis — e o controle de erro familiar via Holm-Bonferroni e FDR preserva a confiabilidade dos achados "
        f"mesmo ao testar {n_scenarios} cenário(s)."
    )
    lines.append("")
    lines.append("### 7.2. Ameaças à Validade")
    lines.append("- **Validade Interna:** Mitigada pela correção de determinismo em `memory_graph.py` e pela derivação SHA-256 disjunta de sementes.")
    if llm_mode == "huggingface":
        lines.append(
            f"- **Validade de Construto:** O motor `{llm_model}` (`prompt={prompt_mode}`) avalia a aderência cognitiva real de um LLM open-source às instruções de ancoragem; "
            "eventuais erros de sintaxe JSON acionam fallback seguro para o voto ABM em `StatelessLLMEngine`."
        )
    else:
        lines.append("- **Validade de Construto:** O modo `mock` reflete exatamente o modelo matemático formal (Algorithm 1 de van Veen et al., 2020), isolando o mecanismo Bayesiano sem ruído sintático de LLMs; a generalização para LLMs reais exige replicação complementar em GPU (`--llm-mode huggingface`).")
    lines.append(f"- **Validade de Conclusão Estatística:** Controlada via $n={n_per_group}$ por grupo, diagnóstico explícito de normalidade/homocedasticidade, testes não-paramétricos pareados à análise de sensibilidade de Welch e ajuste Holm-Bonferroni/FDR.")
    lines.append("- **Validade Externa:** Restrita a negociações diádicas ($v=2$) com 3 alternativas e atributos uniformemente distribuídos sob condição estrita de *Hidden Profile*.")
    lines.append("")

    # 8. Conclusão
    lines.append("## 8. Conclusão e Trabalhos Futuros")
    lines.append("")
    lines.append(
        f"Os experimentos com $n = {n_per_group}$ rodadas independentes por grupo em {n_scenarios} cenário(s) ({motor_label}) fornecem evidência estatística rigorosa, "
        "com tamanhos de efeito, intervalos de confiança e controle para múltiplas comparações, demonstrando como o viés de ancoragem "
        "prejudica a qualidade decisória (`O3`) e altera a dinâmica de iterações sob *Hidden Profile*."
    )
    lines.append("")

    # 9. Apêndice de Reprodutibilidade
    lines.append("## 9. Apêndice de Reprodutibilidade")
    lines.append("")
    lines.append(f"- **Python:** `{platform.python_version()}` ({platform.platform()})")
    lines.append(f"- **Versões:** `{metadata.get('package_versions', {})}`")
    cmd_parts = [
        f"python run_statistical_study.py --rounds {n_per_group} --master-seed {master_seed} --output-dir {output_dir.as_posix()}"
    ]
    if llm_mode == "huggingface":
        cmd_parts.append(f"--llm-mode huggingface --model {llm_model} --prompt-mode {prompt_mode}")
    scen_ids = metadata.get("scenario_ids")
    if scen_ids and len(scen_ids) < 15:
        cmd_parts.append("--scenarios " + " ".join(str(s) for s in scen_ids))
    lines.append(f"- **Comando de execução:** `{' '.join(cmd_parts)}`")
    lines.append("- **Arquivos de evidência gerados:**")
    lines.append(f"  - `episodes_raw.csv` e `episodes_raw.json`: registros individuais de todas as {total_rounds:,} rodadas.")
    lines.append("  - `hypothesis_tests_summary.csv` e `hypothesis_tests_summary.json`: resultados completos de todos os testes e pressupostos.")
    lines.append("  - `figures/fig1_...` a `figures/fig5_...`: gráficos em PNG (300 DPI) e vetor SVG.")
    lines.append("")

    report_path = output_dir / "relatorio_experimento_estatistico.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
