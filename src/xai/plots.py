"""
Geração de Gráficos Científicos e Painéis de Explainable AI (SVG Nativo + Exportação CSV/JSON).

Gera visualizações vetoriais (.svg) sem depender obrigatoriamente de bibliotecas gráficas externas
(e com suporte opcional a Matplotlib quando instalado), reproduzindo:
1. `speed_accuracy_anchoring.svg`: Curvas de Acurácia (%) e Velocidade (Mediana de Interações)
   em função da Carga de Informação (I) para as 4 estratégias e diferentes níveis de ancoragem (Fig. 5 do artigo).
2. `xai_shap_attention_dashboard.svg`: Painel comparativo de Valores SHAP (atributos próprios vs. externos)
   e External Attention Ratio (EAR) entre o Agente 1 (Enviesado) e o Agente 2 (Racional).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import csv
import json
import math

from src.simulation.negotiation_runner import BatchMetricsSummary
from src.xai.shap_explainer import CoalitionSHAPReport


STRATEGY_ORDER = ("Agreement", "Advocacy", "Disagreement", "Random")


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val


def export_batch_results_to_csv_and_json(
    summaries: Sequence[BatchMetricsSummary],
    output_dir: str | Path = "results",
) -> Tuple[Path, Path]:
    """Salva todas as métricas da grade experimental em CSV e JSON para análise estatística (ANCOVA)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_file = out_path / "factorial_experiment_metrics.csv"
    json_file = out_path / "factorial_experiment_metrics.json"

    rows = [
        {
            "strategy": s.strategy,
            "information_load": s.information_load,
            "diversity_ratio": s.diversity_ratio,
            "agent_1_weight_w": s.agent_1_weight_w,
            "edges_per_node_d": s.edges_per_node_d,
            "noise_epsilon": s.noise_epsilon,
            "num_episodes": s.num_episodes,
            "accuracy": s.accuracy,
            "speed_median_turns": s.speed_median_turns,
            "stagnation_rate": s.stagnation_rate,
            "bias_pull_rate": s.bias_pull_rate,
            "mean_info_coverage": s.mean_info_coverage,
            "mean_agent_1_ear": s.mean_agent_1_ear,
            "mean_agent_2_ear": s.mean_agent_2_ear,
        }
        for s in summaries
    ]

    if rows:
        with csv_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    sanitized_rows = [
        {k: _sanitize_json_value(v) for k, v in row.items()}
        for row in rows
    ]
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(sanitized_rows, f, indent=2, ensure_ascii=False, allow_nan=False)

    return csv_file, json_file


def render_speed_accuracy_svg(
    summaries: Sequence[BatchMetricsSummary],
    output_path: str | Path = "results/speed_accuracy_anchoring.svg",
) -> Path:
    """
    Renderiza a Figura 5 de van Veen et al. (2020) ("Effect of Anchoring on Decision Speed and Accuracy")
    em SVG vetorial de alta resolução:
    - Linha superior: 4 painéis (Agreement, Advocacy, Disagreement, Random) para Decision Accuracy (%).
    - Linha inferior: 4 painéis para Interactions (median speed).
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1120, 620
    margin_left, margin_top = 80, 65
    panel_w, panel_h = 225, 210
    gap_x, gap_y = 28, 55

    # Agrupa por (strategy, agent_1_weight_w) ordenado por information_load
    loads = sorted({s.information_load for s in summaries})
    min_load = min(loads) if loads else 8
    max_load = max(loads) if len(loads) > 1 else min_load + 16
    weights = sorted({s.agent_1_weight_w for s in summaries}, reverse=True)

    weight_styles: Dict[float, Tuple[str, str, str]] = {
        1.0: ("#66bb6a", "#9e9e9e", "Sem ancoragem (w1 = 1.0)"),
        0.75: ("#2e7d32", "#616161", "Ancoragem leve (w1 = 0.75)"),
        0.5: ("#1b5e20", "#212121", "Ancoragem forte (w1 = 0.5)"),
    }

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="100%">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="560" y="32" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="18" font-weight="bold" fill="#1a1a1a">'
        'Efeito da Ancoragem na Velocidade e Acurácia da Decisão (2 Agentes)</text>',
    ]

    def x_coord(load_val: int, col_idx: int) -> float:
        x0 = margin_left + col_idx * (panel_w + gap_x)
        if max_load == min_load:
            return x0 + panel_w / 2
        return x0 + 15 + ((load_val - min_load) / (max_load - min_load)) * (panel_w - 30)

    def y_acc_coord(acc_pct: float) -> float:
        y0 = margin_top
        return y0 + panel_h - (max(0.0, min(100.0, acc_pct)) / 100.0) * (panel_h - 20) - 10

    max_speed = max(
        [s.speed_median_turns for s in summaries if s.speed_median_turns == s.speed_median_turns] + [30.0]
    )
    max_speed_axis = max(25.0, float(int(max_speed // 5 + 1) * 5))

    def y_spd_coord(spd: float) -> float:
        y0 = margin_top + panel_h + gap_y
        clamped = max(0.0, min(max_speed_axis, spd))
        return y0 + panel_h - (clamped / max_speed_axis) * (panel_h - 20) - 10

    # Rótulos do eixo Y
    svg_lines.append(
        f'<text x="24" y="{margin_top + panel_h / 2}" text-anchor="middle" '
        f'transform="rotate(-90 24 {margin_top + panel_h / 2})" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#222">'
        f'Acurácia da Decisão (%)</text>'
    )
    svg_lines.append(
        f'<text x="24" y="{margin_top + panel_h + gap_y + panel_h / 2}" text-anchor="middle" '
        f'transform="rotate(-90 24 {margin_top + panel_h + gap_y + panel_h / 2})" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#222">'
        f'Interações (Mediana)</text>'
    )

    panel_titles = ["a) Agreement", "b) Advocacy", "c) Disagreement", "d) Random"]

    for col, strat in enumerate(STRATEGY_ORDER):
        x0 = margin_left + col * (panel_w + gap_x)
        y_top = margin_top
        y_bot = margin_top + panel_h + gap_y

        # Título da coluna
        svg_lines.append(
            f'<text x="{x0 + panel_w / 2}" y="{y_top - 12}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="bold" fill="#222">'
            f'{panel_titles[col]}</text>'
        )

        # Caixas dos painéis
        svg_lines.append(
            f'<rect x="{x0}" y="{y_top}" width="{panel_w}" height="{panel_h}" '
            f'fill="none" stroke="#444" stroke-width="1.2"/>'
        )
        svg_lines.append(
            f'<rect x="{x0}" y="{y_bot}" width="{panel_w}" height="{panel_h}" '
            f'fill="none" stroke="#444" stroke-width="1.2"/>'
        )

        # Linhas de grade horizontais (Acurácia: 0, 20, 40, 60, 80, 100)
        for pct in (0, 20, 40, 60, 80, 100):
            yg = y_acc_coord(pct)
            svg_lines.append(
                f'<line x1="{x0}" y1="{yg:.1f}" x2="{x0 + panel_w}" y2="{yg:.1f}" '
                f'stroke="#eaeaea" stroke-width="1"/>'
            )
            if col == 0:
                svg_lines.append(
                    f'<text x="{x0 - 8}" y="{yg + 4:.1f}" text-anchor="end" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#555">{pct}</text>'
                )

        # Linhas de grade horizontais (Velocidade)
        for step_idx in range(6):
            val = (max_speed_axis / 5.0) * step_idx
            yg = y_spd_coord(val)
            svg_lines.append(
                f'<line x1="{x0}" y1="{yg:.1f}" x2="{x0 + panel_w}" y2="{yg:.1f}" '
                f'stroke="#eaeaea" stroke-width="1"/>'
            )
            if col == 0:
                svg_lines.append(
                    f'<text x="{x0 - 8}" y="{yg + 4:.1f}" text-anchor="end" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#555">{int(val)}</text>'
                )

        # Eixo X (Information Load)
        for lv in loads:
            xg = x_coord(lv, col)
            svg_lines.append(
                f'<text x="{xg:.1f}" y="{y_bot + panel_h + 16}" text-anchor="middle" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#444">{lv}</text>'
            )
        svg_lines.append(
            f'<text x="{x0 + panel_w / 2}" y="{y_bot + panel_h + 36}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#222">Carga de Informação (I)</text>'
        )

        # Plota as séries para cada peso w1
        for w_val in weights:
            cell_items = sorted(
                [s for s in summaries if s.strategy == strat and abs(s.agent_1_weight_w - w_val) < 1e-6],
                key=lambda x: x.information_load,
            )
            if not cell_items:
                continue

            acc_color, spd_color, _ = weight_styles.get(
                w_val, ("#1b5e20", "#212121", f"w1={w_val}")
            )
            stroke_w = "2.6" if w_val <= 0.5 else ("2.0" if w_val < 1.0 else "1.6")

            # Polilinha de Acurácia
            acc_pts = [
                f"{x_coord(it.information_load, col):.1f},{y_acc_coord(it.accuracy * 100.0):.1f}"
                for it in cell_items
            ]
            if len(acc_pts) >= 2:
                svg_lines.append(
                    f'<polyline fill="none" stroke="{acc_color}" stroke-width="{stroke_w}" '
                    f'points="{" ".join(acc_pts)}"/>'
                )
            for it in cell_items:
                cx = x_coord(it.information_load, col)
                cy = y_acc_coord(it.accuracy * 100.0)
                svg_lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{acc_color}"/>')

            # Polilinha de Velocidade (apenas pontos com mediana válida)
            valid_spd = [it for it in cell_items if it.speed_median_turns == it.speed_median_turns]
            spd_pts = [
                f"{x_coord(it.information_load, col):.1f},{y_spd_coord(it.speed_median_turns):.1f}"
                for it in valid_spd
            ]
            if len(spd_pts) >= 2:
                svg_lines.append(
                    f'<polyline fill="none" stroke="{spd_color}" stroke-width="{stroke_w}" '
                    f'points="{" ".join(spd_pts)}"/>'
                )
            for it in valid_spd:
                cx = x_coord(it.information_load, col)
                cy = y_spd_coord(it.speed_median_turns)
                svg_lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{spd_color}"/>')

    # Legenda no primeiro painel
    leg_x = margin_left + 12
    leg_y = margin_top + 18
    for idx, w_val in enumerate(weights):
        acc_color, _, label = weight_styles.get(w_val, ("#1b5e20", "#212121", f"w1={w_val}"))
        ly = leg_y + idx * 16
        svg_lines.append(
            f'<line x1="{leg_x}" y1="{ly}" x2="{leg_x + 18}" y2="{ly}" stroke="{acc_color}" stroke-width="2.4"/>'
        )
        svg_lines.append(
            f'<text x="{leg_x + 24}" y="{ly + 4}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="10" fill="#333">{label}</text>'
        )

    svg_lines.append("</svg>")
    out_file.write_text("\n".join(svg_lines), encoding="utf-8")
    return out_file


def render_xai_dashboard_svg(
    agent_1_shap: CoalitionSHAPReport,
    agent_2_shap: CoalitionSHAPReport,
    agent_1_ear: float,
    agent_2_ear: float,
    output_path: str | Path = "results/xai_shap_attention_dashboard.svg",
) -> Path:
    """
    Gera um painel visual XAI (.svg) comparando:
    1. A importância média SHAP atribuída aos atributos próprios vs. externos para o Agente 1 e Agente 2.
    2. O External Attention Ratio (EAR) nos spans do prompt.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    width, height = 880, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="100%">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="440" y="34" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="17" font-weight="bold" fill="#1a1a1a">'
        'Painel Explainable AI (XAI): Impacto do Viés de Ancoragem (SHAP &amp; Attention EAR)</text>',
    ]

    # Painel Esquerdo: Razão SHAP (Evidência Externa vs Própria)
    svg.append('<rect x="50" y="65" width="360" height="300" fill="#fafafa" stroke="#ddd" rx="6"/>')
    svg.append(
        '<text x="230" y="92" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="13" font-weight="bold" fill="#222">Importância Média SHAP por Origem do Atributo</text>'
    )

    max_imp = max(
        agent_1_shap.mean_self_importance,
        agent_1_shap.mean_other_importance,
        agent_2_shap.mean_self_importance,
        agent_2_shap.mean_other_importance,
        0.1,
    )
    bar_max_h = 180.0
    base_y = 310.0

    bars = [
        ("Ag.1 Própria", agent_1_shap.mean_self_importance, "#1565c0", 85),
        ("Ag.1 Externa (w=0.5)", agent_1_shap.mean_other_importance, "#ef5350", 165),
        ("Ag.2 Própria", agent_2_shap.mean_self_importance, "#1565c0", 255),
        ("Ag.2 Externa (w=1.0)", agent_2_shap.mean_other_importance, "#42a5f5", 335),
    ]
    for label, val, color, bx in bars:
        bh = (val / max_imp) * bar_max_h
        by = base_y - bh
        svg.append(f'<rect x="{bx - 22}" y="{by:.1f}" width="44" height="{bh:.1f}" fill="{color}" rx="3"/>')
        svg.append(
            f'<text x="{bx}" y="{by - 6:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="10" font-weight="bold" fill="#222">{val:.3f}</text>'
        )
        svg.append(
            f'<text x="{bx}" y="{base_y + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="9.5" fill="#333">{label}</text>'
        )

    # Painel Direito: External Attention Ratio (EAR)
    svg.append('<rect x="460" y="65" width="370" height="300" fill="#fafafa" stroke="#ddd" rx="6"/>')
    svg.append(
        '<text x="645" y="92" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="13" font-weight="bold" fill="#222">External Attention Ratio (EAR) nos Tokens</text>'
    )

    # Linha de referência 0.50 (Equilíbrio Racional)
    ref_y = base_y - 0.50 * bar_max_h
    svg.append(
        f'<line x1="485" y1="{ref_y:.1f}" x2="805" y2="{ref_y:.1f}" '
        f'stroke="#666" stroke-dasharray="5,4" stroke-width="1.3"/>'
    )
    svg.append(
        f'<text x="800" y="{ref_y - 6:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="10" fill="#555">Equilíbrio Sem Viés (EAR = 0.50)</text>'
    )

    ear_bars = [
        ("Agente 1 (Enviesado)", agent_1_ear, "#d32f2f", 575),
        ("Agente 2 (Racional)", agent_2_ear, "#388e3c", 715),
    ]
    for label, ear_val, color, bx in ear_bars:
        bh = min(1.0, max(0.0, ear_val)) * bar_max_h
        by = base_y - bh
        svg.append(f'<rect x="{bx - 32}" y="{by:.1f}" width="64" height="{bh:.1f}" fill="{color}" rx="4"/>')
        svg.append(
            f'<text x="{bx}" y="{by - 8:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11" font-weight="bold" fill="#222">{ear_val:.3f}</text>'
        )
        svg.append(
            f'<text x="{bx}" y="{base_y + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11" fill="#222">{label}</text>'
        )

    svg.append("</svg>")
    out_file.write_text("\n".join(svg), encoding="utf-8")
    return out_file


def render_diversity_anchoring_interaction_svg(
    summaries: Sequence[BatchMetricsSummary],
    output_path: str | Path = "results/diversity_anchoring_interaction.svg",
) -> Path:
    """
    Renderiza a Figura 7 de van Veen et al. (2020) ("Interaction Between Anchoring and Team Diversity
    on Decision Speed and Accuracy") em SVG vetorial:
    Compara equipes diversas (r=0.75, verde escuro) vs. homogêneas (r=0.25, verde claro),
    com ancoragem (w1=0.5, linha tracejada) vs. sem ancoragem (w1=1.0, linha contínua).
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1120, 620
    margin_left, margin_top = 80, 65
    panel_w, panel_h = 225, 210
    gap_x, gap_y = 28, 55

    loads = sorted({s.information_load for s in summaries})
    min_load = min(loads) if loads else 12
    max_load = max(loads) if len(loads) > 1 else min_load + 12

    def x_coord(load_val: int, col_idx: int) -> float:
        x0 = margin_left + col_idx * (panel_w + gap_x)
        if max_load == min_load:
            return x0 + panel_w / 2
        return x0 + 15 + ((load_val - min_load) / (max_load - min_load)) * (panel_w - 30)

    def y_acc_coord(acc_pct: float) -> float:
        y0 = margin_top
        return y0 + panel_h - (max(0.0, min(100.0, acc_pct)) / 100.0) * (panel_h - 20) - 10

    max_speed = max(
        [s.speed_median_turns for s in summaries if s.speed_median_turns == s.speed_median_turns] + [30.0]
    )
    max_speed_axis = max(25.0, float(int(max_speed // 5 + 1) * 5))

    def y_spd_coord(spd: float) -> float:
        y0 = margin_top + panel_h + gap_y
        clamped = max(0.0, min(max_speed_axis, spd))
        return y0 + panel_h - (clamped / max_speed_axis) * (panel_h - 20) - 10

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="100%">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="560" y="32" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="18" font-weight="bold" fill="#1a1a1a">'
        'Interação entre Ancoragem e Diversidade de Informação (r=0.75 vs r=0.25)</text>',
        f'<text x="24" y="{margin_top + panel_h / 2}" text-anchor="middle" '
        f'transform="rotate(-90 24 {margin_top + panel_h / 2})" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#222">'
        f'Acurácia da Decisão (%)</text>',
        f'<text x="24" y="{margin_top + panel_h + gap_y + panel_h / 2}" text-anchor="middle" '
        f'transform="rotate(-90 24 {margin_top + panel_h + gap_y + panel_h / 2})" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#222">'
        f'Interações (Mediana)</text>',
    ]

    # (r_val, w_val, acc_color, spd_color, dasharray, label)
    series_specs = [
        (0.75, 1.0, "#1b5e20", "#bf360c", "none", "Diverso (r=0.75), sem viés (w1=1.0)"),
        (0.75, 0.5, "#1b5e20", "#bf360c", "6,4", "Diverso (r=0.75), ancorado (w1=0.5)"),
        (0.25, 1.0, "#81c784", "#ffb74d", "none", "Homogêneo (r=0.25), sem viés (w1=1.0)"),
        (0.25, 0.5, "#81c784", "#ffb74d", "6,4", "Homogêneo (r=0.25), ancorado (w1=0.5)"),
    ]

    panel_titles = ["a) Agreement", "b) Advocacy", "c) Disagreement", "d) Random"]

    for col, strat in enumerate(STRATEGY_ORDER):
        x0 = margin_left + col * (panel_w + gap_x)
        y_top = margin_top
        y_bot = margin_top + panel_h + gap_y

        svg_lines.append(
            f'<text x="{x0 + panel_w / 2}" y="{y_top - 12}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="bold" fill="#222">'
            f'{panel_titles[col]}</text>'
        )
        svg_lines.append(
            f'<rect x="{x0}" y="{y_top}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#444" stroke-width="1.2"/>'
        )
        svg_lines.append(
            f'<rect x="{x0}" y="{y_bot}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#444" stroke-width="1.2"/>'
        )

        for pct in (0, 20, 40, 60, 80, 100):
            yg = y_acc_coord(pct)
            svg_lines.append(f'<line x1="{x0}" y1="{yg:.1f}" x2="{x0 + panel_w}" y2="{yg:.1f}" stroke="#eaeaea" stroke-width="1"/>')
            if col == 0:
                svg_lines.append(
                    f'<text x="{x0 - 8}" y="{yg + 4:.1f}" text-anchor="end" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#555">{pct}</text>'
                )

        for step_idx in range(6):
            val = (max_speed_axis / 5.0) * step_idx
            yg = y_spd_coord(val)
            svg_lines.append(f'<line x1="{x0}" y1="{yg:.1f}" x2="{x0 + panel_w}" y2="{yg:.1f}" stroke="#eaeaea" stroke-width="1"/>')
            if col == 0:
                svg_lines.append(
                    f'<text x="{x0 - 8}" y="{yg + 4:.1f}" text-anchor="end" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#555">{int(val)}</text>'
                )

        for lv in loads:
            xg = x_coord(lv, col)
            svg_lines.append(
                f'<text x="{xg:.1f}" y="{y_bot + panel_h + 16}" text-anchor="middle" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#444">{lv}</text>'
            )
        svg_lines.append(
            f'<text x="{x0 + panel_w / 2}" y="{y_bot + panel_h + 36}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#222">Carga de Informação (I)</text>'
        )

        for r_val, w_val, acc_color, spd_color, dash, _ in series_specs:
            cell_items = sorted(
                [
                    s for s in summaries
                    if s.strategy == strat
                    and abs(s.diversity_ratio - r_val) < 1e-6
                    and abs(s.agent_1_weight_w - w_val) < 1e-6
                ],
                key=lambda x: x.information_load,
            )
            if not cell_items:
                continue

            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            acc_pts = [
                f"{x_coord(it.information_load, col):.1f},{y_acc_coord(it.accuracy * 100.0):.1f}"
                for it in cell_items
            ]
            if len(acc_pts) >= 2:
                svg_lines.append(
                    f'<polyline fill="none" stroke="{acc_color}" stroke-width="2.2"{dash_attr} '
                    f'points="{" ".join(acc_pts)}"/>'
                )

            valid_spd = [it for it in cell_items if it.speed_median_turns == it.speed_median_turns]
            spd_pts = [
                f"{x_coord(it.information_load, col):.1f},{y_spd_coord(it.speed_median_turns):.1f}"
                for it in valid_spd
            ]
            if len(spd_pts) >= 2:
                svg_lines.append(
                    f'<polyline fill="none" stroke="{spd_color}" stroke-width="2.2"{dash_attr} '
                    f'points="{" ".join(spd_pts)}"/>'
                )

    leg_x = margin_left + 8
    leg_y = margin_top + 14
    for idx, (_, _, acc_color, _, dash, label) in enumerate(series_specs):
        ly = leg_y + idx * 14
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        svg_lines.append(
            f'<line x1="{leg_x}" y1="{ly}" x2="{leg_x + 18}" y2="{ly}" stroke="{acc_color}" stroke-width="2.2"{dash_attr}/>'
        )
        svg_lines.append(
            f'<text x="{leg_x + 22}" y="{ly + 3.5}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="9" fill="#333">{label}</text>'
        )

    svg_lines.append("</svg>")
    out_file.write_text("\n".join(svg_lines), encoding="utf-8")
    return out_file

