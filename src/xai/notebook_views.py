"""
Renderizadores Visuais Interativos (HTML/SVG) para Jupyter Notebook.

Transforma os objetos de simulação, matrizes de Hidden Profile, grafos de memória associativa,
logs de Chain-of-Thought, valores SHAP e tabelas de ANCOVA em componentes visuais ricos
renderizados diretamente nas células do Jupyter Notebook (`IPython.display.HTML` / `SVG`),
sem exigir bibliotecas externas além da biblioteca padrão do Python.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import html
import math

from src.environment.hidden_profile import Attribute, HiddenProfileInstance
from src.environment.memory_graph import AssociativeMemoryGraph, build_team_memory_graphs
from src.simulation.negotiation_runner import BatchMetricsSummary, NegotiationResult
from src.xai.ancova_stats import ANCOVAFactorRow
from src.xai.plots import (
    render_diversity_anchoring_interaction_svg,
    render_speed_accuracy_svg,
    render_xai_dashboard_svg,
)


class NotebookHTMLView:
    """Wrapper leve compatível com Jupyter (`_repr_html_`) mesmo sem IPython instalado."""

    def __init__(self, html_content: str) -> None:
        self.html_content = html_content

    def _repr_html_(self) -> str:
        return self.html_content

    def __str__(self) -> str:
        return self.html_content


def show_in_notebook(view: NotebookHTMLView | str) -> NotebookHTMLView:
    """Exibe o bloco HTML/SVG diretamente na célula do Jupyter Notebook e retorna o objeto."""
    wrapped = view if isinstance(view, NotebookHTMLView) else NotebookHTMLView(view)
    try:
        from IPython.display import HTML, display  # type: ignore

        display(HTML(wrapped.html_content))
    except ImportError:
        pass
    return wrapped


def render_hidden_profile_html(instance: HiddenProfileInstance) -> NotebookHTMLView:
    """
    Renderiza a matriz de decisão do Hidden Profile (estilo Figura 2 de van Veen et al., 2020),
    destacando os atributos Comuns vs. Individuais e os ótimos locais divergentes (O1 vs O2 -> O3).
    """
    s1 = instance.agent_initial_scores(1)
    s2 = instance.agent_initial_scores(2)
    sg = instance.global_cumulative_scores()

    rows_html: List[str] = []
    for attr in instance.all_attributes:
        best_j = attr.best_alternative_idx
        badge_bg = "#1976d2" if attr.category == "common" else ("#d32f2f" if attr.owner == 1 else "#388e3c")
        owner_txt = (
            "Comum (Ambos)"
            if attr.category == "common"
            else f"Individual (Agente {attr.owner})"
        )
        cells = []
        for j, score in enumerate(attr.scores):
            bar_w = int(score * 100)
            weight_style = "font-weight:700; color:#0d47a1;" if j == best_j else "color:#444;"
            cells.append(
                f'<td style="padding:5px 10px; border-bottom:1px solid #eee; {weight_style}">'
                f'<div style="display:flex; align-items:center; gap:8px;">'
                f'<span style="width:42px; text-align:right;">{score:.3f}</span>'
                f'<div style="flex:1; background:#f0f4f8; height:8px; border-radius:4px; overflow:hidden;">'
                f'<div style="width:{bar_w}%; background:{"#1565c0" if j==best_j else "#90caf9"}; height:100%;"></div>'
                f'</div></div></td>'
            )
        rows_html.append(
            f"<tr>"
            f'<td style="padding:5px 10px; border-bottom:1px solid #eee; font-family:monospace; font-weight:bold;">{attr.attr_id}</td>'
            f'<td style="padding:5px 10px; border-bottom:1px solid #eee;">'
            f'<span style="background:{badge_bg}; color:#fff; padding:2px 8px; border-radius:10px; font-size:11px;">{owner_txt}</span></td>'
            f'{"".join(cells)}'
            f'<td style="padding:5px 10px; border-bottom:1px solid #eee; text-align:center; font-weight:bold;">{attr.best_alternative_name}</td>'
            f"</tr>"
        )

    html_str = f"""
    <div style="font-family:'Segoe UI', Arial, sans-serif; border:1px solid #dce1e7; border-radius:8px; padding:16px; background:#fff; margin:10px 0;">
      <h3 style="margin:0 0 12px 0; color:#1a202c;">Matriz de Decisão: Paradigma Hidden Profile (I = {instance.information_load}, r = {instance.diversity_ratio:.2f})</h3>
      <div style="display:flex; gap:12px; margin-bottom:14px; flex-wrap:wrap;">
        <div style="flex:1; min-width:210px; background:#fff5f5; border-left:4px solid #d32f2f; padding:10px 12px; border-radius:4px;">
          <div style="font-size:12px; color:#b71c1c; font-weight:bold;">VISÃO INICIAL AGENTE 1 (ENVIESADO)</div>
          <div style="font-size:13px; margin-top:4px;">O1: <b>{s1[0]:.2f}</b> | O2: {s1[1]:.2f} | O3: {s1[2]:.2f}</div>
          <div style="font-size:12px; color:#c62828; margin-top:2px;">Ótimo Local Inicial: <b>O1</b></div>
        </div>
        <div style="flex:1; min-width:210px; background:#f1f8e9; border-left:4px solid #388e3c; padding:10px 12px; border-radius:4px;">
          <div style="font-size:12px; color:#1b5e20; font-weight:bold;">VISÃO INICIAL AGENTE 2 (RACIONAL)</div>
          <div style="font-size:13px; margin-top:4px;">O1: {s2[0]:.2f} | O2: <b>{s2[1]:.2f}</b> | O3: {s2[2]:.2f}</div>
          <div style="font-size:12px; color:#2e7d32; margin-top:2px;">Ótimo Local Inicial: <b>O2</b></div>
        </div>
        <div style="flex:1; min-width:210px; background:#e3f2fd; border-left:4px solid #1565c0; padding:10px 12px; border-radius:4px;">
          <div style="font-size:12px; color:#0d47a1; font-weight:bold;">REALIDADE GLOBAL OCULTA (SOMA TOTAL)</div>
          <div style="font-size:13px; margin-top:4px;">O1: {sg[0]:.2f} | O2: {sg[1]:.2f} | O3: <b>{sg[2]:.2f}</b></div>
          <div style="font-size:12px; color:#1565c0; margin-top:2px;">Decisão Ótima Verdadeira: <b>{instance.optimal_name}</b></div>
        </div>
      </div>
      <div style="max-height:320px; overflow-y:auto; border:1px solid #eee; border-radius:6px;">
        <table style="width:100%; border-collapse:collapse; font-size:12.5px;">
          <thead style="background:#f7f9fc; position:sticky; top:0;">
            <tr>
              <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Atributo</th>
              <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Disponibilidade Inicial</th>
              <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Suporte O1</th>
              <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Suporte O2</th>
              <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Suporte O3</th>
              <th style="padding:8px 10px; text-align:center; border-bottom:2px solid #dde2e8;">Maior Suporte</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>
    </div>
    """
    return NotebookHTMLView(html_str)


def render_memory_graphs_svg_html(
    instance: HiddenProfileInstance,
    edges_per_node_d: int = 2,
    seed: int = 42,
) -> NotebookHTMLView:
    """
    Renderiza em SVG os grafos de memória associativa dos 2 agentes lado a lado
    (estilo Figura 3 de van Veen et al., 2020), diferenciando nós 'common' (azul)
    e 'individual' (vermelho).
    """
    common_attrs = [a for a in instance.all_attributes if a.category == "common"]
    ind_1 = [a for a in instance.agent_1_initial if a.category == "individual"]
    ind_2 = [a for a in instance.agent_2_initial if a.category == "individual"]
    g1, g2 = build_team_memory_graphs(common_attrs, ind_1, ind_2, edges_per_node_d=edges_per_node_d, seed=seed)

    def _draw_graph_panel(g: AssociativeMemoryGraph, cx: float, cy: float, title: str) -> List[str]:
        elems: List[str] = [
            f'<text x="{cx}" y="32" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="14" font-weight="bold" fill="#222">{title}</text>'
        ]
        nodes = sorted(g.attributes_by_id.values(), key=lambda a: (a.category != "common", int(a.attr_id.split("_")[1])))
        n_total = len(nodes)
        coords: Dict[str, Tuple[float, float]] = {}

        common_list = [a for a in nodes if a.category == "common"]
        ind_list = [a for a in nodes if a.category == "individual"]

        # Anel interno para atributos comuns e anel externo para atributos individuais (como na Fig. 3 do artigo)
        r_inner = 72.0
        r_outer = 132.0
        for idx, attr in enumerate(common_list):
            ang = (2 * math.pi * idx) / max(1, len(common_list)) - math.pi / 2
            coords[attr.attr_id] = (cx + r_inner * math.cos(ang), cy + r_inner * math.sin(ang))

        for idx, attr in enumerate(ind_list):
            ang = (2 * math.pi * idx) / max(1, len(ind_list)) - math.pi / 4
            coords[attr.attr_id] = (cx + r_outer * math.cos(ang), cy + r_outer * math.sin(ang))

        drawn_edges = set()
        for u, nbrs in g.adjacency.items():
            for v in nbrs:
                edge_key = (min(u, v), max(u, v))
                if edge_key in drawn_edges or u not in coords or v not in coords:
                    continue
                drawn_edges.add(edge_key)
                x1, y1 = coords[u]
                x2, y2 = coords[v]
                elems.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="#b0bec5" stroke-width="1.4"/>'
                )

        for attr in nodes:
            x, y = coords[attr.attr_id]
            fill = "#29b6f6" if attr.category == "common" else "#e53935"
            stroke = "#0277bd" if attr.category == "common" else "#b71c1c"
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
            elems.append(
                f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="9.5" font-weight="bold" fill="#fff">'
                f'{attr.attr_id}</text>'
            )
        return elems

    svg_parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 350" width="100%" height="100%">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
    ]
    svg_parts.extend(_draw_graph_panel(g1, 215, 185, f"Memória Associativa: Agente 1 (d={edges_per_node_d})"))
    svg_parts.extend(_draw_graph_panel(g2, 605, 185, f"Memória Associativa: Agente 2 (d={edges_per_node_d})"))
    # Legenda
    svg_parts.append('<circle cx="310" cy="332" r="7" fill="#29b6f6" stroke="#0277bd" stroke-width="1.5"/>')
    svg_parts.append('<text x="323" y="336" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#333">Atributo Comum ("common")</text>')
    svg_parts.append('<circle cx="495" cy="332" r="7" fill="#e53935" stroke="#b71c1c" stroke-width="1.5"/>')
    svg_parts.append('<text x="508" y="336" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#333">Atributo Exclusivo ("individual")</text>')
    svg_parts.append("</svg>")
    return NotebookHTMLView("\n".join(svg_parts))


def render_negotiation_timeline_html(result: NegotiationResult, max_rows: int = 20) -> NotebookHTMLView:
    """
    Renderiza a linha do tempo turno a turno da negociação, destacando em vermelho os turnos
    onde o viés de ancoragem prevaleceu sobre a evidência real (O3) no Chain-of-Thought.
    """
    status_bg = "#e8f5e9" if result.reached_optimal_consensus else "#ffebee"
    status_border = "#2e7d32" if result.reached_optimal_consensus else "#c62828"
    status_title = (
        f"CONSENSO ÓTIMO ALCANÇADO ({result.optimal_choice}) EM {result.total_turns} TURNOS"
        if result.reached_optimal_consensus
        else f"FALHA / ESTAGNAÇÃO ({result.TerminationReason}) APÓS {result.total_turns} TURNOS"
    )

    turn_rows: List[str] = []
    displayed_records = []
    for rec in result.audit_log:
        if rec.turn <= 6 or rec.is_novel_to_receiver or rec.anchoring_prevailed_on_agent_1:
            displayed_records.append(rec)
        if len(displayed_records) >= max_rows:
            break

    for rec in displayed_records:
        row_bg = "#fff8f6" if rec.anchoring_prevailed_on_agent_1 else "#ffffff"
        nov_badge = (
            '<span style="background:#2e7d32; color:#fff; padding:1px 6px; border-radius:4px; font-size:10px;">INÉDITO</span>'
            if rec.is_novel_to_receiver
            else '<span style="background:#9e9e9e; color:#fff; padding:1px 6px; border-radius:4px; font-size:10px;">REPETIDO</span>'
        )
        anchor_badge = (
            '<div style="margin-top:4px; display:inline-block; background:#d32f2f; color:#fff; padding:2px 8px; border-radius:4px; font-size:10.5px; font-weight:bold;">'
            '⚠️ VIÉS DE ANCORAGEM BLOQUEOU O3 (Contrafactual sem viés = O3)</div>'
            if rec.anchoring_prevailed_on_agent_1
            else ""
        )

        turn_rows.append(
            f'<tr style="background:{row_bg}; border-bottom:1px solid #eaeaea;">'
            f'<td style="padding:8px; font-weight:bold; text-align:center;">#{rec.turn:02d}</td>'
            f'<td style="padding:8px; font-weight:600; color:{"#b71c1c" if rec.speaker_id==1 else "#1b5e20"};">{html.escape(rec.speaker_name)}</td>'
            f'<td style="padding:8px;"><code style="font-weight:bold;">{rec.shared_attr_id}</code> ({rec.shared_attr_category}) {nov_badge}</td>'
            f'<td style="padding:8px; text-align:center;"><b>{rec.agent_1_vote}</b> <span style="color:#666; font-size:11px;">(s/ viés: {rec.agent_1_unbiased_counterfactual_vote})</span></td>'
            f'<td style="padding:8px; text-align:center;"><b>{rec.agent_2_vote}</b></td>'
            f'<td style="padding:8px; font-size:12px; color:#333;">{html.escape(rec.speaker_cot)}{anchor_badge}</td>'
            f"</tr>"
        )

    c_shap1 = result.agent_1_coalition_shap
    c_shap2 = result.agent_2_coalition_shap

    html_out = f"""
    <div style="font-family:'Segoe UI', Arial, sans-serif; border:1px solid #dce1e7; border-radius:8px; padding:16px; background:#fff; margin:10px 0;">
      <div style="background:{status_bg}; border-left:5px solid {status_border}; padding:10px 14px; border-radius:4px; margin-bottom:14px;">
        <div style="font-weight:bold; font-size:14px; color:{status_border};">{status_title}</div>
        <div style="font-size:12.5px; color:#333; margin-top:4px;">
          Cobertura Individual: <b>{result.information_coverage*100:.1f}%</b> |
          Turnos Bloqueados pela Ancoragem: <b>{len(result.anchoring_prevalence_turns)}</b> ({result.anchoring_prevalence_turns[:8]}) |
          EAR Final (Ag.1 vs Ag.2): <b>{result.agent_1_final_ear:.3f}</b> vs <b>{result.agent_2_final_ear:.3f}</b> |
          Razão SHAP Ext/Própria (Ag.1 vs Ag.2): <b>{c_shap1.other_to_self_ratio:.3f}</b> vs <b>{c_shap2.other_to_self_ratio:.3f}</b>
        </div>
      </div>
      <div style="max-height:380px; overflow-y:auto; border:1px solid #eee; border-radius:6px;">
        <table style="width:100%; border-collapse:collapse; font-size:12.5px;">
          <thead style="background:#f7f9fc; position:sticky; top:0;">
            <tr>
              <th style="padding:8px; border-bottom:2px solid #dde2e8;">Turno</th>
              <th style="padding:8px; text-align:left; border-bottom:2px solid #dde2e8;">Orador</th>
              <th style="padding:8px; text-align:left; border-bottom:2px solid #dde2e8;">Atributo</th>
              <th style="padding:8px; text-align:center; border-bottom:2px solid #dde2e8;">Voto Ag.1 (Enviesado)</th>
              <th style="padding:8px; text-align:center; border-bottom:2px solid #dde2e8;">Voto Ag.2 (Racional)</th>
              <th style="padding:8px; text-align:left; border-bottom:2px solid #dde2e8;">Log de Raciocínio (Chain-of-Thought) &amp; XAI</th>
            </tr>
          </thead>
          <tbody>
            {"".join(turn_rows)}
          </tbody>
        </table>
      </div>
    </div>
    """
    return NotebookHTMLView(html_out)


def render_ancova_and_factorial_html(
    summaries: Sequence[BatchMetricsSummary],
    ancova_rows: Sequence[ANCOVAFactorRow],
) -> NotebookHTMLView:
    """Renderiza a Tabela III (ANCOVA) e o resumo da grade fatorial em HTML formatado para o Notebook."""
    anc_html = []
    for r in ancova_rows:
        f_txt = f"{r.f_statistic:.2f}" if r.factor != "Residual" else "—"
        bar_w = int(min(100.0, r.strength_of_effect_pct))
        anc_html.append(
            f'<tr style="border-bottom:1px solid #eee;">'
            f'<td style="padding:7px 10px; font-weight:600;">{html.escape(r.factor)}</td>'
            f'<td style="padding:7px 10px;">'
            f'<div style="display:flex; align-items:center; gap:8px;">'
            f'<span style="width:48px; text-align:right; font-weight:bold;">{r.strength_of_effect_pct:.1f}%</span>'
            f'<div style="flex:1; background:#edf2f7; height:10px; border-radius:4px; overflow:hidden;">'
            f'<div style="width:{bar_w}%; background:#2b6cb0; height:100%;"></div></div></div></td>'
            f'<td style="padding:7px 10px; text-align:right; font-family:monospace;">{r.sum_of_squares:.2f}</td>'
            f'<td style="padding:7px 10px; text-align:center;">{r.df}</td>'
            f'<td style="padding:7px 10px; text-align:right; font-weight:bold;">{f_txt}</td>'
            f"</tr>"
        )

    html_str = f"""
    <div style="font-family:'Segoe UI', Arial, sans-serif; border:1px solid #dce1e7; border-radius:8px; padding:16px; background:#fff; margin:10px 0;">
      <h3 style="margin:0 0 10px 0; color:#1a202c;">Tabela III (ANCOVA): Decomposição da Variância na Acurácia da Decisão (Equação 5)</h3>
      <table style="width:100%; border-collapse:collapse; font-size:13px;">
        <thead style="background:#f7f9fc;">
          <tr>
            <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Fator Experimental</th>
            <th style="padding:8px 10px; text-align:left; border-bottom:2px solid #dde2e8;">Força do Efeito (η²)</th>
            <th style="padding:8px 10px; text-align:right; border-bottom:2px solid #dde2e8;">Soma dos Quadrados (SS)</th>
            <th style="padding:8px 10px; text-align:center; border-bottom:2px solid #dde2e8;">df</th>
            <th style="padding:8px 10px; text-align:right; border-bottom:2px solid #dde2e8;">Estatística F</th>
          </tr>
        </thead>
        <tbody>
          {"".join(anc_html)}
        </tbody>
      </table>
    </div>
    """
    return NotebookHTMLView(html_str)
