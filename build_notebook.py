"""
Script Auxiliar para Gerar e Pré-Popular o Notebook Principal (`experimento_negociacao_xai.ipynb`)
com todas as células executadas e saídas visuais (HTML/SVG) embutidas.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.environment.hidden_profile import generate_hidden_profile
from src.simulation.negotiation_runner import run_factorial_sweep, run_negotiation_episode
from src.xai.ancova_stats import compute_ancova_table
from src.xai.notebook_views import (
    render_ancova_and_factorial_html,
    render_hidden_profile_html,
    render_memory_graphs_svg_html,
    render_negotiation_timeline_html,
)
from src.xai.plots import (
    export_batch_results_to_csv_and_json,
    render_diversity_anchoring_interaction_svg,
    render_speed_accuracy_svg,
    render_xai_dashboard_svg,
)


def _src_lines(code: str) -> list[str]:
    lines = code.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else [])


def _html_output(html_str: str, exec_count: int) -> dict:
    return {
        "data": {
            "text/html": _src_lines(html_str),
            "text/plain": ["<NotebookHTMLView>"],
        },
        "execution_count": exec_count,
        "metadata": {},
        "output_type": "execute_result",
    }


def build_populated_notebooks() -> None:
    root = Path(__file__).resolve().parent
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Executa a instância Hidden Profile e os grafos de memória
    instance = generate_hidden_profile(information_load=16, diversity_ratio=0.50, seed=2)
    hp_view = render_hidden_profile_html(instance)
    graphs_view = render_memory_graphs_svg_html(instance, edges_per_node_d=2, seed=42)

    # 2. Executa a partida com viés de ancoragem (w1=0.5) vs controle sem viés (w1=1.0)
    res_biased = run_negotiation_episode(
        instance=instance,
        strategy="Disagreement",
        agent_1_weight_w=0.50,
        agent_2_weight_w=1.00,
        edges_per_node_d=2,
        stopping_threshold_gamma=20,
        seed=12,
    )
    res_unbiased = run_negotiation_episode(
        instance=instance,
        strategy="Disagreement",
        agent_1_weight_w=1.00,
        agent_2_weight_w=1.00,
        edges_per_node_d=2,
        stopping_threshold_gamma=20,
        seed=12,
    )
    timeline_biased_view = render_negotiation_timeline_html(res_biased, max_rows=14)
    timeline_unbiased_view = render_negotiation_timeline_html(res_unbiased, max_rows=14)

    # 3. Painel XAI (SHAP + EAR)
    xai_svg_path = render_xai_dashboard_svg(
        res_biased.agent_1_coalition_shap,
        res_biased.agent_2_coalition_shap,
        res_biased.agent_1_final_ear,
        res_biased.agent_2_final_ear,
        output_path=results_dir / "xai_shap_attention_dashboard.svg",
    )
    xai_svg_str = xai_svg_path.read_text(encoding="utf-8")

    # 4. Estudo Fatorial Completo, ANCOVA e Gráficos Fig. 5 e Fig. 7
    summaries = run_factorial_sweep(
        information_loads=(12, 24, 48, 72),
        anchoring_weights=(1.0, 0.75, 0.50),
        diversity_ratios=(0.25, 0.50, 0.75),
        edges_per_node_d=2,
        episodes_per_cell=25,
        stopping_threshold_gamma=20,
        base_seed=42,
    )
    export_batch_results_to_csv_and_json(summaries, output_dir=results_dir)
    ancova_rows = compute_ancova_table(summaries)
    ancova_view = render_ancova_and_factorial_html(summaries, ancova_rows)

    r50_summaries = [s for s in summaries if abs(s.diversity_ratio - 0.50) < 1e-6]
    fig5_svg_path = render_speed_accuracy_svg(
        r50_summaries,
        output_path=results_dir / "speed_accuracy_anchoring.svg",
    )
    fig5_svg_str = fig5_svg_path.read_text(encoding="utf-8")

    fig7_svg_path = render_diversity_anchoring_interaction_svg(
        summaries,
        output_path=results_dir / "diversity_anchoring_interaction.svg",
    )
    fig7_svg_str = fig7_svg_path.read_text(encoding="utf-8")

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """# Experimento Completo: Negociação de Agentes sob Viés de Ancoragem e *Hidden Profile*

**Referência Base:** van Veen, D.-J., Kudesia, R. S., & Heinimann, H. R. (2020). *An Agent-Based Model of Collective Decision-Making: How Information Sharing Strategies Scale With Information Overload*. IEEE Transactions on Computational Social Systems, 7(3), 751–767.

---

### Painel de Execução e Visualização Interativa
Este notebook concentra **toda a execução e visualização** do experimento:
1. **Parametrização e Geração do Dataset (*Hidden Profile*):** Matriz estocástica onde o Agente 1 (enviesado) começa preferindo `O1`, o Agente 2 (racional) prefere `O2`, e a decisão ótima global oculta é `O3`.
2. **Topologia da Memória Associativa (Grafos):** Visualização dos nós comuns (*common*) e exclusivos (*individual*) conectados com *rewiring* de 20%.
3. **Execução Comparativa do Loop de Negociação e Auditoria de *Chain-of-Thought*:** Comparação direta da mesma partida **com viés de ancoragem ($w_1 = 0.5$)** versus **sem viés ($w_1 = 1.0$)**.
4. **Explainable AI (XAI):** Painel visual de **Valores SHAP** (atributos próprios vs. recebidos) e **Rastreamento de Atenção (`EAR`)**.
5. **Simulação Fatorial em Lote, Gráficos *Speed-Accuracy* (Figuras 5 e 7 do artigo) e ANCOVA (Tabela III).**"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 1,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """import os
import sys
from pathlib import Path
import torch

IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
SAVE_TO_DRIVE = True  # Persiste resultados no Google Drive quando rodando no Colab

if IN_COLAB:
    REPO_URL = "https://github.com/HodricVieira/negociacao-agentes-enviesados.git"
    REPO_BRANCH = "notebook"
    REPO_DIR = Path("/content/negociacao-agentes-enviesados")

    if not REPO_DIR.exists():
        !git clone -b {REPO_BRANCH} {REPO_URL} {REPO_DIR}
    else:
        !git -C {REPO_DIR} pull --ff-only

    os.chdir(REPO_DIR)
    PROJECT_ROOT = REPO_DIR
    !pip install -q -r requirements.txt

    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        OUTPUT_DIR = Path("/content/drive/MyDrive/colab_results/negociacao-agentes-enviesados")
    else:
        OUTPUT_DIR = PROJECT_ROOT / "results"
else:
    # Garante que a raiz do projeto esteja no sys.path (funciona tanto na raiz quanto dentro de notebooks/)
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    OUTPUT_DIR = PROJECT_ROOT / "results"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU ativa: {gpu_name} ({vram_gb:.1f} GB VRAM)")
else:
    print("Sem GPU CUDA detectada — usando fallback 'mock' (ou force LLM_MODE = 'huggingface').")

from src.agents.llm_engine import StatelessLLMEngine
from src.environment.hidden_profile import generate_hidden_profile
from src.simulation.negotiation_runner import run_negotiation_episode, run_factorial_sweep
from src.xai.ancova_stats import compute_ancova_table
from src.xai.notebook_views import (
    NotebookHTMLView,
    render_hidden_profile_html,
    render_memory_graphs_svg_html,
    render_negotiation_timeline_html,
    render_ancova_and_factorial_html,
)
from src.xai.plots import (
    export_batch_results_to_csv_and_json,
    render_speed_accuracy_svg,
    render_xai_dashboard_svg,
    render_diversity_anchoring_interaction_svg,
)

# Hiperparâmetros Globais do Experimento
INFORMATION_LOAD = 16          # Quantidade total de atributos (I)
DIVERSITY_RATIO = 0.50         # Proporção de informação individual vs. total (r)
SHARING_STRATEGY = "Disagreement"  # "Disagreement", "Advocacy", "Agreement", "Random"
ANCHORING_WEIGHT_W1 = 0.50     # Peso atribuído pelo Agente 1 às evidências do Agente 2
EDGES_PER_NODE_D = 2           # Conectividade da memória associativa (d)
STOPPING_GAMMA = 20            # Limite de turnos sem atributo inédito para parada
SEED = 2

# Configuração do LLM (usa GPU HuggingFace automaticamente no Colab Pro; fallback 'mock' sem GPU)
LLM_MODE = "huggingface" if torch.cuda.is_available() else "mock"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # No Colab Pro (L4/A100), pode usar "Qwen/Qwen2.5-7B-Instruct"

print(f"Modo LLM: {LLM_MODE} | Modelo: {MODEL_NAME} | Resultados em: {OUTPUT_DIR}")
llm_engine = StatelessLLMEngine(mode=LLM_MODE, model_name_or_path=MODEL_NAME, temperature=0.0)"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """## 1. Geração e Visualização da Matriz de Decisão (*Hidden Profile*)
Abaixo geramos a matriz estocástica normalizada ($\sum_j a_{ij} = 1$) e inspecionamos como a divisão entre atributos **Comuns** e **Individuais** cria ótimos locais subótimos (`O1` para o Agente 1 e `O2` para o Agente 2), ocultando a decisão ótima global (`O3`)."""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "outputs": [_html_output(hp_view.html_content, 2)],
            "source": _src_lines(
                """instance = generate_hidden_profile(
    information_load=INFORMATION_LOAD,
    diversity_ratio=DIVERSITY_RATIO,
    seed=SEED,
)
render_hidden_profile_html(instance)"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """## 2. Visualização dos Grafos de Memória Associativa dos Agentes (Figura 3)
Cada agente organiza suas informações iniciais em uma rede associativa pessoal:
* **Anel Interno (Azul):** Atributos comuns (`common`) com 20% das arestas reconectadas (*rewired*) para simular compreensões parcialmente distintas da mesma situação.
* **Anel Externo (Vermelho):** Atributos individuais exclusivos (`individual`) conectados aleatoriamente a $d$ nós existentes."""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 3,
            "metadata": {},
            "outputs": [_html_output(graphs_view.html_content, 3)],
            "source": _src_lines(
                """render_memory_graphs_svg_html(instance, edges_per_node_d=EDGES_PER_NODE_D, seed=42)"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """## 3. Simulação do Loop de Negociação e Auditoria de *Chain-of-Thought* (CoT)
Executamos a negociação com o **Agente 1 Enviesado ($w_1 = 0.50$)** e o **Agente 2 Racional ($w_2 = 1.00$)**.
A tabela interativa abaixo destaca automaticamente os turnos críticos onde **a evidência acumulada já apontava para `O3`**, mas o desconto Bayesiano de ancoragem manteve o Agente 1 preso em `O1`."""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 4,
            "metadata": {},
            "outputs": [_html_output(timeline_biased_view.html_content, 4)],
            "source": _src_lines(
                """result_biased = run_negotiation_episode(
    instance=instance,
    strategy=SHARING_STRATEGY,
    agent_1_weight_w=ANCHORING_WEIGHT_W1,
    agent_2_weight_w=1.00,
    edges_per_node_d=EDGES_PER_NODE_D,
    stopping_threshold_gamma=STOPPING_GAMMA,
    llm_engine=llm_engine,
    seed=SEED + 10,
)
render_negotiation_timeline_html(result_biased, max_rows=14)"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """### 3.1. Experimento Contrafactual: E se o Agente 1 NÃO tivesse viés de ancoragem ($w_1 = 1.00$)?
Rodando exatamente a mesma instância e semente, mas removendo o viés de ancoragem ($w_1 = 1.0$), verificamos como a dupla alcança o consenso ótimo em `O3`:"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 5,
            "metadata": {},
            "outputs": [_html_output(timeline_unbiased_view.html_content, 5)],
            "source": _src_lines(
                """result_unbiased = run_negotiation_episode(
    instance=instance,
    strategy=SHARING_STRATEGY,
    agent_1_weight_w=1.00,
    agent_2_weight_w=1.00,
    edges_per_node_d=EDGES_PER_NODE_D,
    stopping_threshold_gamma=STOPPING_GAMMA,
    llm_engine=llm_engine,
    seed=SEED + 10,
)
render_negotiation_timeline_html(result_unbiased, max_rows=14)"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """## 4. Painel Visual de Explainable AI (SHAP & Rastreamento de Atenção `EAR`)
O painel abaixo compara:
1. **Esquerda (Valores SHAP por Origem):** A importância marginal média atribuída aos atributos próprios vs. atributos recebidos do oponente. No Agente 1 enviesado, a barra de evidência externa cai pela metade ($w_1 = 0.5$).
2. **Direita (*External Attention Ratio* - `EAR`):** A proporção de atenção dedicada aos spans de tokens introduzidos pelo oponente em relação à linha de equilíbrio racional ($0.50$)."""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 6,
            "metadata": {},
            "outputs": [_html_output(xai_svg_str, 6)],
            "source": _src_lines(
                """xai_svg_path = render_xai_dashboard_svg(
    result_biased.agent_1_coalition_shap,
    result_biased.agent_2_coalition_shap,
    result_biased.agent_1_final_ear,
    result_biased.agent_2_final_ear,
    output_path=OUTPUT_DIR / "xai_shap_attention_dashboard.svg",
)
NotebookHTMLView(xai_svg_path.read_text(encoding="utf-8"))"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """## 5. Estudo Fatorial Completo: Curvas *Speed–Accuracy* (Figuras 5 e 7) e ANCOVA (Tabela III)
Executamos a grade multifatorial variando:
* **Estratégias ($S$):** `Agreement`, `Advocacy`, `Disagreement`, `Random`
* **Carga de Informação ($I$):** `12, 24, 48, 72` atributos
* **Nível de Ancoragem ($w_1$):** `1.00` (sem viés), `0.75` (ancoragem leve), `0.50` (ancoragem forte)
* **Diversidade de Informação ($r$):** `0.25` (homogêneo), `0.50` (baseline), `0.75` (diverso)"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 7,
            "metadata": {},
            "outputs": [_html_output(ancova_view.html_content, 7)],
            "source": _src_lines(
                """summaries = run_factorial_sweep(
    information_loads=(12, 24, 48, 72),
    anchoring_weights=(1.0, 0.75, 0.50),
    diversity_ratios=(0.25, 0.50, 0.75),
    edges_per_node_d=EDGES_PER_NODE_D,
    episodes_per_cell=25,
    stopping_threshold_gamma=STOPPING_GAMMA,
    base_seed=42,
)
export_batch_results_to_csv_and_json(summaries, output_dir=OUTPUT_DIR)
ancova_rows = compute_ancova_table(summaries)
render_ancova_and_factorial_html(summaries, ancova_rows)"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """### 5.1. Gráfico: Efeito do Viés de Ancoragem na Acurácia e Velocidade (Reprodução da Figura 5 do Artigo)"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 8,
            "metadata": {},
            "outputs": [_html_output(fig5_svg_str, 8)],
            "source": _src_lines(
                """r50_summaries = [s for s in summaries if abs(s.diversity_ratio - 0.50) < 1e-6]
fig5_path = render_speed_accuracy_svg(
    r50_summaries,
    output_path=OUTPUT_DIR / "speed_accuracy_anchoring.svg",
)
NotebookHTMLView(fig5_path.read_text(encoding="utf-8"))"""
            ),
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """### 5.2. Gráfico: Interação entre Ancoragem e Diversidade da Equipe (Reprodução da Figura 7 do Artigo)"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": 9,
            "metadata": {},
            "outputs": [_html_output(fig7_svg_str, 9)],
            "source": _src_lines(
                """fig7_path = render_diversity_anchoring_interaction_svg(
    summaries,
    output_path=OUTPUT_DIR / "diversity_anchoring_interaction.svg",
)
NotebookHTMLView(fig7_path.read_text(encoding="utf-8"))"""
            ),
        },
    ]

    nb_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    root_nb = root / "experimento_negociacao_xai.ipynb"
    demo_nb = root / "notebooks" / "demo_walkthrough.ipynb"
    demo_nb.parent.mkdir(parents=True, exist_ok=True)

    serialized = json.dumps(nb_dict, indent=1, ensure_ascii=False)
    root_nb.write_text(serialized, encoding="utf-8")
    demo_nb.write_text(serialized, encoding="utf-8")
    print(f"Notebooks gerados e pré-executados com sucesso:\n - {root_nb}\n - {demo_nb}")


if __name__ == "__main__":
    build_populated_notebooks()
