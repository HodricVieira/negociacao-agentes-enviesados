"""
Constrói e pré-executa o Jupyter Notebook dedicado ao estudo estatístico:
`experimento_estatistico_hipoteses.ipynb`.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def build_and_execute_notebook(
    notebook_path: Path = Path("experimento_estatistico_hipoteses.ipynb"),
    results_dir: str = "results/statistical_study",
) -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            "# Estudo Estatístico e Testes de Hipótese: Negociação Multiagente sob *Hidden Profile* e Viés de Ancoragem\n\n"
            "Este notebook consolida a coleta experimental com **amostras independentes** "
            "(**Controle** $w_1 = 1.0$ vs. **Tratamento** $w_1 = 0.5 / 0.75$, com $n = 100$ rodadas por grupo), "
            "a verificação formal de pressupostos (normalidade e homocedasticidade), os testes de hipótese "
            "(**Welch**, **Mann-Whitney U**, **Bootstrap BCa**, **Permutação**, **Fisher** e **Qui-Quadrado**) "
            "e os gráficos gerados para evidência e futura submissão a evento."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image, Markdown\n\n"
            f"RESULTS_DIR = Path('{results_dir}')\n"
            "df_raw = pd.read_csv(RESULTS_DIR / 'episodes_raw.csv')\n"
            "df_summary = pd.read_csv(RESULTS_DIR / 'hypothesis_tests_summary.csv')\n"
            "with open(RESULTS_DIR / 'hypothesis_tests_summary.json', encoding='utf-8') as f:\n"
            "    analyses = json.load(f)\n\n"
            "print(f'Total de rodadas individuais: {len(df_raw)} | Cenários: {df_raw[\"scenario_id\"].nunique()}')\n"
            "print('Contagem por grupo no primeiro cenário:', df_raw[df_raw['scenario_id'] == df_raw['scenario_id'].iloc[0]]['group'].value_counts().to_dict())"
        ),
        nbf.v4.new_markdown_cell("## 1. Verificação dos Pressupostos de Normalidade e Homocedasticidade"),
        nbf.v4.new_code_cell(
            "cols_assumptions = [\n"
            "    'scenario_id', 'ctrl_turns_mean', 'ctrl_turns_std', 'ctrl_shapiro_p', 'ctrl_is_approx_normal',\n"
            "    'treat_turns_mean', 'treat_turns_std', 'treat_shapiro_p', 'treat_is_approx_normal',\n"
            "    'levene_p', 'homoscedastic', 'welch_assumptions_met', 'recommended_turns_test'\n"
            "]\n"
            "display(df_summary[cols_assumptions])"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(RESULTS_DIR / 'figures' / 'fig1_normality_diagnostics_primary.png')))"
        ),
        nbf.v4.new_markdown_cell("## 2. Testes de Hipótese: Quantidade de Iterações e Resultado Final"),
        nbf.v4.new_code_cell(
            "cols_tests = [\n"
            "    'scenario_id', 'turns_mean_diff', 'turns_welch_p', 'turns_mw_p', 'turns_perm_p',\n"
            "    'turns_recommended_p_holm', 'turns_hedges_g', 'turns_cliffs_delta',\n"
            "    'ctrl_optimal_rate', 'treat_optimal_rate', 'diff_optimal_rate', 'outcome_fisher_p', 'outcome_fisher_p_holm'\n"
            "]\n"
            "display(df_summary[cols_tests])"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(RESULTS_DIR / 'figures' / 'fig2_iterations_comparison_primary.png')))\n"
            "display(Image(filename=str(RESULTS_DIR / 'figures' / 'fig3_outcomes_distribution_primary.png')))"
        ),
        nbf.v4.new_markdown_cell("## 3. Bateria Multiparâmetro e Efeito da Topologia de Busca"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(RESULTS_DIR / 'figures' / 'fig4_multiparameter_forest_plot.png')))\n"
            "display(Image(filename=str(RESULTS_DIR / 'figures' / 'fig5_local_vs_distant_search.png')))"
        ),
        nbf.v4.new_markdown_cell("## 4. Verificação de Independência das Sementes e Integridade dos Dados"),
        nbf.v4.new_code_cell(
            "ctrl_seeds = set(df_raw[df_raw['group'] == 'control']['instance_seed'])\n"
            "treat_seeds = set(df_raw[df_raw['group'] == 'treatment']['instance_seed'])\n"
            "assert ctrl_seeds.isdisjoint(treat_seeds), 'Erro: sobreposição de sementes!'\n"
            "print(f'Sementes Controle: {len(ctrl_seeds)} únicas | Sementes Tratamento: {len(treat_seeds)} únicas | Interseção: 0')"
        ),
    ]

    nb["cells"] = cells
    client = NotebookClient(nb, timeout=180, kernel_name="python3")
    client.execute(cwd=str(Path.cwd()))

    with notebook_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return notebook_path


if __name__ == "__main__":
    out = build_and_execute_notebook()
    print(f"Notebook executado e salvo em: {out}")
