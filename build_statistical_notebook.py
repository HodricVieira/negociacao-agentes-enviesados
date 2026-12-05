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
    nb.metadata["colab"] = {"provenance": []}

    setup_cell = """#@title 0. Configuração do Ambiente (Google Colab / Local) e Google Drive
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

SAVE_TO_DRIVE = True  #@param {type:"boolean"}
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/colab_results/negociacao-agentes-enviesados/statistical_study"  #@param {type:"string"}
USE_TIMESTAMP_SUBDIR = False  #@param {type:"boolean"}
CREATE_ZIP_BUNDLE = False  #@param {type:"boolean"}
REPO_URL = "https://github.com/HodricVieira/negociacao-agentes-enviesados.git"  #@param {type:"string"}
REPO_BRANCH = "Estatistico"  #@param {type:"string"}
REPO_DIR_STR = "/content/negociacao-agentes-enviesados"  #@param {type:"string"}
LOCAL_RESULTS_DIR = __LOCAL_RESULTS_DIR__

def _detect_colab() -> bool:
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


IN_COLAB = _detect_colab()

if IN_COLAB:
    REPO_DIR = Path(REPO_DIR_STR)
    if not REPO_DIR.exists():
        clone_proc = subprocess.run(
            ["git", "clone", "-b", REPO_BRANCH, REPO_URL, str(REPO_DIR)],
            capture_output=True,
            text=True,
        )
        if clone_proc.returncode != 0:
            print(
                f"Aviso: falha ao clonar branch '{REPO_BRANCH}' ({clone_proc.stderr.strip()}). "
                "Tentando branch padrão do repositório..."
            )
            subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
    else:
        fetch_proc = subprocess.run(
            ["git", "-C", str(REPO_DIR), "fetch", "origin", REPO_BRANCH],
            capture_output=True,
            text=True,
        )
        if fetch_proc.returncode == 0:
            subprocess.run(["git", "-C", str(REPO_DIR), "checkout", REPO_BRANCH], check=True)
            pull_proc = subprocess.run(
                ["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", REPO_BRANCH],
                capture_output=True,
                text=True,
            )
            if pull_proc.returncode != 0:
                print(
                    f"Aviso: git pull --ff-only não aplicado ({pull_proc.stderr.strip()}); "
                    "mantendo cópia local existente."
                )
        else:
            print(
                f"Aviso: branch '{REPO_BRANCH}' não encontrada no remoto ({fetch_proc.stderr.strip()}); "
                "mantendo cópia local existente."
            )

    os.chdir(REPO_DIR)
    PROJECT_ROOT = REPO_DIR

    required_pkgs = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("statsmodels", "statsmodels"),
        ("matplotlib", "matplotlib"),
        ("yaml", "pyyaml"),
    ]
    missing_pkgs = [pkg for mod, pkg in required_pkgs if importlib.util.find_spec(mod) is None]
    if missing_pkgs:
        print(f"Instalando dependências ausentes: {missing_pkgs}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs], check=True)

    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        base_output_dir = Path(DRIVE_OUTPUT_DIR)
    else:
        base_output_dir = PROJECT_ROOT / LOCAL_RESULTS_DIR
else:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    base_output_dir = PROJECT_ROOT / LOCAL_RESULTS_DIR

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = (
    base_output_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    if USE_TIMESTAMP_SUBDIR
    else base_output_dir
)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

env_label = "Google Colab" if IN_COLAB else "Local"
print(f"Ambiente: {env_label} | Raiz do projeto: {PROJECT_ROOT.resolve()}")
print(f"SAVE_TO_DRIVE={SAVE_TO_DRIVE} | Diretório de saída (RESULTS_DIR): {RESULTS_DIR.resolve()}")""".replace(
        "__LOCAL_RESULTS_DIR__", repr(results_dir)
    )

    exec_load_cell = """#@title 0.1. Parâmetros e Execução do Estudo Estatístico
import json
import pandas as pd
from IPython.display import display, Image, Markdown

RUN_STUDY = True  #@param {type:"boolean"}
ROUNDS_PER_GROUP = 100  #@param {type:"integer"}
MASTER_SEED = 2026  #@param {type:"integer"}
ALPHA = 0.05  #@param {type:"number"}
N_BOOT = 10000  #@param {type:"integer"}
N_PERM = 10000  #@param {type:"integer"}

REQUIRED_FILES = [
    RESULTS_DIR / "episodes_raw.csv",
    RESULTS_DIR / "episodes_raw.json",
    RESULTS_DIR / "hypothesis_tests_summary.csv",
    RESULTS_DIR / "hypothesis_tests_summary.json",
    RESULTS_DIR / "relatorio_experimento_estatistico.md",
    RESULTS_DIR / "figures" / "fig1_normality_diagnostics_primary.png",
    RESULTS_DIR / "figures" / "fig2_iterations_comparison_primary.png",
    RESULTS_DIR / "figures" / "fig3_outcomes_distribution_primary.png",
    RESULTS_DIR / "figures" / "fig4_multiparameter_forest_plot.png",
    RESULTS_DIR / "figures" / "fig5_local_vs_distant_search.png",
]

missing_files = [p for p in REQUIRED_FILES if not p.exists()]
if RUN_STUDY or missing_files:
    if not RUN_STUDY and missing_files:
        print(
            f"Artefatos ausentes em {RESULTS_DIR} ({len(missing_files)} arquivo(s)); "
            "executando o estudo estatístico automaticamente..."
        )
    from run_statistical_study import run_study

    run_study(
        rounds_per_group=ROUNDS_PER_GROUP,
        master_seed=MASTER_SEED,
        output_dir=RESULTS_DIR,
        alpha=ALPHA,
        n_boot=N_BOOT,
        n_perm=N_PERM,
    )
else:
    print(f"Reutilizando artefatos existentes em {RESULTS_DIR} (RUN_STUDY = False).")

df_raw = pd.read_csv(RESULTS_DIR / 'episodes_raw.csv')
df_summary = pd.read_csv(RESULTS_DIR / 'hypothesis_tests_summary.csv')
with open(RESULTS_DIR / 'hypothesis_tests_summary.json', encoding='utf-8') as f:
    analyses = json.load(f)

print(f'Total de rodadas individuais: {len(df_raw)} | Cenários: {df_raw["scenario_id"].nunique()}')
print('Contagem por grupo no primeiro cenário:', df_raw[df_raw['scenario_id'] == df_raw['scenario_id'].iloc[0]]['group'].value_counts().to_dict())"""

    inventory_cell = """import os
import zipfile

if hasattr(os, "sync"):
    os.sync()

missing = [p for p in REQUIRED_FILES if not p.exists()]
assert not missing, f"Artefatos obrigatórios ausentes em {RESULTS_DIR}: {missing}"

all_files = sorted(p for p in RESULTS_DIR.rglob("*") if p.is_file())
df_artifacts = pd.DataFrame(
    [
        {
            "arquivo": p.relative_to(RESULTS_DIR).as_posix(),
            "tamanho_kb": round(p.stat().st_size / 1024.0, 2),
            "caminho": str(p.resolve()),
        }
        for p in all_files
    ]
)

if CREATE_ZIP_BUNDLE:
    zip_path = RESULTS_DIR.parent / f"{RESULTS_DIR.name}_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            zf.write(p, arcname=p.relative_to(RESULTS_DIR).as_posix())
    if hasattr(os, "sync"):
        os.sync()
    print(f"Pacote ZIP gerado em: {zip_path.resolve()} ({zip_path.stat().st_size / 1024.0:.2f} KB)")

display(df_artifacts)
storage_target = "Google Drive" if (IN_COLAB and SAVE_TO_DRIVE) else "ambiente local"
print(f"Persistência concluída no {storage_target}: {len(all_files)} arquivo(s) salvos em {RESULTS_DIR.resolve()}")"""

    cells = [
        nbf.v4.new_markdown_cell(
            "# Estudo Estatístico e Testes de Hipótese: Negociação Multiagente sob *Hidden Profile* e Viés de Ancoragem\n\n"
            "Este notebook consolida a coleta experimental com **amostras independentes** "
            "(**Controle** $w_1 = 1.0$ vs. **Tratamento** $w_1 = 0.5 / 0.75$, com $n = 100$ rodadas por grupo), "
            "a verificação formal de pressupostos (normalidade e homocedasticidade), os testes de hipótese "
            "(**Welch**, **Mann-Whitney U**, **Bootstrap BCa**, **Permutação**, **Fisher** e **Qui-Quadrado**) "
            "e os gráficos gerados para evidência e futura submissão a evento.\n\n"
            "> **Compatibilidade Google Colab & Google Drive:** Ao ser executado no Google Colab, o notebook detecta "
            "o ambiente automaticamente, sincroniza o repositório, monta o Google Drive, executa o pipeline "
            "estatístico completo (`run_study`) e salva todos os datasets (CSV/JSON), figuras (PNG/SVG) e o "
            "relatório técnico em Markdown diretamente no Drive (mantendo compatibilidade total com execução local)."
        ),
        nbf.v4.new_code_cell(setup_cell),
        nbf.v4.new_code_cell(exec_load_cell),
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
        nbf.v4.new_markdown_cell("## 5. Artefatos Salvos e Persistência no Google Drive"),
        nbf.v4.new_code_cell(inventory_cell),
    ]

    nb["cells"] = cells
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute(cwd=str(Path.cwd()))

    with notebook_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return notebook_path


if __name__ == "__main__":
    out = build_and_execute_notebook()
    print(f"Notebook executado e salvo em: {out}")
