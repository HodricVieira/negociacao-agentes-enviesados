"""
Constrói e pré-executa o Jupyter Notebook dedicado ao estudo estatístico:
`experimento_estatistico_hipoteses.ipynb`.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def build_notebook_cells(results_dir: str = "results/statistical_study") -> list:
    setup_cell = """#@title 0. Configuração do Ambiente (Google Colab / Local), GPU/LLM e Google Drive
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import re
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

LLM_MODE = "auto"  #@param ["auto", "huggingface", "mock"]
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  #@param ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"] {allow-input: true}
PROMPT_MODE = "explicit_weights"  #@param ["explicit_weights", "prompt_induced"]
MAX_NEW_TOKENS = 256  #@param {type:"integer"}
TEMPERATURE = 0.1  #@param {type:"number"}
EXTRACT_ATTENTION = False  #@param {type:"boolean"}

def _detect_colab() -> bool:
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


def _detect_cuda() -> tuple[bool, str]:
    if importlib.util.find_spec("torch") is None:
        return False, "PyTorch não instalado"
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return True, f"{gpu_name} ({vram_gb:.1f} GB VRAM)"
    return False, "Sem GPU CUDA"


IN_COLAB = _detect_colab()
HAS_CUDA, GPU_DESC = _detect_cuda()
ACTIVE_LLM_MODE = ("huggingface" if (IN_COLAB and HAS_CUDA) else "mock") if LLM_MODE == "auto" else LLM_MODE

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
    if ACTIVE_LLM_MODE == "huggingface":
        required_pkgs.extend([
            ("torch", "torch"),
            ("transformers", "transformers"),
            ("accelerate", "accelerate"),
        ])

    missing_pkgs = [pkg for mod, pkg in required_pkgs if importlib.util.find_spec(mod) is None]
    if missing_pkgs:
        print(f"Instalando dependências ausentes: {missing_pkgs}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs], check=True)
        if ACTIVE_LLM_MODE == "huggingface":
            HAS_CUDA, GPU_DESC = _detect_cuda()

    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        if ACTIVE_LLM_MODE == "huggingface":
            model_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", MODEL_NAME.split("/")[-1])
            base_output_dir = Path(DRIVE_OUTPUT_DIR) / f"llm_{model_slug}"
        else:
            base_output_dir = Path(DRIVE_OUTPUT_DIR)
    else:
        base_output_dir = PROJECT_ROOT / LOCAL_RESULTS_DIR
else:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    base_output_dir = PROJECT_ROOT / LOCAL_RESULTS_DIR

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BASE_RESULTS_DIR = base_output_dir
BASE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SHARED_CHECKPOINT_PATH = BASE_RESULTS_DIR / "episodes_checkpoint.jsonl"
RESULTS_DIR = BASE_RESULTS_DIR

env_label = "Google Colab" if IN_COLAB else "Local"
llm_label = f"huggingface ({MODEL_NAME})" if ACTIVE_LLM_MODE == "huggingface" else "mock (ABM determinístico)"
print(f"Ambiente: {env_label} | GPU: {GPU_DESC} | Raiz do projeto: {PROJECT_ROOT.resolve()}")
print(f"Motor ativo: {llm_label} | SAVE_TO_DRIVE={SAVE_TO_DRIVE}")
print(f"Diretório base (BASE_RESULTS_DIR): {BASE_RESULTS_DIR.resolve()}")
print(f"Checkpoint compartilhado (SHARED_CHECKPOINT_PATH): {SHARED_CHECKPOINT_PATH.resolve()}")""".replace(
        "__LOCAL_RESULTS_DIR__", repr(results_dir)
    )

    exec_load_cell = """#@title 0.1. Parâmetros e Execução do Estudo Estatístico
import importlib
import json
import pandas as pd
from IPython.display import display, Image, Markdown

RUN_STUDY = True  #@param {type:"boolean"}
SCENARIO_PRESET = "auto"  #@param ["auto", "P1_only", "primary_P1_P2", "remaining_13", "all_15", "custom"]
CUSTOM_SCENARIOS = ""  #@param {type:"string"}
RUN_TAG = ""  #@param {type:"string"}
AVOID_OVERWRITE = True  #@param {type:"boolean"}
ROUNDS_PER_GROUP_LLM = 50  #@param {type:"integer"}
ROUNDS_PER_GROUP_MOCK = 100  #@param {type:"integer"}
RESUME_CHECKPOINT = True  #@param {type:"boolean"}
MASTER_SEED = 2026  #@param {type:"integer"}
ALPHA = 0.05  #@param {type:"number"}
N_BOOT = 10000  #@param {type:"integer"}
N_PERM = 10000  #@param {type:"integer"}

if SCENARIO_PRESET == "auto":
    SELECTED_SCENARIOS = (
        ["P1_primary_disagreement_distant", "P2_primary_disagreement_local"]
        if ACTIVE_LLM_MODE == "huggingface"
        else None
    )
elif SCENARIO_PRESET == "P1_only":
    SELECTED_SCENARIOS = ["P1_primary_disagreement_distant"]
elif SCENARIO_PRESET == "primary_P1_P2":
    SELECTED_SCENARIOS = ["P1_primary_disagreement_distant", "P2_primary_disagreement_local"]
elif SCENARIO_PRESET == "remaining_13":
    SELECTED_SCENARIOS = [
        "S1_advocacy_distant",
        "S2_agreement_distant",
        "S3_random_distant",
        "S4_random_local",
        "S5_advocacy_local",
        "S6_agreement_local",
        "I1_load12_distant",
        "I2_load24_distant",
        "I3_load48_distant",
        "R1_div25_distant",
        "R2_div75_distant",
        "W1_mild_anchoring_distant",
        "N1_noise10_distant",
    ]
elif SCENARIO_PRESET == "custom":
    SELECTED_SCENARIOS = [s.strip() for s in CUSTOM_SCENARIOS.split(",") if s.strip()]
    if not SELECTED_SCENARIOS:
        raise ValueError(
            "Quando SCENARIO_PRESET='custom', informe um ou mais IDs/prefixos em CUSTOM_SCENARIOS "
            "(ex.: 'S1, S3, I2')."
        )
else:
    SELECTED_SCENARIOS = None

ROUNDS_PER_GROUP = ROUNDS_PER_GROUP_LLM if ACTIVE_LLM_MODE == "huggingface" else ROUNDS_PER_GROUP_MOCK

import run_statistical_study
importlib.reload(run_statistical_study)
from run_statistical_study import build_experiment_slug, resolve_non_overwriting_dir, run_study

exp_slug = build_experiment_slug(SELECTED_SCENARIOS, ROUNDS_PER_GROUP, run_tag=RUN_TAG)
isolate_subdir = (
    IN_COLAB
    or USE_TIMESTAMP_SUBDIR
    or bool(RUN_TAG.strip())
    or (SCENARIO_PRESET in ("P1_only", "remaining_13", "custom"))
)

if isolate_subdir:
    if RUN_STUDY:
        RESULTS_DIR = resolve_non_overwriting_dir(
            BASE_RESULTS_DIR,
            run_label=exp_slug,
            avoid_overwrite=AVOID_OVERWRITE,
            always_timestamp=USE_TIMESTAMP_SUBDIR,
        )
    else:
        candidate = BASE_RESULTS_DIR / exp_slug
        RESULTS_DIR = candidate if (candidate / "episodes_raw.csv").exists() else BASE_RESULTS_DIR
else:
    RESULTS_DIR = BASE_RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ACTIVE_CHECKPOINT = (
    SHARED_CHECKPOINT_PATH
    if (RESUME_CHECKPOINT and ACTIVE_LLM_MODE == "huggingface")
    else None
)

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

    print(
        f"Configuração: SCENARIO_PRESET={SCENARIO_PRESET} | cenários={SELECTED_SCENARIOS or 'ALL (15)'} | "
        f"rounds/grupo={ROUNDS_PER_GROUP} | motor={ACTIVE_LLM_MODE} | resume={RESUME_CHECKPOINT}"
    )
    print(f"Artefatos desta execução (sem sobrescrever anteriores): {RESULTS_DIR.resolve()}")
    if ACTIVE_CHECKPOINT is not None:
        print(f"Checkpoint compartilhado: {ACTIVE_CHECKPOINT.resolve()}")

    run_study(
        rounds_per_group=ROUNDS_PER_GROUP,
        master_seed=MASTER_SEED,
        output_dir=RESULTS_DIR,
        alpha=ALPHA,
        n_boot=N_BOOT,
        n_perm=N_PERM,
        llm_mode=ACTIVE_LLM_MODE,
        model_name=MODEL_NAME,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        prompt_mode=PROMPT_MODE,
        extract_attention=EXTRACT_ATTENTION,
        scenario_ids=SELECTED_SCENARIOS,
        resume_checkpoint=RESUME_CHECKPOINT,
        checkpoint_path=ACTIVE_CHECKPOINT,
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
print(f"Persistência concluída no {storage_target}: {len(all_files)} arquivo(s) salvos em {RESULTS_DIR.resolve()}")
if SHARED_CHECKPOINT_PATH.exists():
    print(f"Checkpoint compartilhado preservado em: {SHARED_CHECKPOINT_PATH.resolve()}")"""

    return [
        nbf.v4.new_markdown_cell(
            "# Estudo Estatístico e Testes de Hipótese: Negociação Multiagente sob *Hidden Profile* e Viés de Ancoragem\n\n"
            "Este notebook consolida a coleta experimental com **amostras independentes** "
            "(**Controle** $w_1 = 1.0$ vs. **Tratamento** $w_1 = 0.5 / 0.75$), "
            "a verificação formal de pressupostos (normalidade e homocedasticidade), os testes de hipótese "
            "(**Welch**, **Mann-Whitney U**, **Bootstrap BCa**, **Permutação**, **Fisher** e **Qui-Quadrado**) "
            "e os gráficos gerados para evidência e futura submissão a evento.\n\n"
            "> **Execução no Google Colab (LLM real em GPU ou ABM `mock`) & Persistência no Drive:** "
            "No Colab com GPU CUDA (`LLM_MODE = \"auto\"`), o notebook usa automaticamente um **LLM real via HuggingFace** "
            "(ex.: `Qwen/Qwen2.5-1.5B-Instruct`) nos cenários selecionados (`SCENARIO_PRESET` ou `CUSTOM_SCENARIOS`) com "
            "**checkpoint compartilhado por episódio no Google Drive** (`episodes_checkpoint.jsonl`), permitindo retomar "
            "ou consolidar lotes sem perder nem sobrescrever os artefatos de execuções anteriores (`AVOID_OVERWRITE = True`). "
            "Sem GPU ou em execução local (`mock`), executa a bateria completa de 15 cenários determinísticos e salva todos os CSVs, "
            "JSONs, figuras (PNG/SVG) e o relatório técnico em Markdown."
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

    nb["cells"] = build_notebook_cells(results_dir=results_dir)
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute(cwd=str(Path.cwd()))

    with notebook_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return notebook_path


if __name__ == "__main__":
    out = build_and_execute_notebook()
    print(f"Notebook executado e salvo em: {out}")
