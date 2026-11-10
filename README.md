# Negociação de Agentes sob Viés de Ancoragem e *Hidden Profile* (ABM + LLM + XAI)

Experimento computacional multiagente inspirado no artigo:
> **van Veen, D.-J., Kudesia, R. S., & Heinimann, H. R. (2020).** *An Agent-Based Model of Collective Decision-Making: How Information Sharing Strategies Scale With Information Overload*. IEEE Transactions on Computational Social Systems, 7(3), 751–767.

---

## 1. Visão Geral do Projeto

Este projeto investiga como o **viés de ancoragem cognitiva** afeta a dinâmica de negociação, a velocidade de consenso e a qualidade decisória quando **2 agentes** precisam tomar uma decisão conjunta sob o paradigma de **Hidden Profile** (perfil oculto).

A arquitetura combina o rigor matemático do **Modelo Baseado em Agentes (ABM)** do artigo original com **Large Language Models (LLMs) open-source locais** e um pipeline de **Explainable AI (XAI)**:

* **Agente 1 (`Agente_1_Enviesado`):** Sofre de ancoragem cognitiva nas suas informações iniciais ($w_1 = 0.50$ ou $0.75$). Ele atribui às evidências inéditas compartilhadas pelo oponente apenas metade do peso das suas informações originais.
* **Agente 2 (`Agente_2_Racional`):** Não possui viés de ancoragem ($w_2 = 1.00$). Processa e integra todas as informações (próprias e recebidas) com peso igualitário.
* **Condição Estrita de *Hidden Profile* Diádico:**
  * Com base apenas nas suas informações iniciais, o **Agente 1 prefere `O1`**.
  * Com base apenas nas suas informações iniciais, o **Agente 2 prefere `O2`**.
  * Quando todas as informações do ambiente são integradas sem viés, **a decisão ótima global real é `O3`**.

---

## 2. Workflow e Arquitetura do Sistema

O fluxo completo do experimento segue 4 etapas acopladas em cada partida:

```mermaid
flowchart LR
    subgraph Fase1["1. Geração do Ambiente"]
        HP["Gerador Hidden Profile\n(src/environment/hidden_profile.py)"]
        MG["Grafos de Memória Associativa\n(src/environment/memory_graph.py)"]
        HP --> MG
    end

    subgraph Fase2["2. Loop de Negociação (Turn-Based)"]
        HC["Busca Hill-Climbing Local\n(Estratégia S: Disagreement,\nAdvocacy, Agreement, Random)"]
        PR["Prompt Stateless (RAG-like)\nMemória Própria vs. Recebida\n(src/agents/prompts.py)"]
        LLM["Inferência LLM / ABM\nGeração de CoT + Argumento + Voto\n(src/agents/llm_engine.py)"]
        UPD["Atualização Bayesiana (Algorithm 1)\nDesconto de Ancoragem w\n(src/agents/abm_core.py)"]
        CHK{"Critério de Parada\nConsenso em O3\nou Estagnação >= γ?"}

        MG --> HC --> PR --> LLM --> UPD --> CHK
        CHK -- "Continua" --> HC
    end

    subgraph Fase3["3. Explainable AI (XAI)"]
        ATT["Rastreamento de Atenção\nAttention Rollout & EAR\n(src/xai/attention_tracker.py)"]
        SHAP["Valores SHAP de Atributos\nAditivo & Coalizões de Voto\n(src/xai/shap_explainer.py)"]
        COT["Auditoria de Chain-of-Thought\nJanela de Bloqueio por Ancoragem\n(src/xai/cot_auditor.py)"]
    end

    subgraph Fase4["4. Estatística e Gráficos"]
        ANC["Tabela ANCOVA (Eq. 5)\nForça dos Efeitos (η² e F)\n(src/xai/ancova_stats.py)"]
        PLT["Exportação SVG, CSV e JSON\n(src/xai/plots.py)"]
    end

    LLM -.-> ATT & SHAP & COT
    CHK -- "Fim da Partida" --> ANC --> PLT
```

### Detalhamento das Etapas do Workflow

1. **Geração da Matriz Estocástica e Particionamento (`hidden_profile.py`):**
   * Sorteia $I$ atributos (*Information Load*) com pontuações uniformes $x_{ij} \sim \mathcal{U}(0, 1)$ para as alternativas $\{O_1, O_2, O_3\}$, normalizando cada linha ($\sum_j a_{ij} = 1$).
   * Divide os atributos entre **Comuns** (conhecidos por ambos) e **Individuais** (exclusivos de um agente) segundo a razão de diversidade $r = \frac{\text{individual}}{\text{total}} \in \{0.25, 0.50, 0.75\}$.
   * Valida que os ótimos locais iniciais divergem (`O1` vs. `O2`) e que o ótimo global oculto é `O3`.
2. **Construção da Memória Associativa em Grafo (`memory_graph.py`):**
   * Cria um grafo com os atributos comuns ($d$ arestas por nó), aplica *rewiring* de 20% das arestas para cada agente e conecta os atributos individuais exclusivos.
   * A cada turno, o agente busca o atributo a compartilhar caminhando pela vizinhança local $\mathcal{N}(v_{\text{atual}})$ via *hill-climbing*.
3. **Estratégias de Compartilhamento e Atualização Bayesiana (`abm_core.py`):**
   * **Advocacy:** Compartilha o atributo da vizinhança que mais apoia a própria preferência atual.
   * **Disagreement:** Compartilha o atributo que mais apoia uma alternativa contrária à última defendida.
   * **Agreement:** Compartilha o atributo que apoia o último voto do oponente (*groupthink*).
   * **Random:** Compartilha um atributo sorteado uniformemente na vizinhança local.
   * Ao receber um atributo inédito $a_{\text{new}}$, o agente aplica o **Algorithm 1** do artigo:
     $$S_{k, j}(t) = \sum_{a_i \in A_k(t)} w_{k, i} \cdot a_{ij}$$
     onde $w_{k,i} = 1.0$ para informações iniciais próprias e $w_{k,i} = w_k$ ($0.5$ para o agente enviesado, $1.0$ para o racional) para informações recebidas do oponente.
4. **Prompt Stateless e Inferência LLM (`prompts.py` e `llm_engine.py`):**
   * Em vez de manter sessão contínua sujeita a alucinações de contexto longo, toda a memória atual do agente é estruturada a cada turno em dois blocos explícitos: `[MEMORIA_INICIAL_PROPRIA]` e `[EVIDENCIAS_RECEBIDAS_OPONENTE]`.
   * O agente gera um JSON contendo seu `raciocinio_cot` (*Chain-of-Thought*), `estimativa_suporte`, `argumento_dialogo`, `atributo_compartilhado` e `voto_atual`.
5. **Auditoria de Explicabilidade (`src/xai/`):**
   * **External Attention Ratio (`EAR`):** Mede a proporção de atenção dedicada aos tokens dos atributos recebidos do oponente versus os atributos próprios ($\text{EAR} = 0.50$ indica atenção equilibrada; $\text{EAR} < 0.50$ comprova sub-atenção causada pelo viés).
   * **Coalition & Additive SHAP:** Calcula o valor de Shapley de cada atributo na memória sobre a decisão ótima `O3` e lista quais atributos compartilhados pelo Agente 2 foram mais penalizados pelo Agente 1.
   * **Auditoria Contrafactual de CoT:** Calcula simultaneamente o voto com viés ($w_1=0.5$) e qual seria o voto sem viés ($w_1=1.0$), sinalizando exatamente em quais turnos (`anchoring_prevalence_turns`) o viés de ancoragem impediu o consenso em `O3`.

---

## 3. Estrutura de Diretórios

```text
negociacao agentes enviesados/
├── config/
│   └── experiment_config.yaml         # Hiperparâmetros padrão do experimento
├── src/
│   ├── environment/
│   │   ├── hidden_profile.py          # Gerador de matrizes normalizadas, ruído subjetivo e filtro Hidden Profile
│   │   └── memory_graph.py            # Grafo associativo (rewiring 20% + busca hill-climbing)
│   ├── agents/
│   │   ├── abm_core.py                # Algorithm 1 (Bayesian update com peso w) e 4 estratégias S
│   │   ├── prompts.py                 # Construtor de prompts stateless com separação Self vs. Other
│   │   └── llm_engine.py              # Motor de inferência (modo 'mock' rápido e modo 'huggingface' PyTorch)
│   ├── simulation/
│   │   └── negotiation_runner.py      # Loop turn-based, check_consensus, batch runner e varredura fatorial
│   └── xai/
│       ├── attention_tracker.py       # Extração de Attention Rollout e cálculo do índice EAR
│       ├── shap_explainer.py          # SHAP Aditivo e Monte Carlo Shapley por coalizões de atributos
│       ├── cot_auditor.py             # Auditoria do log de Chain-of-Thought e janelas de bloqueio
│       ├── ancova_stats.py            # Modelo estatístico ANCOVA (Equação 5 e Tabela III do artigo)
│       ├── explainer.py               # Estruturas base de auditoria de turno e SHAP
│       └── plots.py                   # Renderizador de gráficos vetoriais SVG e exportação CSV/JSON
├── experimento_negociacao_xai.ipynb   # Notebook principal (execução e visualização interativa completa)
├── notebooks/
│   └── demo_walkthrough.ipynb         # Cópia sincronizada do notebook principal
├── src/
│   ├── environment/
│   │   ├── hidden_profile.py          # Gerador de matrizes normalizadas, ruído subjetivo e filtro Hidden Profile
│   │   └── memory_graph.py            # Grafo associativo (rewiring 20% + busca hill-climbing)
│   ├── agents/
│   │   ├── abm_core.py                # Algorithm 1 (Bayesian update com peso w) e 4 estratégias S
│   │   ├── prompts.py                 # Construtor de prompts stateless com separação Self vs. Other
│   │   └── llm_engine.py              # Motor de inferência (modo 'mock' rápido e modo 'huggingface' PyTorch)
│   ├── simulation/
│   │   └── negotiation_runner.py      # Loop turn-based, check_consensus, batch runner e varredura fatorial
│   └── xai/
│       ├── notebook_views.py          # Renderizadores visuais ricos (HTML/SVG) para células do Jupyter Notebook
│       ├── attention_tracker.py       # Extração de Attention Rollout e cálculo do índice EAR
│       ├── shap_explainer.py          # SHAP Aditivo e Monte Carlo Shapley por coalizões de atributos
│       ├── cot_auditor.py             # Auditoria do log de Chain-of-Thought e janelas de bloqueio
│       ├── ancova_stats.py            # Modelo estatístico ANCOVA (Equação 5 e Tabela III do artigo)
│       ├── explainer.py               # Estruturas base de auditoria de turno e SHAP
│       └── plots.py                   # Renderizador de gráficos vetoriais SVG e exportação CSV/JSON
├── results/                           # Gráficos (.svg) e tabelas (.csv / .json) gerados pela execução
├── tests/
│   └── test_hidden_profile.py         # Suíte de testes unitários automatizados
├── build_notebook.py                  # Script que reconstrói e pré-executa o notebook com todas as saídas visuais
├── main.py                            # CLI opcional em modo terminal
├── requirements.txt                   # Dependências opcionais (PyTorch, Transformers, Jupyter, etc.)
└── README.md                          # Documentação do projeto
```

---

## 4. Como Executar e Visualizar no Jupyter Notebook

Toda a execução e visualização do experimento é centrada no notebook interativo **`experimento_negociacao_xai.ipynb`** (disponível na raiz do projeto e também em `notebooks/demo_walkthrough.ipynb`).

O notebook **já vem pré-executado com todos os gráficos vetoriais e tabelas HTML renderizados nas células**, permitindo visualização imediata ao abri-lo no VS Code, Antigravity IDE ou JupyterLab:

1. **Matriz de Decisão (*Hidden Profile*):** Tabela visual com barras de suporte para `O1`, `O2` e `O3`, destacando atributos comuns vs. exclusivos e os ótimos locais divergentes.
2. **Grafos de Memória Associativa (Figura 3):** Diagrama SVG da topologia em anel interno (atributos comuns com *rewiring* de 20%) e anel externo (atributos individuais exclusivos) para os 2 agentes.
3. **Linha do Tempo da Negociação e Auditoria de *Chain-of-Thought*:** Tabela interativa turno a turno destacando em vermelho exatamente quando o viés de ancoragem ($w_1=0.5$) bloqueou a decisão ótima `O3`, seguida do experimento contrafactual sem viés ($w_1=1.0$).
4. **Painel Explainable AI (XAI):** Gráficos lado a lado de importância média **SHAP** por origem do atributo e **External Attention Ratio (`EAR`)**.
5. **Estudo Fatorial Completo, ANCOVA (Tabela III) e Curvas *Speed–Accuracy* (Figuras 5 e 7):** Decomposição de variância e curvas escalando com a Carga de Informação ($I \in \{12, 24, 48, 72\}$).

### 4.1. Abrindo ou Re-executando o Notebook

* **No VS Code / Antigravity IDE:** Basta abrir o arquivo `experimento_negociacao_xai.ipynb` para visualizar imediatamente todas as saídas gráficas ou clicar em **Run All** para re-executar as células alterando os hiperparâmetros da Célula 1 (`INFORMATION_LOAD`, `DIVERSITY_RATIO`, `SHARING_STRATEGY`, `ANCHORING_WEIGHT_W1`, `LLM_MODE`).
* **Para re-gerar e pré-executar o notebook via script (sem precisar abrir servidor Jupyter):**
  ```powershell
  python build_notebook.py
  ```
* **Via JupyterLab / Jupyter Notebook:**
  ```powershell
  python -m pip install notebook jupyterlab
  python -m jupyter lab experimento_negociacao_xai.ipynb
  ```

### 4.2. Instalação Opcional de Dependências (para modo HuggingFace)

```powershell
python -m pip install -r requirements.txt
```

### 4.2. Executar os Testes Unitários

Para verificar a integridade matemática do gerador de *Hidden Profile*, normalização $\ell_1$, atualização Bayesiana com ancoragem (`Algorithm 1`), *Attention Rollout*, SHAP e ANCOVA:

```powershell
python -m unittest discover -s tests -v
```
*(No seu ambiente atual, caso o alias `python` da Windows Store esteja desativado, utilize o caminho direto do interpretador: `C:\Users\rodri\.local\bin\python3.14.exe -m unittest discover -s tests -v`).*

### 4.3. Executar a Simulação Principal e o Estudo Fatorial (`main.py`)

O script `main.py` executa primeiro uma **demonstração auditada turno a turno** (exibindo o *Chain-of-Thought* e os indicadores XAI) e, em seguida, roda a **varredura fatorial completa** exportando os gráficos e tabelas para a pasta `results/`:

```powershell
python main.py
```

Você pode personalizar os parâmetros via linha de comando:

```powershell
# Exemplo customizando a carga de informação (I=24), estratégia (Advocacy), peso do viés (w1=0.5) e número de episódios
python main.py --load 24 --diversity 0.50 --strategy Disagreement --w1 0.50 --episodes 30 --seed 2
```

#### Parâmetros Disponíveis na CLI (`main.py`)

| Argumento | Padrão | Descrição |
| :--- | :---: | :--- |
| `--load` | `16` | Carga total de informação ($I$ atributos no ambiente) para a partida de demonstração |
| `--diversity` | `0.50` | Proporção $r$ de atributos individuais sobre o total (`0.25`, `0.50`, `0.75`) |
| `--strategy` | `Disagreement` | Estratégia comunicativa da equipe (`Disagreement`, `Advocacy`, `Agreement`, `Random`) |
| `--w1` | `0.50` | Peso atribuído pelo Agente 1 (enviesado) às evidências recebidas do Agente 2 (`0.50`, `0.75`, `1.00`) |
| `--noise` | `0.0` | Nível de ruído subjetivo $\epsilon$ na recepção de atributos (`0.0`, `0.05`, `0.30`) |
| `--episodes` | `25` | Número de episódios simulados por célula na varredura fatorial |
| `--llm-mode` | `mock` | Modo de inferência: `mock` (execução instantânea fiel ao ABM) ou `huggingface` (PyTorch local) |
| `--model` | `Qwen/Qwen2.5-1.5B-Instruct` | Nome ou caminho do modelo local no HuggingFace Hub (quando `--llm-mode huggingface`) |
| `--seed` | `2` | Semente aleatória para reprodutibilidade exata |
| `--output-dir` | `results` | Diretório onde serão salvos os arquivos `.csv`, `.json` e `.svg` |

### 4.4. Executar com um LLM Open-Source Local (HuggingFace Transformers)

Com `torch` e `transformers` instalados, execute:

```powershell
python main.py --llm-mode huggingface --model Qwen/Qwen2.5-1.5B-Instruct --episodes 10
```

O motor carregará o modelo com `attn_implementation="eager"` e `output_attentions=True`, extraindo diretamente os tensores de atenção das camadas do Transformer sobre os spans de atributos próprios vs. externos no prompt.

---

## 5. Artefatos e Saídas Geradas (`results/`)

Após a execução de `main.py`, quatro arquivos principais são gerados na pasta `results/`:

1. **`results/factorial_experiment_metrics.csv` & `.json`:**
   Tabela com todas as 144 combinações fatoriais avaliadas, contendo `accuracy`, `speed_median_turns`, `stagnation_rate`, `bias_pull_rate`, `mean_info_coverage`, `mean_agent_1_ear` e `mean_agent_2_ear`.
2. **`results/speed_accuracy_anchoring.svg`:**
   Gráfico vetorial de alta resolução (reproduzindo a **Figura 5** de van Veen et al., 2020) com as curvas de Acurácia (%) e Velocidade (mediana de interações) em função da Carga de Informação ($I$) para as 4 estratégias sob diferentes níveis de ancoragem ($w_1 \in \{1.0, 0.75, 0.5\}$).
3. **`results/xai_shap_attention_dashboard.svg`:**
   Painel visual comparando a importância média SHAP atribuída pelo Agente 1 e pelo Agente 2 às informações próprias vs. externas, ao lado do gráfico de *External Attention Ratio* (`EAR`).
