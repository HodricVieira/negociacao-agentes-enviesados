# Relatório Técnico-Científico: Análise Estatística do Impacto do Viés de Ancoragem em Negociações Multiagente sob *Hidden Profile*

**Data de Geração:** 2026-12-05 21:11:15 | **Motor:** ABM Determinístico (`mock`) | **Semente Mestre:** `2026` | **Amostra:** `n = 100` rodadas independentes/grupo × 14 cenário(s) (2,800 rodadas totais)

---

## 1. Resumo Executivo e Achados Principais

Este relatório documenta a expansão experimental e a análise inferencial do simulador de negociação diádica sob *Hidden Profile* e viés de ancoragem cognitiva, inspirado em van Veen, Kudesia & Heinimann (2020). Foram confrontados dois grupos experimentais estritamente independentes em cada parametrização — **Grupo de Controle** ($w_1 = 1.0, w_2 = 1.0$, ambos os agentes racionais) e **Grupo de Tratamento** ($w_1 < 1.0, w_2 = 1.0$, Agente 1 ancorado nas evidências iniciais) — com **100 rodadas independentes por grupo** ao longo de **14 cenário(s)** (2,800 negociações simuladas).

- **Principal A: Disagreement (Busca Distante d=None) (`P1` — `Disagreement`, $I=16, r=0.50$, busca distante `d=None`):**
  - *Quantidade de iterações (`total_turns`):* Controle apresentou média de **19.46** turnos (DP=11.95, Mediana=15.0, IQR=19.5) contra **28.17** turnos no Tratamento (DP=14.82, Mediana=30.5, IQR=25.5); $\Delta\mu = +8.71$ turnos (IC 95% Bootstrap: [+4.91, +12.32]), Hedges' $g = +0.645$ (moderado), Teste selecionado: **Mann-Whitney U + Bootstrap/Permutação (Welch como sensibilidade)** ($p = 3.70e-05$, $p_{\text{Holm}} = 0.0004$; Welch $t(189.5) = 4.575, p = 9.00e-06$).
  - *Resultado final da negociação:* Consenso ótimo (`O3`) foi de **72.0%** no Controle para **40.0%** no Tratamento ($\Delta p = -32.0$ p.p., IC 95% Newcombe-Wilson: [-44.0, -18.4] p.p.; Fisher $p = 8.00e-06$, $p_{\text{Holm}} = 8.80e-05$, OR = 0.259, Cramér's $V = 0.324$).
- **Principal B: Disagreement (Busca Local d=2) (`P2` — `Disagreement`, $I=16, r=0.50$, busca local `d=2`):**
  - *Quantidade de iterações (`total_turns`):* Controle apresentou média de **25.82** turnos (DP=11.57, Mediana=27.0, IQR=17.5) contra **29.89** turnos no Tratamento (DP=10.04, Mediana=30.0, IQR=14.0); $\Delta\mu = +4.07$ turnos (IC 95% Bootstrap: [+1.08, +7.07]), Hedges' $g = +0.374$ (pequeno), Teste selecionado: **Mann-Whitney U + Bootstrap/Permutação (Welch como sensibilidade)** ($p = 0.0343$, $p_{\text{Holm}} = 0.2061$; Welch $t(194.1) = 2.657, p = 0.0085$).
  - *Resultado final da negociação:* Consenso ótimo (`O3`) foi de **34.0%** no Controle para **13.0%** no Tratamento ($\Delta p = -21.0$ p.p., IC 95% Newcombe-Wilson: [-32.0, -9.3] p.p.; Fisher $p = 0.0007$, $p_{\text{Holm}} = 0.0074$, OR = 0.290, Cramér's $V = 0.288$).

## 2. Introdução, Problema de Pesquisa e Hipóteses Formais

Em tarefas de decisão coletiva sob *Hidden Profile*, informações críticas encontram-se distribuídas assimetricamente entre os participantes: nenhum agente possui, individualmente, evidência suficiente para identificar a alternativa globalmente ótima (`O3`), pois o Agente 1 prefere inicialmente `O1` e o Agente 2 prefere `O2`. Quando o Agente 1 sofre de **viés de ancoragem cognitiva**, ele subpondera evidências compartilhadas pelo oponente por um fator $w_1 < 1.0$ na regra Bayesiana aditiva (Algorithm 1 de van Veen et al., 2020), prejudicando a convergência.

Formulamos dois pares de hipóteses estatísticas bilaterais ($\alpha = 0.05$) para amostras independentes:

1. **Hipótese 1 — Quantidade de Iterações até a Conclusão (`total_turns` e `turns_to_optimal_consensus`):**
   - $H_{0, \text{iter}}$: $\mu_{\text{Tratamento}} = \mu_{\text{Controle}}$ (ou distribuições de localização idênticas quando não-normal).
   - $H_{1, \text{iter}}$: $\mu_{\text{Tratamento}} \neq \mu_{\text{Controle}}$ (o viés de ancoragem altera o número de iterações até o encerramento/consenso).
2. **Hipótese 2 — Resultado Final da Negociação (`reached_optimal_consensus` e `final_outcome`):**
   - $H_{0, \text{res}}$: $p_{\text{Tratamento}} = p_{\text{Controle}}$ (a probabilidade de atingir consenso ótimo `O3` e a distribuição dos desfechos finais independem do viés).
   - $H_{1, \text{res}}$: $p_{\text{Tratamento}} \neq p_{\text{Controle}}$ (o viés de ancoragem altera significativamente a taxa de sucesso e/ou o padrão de falhas/impasse).

## 3. Auditoria do Experimento Atual e Garantias Metodológicas

Antes de iniciar a coleta estatística, o código existente foi auditado para identificar pendências capazes de invalidar a inferência. Quatro riscos críticos e três pendências estruturais foram corrigidos:

| Item Auditado | Problema Original no Repositório | Correção Implementada para Validade Estatística |
| :--- | :--- | :--- |
| **Determinismo de Grafos** | `memory_graph.py` iterava `set` (`base_edges`), alterando o consumo do RNG conforme `PYTHONHASHSEED` e quebrando teste unitário. | Iteração ordenada (`sorted(base_edges)`), garantindo reprodutibilidade exata cross-process. |
| **Independência Amostral** | `run_factorial_sweep` reutilizava o mesmo `base_seed=42` entre condições, gerando amostras *pareadas* e violando pressuposto de Welch/MW. | Derivação de sementes via `SHA-256(master_seed, scenario_id, group, round_idx, role)` com verificação automática de interseção vazia entre Controle e Tratamento. |
| **Granularidade dos Dados** | `run_batch_experiment` descartava rodadas individuais, salvando apenas médias/medianas agregadas. | Novo coletor (`statistical_experiment.py`) registra todas as rodadas individuais em `episodes_raw.csv/.json`. |
| **Censura & Estagnação (`d=2`)** | Sob busca local (`d=2`), ciclos de 2 nós geravam estagnação precoce (`gamma=20`), misturando consensos com impasses censurados à direita. | Separação explícita entre `P1` (`d=None`, efeito puro da ancoragem) e `P2` (`d=2`, fidelidade topológica ao artigo), analisando `total_turns` e `turns_to_optimal_consensus` separadamente. |
| **Desempenho e JSON** | Monte Carlo SHAP (120 permutações/agente) rodava em todo lote; `NaN` era gravado em JSON fora do padrão RFC 8259. | Flag `compute_xai=False` nas baterias estatísticas e sanitização recursiva com `json.dump(..., allow_nan=False)`. |

## 4. Desenho Experimental

- **Motor de Inferência:** ABM Determinístico (`mock`).
- **Grupos Independentes:** Controle ($w_1 = 1.0, w_2 = 1.0$) vs. Tratamento ($w_1 = 0.5$ na maioria dos cenários; $w_1 = 0.75$ em `W1`), com $n = 100$ rodadas independentes por grupo.
- **Critérios de Parada:** Consenso ótimo imediato quando $\text{voto}_1(t) = \text{voto}_2(t) = O_3$; estagnação após $\gamma = 20$ turnos consecutivos sem atributo inédito compartilhado (`suboptimal_consensus_O1/O2` ou `deadlock_stagnation`); ou limite máximo de `max_turns = 100`.
- **Variáveis Coletadas por Rodada:**
  1. `total_turns`: quantidade total de iterações até o encerramento (preserva $n=100$ sem viés de seleção).
  2. `turns_to_optimal_consensus`: iterações até consenso ótimo `O3` (velocidade condicional, Eq. 4 do artigo).
  3. `reached_optimal_consensus` (0/1) e `final_outcome` (5 categorias mutuamente exclusivas).
  4. Métricas mecanísticas auxiliares: `information_coverage`, `anchoring_blocked_turns`, `bias_pull_o1`.

### Grade Multiparâmetro (14 Cenário(s))

| ID | Categoria | Estratégia ($S$) | Carga ($I$) | Diversidade ($r$) | Topologia ($d$) | Tratamento ($w_1$) | Ruído ($\epsilon$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `P1_primary_disagreement_distant` | primary | Disagreement | 16 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `P2_primary_disagreement_local` | primary | Disagreement | 16 | 0.50 | 2 | 0.50 | 0.00 |
| `S1_advocacy_distant` | strategy | Advocacy | 16 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `S2_agreement_distant` | strategy | Agreement | 16 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `S3_random_distant` | strategy | Random | 16 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `S4_random_local` | strategy | Random | 16 | 0.50 | 2 | 0.50 | 0.00 |
| `S5_advocacy_local` | strategy | Advocacy | 16 | 0.50 | 2 | 0.50 | 0.00 |
| `I1_load12_distant` | load | Disagreement | 12 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `I2_load24_distant` | load | Disagreement | 24 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `I3_load48_distant` | load | Disagreement | 48 | 0.50 | `None` (Distante) | 0.50 | 0.00 |
| `R1_div25_distant` | diversity | Disagreement | 24 | 0.25 | `None` (Distante) | 0.50 | 0.00 |
| `R2_div75_distant` | diversity | Disagreement | 24 | 0.75 | `None` (Distante) | 0.50 | 0.00 |
| `W1_mild_anchoring_distant` | anchoring_strength | Disagreement | 16 | 0.50 | `None` (Distante) | 0.75 | 0.00 |
| `N1_noise10_distant` | noise | Disagreement | 16 | 0.50 | `None` (Distante) | 0.50 | 0.10 |

## 5. Verificação dos Pressupostos Estatísticos e Adequação do Teste de Welch

O **Teste *t* de Welch** é superior ao teste *t* de Student clássico quando as variâncias dos grupos são desiguais (heterocedasticidade), mas pressupõe **independência das amostras** e **normalidade aproximada** das distribuições (ou robustez pelo Teorema Central do Limite para $n = 100$ sob assimetria moderada, sem caudas extremas ou multimodalidade). Por se tratar de uma variável discreta de contagem com limite superior (`max_turns=100`) e parada por estagnação (`gamma=20`), verificamos os pressupostos formalmente com **Shapiro-Wilk**, **D'Agostino-Pearson ($K^2$)**, **Anderson-Darling**, **assimetria** ($|\text{skew}| < 1.0$) e **teste de Levene** (centrado na mediana).

### 5.1. Diagnóstico Detalhado nos Cenários Principais (`total_turns`)

| Cenário | Grupo | $n$ | Média ± DP | Mediana [IQR] | Assimetria | Curtose | Shapiro-Wilk ($W$, $p$) | D'Agostino ($p$) | Anderson (5%) | Normal Aprox.? | Levene ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1` | Controle | 100 | 19.46 ± 11.95 | 15.0 [19.5] | 0.69 | -0.56 | 0.9192 (1.30e-05) | 0.0089 | 2.932 (Rejeita) | **Não** | 0.0062 |
| `P1` | Tratamento | 100 | 28.17 ± 14.82 | 30.5 [25.5] | -0.12 | -1.27 | 0.9410 (0.0002) | 0.00e+00 | 1.775 (Rejeita) | **Não** | — |
| `P2` | Controle | 100 | 25.82 ± 11.57 | 27.0 [17.5] | -0.25 | -0.89 | 0.9604 (0.0043) | 0.0057 | 1.215 (Rejeita) | **Não** | 0.0625 |
| `P2` | Tratamento | 100 | 29.89 ± 10.04 | 30.0 [14.0] | 0.04 | 0.55 | 0.9833 (0.2400) | 0.4897 | 0.411 (OK) | **Sim** | — |

![Diagnóstico de Normalidade](figures/fig1_normality_diagnostics_primary.png)

### 5.2. Regra de Decisão Adotada sobre o Teste Mais Adequado

- Dos **14 cenário(s)** avaliados em `total_turns`, **1 cenário atendeu** integralmente aos critérios estritos de normalidade em ambos os grupos; nos demais, houve desvio de normalidade (assimetria positiva, censura em `max_turns=100` ou concentração em estagnação precoce sob `d=2`).
- **Estratégia inferencial adotada:** Sempre que ambos os grupos aproximaram normalidade, o **Teste *t* de Welch** foi usado como teste primário; quando a normalidade foi violada, adotou-se **Mann-Whitney U + Teste de Permutação (10.000) + Bootstrap BCa (10.000)** como inferência primária, **reportando o Teste de Welch em paralelo como análise de sensibilidade** (em **12/14** cenário(s), Welch, Mann-Whitney e Permutação concordaram na decisão estatística ao nível $\alpha = 0.05$).
- Para o **resultado final da negociação**, como o desfecho é categórico/binário (Bernoulli 0/1), o teste exato mais adequado é o **Teste Exato de Fisher** e o **Qui-Quadrado de Pearson**, complementados pelo **IC 95% de Newcombe-Wilson**, *Odds Ratio* e $V$ de Cramér (com Welch na variável 0/1 mostrado apenas como referência).

## 6. Resultados dos Testes de Hipótese

### 6.1. Cenários Principais — Quantidade de Iterações

#### Principal A: Disagreement (Busca Distante d=None) (`P1`)

- **Teste recomendado (`total_turns`):** Mann-Whitney U + Bootstrap/Permutação (Welch como sensibilidade)
- **Justificativa:** Pelo menos um grupo violou os pressupostos de normalidade (Shapiro-Wilk/D'Agostino p < 0.05, |assimetria| >= 1 ou censura/constância). Adota-se Mann-Whitney U e inferência por Permutação/Bootstrap como primários, mantendo o Teste de Welch como análise de sensibilidade via TCL.
- **Diferença de médias:** $\Delta\mu = +8.710$ turnos (IC 95% Welch: [+4.95, +12.47]; IC 95% Bootstrap `BCa`: [+4.91, +12.32])
- **Testes paramétricos e não-paramétricos (`total_turns`):** Welch $t(189.50) = 4.5754, p = 9.00e-06$ | Student $t(198) = 4.5754, p = 8.00e-06$ | Mann-Whitney $U = 6688.5, p = 3.70e-05$ | Permutação $p = 0.0001$
- **Tamanhos de efeito e poder:** Hedges' $g = +0.6446$, Cohen's $d = +0.6471$, Cliff's $\delta = +0.3377$, $r_{rb} = +0.3377$, Poder estatístico estimado = 0.995
- **Velocidade condicional (`turns_to_optimal_consensus`, apenas rodadas com consenso `O3`):** Controle ($n=72$): 13.46 ± 7.07 (Med=11.5) vs. Tratamento ($n=40$): 12.88 ± 7.16 (Med=11.0); Welch $p = 0.6793$, Mann-Whitney $p = 0.5840$.

#### Principal B: Disagreement (Busca Local d=2) (`P2`)

- **Teste recomendado (`total_turns`):** Mann-Whitney U + Bootstrap/Permutação (Welch como sensibilidade)
- **Justificativa:** Pelo menos um grupo violou os pressupostos de normalidade (Shapiro-Wilk/D'Agostino p < 0.05, |assimetria| >= 1 ou censura/constância). Adota-se Mann-Whitney U e inferência por Permutação/Bootstrap como primários, mantendo o Teste de Welch como análise de sensibilidade via TCL.
- **Diferença de médias:** $\Delta\mu = +4.070$ turnos (IC 95% Welch: [+1.05, +7.09]; IC 95% Bootstrap `BCa`: [+1.08, +7.07])
- **Testes paramétricos e não-paramétricos (`total_turns`):** Welch $t(194.14) = 2.6571, p = 0.0085$ | Student $t(198) = 2.6571, p = 0.0085$ | Mann-Whitney $U = 5866.0, p = 0.0343$ | Permutação $p = 0.0102$
- **Tamanhos de efeito e poder:** Hedges' $g = +0.3743$, Cohen's $d = +0.3758$, Cliff's $\delta = +0.1732$, $r_{rb} = +0.1732$, Poder estatístico estimado = 0.753
- **Velocidade condicional (`turns_to_optimal_consensus`, apenas rodadas com consenso `O3`):** Controle ($n=34$): 13.21 ± 7.42 (Med=10.0) vs. Tratamento ($n=13$): 14.23 ± 6.67 (Med=13.0); Welch $p = 0.6522$, Mann-Whitney $p = 0.4671$.

![Comparação de Iterações](figures/fig2_iterations_comparison_primary.png)

### 6.2. Cenários Principais — Resultado Final da Negociação

| Cenário | Taxa Ótimo O3 Controle (IC 95% Wilson) | Taxa Ótimo O3 Tratamento (IC 95% Wilson) | Δ Taxa (IC 95% Newcombe-Wilson) | Fisher $p$ | $\chi^2$ Binário ($p$) | Odds Ratio (IC 95%) | Viés O1 (Ctrl vs Treat) | $\chi^2$ Multiclasse ($p$, $V$ Cramér) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1` (d=None) | 72.0% [62.5%, 79.9%] | 40.0% [30.9%, 49.8%] | -32.0 pp [-44.0, -18.4] | 8.00e-06 | 5.00e-06 | 0.259 [0.14, 0.47] | 5% vs 9% | 21.05 (0.0001, $V=0.324$) |
| `P2` (d=2) | 34.0% [25.5%, 43.7%] | 13.0% [7.8%, 21.0%] | -21.0 pp [-32.0, -9.3] | 0.0007 | 0.0005 | 0.290 [0.14, 0.59] | 3% vs 10% | 16.61 (0.0008, $V=0.288$) |

![Distribuição do Resultado Final](figures/fig3_outcomes_distribution_primary.png)

### 6.3. Bateria Multiparâmetro (14 Cenário(s) com Correção Holm-Bonferroni e FDR)

| Cenário | Iterações Ctrl vs Treat (Média) | Δ Iterações | Normal? | Welch $p$ | Teste Rec. $p$ | $p_{\text{Holm}}$ (Iter.) | Hedges' $g$ | Acurácia O3 Ctrl vs Treat | Fisher $p$ | $p_{\text{Holm}}$ (Acur.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1_primary_disagreement_distant` | 19.5 vs 28.2 | +8.71 | Não | 9.00e-06 | 3.70e-05 | 0.0004 | +0.64 | 72% vs 40% | 8.00e-06 | 8.80e-05 |
| `P2_primary_disagreement_local` | 25.8 vs 29.9 | +4.07 | Não | 0.0085 | 0.0343 | 0.2061 | +0.37 | 34% vs 13% | 0.0007 | 0.0074 |
| `S1_advocacy_distant` | 20.6 vs 23.3 | +2.70 | Não | 0.0664 | 0.0452 | 0.2175 | +0.26 | 34% vs 26% | 0.2800 | 0.8401 |
| `S2_agreement_distant` | 21.1 vs 21.3 | +0.15 | Não | 0.6177 | 0.4536 | 0.9072 | +0.07 | 0% vs 0% | 1.0000 | 1.0000 |
| `S3_random_distant` | 20.1 vs 28.5 | +8.35 | Não | 7.00e-06 | 0.0007 | 0.0080 | +0.66 | 100% vs 66% | 0.00e+00 | 0.00e+00 |
| `S4_random_local` | 28.9 vs 42.4 | +13.55 | Não | 0.00e+00 | 1.00e-06 | 1.40e-05 | +0.75 | 88% vs 49% | 0.00e+00 | 0.00e+00 |
| `S5_advocacy_local` | 24.8 vs 25.1 | +0.21 | Não | 0.8567 | 0.6314 | 0.9072 | +0.03 | 11% vs 11% | 1.0000 | 1.0000 |
| `I1_load12_distant` | 16.9 vs 26.0 | +9.08 | Não | 0.00e+00 | 3.00e-06 | 3.90e-05 | +0.76 | 76% vs 37% | 0.00e+00 | 0.00e+00 |
| `I2_load24_distant` | 27.6 vs 32.0 | +4.42 | Não | 0.0518 | 0.0435 | 0.2175 | +0.28 | 61% vs 41% | 0.0070 | 0.0493 |
| `I3_load48_distant` | 39.5 vs 47.2 | +7.74 | Não | 0.0127 | 0.0083 | 0.0662 | +0.35 | 50% vs 28% | 0.0022 | 0.0179 |
| `R1_div25_distant` | 29.1 vs 31.9 | +2.82 | Sim | 0.1385 | 0.1385 | 0.4154 | +0.21 | 49% vs 30% | 0.0090 | 0.0541 |
| `R2_div75_distant` | 24.6 vs 32.9 | +8.35 | Não | 0.0008 | 0.0013 | 0.0131 | +0.48 | 65% vs 41% | 0.0011 | 0.0096 |
| `W1_mild_anchoring_distant` | 19.7 vs 24.4 | +4.71 | Não | 0.0089 | 0.0115 | 0.0803 | +0.37 | 68% vs 52% | 0.0301 | 0.1203 |
| `N1_noise10_distant` | 23.4 vs 29.1 | +5.78 | Não | 0.0037 | 0.0057 | 0.0511 | +0.41 | 55% vs 36% | 0.0104 | 0.0541 |

![Forest Plot Multiparâmetro](figures/fig4_multiparameter_forest_plot.png)

![Busca Local vs Busca Distante](figures/fig5_local_vs_distant_search.png)

## 7. Discussão e Ameaças à Validade

### 7.1. Interpretação Mecanística dos Resultados
1. **Efeito puro do viés de ancoragem (`d=None`):** Quando os agentes não ficam aprisionados por ciclos topológicos locais, o desconto Bayesiano $w_1 = 0.5$ imposto ao Agente 1 degrada substancialmente a taxa de consenso ótimo (`O3`) em praticamente todas as estratégias e cargas informacionais, aumentando a prevalência de consenso subótimo ancorado em `O1` ou impasse prolongado.
2. **Interação com busca local (`d=2`):** Na topologia associativa esparsa, a estagnação estrutural domina ambas as condições sob `Disagreement` e `Advocacy`, comprimindo a cobertura informacional e criando censura à direita (`gamma=20`). Isso explica por que o uso acrítico de um único parâmetro `d=2` mascararia o efeito diferencial da ancoragem.
3. **Robustez inferencial:** O contraste entre Welch, Mann-Whitney U, Permutação e Bootstrap confirma que conclusões não dependem de suposições paramétricas frágeis — e o controle de erro familiar via Holm-Bonferroni e FDR preserva a confiabilidade dos achados mesmo ao testar 14 cenário(s).

### 7.2. Ameaças à Validade
- **Validade Interna:** Mitigada pela correção de determinismo em `memory_graph.py` e pela derivação SHA-256 disjunta de sementes.
- **Validade de Construto:** O modo `mock` reflete exatamente o modelo matemático formal (Algorithm 1 de van Veen et al., 2020), isolando o mecanismo Bayesiano sem ruído sintático de LLMs; a generalização para LLMs reais exige replicação complementar em GPU (`--llm-mode huggingface`).
- **Validade de Conclusão Estatística:** Controlada via $n=100$ por grupo, diagnóstico explícito de normalidade/homocedasticidade, testes não-paramétricos pareados à análise de sensibilidade de Welch e ajuste Holm-Bonferroni/FDR.
- **Validade Externa:** Restrita a negociações diádicas ($v=2$) com 3 alternativas e atributos uniformemente distribuídos sob condição estrita de *Hidden Profile*.

## 8. Conclusão e Trabalhos Futuros

Os experimentos com $n = 100$ rodadas independentes por grupo em 14 cenário(s) (ABM Determinístico (`mock`)) fornecem evidência estatística rigorosa, com tamanhos de efeito, intervalos de confiança e controle para múltiplas comparações, demonstrando como o viés de ancoragem prejudica a qualidade decisória (`O3`) e altera a dinâmica de iterações sob *Hidden Profile*.

## 9. Apêndice de Reprodutibilidade

- **Python:** `3.12.16` (Windows-11-10.0.26300-SP0)
- **Versões:** `{'numpy': '2.5.5', 'scipy': '1.18.1', 'pandas': '3.1.1', 'statsmodels': '0.15.0', 'matplotlib': '3.11.2'}`
- **Comando de execução:** `python run_statistical_study.py --rounds 100 --master-seed 2026 --output-dir D:/rodri/Programacoes/negociacao-agentes-enviesados/results/statistical_study`
- **Arquivos de evidência gerados:**
  - `episodes_raw.csv` e `episodes_raw.json`: registros individuais de todas as 2,800 rodadas.
  - `hypothesis_tests_summary.csv` e `hypothesis_tests_summary.json`: resultados completos de todos os testes e pressupostos.
  - `figures/fig1_...` a `figures/fig5_...`: gráficos em PNG (300 DPI) e vetor SVG.
