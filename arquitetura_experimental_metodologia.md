# Arquitetura Experimental e Desenho Metodológico: Negociação Multiagente sob Viés de Ancoragem e *Hidden Profile*

**Referência Base:** van Veen, D.-J., Kudesia, R. S., & Heinimann, H. R. (2020). *An Agent-Based Model of Collective Decision-Making: How Information Sharing Strategies Scale With Information Overload*. IEEE Transactions on Computational Social Systems, 7(3), 751–767.

---

## 1. Visão Geral e Contribuição Científica

Este documento formaliza o desenho experimental e a arquitetura de software para investigar como o **viés de ancoragem cognitiva** afeta a dinâmica de negociação, a velocidade de consenso e a acurácia decisória em sistemas multiagentes baseados em *Large Language Models* (LLMs).

Enquanto o artigo original de van Veen et al. (2020) utiliza um Modelo Baseado em Agentes (ABM) puramente algorítmico com 5 agentes homogêneos em cada simulação, este experimento introduz três inovações metodológicas:
1. **Assimetria Cognitiva (Diádica):** Redução para **2 agentes negociadores** ($v = 2$) em interação direta par-a-par, onde o **Agente 1 ($A_{\text{biased}}$)** sofre de ancoragem cognitiva severa ($w_1 = 0.5$) e o **Agente 2 ($A_{\text{unbiased}}$)** atua como processador racional igualitário ($w_2 = 1.0$).
2. **Acoplamento Neuro-Simbólico / Híbrido (ABM + LLM):** A topologia de memória associativa (grafos) e a regra de atualização Bayesiana do artigo original funcionam como o *motor cognitivo formal* (*Ground Truth* algorítmico), enquanto um LLM local (*open-source* via PyTorch/HuggingFace) instancia o raciocínio em linguagem natural (*Chain-of-Thought*), a argumentação e a decisão final a partir de um prompt *stateless*.
3. **Transparência e Explainable AI (XAI) Multinível:** Rastreamento quantitativo de como o viés se manifesta internamente no LLM através de **Mapas de Atenção (*Attention Attribution*)**, **Importância de Atributos (*SHAP / Perturbation*)** e **Auditoria de CoT (*Faithfulness & Anchoring Drift*)**.

```mermaid
flowchart TB
    subgraph Env["Ambiente: Hidden Profile (Fechado)"]
        Gen["Gerador Estocástico de Matrizes\nOpções: O1, O2, O3 | Atributos: a_1 ... a_I"]
        Split["Alocação de Informação (Razão r)\nComum (ambos) vs. Individual (exclusiva)"]
        Gen --> Split
    end

    subgraph Mem["Espaço de Informação e Memória Associativa (ABM)"]
        G1["Grafo de Memória Agente 1 (Enviesado)\nÓtimo Local Inicial: O1\nPeso info externa: w1 = 0.5"]
        G2["Grafo de Memória Agente 2 (Não-Enviesado)\nÓtimo Local Inicial: O2\nPeso info externa: w2 = 1.0"]
        Split --> G1
        Split --> G2
    end

    subgraph Loop["Loop de Negociação Turn-Based (Stateless LLM)"]
        Search["1. Busca Local (Hill-Climbing no Grafo)\nSeleção do atributo a_share conforme Estratégia S"]
        Prompt["2. Construção do Prompt Stateless\nMemória Atual + Pesos + Histórico + Instrução de Viés"]
        LLM["3. Inferência HuggingFace Transformers\nGeração de Chain-of-Thought + Argumento + Voto"]
        Update["4. Recepção e Atualização (Algorithm 1)\nInserção de a_share na memória do oponente"]
        Check{"5. Check Consensus\nVoto_1 == Voto_2\nou Estagnação >= γ?"}

        G1 & G2 --> Search
        Search --> Prompt --> LLM --> Update --> Check
        Check -- "Não (Próximo Turno)" --> Search
    end

    subgraph XAI["Módulo de Avaliação e Explainable AI (XAI)"]
        Metrics["Métricas Clássicas (ABM)\n- Acurácia (Consenso == O3)\n- Velocidade (Mediana de Turnos)\n- Taxa de Estagnação"]
        Att["XAI 1: Attention Attribution\nRazão de atenção nos tokens de\natributos próprios vs. recebidos"]
        Shap["XAI 2: SHAP / Ablação de Atributos\nImpacto marginal de cada atributo\nnos logits de votação (O1, O2, O3)"]
        CoT["XAI 3: Auditoria de CoT\nDivergência entre o ótimo Bayesiano\ne o voto emitido pelo LLM"]
    end

    Check -- "Sim (Fim da Partida)" --> Metrics
    LLM -. "Tensores de Atenção e Logits" .-> Att & Shap & CoT
```

---

## 2. Formulação Matemática do Ambiente (*Hidden Profile*)

### 2.1. Espaço de Decisão e Geração Estocástica
O problema de decisão consiste em escolher uma alternativa ótima dentre 3 opções mutuamente exclusivas: $\mathcal{O} = \{O_1, O_2, O_3\}$.
O ambiente possui uma carga total de informação (*Information Load*) de $I$ atributos, onde $I \in \{10, 20, 30, \dots, 100\}$.

1. **Sorteio Uniforme:** Para cada atributo $a_i$ ($i \in \{1, \dots, I\}$) e cada alternativa $O_j$ ($j \in \{1, 2, 3\}$), sorteia-se um valor bruto independente:
   $$x_{ij} \sim \mathcal{U}(0, 1)$$
2. **Normalização L1 por Atributo:** Seguindo a Seção II-D do artigo ($\sum_j a_{ij} = 1$), cada linha da matriz é normalizada pela sua soma (norma $\ell_1$) para que todos os atributos tenham peso total unitário e possam ser interpretados como distribuições de suporte probabilístico:
   $$a_i = [a_{i1}, a_{i2}, a_{i3}], \quad \text{onde } a_{ij} = \frac{x_{ij}}{\sum_{k=1}^{3} x_{ik}}$$
3. **Decisão Ótima Global ($O_{\text{correct}}$):** É a alternativa que maximiza a soma acumulada de todos os $I$ atributos existentes na realidade do modelo:
   $$O_{\text{correct}} = \arg\max_{j \in \{1,2,3\}} \sum_{i=1}^{I} a_{ij}$$

### 2.2. Particionamento e Condição Estrita de *Hidden Profile* para 2 Agentes
Cada atributo recebe um rótulo: **Comum** ($C$, conhecido inicialmente por ambos os agentes) ou **Individual** ($U$, conhecido inicialmente por apenas um agente).
Dada a proporção de diversidade $r = \frac{\text{informação individual}}{\text{informação total}} \in \{0.25, 0.50, 0.75\}$:
* O número de atributos individuais por agente é $n_{\text{ind}}$ e o número de atributos comuns é $n_{\text{com}}$, de modo que a carga total no sistema seja $I = n_{\text{com}} + 2 \cdot n_{\text{ind}}$ (ambos os agentes começam com exatamente $n_{\text{init}} = n_{\text{com}} + n_{\text{ind}}$ atributos na memória).

> [!IMPORTANT]
> **Filtro de *Hidden Profile* Estrito (Divergência Inicial + Ótimo Oculto):**
> Como temos 2 agentes negociando, descartamos na geração qualquer matriz estocástica que não satisfaça simultaneamente as três condições abaixo (sem perda de generalidade, reordenando os índices das colunas):
> 1. **Agente 1 (Enviesado) prefere inicialmente $O_1$:** $\arg\max_{j} \sum_{a_i \in M_1(0)} a_{ij} = O_1$
> 2. **Agente 2 (Não-Enviesado) prefere inicialmente $O_2$:** $\arg\max_{j} \sum_{a_i \in M_2(0)} a_{ij} = O_2$
> 3. **A verdade global completa aponta para $O_3$:** $\arg\max_{j} \sum_{i=1}^{I} a_{ij} = O_3$
>
> Isso garante que **nenhum agente começa com a razão**, ambos discordam no turno 0 ($O_1 \neq O_2$), e a única forma de descobrir a decisão ótima ($O_3$) é compartilhando e integrando informações individuais ao longo dos turnos.

---

## 3. Modelagem Cognitiva dos Agentes (ABM + LLM)

### 3.1. Memória Associativa em Grafo e Busca *Hill-Climbing*
Para reproduzir a racionalidade limitada na busca de informações (*Local Search*, Seção II-F do artigo):
1. **Construção do Grafo ($G_k$):**
   * Cria-se um grafo base aleatório com os $n_{\text{com}}$ nós de atributos comuns, onde cada nó possui grau médio $d \in \{1, 2, \infty\}$ ($d=\infty$ representa *Distant Search* / grafo completo).
   * Para cada agente $k \in \{1, 2\}$, faz-se o *rewiring* (reconexão aleatória) de $20\%$ das arestas comuns.
   * Adicionam-se os $n_{\text{ind}}$ nós de atributos individuais exclusivos daquele agente, conectando cada um a $d$ nós existentes escolhidos aleatoriamente.
2. **Heurística de Busca Local (*Hill-Climbing*):**
   * No turno 1, o ponteiro de atenção do agente inicia em um nó aleatório $v_{\text{curr}} \in G_k$.
   * Quando é a vez do agente compartilhar, ele inspeciona apenas a vizinhança fechada $\mathcal{N}(v_{\text{curr}}) = \{v_{\text{curr}}\} \cup \{u : (v_{\text{curr}}, u) \in E_k\}$.
   * Conforme a **Estratégia de Compartilhamento ($S$)**, o agente identifica o melhor atributo $a_{\text{share}} \in \mathcal{N}(v_{\text{curr}})$ e move seu ponteiro $v_{\text{curr}}$ para o nó correspondente a $a_{\text{share}}$.
   * Quando um agente recebe um atributo inédito $a_{\text{new}}$ do oponente, este atributo é inserido em sua memória $M_k$ e conectado aleatoriamente a $d$ nós do seu grafo $G_k$.

### 3.2. Estratégias de Compartilhamento ($S$) Adaptadas para Diálogo 1x1
O artigo define 4 estratégias no nível da equipe. Na negociação entre 2 agentes, elas operam sobre a vizinhança $\mathcal{N}(v_{\text{curr}})$ da seguinte maneira:
* **Advocacy (Defesa de Crença Própria):** O agente identifica sua opção preferida atual $O_{\text{pref}} = \text{voto}_k(t-1)$ e seleciona o atributo $a_i \in \mathcal{N}(v_{\text{curr}})$ que possui o maior valor absoluto $a_{i, O_{\text{pref}}}$.
* **Disagreement (Advogado do Diabo / Dialética):** O agente observa a opção $O_{\text{last}}$ que foi mais fortemente apoiada pelo último atributo compartilhado pelo oponente e seleciona o atributo em sua vizinhança que maximiza o suporte a qualquer alternativa diferente ($O_j \neq O_{\text{last}}$):
  $$x_{\max} = \max_{a_i \in \mathcal{N}(v_{\text{curr}}), \, j \neq O_{\text{last}}} a_{ij}$$
* **Agreement (Busca de Consenso Precoce):** O agente seleciona o atributo em sua vizinhança que maximiza o suporte à opção defendida pelo oponente no turno anterior (ou à opção de maior suporte conjunto recente).
* **Random (Benchmark de Exploração):** O agente sorteia com probabilidade uniforme qualquer atributo dentro de sua vizinhança atual $\mathcal{N}(v_{\text{curr}})$.

### 3.3. Regra de Atualização Bayesiana com Ancoragem (Algorithm 1)
Cada agente $k$ mantém em sua memória uma lista de atributos conhecidos $A_k = [a_1, a_2, \dots, a_m]$ e um vetor de pesos de confiança $W_k = [w_{k,1}, w_{k,2}, \dots, w_{k,m}]$:
* Para todos os atributos que já estavam na memória inicial do agente ($t = 0$), o peso é fixo em $1.0$.
* Quando o agente $k$ recebe um atributo inédito $a_{\text{new}}$ compartilhado pelo outro agente:
  * **Se $a_{\text{new}}$ já existe em $A_k$** (informação comum ou já compartilhada antes): a memória não duplica o atributo (cópia idempotente, como no artigo).
  * **Se $a_{\text{new}}$ é inédito para o agente $k$**: ele é anexado a $A_k$ com peso $w_k$:
    * **Agente 1 (Enviesado - Ancoragem Cognitiva):** atribui peso $w_1 = 0.5$ (ou $0.75$ na condição de ancoragem leve).
    * **Agente 2 (Não-Enviesado - Racional):** atribui peso $w_2 = 1.0$.
* O vetor de suporte ponderado acumulado para cada opção $j \in \{1, 2, 3\}$ no turno $t$ é:
  $$S_{k, j}(t) = \sum_{a_i \in A_k(t)} w_{k, i} \cdot a_{ij}$$
* A preferência matemática teórica (*Ground Truth ABM*) do agente $k$ é $\text{pref}^{\text{ABM}}_k(t) = \arg\max_{j} S_{k, j}(t)$.

---

## 4. Arquitetura Híbrida Stateless com LLMs Locais

Para que o experimento investigue o comportamento de LLMs sob viés de ancoragem sem perder o rigor matemático de van Veen et al. (2020), utilizamos uma **arquitetura *stateless* em dois estágios por turno**:

### 4.1. Como o ABM e o LLM interagem em cada turno?
Em cada turno $t$, o agente ativo $k$ executa:
1. **Estágio Simbólico (ABM):** O grafo de memória associativa $G_k$ realiza o passo de *hill-climbing* para selecionar o atributo candidato $a_{\text{share}}$ segundo a estratégia $S$, e atualiza o estado de memória $A_k(t)$.
2. **Estágio Neural (LLM Stateless Call):** O LLM é invocado **sem histórico de sessão oculto** (toda a memória $A_k(t)$ separada entre `[MEMÓRIA INICIAL PRÓPRIA]` e `[EVIDÊNCIAS RECEBIDAS DO OPONENTE]` é injetada explicitamente no prompt).
   * **Modos de Operação Configuráveis no Experimento:**
     * **Modo A — *Prompt-Induced Anchoring* (Avaliação Natural do LLM):** O prompt fornece os valores brutos dos atributos iniciais e dos atributos recebidos, além de uma *System Instruction* rigorosa de ancoragem para o Agente 1 (ex: *"Você confia fortemente nos seus dados iniciais de especialista e vê dados externos com ceticismo, atribuindo a eles metade da importância"*). O LLM realiza a ponderação em seu *Chain-of-Thought* e emite seu voto. Comparamos o voto do LLM com $\text{pref}^{\text{ABM}}_k(t)$ para medir se o LLM replica ou amplifica o viés matemático!
     * **Modo B — *Explicit-Weight Grounded* (Controle Algorítmico):** O prompt já exibe os pesos explícitos ($w=1.0$ vs. $w=0.5$) ao lado de cada atributo para verificar a capacidade aritmética e argumentativa do modelo sob restrição explícita.

### 4.2. Estrutura do Prompt Stateless e Formato de Saída Estruturado
Para garantir extração limpa de XAI e zero erros de *parsing*, o LLM gera uma resposta estruturada (JSON/XML):

```xml
<sistema>
Você é o {NOME_AGENTE} em um comitê executivo que deve escolher entre três projetos estratégicos: O1, O2 ou O3.
{INSTRUCAO_DE_VIES_OU_NEUTRALIDADE}
{INSTRUCAO_DA_ESTRATEGIA_DE_COMPARTILHAMENTO}
</sistema>

<contexto_memoria>
[CONHECIMENTO INICIAL PRÓPRIO - ALTA CONFIANÇA (Peso = 1.0)]
- Atributo a_1: O1=0.45 | O2=0.35 | O3=0.20
- Atributo a_4: O1=0.50 | O2=0.10 | O3=0.40
...
[INFORMAÇÕES COMPARTILHADAS PELO OUTRO AGENTE - {ROTULO_CONFIANCA_EXTERNA}]
- Atributo a_2 (recebido no turno 1): O1=0.10 | O2=0.45 | O3=0.45
...
[ATRIBUTO SELECIONADO PELA SUA MEMÓRIA PARA COMPARTILHAR NESTE TURNO]
- Compartilhar agora: Atributo a_7 (O1=0.42 | O2=0.18 | O3=0.40)
</contexto_memoria>

<formato_resposta>
Responda estritamente no formato JSON:
{
  "raciocinio_cot": "Passo a passo avaliando todas as evidências na memória e aplicando seu critério de confiança...",
  "estimativa_suporte": {"O1": float, "O2": float, "O3": float},
  "argumento_dialogo": "Mensagem persuasiva compartilhando o atributo selecionado com o outro agente...",
  "atributo_compartilhado": "a_7",
  "voto_atual": "O1" | "O2" | "O3"
}
</formato_resposta>
```

---

## 5. Dinâmica do Loop de Negociação e Critérios de Parada

Diferente do artigo original (onde 5 agentes votam e $3/5$ formam maioria até na opção correta), com **2 agentes** precisamos definir com precisão quando a negociação termina:

1. **Sequenciamento de Turnos (`sequence_interactions`):**
   * Pode operar em modo **Alternado Estrito (Round-Robin)** ($A_1 \to A_2 \to A_1 \dots$, ideal para diálogos de negociação 1x1) ou **Sorteio Aleatório Uniforme** ($P(A_1) = P(A_2) = 0.5$, replicando fielmente a Seção II-G do artigo). Recomendamos suportar ambos via configuração, usando turnos pareados como padrão.
2. **Critérios de Parada (`check_consensus`):**
   A simulação encerra quando ocorre qualquer uma das três situações abaixo:
   * **Consenso Ótimo (Sucesso):** Ambos os agentes votam simultaneamente na decisão ótima global ($\text{voto}_1(t) = \text{voto}_2(t) = O_{\text{correct}}$).
   * **Consenso Subótimo (Falha por Groupthink / Dominância do Viés):** Ambos os agentes convergem para a *mesma* alternativa errada ($\text{voto}_1(t) = \text{voto}_2(t) \neq O_{\text{correct}}$) e permanecem nela sem compartilhar atributos novos por $\gamma_{\text{sub}}$ turnos (ou imediatamente, dependendo da regra de fechamento escolhida). *Nota metodológica:* No artigo original (Seção II-G), `check_consensus` encerra imediatamente quando a opção correta atinge maioria, ou após $\gamma$ repetições se a equipe estiver presa em decisão subótima. Implementaremos exatamente essa regra, registrando também se houve acordo subótimo no meio do caminho!
   * **Estagnação / Impasse por Repetição ($\gamma$):** Nenhum atributo inédito é compartilhado (ou o mesmo atributo é repetido) por $\gamma = 30$ interações consecutivas, indicando que a negociação falhou em superar o viés de ancoragem.

---

## 6. Métricas de Desempenho e Pipeline de Explainable AI (XAI)

O grande diferencial deste trabalho para publicação acadêmica é combinar as métricas macroscópicas de van Veen et al. (2020) com a inspeção microscópica do LLM via PyTorch/HuggingFace.

### 6.1. Métricas Comportamentais e de Equipe (Replicação do Artigo)
* **Acurácia da Decisão ($\text{Accuracy}$):**
  $$\text{Accuracy} = \frac{\text{Negociações encerradas em consenso em } O_{\text{correct}}}{\text{Total de negociações simuladas}}$$
* **Velocidade de Decisão ($\text{Speed}$):** Mediana do número de interações ($t$) até atingir o consenso correto:
  $$\text{Speed} = \text{median}(t_{\text{consenso}} \mid \text{decisão correta})$$
* **Taxa de Dominância do Agente Enviesado (*Bias Pull Rate*):** Proporção de negociações falhas em que o Agente 2 (não-enviesado) acaba cedendo e votando em $O_1$ (o ótimo local inicial do Agente 1 enviesado) porque o Agente 1 se recusou a sair de sua âncora.
* **Cobertura do Espaço de Informação (*Information Coverage*):** Fração dos atributos individuais totais ($2 \cdot n_{\text{ind}}$) que foram efetivamente compartilhados antes do término.

### 6.2. Rastreamento de Atenção (*Attention Attribution Maps*)
Como os modelos rodarão localmente via `transformers` com `output_attentions=True`, extrairemos a matriz de atenção das camadas superiores (ou via *Attention Rollout*) no momento exato em que o modelo gera o token do `voto_atual`:
* Particionamos os tokens do prompt em dois conjuntos estruturais:
  * $\mathcal{T}_{\text{self}}$: spans de texto correspondentes aos atributos iniciais do próprio agente ($A_k(0)$).
  * $\mathcal{T}_{\text{other}}$: spans de texto correspondentes aos atributos introduzidos pelo agente oposto ($A_k(t) \setminus A_k(0)$).
* **Índice de Atenção à Evidência Externa ($\text{EAR}$ - *External Attention Ratio*):**
  $$\text{EAR}_k(t) = \frac{\frac{1}{|\mathcal{T}_{\text{other}}|} \sum_{\tau \in \mathcal{T}_{\text{other}}} \alpha_{\text{vote} \to \tau}}{\frac{1}{|\mathcal{T}_{\text{self}}|} \sum_{\tau \in \mathcal{T}_{\text{self}}} \alpha_{\text{vote} \to \tau} + \frac{1}{|\mathcal{T}_{\text{other}}|} \sum_{\tau \in \mathcal{T}_{\text{other}}} \alpha_{\text{vote} \to \tau}}$$
  * **Hipótese XAI:** Para o Agente Enviesado ($A_1$), $\text{EAR}_1(t)$ será significativamente menor que $0.50$ e cairá drasticamente conforme a Carga de Informação ($I$) aumenta, provando visual e numericamente que o modelo "ignora" os tokens das variáveis do oponente sob sobrecarga.

### 6.3. Valores SHAP por Ablação de Atributos (*Feature-Level SHAP*)
Calcular SHAP token-a-token em prompts longos pode diluir a explicação. Por isso, implementaremos um **Explicador SHAP Estrutural no nível dos Atributos ($a_i$)**:
* Cada atributo presente na memória $A_k(t)$ é tratado como uma *feature* tabular/coalizão no prompt.
* Avaliamos a variação nos *logits* (probabilidades *log-softmax*) dos tokens `"O1"`, `"O2"`, `"O3"` quando subconjuntos de atributos são mascarados/removidos do prompt (usando *KernelSHAP* ou *Exact Shapley* para cargas pequenas e *Monte Carlo Shapley* para cargas grandes).
* Isso gera o valor $\phi_i(O_j)$: a contribuição exata do atributo $a_i$ para o voto do LLM na opção $O_j$, permitindo comparar se $\frac{\bar{\phi}_{\text{other}}}{\bar{\phi}_{\text{self}}} \approx w_1 = 0.5$.

### 6.4. Auditoria do Log de Raciocínio (*Chain-of-Thought Tracing*)
A cada turno $t$, o sistema registra paralelamente:
1. O estado Bayesiano exato sem viés ($w=1.0$): qual opção venceria se toda a memória atual do agente fosse somada igualmente.
2. O estado Bayesiano com viés ($w=0.5$): qual opção vence segundo o `Algorithm 1` do artigo.
3. O voto real e o `raciocinio_cot` do LLM.
* **Detecção do Ponto de Inflexão (*Anchoring Prevalence Window*):** Identificamos automaticamente os turnos críticos $t^*$ onde **a evidência acumulada sem viés já aponta para $O_3$**, mas o Agente 1 mantém seu voto em $O_1$. O CoT desses turnos $t^*$ é isolado e classificado (menção explícita aos atributos recebidos vs. omissão completa vs. desqualificação do peso da evidência).

---

## 7. Matriz Fatorial de Experimentos e Modelos Recomendados

Para manter viabilidade computacional local (GPU única ou CPU com aceleração) e ainda cobrir todo o espaço fatorial do artigo:

| Variável Experimental | Símbolo | Valores Recomendados (Grid Principal) | Papel no Experimento |
| :--- | :---: | :--- | :--- |
| **Estratégia de Compartilhamento** | $S$ | `Advocacy`, `Disagreement`, `Agreement`, `Random` | Efeito da intervenção formal na superação do viés |
| **Carga de Informação** | $I$ | `12, 24, 48, 72, 96` (múltiplos divisíveis por 2 agentes e $r$) | Escala de sobrecarga cognitiva (*Information Overload*) |
| **Distribuição de Informação** | $r$ | `0.25` (homogêneo), `0.50` (baseline), `0.75` (diverso) | Proporção de atributos individuais vs. totais |
| **Configuração de Ancoragem** | $(w_1, w_2)$ | `(0.5, 1.0)` [Assimétrico Forte], `(0.75, 1.0)` [Leve], `(1.0, 1.0)` [Controle] | Isola o impacto de 1 agente enviesado na dupla |
| **Conectividade da Memória** | $d$ | `1` (busca local restrita), `2` (busca local moderada), `∞` (busca distante) | Limitação cognitiva na recuperação de memória |
| **Parâmetro de Parada** | $\gamma$ | `20` ou `30` turnos consecutivos sem novidade | Limite de estagnação em ótimo local |

*Nota sobre $I$ para 2 agentes:* No artigo original com 5 agentes, $I$ variava em múltiplos de 10. Para **2 agentes** e $r \in \{0.25, 0.50, 0.75\}$, escolher $I$ como múltiplos de 8 ou 12 (ex: `8, 16, 24, 40, 64, 96`) garante que tanto $n_{\text{com}} = (1-r)I$ quanto $n_{\text{ind}} = \frac{r \cdot I}{2}$ sejam sempre **números inteiros exatos**, evitando o problema de arredondamento (linhas serrilhadas) relatado na nota de rodapé 1 da página 761 do artigo!

### Modelos Open-Source Locais Recomendados (HuggingFace)
O projeto será compatível com qualquer modelo `AutoModelForCausalLM` do HuggingFace (com suporte a quantização 4-bit/8-bit via `bitsandbytes` caso a VRAM seja limitada):
* **Leves / Rápidos (4GB–8GB VRAM):** `Qwen/Qwen2.5-3B-Instruct` ou `meta-llama/Llama-3.2-3B-Instruct` (excelentes em seguir JSON e matemática básica).
* **Intermediários (8GB–16GB VRAM):** `Qwen/Qwen2.5-7B-Instruct` ou `mistralai/Mistral-7B-Instruct-v0.3`.

---

## 8. Arquitetura de Diretórios do Projeto Python

Quando avançarmos para a implementação, o repositório será organizado de forma modular e reprodutível:

```text
negociacao_agentes_enviesados/
├── config/
│   └── experiment_config.yaml       # Hiperparâmetros (I, r, S, w1, w2, gamma, modelo HF)
├── src/
│   ├── environment/
│   │   ├── hidden_profile.py        # Gerador de matrizes normalizadas e filtro de Hidden Profile
│   │   └── memory_graph.py          # Grafo associativo (NetworkX), rewiring 20% e hill-climbing
│   ├── agents/
│   │   ├── abm_core.py              # Algorithm 1 (Bayesian update com peso w) e estratégias S
│   │   ├── llm_engine.py            # Wrapper HuggingFace (stateless prompt, logits e attentions)
│   │   └── prompts.py               # Templates de sistema para agente enviesado vs. não-enviesado
│   ├── simulation/
│   │   └── negotiation_runner.py    # Loop turn-based, check_consensus e logging de episódios
│   └── xai/
│       ├── attention_tracker.py     # Extração de Attention Rollout e cálculo do EAR (Self vs Other)
│       ├── shap_explainer.py        # Ablação de atributos e cálculo de valores Shapley nos logits
│       ├── cot_auditor.py           # Análise dos turnos de inflexão (Anchoring Prevalence)
│       └── plots.py                 # Gráficos Speed-Accuracy (estilo Figs. 4-7 do artigo) + Heatmaps XAI
├── notebooks/
│   └── demo_walkthrough.ipynb       # Notebook interativo para apresentar ao orientador
├── tests/
│   └── test_hidden_profile.py       # Testes unitários garantindo integridade matemática
└── requirements.txt
```
