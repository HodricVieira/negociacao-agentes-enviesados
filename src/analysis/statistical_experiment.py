"""
Coleta Experimental Controlada com Amostras Independentes (Controle vs. Tratamento).

Garante:
1. Separação estrita entre Grupo de Controle (w1=1.0, sem viés) e Grupo de Tratamento (w1<1.0, enviesado).
2. Independência amostral via sementes criptograficamente disjuntas (SHA-256) por grupo e rodada.
3. Registro granular de cada uma das N=100 rodadas por grupo (iterações e resultado final),
   permitindo testes formais de normalidade, homocedasticidade e testes de hipótese.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import yaml
import pandas as pd

from src.agents.llm_engine import StatelessLLMEngine
from src.environment.hidden_profile import generate_hidden_profile
from src.simulation.negotiation_runner import run_negotiation_episode


@dataclass(frozen=True)
class ScenarioSpec:
    """Especificação de um cenário comparativo Controle vs. Tratamento."""

    scenario_id: str
    name: str
    category: str
    description: str
    is_primary: bool
    strategy: str
    information_load: int
    diversity_ratio: float
    edges_per_node_d: Optional[int]
    noise_epsilon: float = 0.0
    stopping_threshold_gamma: int = 20
    max_turns: int = 100
    control_w1: float = 1.0
    treatment_w1: float = 0.5
    agent_2_weight_w: float = 1.0
    n_rounds_per_group: int = 100


@dataclass
class EpisodeRecord:
    """Registro bruto de uma única rodada de negociação para análise estatística."""

    scenario_id: str
    scenario_name: str
    category: str
    is_primary: bool
    group: str
    round_idx: int
    instance_seed: int
    episode_seed: int
    strategy: str
    information_load: int
    diversity_ratio: float
    agent_1_weight_w: float
    agent_2_weight_w: float
    edges_per_node_d: Optional[int]
    noise_epsilon: float
    stopping_threshold_gamma: int
    max_turns: int
    total_turns: int
    turns_to_optimal_consensus: Optional[int]
    reached_optimal_consensus: int
    final_outcome: str
    termination_reason: str
    consensus_choice: Optional[str]
    final_agent_1_vote: str
    final_agent_2_vote: str
    bias_pull_o1: int
    information_coverage: float
    anchoring_blocked_turns: int
    agent_1_final_ear: float
    agent_2_final_ear: float
    generation_attempts: int


def derive_independent_seed(
    master_seed: int,
    scenario_id: str,
    group: str,
    round_idx: int,
    role: str,
) -> int:
    """
    Deriva uma semente inteira determinística de 32 bits via SHA-256.
    Garante fluxos estritamente disjuntos entre Controle e Tratamento e reprodutibilidade cross-process.
    """
    payload = f"{master_seed}|{scenario_id}|{group}|{round_idx}|{role}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed_val = int.from_bytes(digest[:4], byteorder="big", signed=False)
    return seed_val if seed_val > 0 else 1


def load_statistical_config(config_path: str | Path = "config/experiment_config.yaml") -> Dict[str, Any]:
    """Lê a seção `statistical_study` do arquivo YAML de configuração, com fallback seguro."""
    defaults: Dict[str, Any] = {
        "master_seed": 2026,
        "n_rounds_per_group": 100,
        "alpha": 0.05,
        "bootstrap_resamples": 10000,
        "permutation_resamples": 10000,
        "output_dir": "results/statistical_study",
    }
    path = Path(config_path)
    if not path.exists():
        return defaults
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = data.get("statistical_study", {})
    if isinstance(section, dict):
        defaults.update(section)
    return defaults


def build_default_scenarios(n_rounds_per_group: int = 100) -> List[ScenarioSpec]:
    """
    Define os 2 cenários principais (Distant Search e Local Search) e a bateria multiparâmetro
    cobrindo variações de estratégia (S), carga (I), diversidade (r), ancoragem (w1) e ruído (epsilon).
    """
    return [
        ScenarioSpec(
            scenario_id="P1_primary_disagreement_distant",
            name="Principal A: Disagreement (Busca Distante d=None)",
            category="primary",
            description="Cenário principal sem restrição de vizinhança no grafo (d=None), isolando o efeito puro da ancoragem (w1=0.5 vs 1.0).",
            is_primary=True,
            strategy="Disagreement",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="P2_primary_disagreement_local",
            name="Principal B: Disagreement (Busca Local d=2)",
            category="primary",
            description="Cenário principal fiel à topologia associativa local do artigo original (d=2), sujeito a ciclos e censura por estagnação.",
            is_primary=True,
            strategy="Disagreement",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=2,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="S1_advocacy_distant",
            name="Estratégia Advocacy (d=None)",
            category="strategy",
            description="Estratégia Advocacy em busca distante (I=16, r=0.50).",
            is_primary=False,
            strategy="Advocacy",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="S2_agreement_distant",
            name="Estratégia Agreement (d=None)",
            category="strategy",
            description="Estratégia Agreement em busca distante (I=16, r=0.50).",
            is_primary=False,
            strategy="Agreement",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="S3_random_distant",
            name="Estratégia Random (d=None)",
            category="strategy",
            description="Estratégia Random em busca distante (I=16, r=0.50).",
            is_primary=False,
            strategy="Random",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="S4_random_local",
            name="Estratégia Random (d=2)",
            category="strategy",
            description="Estratégia Random em busca local d=2 (I=16, r=0.50).",
            is_primary=False,
            strategy="Random",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=2,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="S5_advocacy_local",
            name="Estratégia Advocacy (d=2)",
            category="strategy",
            description="Estratégia Advocacy em busca local d=2 (I=16, r=0.50).",
            is_primary=False,
            strategy="Advocacy",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=2,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="S6_agreement_local",
            name="Estratégia Agreement (d=2)",
            category="strategy",
            description="Estratégia Agreement em busca local d=2 (I=16, r=0.50).",
            is_primary=False,
            strategy="Agreement",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=2,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="I1_load12_distant",
            name="Carga Baixa I=12 (Disagreement, d=None)",
            category="load",
            description="Disagreement em busca distante com carga informacional I=12.",
            is_primary=False,
            strategy="Disagreement",
            information_load=12,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="I2_load24_distant",
            name="Carga Média I=24 (Disagreement, d=None)",
            category="load",
            description="Disagreement em busca distante com carga informacional I=24.",
            is_primary=False,
            strategy="Disagreement",
            information_load=24,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="I3_load48_distant",
            name="Carga Alta I=48 (Disagreement, d=None)",
            category="load",
            description="Disagreement em busca distante com sobrecarga informacional I=48.",
            is_primary=False,
            strategy="Disagreement",
            information_load=48,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="R1_div25_distant",
            name="Baixa Diversidade r=0.25 (I=24, d=None)",
            category="diversity",
            description="Disagreement com predominância de informação comum (r=0.25, I=24, d=None).",
            is_primary=False,
            strategy="Disagreement",
            information_load=24,
            diversity_ratio=0.25,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="R2_div75_distant",
            name="Alta Diversidade r=0.75 (I=24, d=None)",
            category="diversity",
            description="Disagreement com alta assimetria informacional (r=0.75, I=24, d=None).",
            is_primary=False,
            strategy="Disagreement",
            information_load=24,
            diversity_ratio=0.75,
            edges_per_node_d=None,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="W1_mild_anchoring_distant",
            name="Ancoragem Leve w1=0.75 (Disagreement, d=None)",
            category="anchoring_strength",
            description="Compara Controle (w1=1.0) contra Tratamento com ancoragem moderada (w1=0.75).",
            is_primary=False,
            strategy="Disagreement",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            treatment_w1=0.75,
            n_rounds_per_group=n_rounds_per_group,
        ),
        ScenarioSpec(
            scenario_id="N1_noise10_distant",
            name="Ruído Subjetivo eps=0.10 (Disagreement, d=None)",
            category="noise",
            description="Disagreement em busca distante sob ruído perceptivo epsilon=0.10.",
            is_primary=False,
            strategy="Disagreement",
            information_load=16,
            diversity_ratio=0.50,
            edges_per_node_d=None,
            noise_epsilon=0.10,
            n_rounds_per_group=n_rounds_per_group,
        ),
    ]


def select_scenarios(
    scenario_ids: Optional[Sequence[str]] = None,
    n_rounds_per_group: int = 100,
) -> List[ScenarioSpec]:
    """
    Seleciona um subconjunto dos cenários padrão por ID completo ou prefixo (ex.: 'P1', 'P2', 'I2').
    Retorna todos os cenários se `scenario_ids` for None, vazio ou contiver 'ALL'.
    """
    all_specs = build_default_scenarios(n_rounds_per_group=n_rounds_per_group)
    if not scenario_ids:
        return all_specs

    tokens = [str(tok).strip() for tok in scenario_ids if str(tok).strip()]
    if not tokens or any(tok.upper() == "ALL" for tok in tokens):
        return all_specs

    by_id = {spec.scenario_id: spec for spec in all_specs}
    by_prefix = {spec.scenario_id.split("_", 1)[0]: spec for spec in all_specs}

    selected: List[ScenarioSpec] = []
    seen_ids: set[str] = set()
    unknown: List[str] = []

    for tok in tokens:
        spec = by_id.get(tok) or by_prefix.get(tok)
        if spec is None:
            unknown.append(tok)
            continue
        if spec.scenario_id not in seen_ids:
            seen_ids.add(spec.scenario_id)
            selected.append(spec)

    if unknown:
        avail = ", ".join(spec.scenario_id for spec in all_specs)
        raise ValueError(f"Cenário(s) desconhecido(s): {unknown}. Disponíveis: {avail}")

    return selected


def _load_episode_checkpoint(
    checkpoint_path: Path,
    expected_meta: Dict[str, Any],
) -> Dict[Tuple[str, str, int], EpisodeRecord]:
    """Carrega registros já concluídos de um checkpoint JSONL compatível com `expected_meta`."""
    cache: Dict[Tuple[str, str, int], EpisodeRecord] = {}
    if not checkpoint_path.exists():
        return cache

    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
                if entry.get("meta") != expected_meta:
                    continue
                rec = EpisodeRecord(**entry["record"])
                cache[(rec.scenario_id, rec.group, rec.round_idx)] = rec
            except (json.JSONDecodeError, TypeError, KeyError):
                continue

    return cache


def _append_episode_checkpoint(
    checkpoint_path: Path,
    meta: Dict[str, Any],
    rec: EpisodeRecord,
) -> None:
    """Persiste imediatamente um episódio concluído no checkpoint JSONL (seguro para Google Drive)."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"meta": meta, "record": asdict(rec)}, ensure_ascii=False) + "\n"
    with checkpoint_path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _classify_final_outcome(
    reached_optimal: bool,
    consensus_choice: Optional[str],
    termination_reason: str,
) -> str:
    if reached_optimal:
        return "optimal_consensus"
    if consensus_choice == "O1":
        return "suboptimal_consensus_O1"
    if consensus_choice == "O2":
        return "suboptimal_consensus_O2"
    if termination_reason == "max_turns_reached":
        return "max_turns_reached"
    return "deadlock_stagnation"


def run_two_group_scenario(
    spec: ScenarioSpec,
    master_seed: int = 2026,
    llm_engine: Optional[StatelessLLMEngine] = None,
    prompt_mode: str = "explicit_weights",
    checkpoint_path: Optional[Path] = None,
    checkpoint_cache: Optional[Dict[Tuple[str, str, int], EpisodeRecord]] = None,
    checkpoint_meta: Optional[Dict[str, Any]] = None,
    verbose_progress: bool = False,
) -> List[EpisodeRecord]:
    """
    Executa um cenário completo com dois grupos independentes (Controle vs. Tratamento),
    cada um com `spec.n_rounds_per_group` rodadas.
    """
    engine = llm_engine or StatelessLLMEngine(mode="mock")
    records: List[EpisodeRecord] = []

    group_configs = [
        ("control", spec.control_w1),
        ("treatment", spec.treatment_w1),
    ]

    seeds_by_group: Dict[str, set[int]] = {"control": set(), "treatment": set()}

    for group_name, w1 in group_configs:
        for round_idx in range(1, spec.n_rounds_per_group + 1):
            inst_seed = derive_independent_seed(
                master_seed, spec.scenario_id, group_name, round_idx, "instance"
            )
            ep_seed = derive_independent_seed(
                master_seed, spec.scenario_id, group_name, round_idx, "episode"
            )
            seeds_by_group[group_name].add(inst_seed)
            seeds_by_group[group_name].add(ep_seed)

            cache_key = (spec.scenario_id, group_name, round_idx)
            cached_rec = checkpoint_cache.get(cache_key) if checkpoint_cache is not None else None
            if (
                cached_rec is not None
                and cached_rec.instance_seed == inst_seed
                and cached_rec.episode_seed == ep_seed
            ):
                records.append(cached_rec)
                continue

            t0 = time.perf_counter()
            instance = generate_hidden_profile(
                information_load=spec.information_load,
                diversity_ratio=spec.diversity_ratio,
                seed=inst_seed,
            )
            res = run_negotiation_episode(
                instance=instance,
                strategy=spec.strategy,
                agent_1_weight_w=w1,
                agent_2_weight_w=spec.agent_2_weight_w,
                edges_per_node_d=spec.edges_per_node_d,
                noise_epsilon=spec.noise_epsilon,
                stopping_threshold_gamma=spec.stopping_threshold_gamma,
                max_turns=spec.max_turns,
                llm_engine=engine,
                prompt_mode=prompt_mode,
                seed=ep_seed,
                compute_xai=False,
            )
            dt = time.perf_counter() - t0

            reached_opt = int(res.reached_optimal_consensus)
            final_outcome = _classify_final_outcome(
                res.reached_optimal_consensus,
                res.consensus_choice,
                res.TerminationReason,
            )
            bias_pull = int((not res.reached_optimal_consensus) and (res.consensus_choice == "O1"))

            rec = EpisodeRecord(
                scenario_id=spec.scenario_id,
                scenario_name=spec.name,
                category=spec.category,
                is_primary=spec.is_primary,
                group=group_name,
                round_idx=round_idx,
                instance_seed=inst_seed,
                episode_seed=ep_seed,
                strategy=spec.strategy,
                information_load=spec.information_load,
                diversity_ratio=spec.diversity_ratio,
                agent_1_weight_w=w1,
                agent_2_weight_w=spec.agent_2_weight_w,
                edges_per_node_d=spec.edges_per_node_d,
                noise_epsilon=spec.noise_epsilon,
                stopping_threshold_gamma=spec.stopping_threshold_gamma,
                max_turns=spec.max_turns,
                total_turns=res.total_turns,
                turns_to_optimal_consensus=res.total_turns if res.reached_optimal_consensus else None,
                reached_optimal_consensus=reached_opt,
                final_outcome=final_outcome,
                termination_reason=res.TerminationReason,
                consensus_choice=res.consensus_choice,
                final_agent_1_vote=res.final_agent_1_vote,
                final_agent_2_vote=res.final_agent_2_vote,
                bias_pull_o1=bias_pull,
                information_coverage=res.information_coverage,
                anchoring_blocked_turns=res.anchoring_blocked_turn_count,
                agent_1_final_ear=res.agent_1_final_ear,
                agent_2_final_ear=res.agent_2_final_ear,
                generation_attempts=instance.generation_attempts,
            )
            records.append(rec)

            if checkpoint_path is not None and checkpoint_meta is not None:
                _append_episode_checkpoint(checkpoint_path, checkpoint_meta, rec)
                if checkpoint_cache is not None:
                    checkpoint_cache[cache_key] = rec

            if verbose_progress:
                print(
                    f"  [{spec.scenario_id} | {group_name} {round_idx}/{spec.n_rounds_per_group}] "
                    f"turns={rec.total_turns}, outcome={rec.final_outcome} ({dt:.1f}s)",
                    flush=True,
                )

    # Garantia programática de independência amostral entre Controle e Tratamento
    if not seeds_by_group["control"].isdisjoint(seeds_by_group["treatment"]):
        raise RuntimeError(
            f"Violação de independência de sementes detectada no cenário {spec.scenario_id}."
        )

    return records


def run_multiparameter_study(
    specs: Optional[Sequence[ScenarioSpec]] = None,
    master_seed: int = 2026,
    llm_engine: Optional[StatelessLLMEngine] = None,
    prompt_mode: str = "explicit_weights",
    checkpoint_path: Optional[Path] = None,
    verbose_progress: Optional[bool] = None,
) -> pd.DataFrame:
    """Executa toda a bateria multiparâmetro e retorna um DataFrame consolidado por rodada."""
    scenario_list = list(specs) if specs is not None else build_default_scenarios()
    engine = llm_engine or StatelessLLMEngine(mode="mock")
    show_progress = (engine.mode == "huggingface") if verbose_progress is None else verbose_progress

    checkpoint_meta: Dict[str, Any] = {
        "llm_mode": engine.mode,
        "llm_model": engine.model_name_or_path if engine.mode == "huggingface" else "mock",
        "prompt_mode": prompt_mode,
        "master_seed": master_seed,
    }
    checkpoint_cache: Optional[Dict[Tuple[str, str, int], EpisodeRecord]] = None
    if checkpoint_path is not None:
        checkpoint_cache = _load_episode_checkpoint(checkpoint_path, checkpoint_meta)
        if checkpoint_cache:
            print(f"      -> Retomando {len(checkpoint_cache)} episódio(s) do checkpoint: {checkpoint_path}")

    all_records: List[Dict[str, Any]] = []
    seen_instance_seeds: set[int] = set()

    for spec in scenario_list:
        recs = run_two_group_scenario(
            spec,
            master_seed=master_seed,
            llm_engine=engine,
            prompt_mode=prompt_mode,
            checkpoint_path=checkpoint_path,
            checkpoint_cache=checkpoint_cache,
            checkpoint_meta=checkpoint_meta,
            verbose_progress=show_progress,
        )
        for rec in recs:
            if rec.instance_seed in seen_instance_seeds:
                raise RuntimeError(
                    f"Semente de instância duplicada ({rec.instance_seed}) no cenário {spec.scenario_id}."
                )
            seen_instance_seeds.add(rec.instance_seed)
            all_records.append(asdict(rec))

    return pd.DataFrame(all_records)
