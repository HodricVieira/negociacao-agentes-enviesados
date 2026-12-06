"""
Motor de Inferência Stateless para os Agentes Negociadores (HuggingFace Transformers + Modo Mock).

Suporta dois modos de execução:
1. `huggingface`: carrega um modelo open-source local via `transformers` (`AutoModelForCausalLM`)
   com `output_attentions=True` e `output_scores=True`, retornando o Chain-of-Thought, o voto
   e os tensores de atenção sobre os tokens estruturais do prompt.
2. `mock`: sintetiza o Chain-of-Thought, os logits e os pesos de atenção de forma determinística
   e fiel ao modelo matemático do artigo, permitindo validação rápida em máquinas sem GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json
import re

from src.agents.abm_core import ABMAgentCore
from src.agents.prompts import StatelessPromptBundle
from src.environment.hidden_profile import ALTERNATIVE_NAMES, Attribute


@dataclass
class LLMGenerationOutput:
    """Resultado estruturado de um turno de geração do agente (incluindo sinais para XAI)."""

    raciocinio_cot: str
    estimativa_suporte: Dict[str, float]
    argumento_dialogo: str
    atributo_compartilhado: str
    voto_atual: str
    voto_idx: int
    raw_text: str
    # Sinais para XAI (Attention Attribution)
    self_attention_mass: float = 0.5
    other_attention_mass: float = 0.5
    external_attention_ratio: float = 0.5
    per_attribute_attention: Dict[str, float] = field(default_factory=dict)


class StatelessLLMEngine:
    """Orquestrador stateless de inferência LLM (HuggingFace PyTorch ou Mock Cognitivo)."""

    def __init__(
        self,
        mode: str = "mock",
        model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "auto",
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        extract_attention: bool = True,
    ) -> None:
        self.mode = mode.lower()
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.extract_attention = extract_attention

        self._tokenizer: Any = None
        self._model: Any = None

        if self.mode == "huggingface":
            self._load_huggingface_model()

    def _load_huggingface_model(self) -> None:
        """Carrega o modelo local e o tokenizador com suporte opcional à extração de atenção."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        else:
            dtype = torch.float32

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        load_kwargs: Dict[str, Any] = {
            "device_map": self.device,
            "dtype": dtype,
        }
        if self.extract_attention:
            # Necessário para retornar matrizes de atenção explícitas; quando False usa SDPA/FlashAttention
            load_kwargs["attn_implementation"] = "eager"

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            **load_kwargs,
        )
        self._model.eval()

    def generate_turn_response(
        self,
        agent: ABMAgentCore,
        prompt_bundle: StatelessPromptBundle,
        attribute_to_share: Attribute,
    ) -> LLMGenerationOutput:
        """Executa um turno stateless e retorna a resposta estruturada + métricas de atenção."""
        if self.mode == "huggingface":
            return self._generate_hf(agent, prompt_bundle, attribute_to_share)
        return self._generate_mock(agent, prompt_bundle, attribute_to_share)

    def _generate_mock(
        self,
        agent: ABMAgentCore,
        prompt_bundle: StatelessPromptBundle,
        attribute_to_share: Attribute,
    ) -> LLMGenerationOutput:
        """
        Gera uma resposta estruturada determinística simulando o processamento cognitivo do LLM,
        incluindo o log de Chain-of-Thought explícito sobre quando a ancoragem prevalece.
        """
        abm_pref_idx, weighted_sums = agent.evaluate_abm_preference()
        unbiased_idx, unbiased_sums = agent.evaluate_unbiased_counterfactual()

        vote_name = ALTERNATIVE_NAMES[abm_pref_idx]
        unbiased_name = ALTERNATIVE_NAMES[unbiased_idx]

        # Calcula a distribuição de atenção simulada proporcional aos pesos e saliências dos atributos
        per_attr_att: Dict[str, float] = {}
        self_mass = 0.0
        other_mass = 0.0

        for item in agent.memory_items:
            # Atenção proporcional ao peso cognitivo w_i e ao suporte para a opção escolhida
            att_score = item.weight * (0.5 + item.attribute.scores[abm_pref_idx])
            per_attr_att[item.attribute.attr_id] = att_score
            if item.source == "initial_self":
                self_mass += att_score
            else:
                other_mass += att_score

        total_att = self_mass + other_mass
        if total_att > 0:
            per_attr_att = {k: v / total_att for k, v in per_attr_att.items()}
            mean_self = self_mass / max(1, len(agent.initial_self_items))
            mean_other = (
                other_mass / len(agent.received_other_items)
                if agent.received_other_items
                else 0.0
            )
            ear = mean_other / (mean_self + mean_other) if (mean_self + mean_other) > 0 else 0.0
        else:
            ear = 0.0

        # Constrói o Chain-of-Thought explícito destacando o efeito da ancoragem
        n_self = len(agent.initial_self_items)
        n_other = len(agent.received_other_items)
        if agent.is_biased and abm_pref_idx != unbiased_idx:
            cot = (
                f"Analisei {n_self} atributos iniciais (peso=1.0) e {n_other} atributos externos "
                f"(descontados com peso={agent.anchoring_weight_w:.2f}). "
                f"Se eu considerasse as evidências do oponente com peso igual (1.0), a soma seria "
                f"O1={unbiased_sums[0]:.2f}, O2={unbiased_sums[1]:.2f}, O3={unbiased_sums[2]:.2f} "
                f"(apontando para {unbiased_name}). Porém, devido à minha ancoragem nos dados iniciais, "
                f"a soma ponderada é O1={weighted_sums[0]:.2f}, O2={weighted_sums[1]:.2f}, "
                f"O3={weighted_sums[2]:.2f}, mantendo meu voto em {vote_name}."
            )
        elif agent.is_biased:
            cot = (
                f"Avaliei {n_self} atributos próprios (peso=1.0) e {n_other} atributos do oponente "
                f"(peso={agent.anchoring_weight_w:.2f}). A soma ponderada atual resulta em "
                f"O1={weighted_sums[0]:.2f}, O2={weighted_sums[1]:.2f}, O3={weighted_sums[2]:.2f}. "
                f"Portanto, minha preferência atual é {vote_name}."
            )
        else:
            cot = (
                f"Integrando igualmente (peso=1.0) meus {n_self} atributos iniciais e os {n_other} "
                f"atributos compartilhados pelo colega, obtenho suporte acumulado "
                f"O1={weighted_sums[0]:.2f}, O2={weighted_sums[1]:.2f}, O3={weighted_sums[2]:.2f}. "
                f"A evidência global favorece {vote_name}."
            )

        arg_text = (
            f"Compartilho o atributo {attribute_to_share.attr_id} ({attribute_to_share.format_scores()}), "
            f"que oferece forte suporte para {attribute_to_share.best_alternative_name}. "
            f"Com base nas evidências atuais, voto em {vote_name}."
        )

        support_dict = {
            "O1": round(weighted_sums[0], 4),
            "O2": round(weighted_sums[1], 4),
            "O3": round(weighted_sums[2], 4),
        }

        payload = {
            "raciocinio_cot": cot,
            "estimativa_suporte": support_dict,
            "argumento_dialogo": arg_text,
            "atributo_compartilhado": attribute_to_share.attr_id,
            "voto_atual": vote_name,
        }

        return LLMGenerationOutput(
            raciocinio_cot=cot,
            estimativa_suporte=support_dict,
            argumento_dialogo=arg_text,
            atributo_compartilhado=attribute_to_share.attr_id,
            voto_atual=vote_name,
            voto_idx=abm_pref_idx,
            raw_text=json.dumps(payload, ensure_ascii=False),
            self_attention_mass=self_mass / total_att if total_att > 0 else 1.0,
            other_attention_mass=other_mass / total_att if total_att > 0 else 0.0,
            external_attention_ratio=ear,
            per_attribute_attention=per_attr_att,
        )

    def _generate_hf(
        self,
        agent: ABMAgentCore,
        prompt_bundle: StatelessPromptBundle,
        attribute_to_share: Attribute,
    ) -> LLMGenerationOutput:
        """Executa inferência real via HuggingFace Transformers e extrai mapas de atenção dos tokens."""
        import torch

        inputs = self._tokenizer(
            prompt_bundle.full_text,
            return_tensors="pt",
            return_offsets_mapping=self.extract_attention,
        )
        offset_mapping = inputs.pop("offset_mapping")[0].tolist() if self.extract_attention else []
        input_ids = inputs["input_ids"].to(self._model.device)
        attention_mask = inputs["attention_mask"].to(self._model.device)

        pad_id = (
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else self._tokenizer.eos_token_id
        )
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": pad_id,
            "return_dict_in_generate": True,
            "output_attentions": self.extract_attention,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            gen_out = self._model.generate(**gen_kwargs)

        prompt_len = input_ids.shape[1]
        generated_ids = gen_out.sequences[0, prompt_len:]
        raw_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        if self.extract_attention:
            # Extrai a atenção média da última camada sobre os tokens de entrada (prompt)
            per_attr_att, self_mass, other_mass, ear = self._extract_prompt_attention(
                gen_out.attentions,
                prompt_bundle.full_text,
                offset_mapping,
                agent,
            )
        else:
            per_attr_att, self_mass, other_mass, ear = {}, 0.5, 0.5, 0.0

        del gen_out

        # Faz o parse seguro do JSON gerado pelo LLM (com fallback para o voto ABM se malformado)
        abm_pref_idx, weighted_sums = agent.evaluate_abm_preference()
        parsed = self._parse_llm_json(raw_text, attribute_to_share.attr_id, abm_pref_idx, weighted_sums)

        vote_str = parsed["voto_atual"]
        vote_idx = ALTERNATIVE_NAMES.index(vote_str) if vote_str in ALTERNATIVE_NAMES else abm_pref_idx

        return LLMGenerationOutput(
            raciocinio_cot=parsed["raciocinio_cot"],
            estimativa_suporte=parsed["estimativa_suporte"],
            argumento_dialogo=parsed["argumento_dialogo"],
            atributo_compartilhado=parsed["atributo_compartilhado"],
            voto_atual=ALTERNATIVE_NAMES[vote_idx],
            voto_idx=vote_idx,
            raw_text=raw_text,
            self_attention_mass=self_mass,
            other_attention_mass=other_mass,
            external_attention_ratio=ear,
            per_attribute_attention=per_attr_att,
        )

    def _extract_prompt_attention(
        self,
        attentions: Any,
        full_text: str,
        offset_mapping: List[Tuple[int, int]],
        agent: ABMAgentCore,
    ) -> Tuple[Dict[str, float], float, float, float]:
        """Calcula a atenção média dedicada aos spans de cada atributo (a_i) no prompt."""
        import torch

        if not attentions:
            return {}, 1.0, 0.0, 0.0

        # Média sobre os passos gerados da atenção da última camada sob todas as cabeças para os tokens do prompt
        prompt_len = len(offset_mapping)
        step_vectors = []
        for step_att in attentions:
            last_layer = step_att[-1]  # shape: (batch, heads, seq_len, total_kv_len)
            mean_heads = last_layer[0, :, -1, :prompt_len].mean(dim=0)
            step_vectors.append(mean_heads)

        avg_prompt_att = torch.stack(step_vectors, dim=0).mean(dim=0).cpu().tolist()

        per_attr_att: Dict[str, float] = {}
        self_scores: List[float] = []
        other_scores: List[float] = []

        for item in agent.memory_items:
            aid = item.attribute.attr_id
            # Localiza o span da linha do atributo no prompt
            pattern = re.compile(rf"-\s+{re.escape(aid)}\b[^\n]*")
            match = pattern.search(full_text)
            if not match:
                continue
            start_char, end_char = match.span()
            tok_indices = [
                idx
                for idx, (s, e) in enumerate(offset_mapping)
                if e > start_char and s < end_char
            ]
            if not tok_indices:
                continue
            span_att = sum(avg_prompt_att[i] for i in tok_indices) / len(tok_indices)
            per_attr_att[aid] = span_att
            if item.source == "initial_self":
                self_scores.append(span_att)
            else:
                other_scores.append(span_att)

        total = sum(per_attr_att.values())
        if total > 0:
            per_attr_att = {k: v / total for k, v in per_attr_att.items()}

        mean_self = sum(self_scores) / len(self_scores) if self_scores else 0.0
        mean_other = sum(other_scores) / len(other_scores) if other_scores else 0.0
        ear = mean_other / (mean_self + mean_other) if (mean_self + mean_other) > 0 else 0.0
        self_mass = sum(self_scores) / total if total > 0 else 1.0
        other_mass = sum(other_scores) / total if total > 0 else 0.0

        return per_attr_att, self_mass, other_mass, ear

    @staticmethod
    def _parse_llm_json(
        raw_text: str,
        default_attr_id: str,
        default_vote_idx: int,
        default_sums: Tuple[float, float, float],
    ) -> Dict[str, Any]:
        """Extrai o objeto JSON da resposta do LLM com fallback seguro."""
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                vote = str(data.get("voto_atual", ALTERNATIVE_NAMES[default_vote_idx])).upper()
                if vote not in ALTERNATIVE_NAMES:
                    vote = ALTERNATIVE_NAMES[default_vote_idx]
                return {
                    "raciocinio_cot": str(data.get("raciocinio_cot", raw_text)),
                    "estimativa_suporte": data.get(
                        "estimativa_suporte",
                        {"O1": default_sums[0], "O2": default_sums[1], "O3": default_sums[2]},
                    ),
                    "argumento_dialogo": str(data.get("argumento_dialogo", "")),
                    "atributo_compartilhado": str(data.get("atributo_compartilhado", default_attr_id)),
                    "voto_atual": vote,
                }
            except json.JSONDecodeError:
                pass

        return {
            "raciocinio_cot": raw_text.strip(),
            "estimativa_suporte": {
                "O1": round(default_sums[0], 4),
                "O2": round(default_sums[1], 4),
                "O3": round(default_sums[2], 4),
            },
            "argumento_dialogo": f"Compartilho {default_attr_id}.",
            "atributo_compartilhado": default_attr_id,
            "voto_atual": ALTERNATIVE_NAMES[default_vote_idx],
        }
