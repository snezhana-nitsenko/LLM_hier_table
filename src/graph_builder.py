from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.profiler import format_profile_for_llm
from src.prompts import GRAPH_BUILDER_SYSTEM_PROMPT


class RelationEdge(BaseModel):
    source_table: str
    source_col: str
    target_table: str
    target_col: str
    relation: Literal["join_key", "parent_of", "equivalent"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class RelationGraph(BaseModel):
    edges: list[RelationEdge] = Field(default_factory=list)


class LocalLLMClient:
    """Обёртка для запуска локальной LLM (например, Qwen2.5-7B-Instruct) на GPU Kaggle."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        model_kwargs: dict[str, Any] = {"device_map": "auto"}
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.tokenizer(
            [text], return_tensors="pt", truncation=True, max_length=8192
        ).to(self.model.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        try:
            with torch.no_grad():
                output_ids = self.model.generate(**inputs, **gen_kwargs)
            generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
            return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        finally:
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def extract_json_from_text(raw_text: str) -> dict[str, Any]:
    """Достаёт JSON-объект из ответа LLM, даже если модель обернула его в ```json ... ```."""
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    json_str = match.group(1) if match else raw_text

    start = json_str.find("{")
    end = json_str.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Не удалось найти JSON в ответе модели:\n{raw_text[:500]}")

    return json.loads(json_str[start : end + 1])


def build_relation_graph(
    profile: dict[str, Any],
    llm_client: LocalLLMClient,
    system_prompt: str = GRAPH_BUILDER_SYSTEM_PROMPT,
    max_new_tokens: int = 2048,
) -> RelationGraph:
    """
    Этап 2: подаёт профиль БД в локальную LLM и возвращает валидированный граф связей.
    """
    profile_text = format_profile_for_llm(profile)
    user_prompt = f"Построй граф существенных связей для следующей базы данных:\n\n{profile_text}"

    raw_response = llm_client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    parsed = extract_json_from_text(raw_response)
    return RelationGraph.model_validate(parsed)