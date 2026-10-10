"""Tiny CPU stand-ins for a tokenizer, a backbone and a compiled artifact."""

from __future__ import annotations

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from lotr.artifact import LoTRArtifact
from lotr.generation import Generation
from lotr.hooks import HeadGateHooks
from lotr.model import ModelBundle

VOCAB = [chr(code) for code in range(32, 127)] + ["\n", "<eos>"]
EOS = len(VOCAB) - 1


class CharTokenizer:
    """One token per printable character; a minimal chat template."""

    eos_token_id = EOS

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [VOCAB.index(char) for char in text]

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and i == EOS))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt) -> str:
        assert not tokenize and add_generation_prompt
        return "U:" + messages[0]["content"] + "\nA:"


def tiny_bundle(seed: int = 0, layers: int = 4, heads: int = 2) -> ModelBundle:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(VOCAB),
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(config).eval()
    return ModelBundle(
        model=model, tokenizer=CharTokenizer(), hooks=HeadGateHooks(model)
    )


def tiny_artifact(
    bundle: ModelBundle, templates: torch.Tensor | None = None
) -> LoTRArtifact:
    config = bundle.model.config
    layers, heads, hidden, k = (
        config.num_hidden_layers,
        config.num_attention_heads,
        8,
        3,
    )
    generator = torch.Generator().manual_seed(1)
    if templates is None:
        templates = torch.rand(k, layers, heads, generator=generator)
        templates[:, :3] = 1.0
    probes = {}
    for layer in range(3, layers):
        probes[f"layers.{layer}.weight"] = torch.randn(k, hidden, generator=generator)
        probes[f"layers.{layer}.bias"] = torch.randn(k, generator=generator)
    return LoTRArtifact(
        metadata={
            "num_states": k,
            "num_layers": layers,
            "num_heads": heads,
            "hidden_size": hidden,
            "cluster_dim": 3,
            "foundation_layers": 3,
        },
        probe_state=probes,
        templates=templates,
        centroids=np.zeros((k, 3), dtype=np.float32),
    )


class ScriptedGenerator:
    """Returns pre-scripted completions in call order and records every prompt."""

    def __init__(self, tokenizer: CharTokenizer, completions: list[str], logprobs=None):
        self.tokenizer = tokenizer
        self.completions = list(completions)
        self.logprobs = list(logprobs or [])
        self.calls: list[tuple[list[int], int, float]] = []

    def generate(
        self, prompt_ids, *, max_new_tokens: int, temperature: float
    ) -> Generation:
        self.calls.append((list(prompt_ids), max_new_tokens, temperature))
        ids = self.tokenizer.encode(self.completions.pop(0))[:max_new_tokens]
        mean = self.logprobs.pop(0) if self.logprobs else -1.0
        return Generation(
            prompt_ids=list(prompt_ids),
            completion_ids=ids,
            token_logprobs=[mean] * len(ids),
            stopped_by_eos=False,
        )

    def prompt_text(self, index: int) -> str:
        return self.tokenizer.decode(self.calls[index][0])
