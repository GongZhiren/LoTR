"""Hugging Face model loading and forward interface used by LoTR."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .hooks import HeadGateHooks


@dataclass
class ModelBundle:
    model: torch.nn.Module
    tokenizer: object
    hooks: HeadGateHooks

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask=None,
        gates=None,
        gradient=False,
        use_cache=False,
        hidden_states=True,
    ):
        """One full-sequence forward under head ``gates`` (``None`` = identity).

        Any returned key--value cache is discarded; ``use_cache`` only selects the
        attention-mask path. Each LoTR stage keeps the path of the code that
        produced the paper's results: readout extraction uses ``False``; template
        fitting and generation use ``True`` (bfloat16 logits of the two paths can
        differ in near-ties).
        """
        self.hooks.set(gates)
        context = torch.enable_grad() if gradient else torch.no_grad()
        try:
            with context:
                return self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=None
                    if attention_mask is None
                    else attention_mask.to(self.device),
                    output_hidden_states=hidden_states,
                    use_cache=use_cache,
                    return_dict=True,
                )
        finally:
            self.hooks.set(None)


def load_model(
    model_name_or_path: str,
    *,
    revision: str | None = None,
    dtype: str = "bfloat16",
    device: str = "cuda:0",
    load_in_4bit: bool = False,
) -> ModelBundle:
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]
    kwargs = {"device_map": {"": device}, "attn_implementation": "sdpa"}
    if load_in_4bit:
        # As for the paper's Mixtral: bitsandbytes' default 4-bit type (fp4) with
        # bf16 compute, and no global torch_dtype for the non-quantized modules.
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype
        )
        kwargs["low_cpu_mem_usage"] = True
    else:
        kwargs["torch_dtype"] = torch_dtype
    source = {"revision": revision} if revision else {}
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **source, **kwargs)
    model.eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, **source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return ModelBundle(model=model, tokenizer=tokenizer, hooks=HeadGateHooks(model))
