"""The eight outer reasoning paradigms evaluated with and without LoTR."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Call, Paradigm, ParadigmResult, Sample, TokenGenerator
from .sampling import BestOfN, SelfConsistency
from .search import ConstrainedBeam, MiniMCTS
from .single_pass import ChainOfThought, Vanilla
from .staged import PlanAndSolve, SelfRefine

PARADIGMS: dict[str, type[Paradigm]] = {
    cls.name: cls
    for cls in (
        Vanilla,
        ChainOfThought,
        PlanAndSolve,
        SelfRefine,
        SelfConsistency,
        BestOfN,
        ConstrainedBeam,
        MiniMCTS,
    )
}


def build_paradigm(
    name: str, generator: TokenGenerator, tokenizer: Any, settings: Mapping[str, Any]
) -> Paradigm:
    """Instantiate paradigm ``name`` with its ``settings`` from paradigms.yaml."""
    if name not in PARADIGMS:
        raise KeyError(f"unknown paradigm {name!r}; choose from {sorted(PARADIGMS)}")
    return PARADIGMS[name](generator, tokenizer, **dict(settings))


__all__ = [
    "PARADIGMS",
    "BestOfN",
    "Call",
    "ChainOfThought",
    "ConstrainedBeam",
    "MiniMCTS",
    "Paradigm",
    "ParadigmResult",
    "PlanAndSolve",
    "Sample",
    "SelfConsistency",
    "SelfRefine",
    "TokenGenerator",
    "Vanilla",
    "build_paradigm",
]
