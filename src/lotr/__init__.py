"""LoTR: Logic-of-Thought Routing for plug-and-play reasoning of LLMs."""

from .artifact import LoTRArtifact, load_artifact, save_artifact
from .routing import compose_gates

__version__ = "1.0.0"
__all__ = ["LoTRArtifact", "compose_gates", "load_artifact", "save_artifact"]
