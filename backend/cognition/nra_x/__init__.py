"""
NRA-X v0 — minimal cognitive substrate.

Scope, deliberately: a single closed loop —

    observation -> representation -> state -> prediction ->
    new_observation -> prediction error -> state update

No chatbot, no dashboard, no planning, no memory beyond the current
window and predictor weights, no LLM calls. See ../README.md for what
this is and is not trying to demonstrate.
"""
from .baselines import OnlineARBaseline
from .core import NRAXCore
from .core_with_memory import NRAXCoreWithMemory
from .core_with_metacognition import NRAXCoreWithMetacognition
from .core_with_planning import NRAXCoreWithPlanning
from .core_with_world_model import NRAXCoreWithWorldModel
from .representation import ResonanceEncoder

__all__ = [
    "NRAXCore",
    "NRAXCoreWithMemory",
    "NRAXCoreWithMetacognition",
    "NRAXCoreWithPlanning",
    "NRAXCoreWithWorldModel",
    "OnlineARBaseline",
    "ResonanceEncoder",
]
