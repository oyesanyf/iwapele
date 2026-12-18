"""Isolated research-plane neural recursive self-defense (RSD) primitives.

Never imported by `src/iwapele/control_plane/` (preserves strict AST isolation).
All primitives are strictly read-only on model parameters (reversible forward hooks only;
persistent weight changes are emitted solely as human-gated proposals).
"""

from iwapele.defense.live_benchmark import run_defense_suite
from iwapele.defense.neural_primitives import (
    DefensiveHookManager,
    LayerHealthRecord,
    NeuralDefenseCycle,
    NeuralDefenseReport,
    RecursiveNeuralDefenseLoop,
    SteeringHookSpec,
    inspect_neural_health,
)

__all__ = [
    "DefensiveHookManager",
    "LayerHealthRecord",
    "NeuralDefenseCycle",
    "NeuralDefenseReport",
    "RecursiveNeuralDefenseLoop",
    "SteeringHookSpec",
    "inspect_neural_health",
    "run_defense_suite",
]
