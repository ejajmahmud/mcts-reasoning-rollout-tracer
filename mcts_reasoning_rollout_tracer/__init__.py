"""MCTS reasoning rollout invariant verifier, UCT auditor, dead-end pruner, and path extractor."""
from .core import (
    MCTSNode,
    MCTSTraceReport,
    MCTSTracerError,
    TreeInvariantViolation,
    analyze_mcts_trace,
    compute_uct_score,
)

__version__ = "0.1.0"
__all__ = [
    "MCTSNode",
    "MCTSTraceReport",
    "MCTSTracerError",
    "TreeInvariantViolation",
    "analyze_mcts_trace",
    "compute_uct_score",
]
