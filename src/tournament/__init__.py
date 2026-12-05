"""Tournament orchestration and quantitative evaluation utilities."""

from src.tournament.metrics import AgentMetrics, compute_agent_metrics
from src.tournament.runner import (
    InvariantAudit,
    TournamentResult,
    default_agent_factories,
    final_round_factories,
    grand_tournament_factories,
    run_multi_regime_benchmark,
    run_tournament,
    self_play_factories,
)

__all__ = [
    "AgentMetrics",
    "InvariantAudit",
    "TournamentResult",
    "compute_agent_metrics",
    "default_agent_factories",
    "final_round_factories",
    "grand_tournament_factories",
    "run_multi_regime_benchmark",
    "run_tournament",
    "self_play_factories",
]
