"""Head-to-head multi-agent tournament and out-of-sample benchmark runner."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

from src.agents import (
    AdversarialMM,
    AggressiveASMM,
    LatencyArbMM,
    MarketMakerAgent,
    NaiveSymmetricMM,
    PennyJumperMM,
    PredatoryBaiterMM,
    VanillaASMM,
)
from src.engine.flow import AdversarialFlowEngine
from src.engine.lob import LimitOrderBook
from src.engine.types import MarketRegime, OrderType, RiskLimits, Side, SimulationConfig
from src.tournament.metrics import AgentMetrics, compute_agent_metrics

AgentFactory = Callable[[RiskLimits], MarketMakerAgent]


@dataclass(frozen=True, slots=True)
class InvariantAudit:
    """Runtime invariant verification summary over the entire episode."""

    all_passed: bool
    max_inventory_breaches: int
    crossed_book_events: int
    max_cash_conservation_error: float
    max_inventory_conservation_error: int
    self_trade_events: int


@dataclass(slots=True)
class TournamentResult:
    """Complete result from a multi-agent head-to-head simulation run."""

    regime: str
    seed: int
    n_steps: int
    elapsed_ms: float
    leaderboard: List[AgentMetrics]
    invariants: InvariantAudit
    timestamps: List[int]
    mid_prices: List[float]
    fundamental_prices: List[float]
    vpin_series: List[float]
    equity_curves: Dict[str, List[float]]
    inventory_curves: Dict[str, List[int]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime,
            "seed": self.seed,
            "n_steps": self.n_steps,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "leaderboard": [m.to_dict() for m in self.leaderboard],
            "invariants": asdict(self.invariants),
            "timestamps": self.timestamps,
            "mid_prices": self.mid_prices,
            "fundamental_prices": self.fundamental_prices,
            "vpin_series": self.vpin_series,
            "equity_curves": self.equity_curves,
            "inventory_curves": self.inventory_curves,
        }


def default_agent_factories() -> List[AgentFactory]:
    """Standard tournament lineup: our AdversarialMM vs 3 distinct baselines."""
    return [
        lambda limits: AdversarialMM(agent_id="AdversarialMM", limits=limits),
        lambda limits: VanillaASMM(agent_id="VanillaASMM", limits=limits),
        lambda limits: PennyJumperMM(agent_id="PennyJumperMM", limits=limits),
        lambda limits: NaiveSymmetricMM(agent_id="NaiveSymmetricMM", limits=limits),
    ]


def final_round_factories() -> List[AgentFactory]:
    """6-agent Live Final Round lineup including aggressive and predatory rivals."""
    return [
        lambda limits: AdversarialMM(agent_id="AdversarialMM", limits=limits),
        lambda limits: AggressiveASMM(agent_id="AggressiveASMM", limits=limits),
        lambda limits: PredatoryBaiterMM(agent_id="PredatoryBaiterMM", limits=limits),
        lambda limits: VanillaASMM(agent_id="VanillaASMM", limits=limits),
        lambda limits: PennyJumperMM(agent_id="PennyJumperMM", limits=limits),
        lambda limits: NaiveSymmetricMM(agent_id="NaiveSymmetricMM", limits=limits),
    ]


def self_play_factories() -> List[AgentFactory]:
    """6-agent self-play stress lineup: AdversarialMM vs clones, LatencyArb, and Predators."""
    return [
        lambda limits: AdversarialMM(agent_id="AdversarialMM", limits=limits),
        lambda limits: AdversarialMM(
            agent_id="AdversarialMM_Tight", limits=limits, base_gamma=0.022, tox_widen_coef=1.6
        ),
        lambda limits: AdversarialMM(
            agent_id="AdversarialMM_Wide", limits=limits, base_gamma=0.050, tox_widen_coef=2.6
        ),
        lambda limits: LatencyArbMM(agent_id="LatencyArbMM", limits=limits),
        lambda limits: PredatoryBaiterMM(agent_id="PredatoryBaiterMM", limits=limits),
        lambda limits: AggressiveASMM(agent_id="AggressiveASMM", limits=limits),
    ]


def run_tournament(
    config: Optional[SimulationConfig] = None,
    factories: Optional[Sequence[AgentFactory]] = None,
    downsample_points: int = 250,
) -> TournamentResult:
    """Execute a deterministic head-to-head market-making tournament."""
    cfg = config or SimulationConfig()
    agent_factories = list(factories) if factories is not None else default_agent_factories()

    t_start = time.perf_counter()
    lob = LimitOrderBook(
        tick_size=cfg.tick_size,
        maker_fee_bps=cfg.maker_fee_bps,
        taker_fee_bps=cfg.taker_fee_bps,
        reference_price=cfg.initial_price,
    )
    flow = AdversarialFlowEngine(cfg)
    flow.seed_initial_book(lob)

    agents: List[MarketMakerAgent] = [factory(cfg.risk_limits) for factory in agent_factories]
    for ag in agents:
        lob.register_account(ag.agent_id, initial_cash=cfg.initial_cash, stp_enabled=True)

    order_rng = np.random.default_rng(cfg.seed + 10_007)

    mid_prices: List[float] = []
    fundamental_prices: List[float] = []
    vpin_series: List[float] = []
    equity_curves: Dict[str, List[float]] = {ag.agent_id: [] for ag in agents}
    inventory_curves: Dict[str, List[int]] = {ag.agent_id: [] for ag in agents}
    latencies_ns: Dict[str, List[int]] = {ag.agent_id: [] for ag in agents}

    inv_breaches = 0
    crossed_events = 0
    max_cash_err = 0.0
    max_inv_err = 0

    for step in range(cfg.n_steps):
        # Randomize agent quote refresh order per step to eliminate positional latency bias
        order_idx = order_rng.permutation(len(agents))
        snapshot = lob.snapshot(depth=5, remaining_steps=cfg.n_steps - step)

        for idx in order_idx:
            ag = agents[int(idx)]
            acc = lob.accounts[ag.agent_id]

            t0_ns = time.perf_counter_ns()
            raw_quote = ag.compute_quote(snapshot, acc)
            # Cancel agent's stale quotes before checking BBO for post-only clamping
            lob.cancel_all(ag.agent_id)
            safe_quote = ag.risk_guard.sanitize(
                raw_quote,
                acc,
                mark_price=snapshot.mid_price,
                book_best_bid_ticks=lob.best_bid_ticks(),
                book_best_ask_ticks=lob.best_ask_ticks(),
                tick_size=cfg.tick_size,
            )
            t1_ns = time.perf_counter_ns()
            latencies_ns[ag.agent_id].append(t1_ns - t0_ns)

            if safe_quote.bid_ticks is not None and safe_quote.bid_qty > 0:
                lob.submit_order(
                    ag.agent_id,
                    Side.BUY,
                    safe_quote.bid_qty,
                    OrderType.LIMIT,
                    price_ticks=safe_quote.bid_ticks,
                    post_only=cfg.risk_limits.post_only,
                )
            if safe_quote.ask_ticks is not None and safe_quote.ask_qty > 0:
                lob.submit_order(
                    ag.agent_id,
                    Side.SELL,
                    safe_quote.ask_qty,
                    OrderType.LIMIT,
                    price_ticks=safe_quote.ask_ticks,
                    post_only=cfg.risk_limits.post_only,
                )

        # Execute external market and adversarial order flow against resting MM quotes
        telemetry = flow.execute_market_flow(lob, step=step)

        # Rotate step telemetry and advance simulation clock
        lob.advance_step()
        mark_mid = lob.mid_price()
        mid_prices.append(mark_mid)
        fundamental_prices.append(telemetry.fundamental_price)

        # Record VPIN from AdversarialMM if present (for visualization)
        vpin_val = 0.0
        for ag in agents:
            if isinstance(ag, AdversarialMM) and ag.last_signal is not None:
                vpin_val = ag.last_signal.vpin
                break
        vpin_series.append(round(vpin_val, 4))

        # Verify invariants and record curves
        bb = lob.best_bid_ticks()
        ba = lob.best_ask_ticks()
        if bb is not None and ba is not None and bb >= ba:
            crossed_events += 1

        max_cash_err = max(max_cash_err, abs(lob.cash_conservation_error()))
        max_inv_err = max(max_inv_err, abs(lob.total_inventory_imbalance()))

        for ag in agents:
            acc = lob.accounts[ag.agent_id]
            if abs(acc.inventory) > cfg.risk_limits.max_inventory:
                inv_breaches += 1
            equity_curves[ag.agent_id].append(acc.mark_to_market(mark_mid))
            inventory_curves[ag.agent_id].append(acc.inventory)

    # Check zero self-trades among registered MM agents
    mm_ids = {ag.agent_id for ag in agents}
    self_trades = sum(
        1 for tr in lob.trades if tr.aggressor_id == tr.maker_id and tr.aggressor_id in mm_ids
    )

    leaderboard: List[AgentMetrics] = []
    for ag in agents:
        metrics = compute_agent_metrics(
            agent_id=ag.agent_id,
            account=lob.accounts[ag.agent_id],
            equity_curve=equity_curves[ag.agent_id],
            inventory_curve=inventory_curves[ag.agent_id],
            mid_prices=mid_prices,
            trades=lob.trades,
            latencies_ns=latencies_ns[ag.agent_id],
        )
        leaderboard.append(metrics)

    # Rank primarily by Net PnL (descending), tie-break by Sharpe
    leaderboard.sort(key=lambda m: (m.net_pnl, m.sharpe_ratio), reverse=True)

    elapsed_ms = (time.perf_counter() - t_start) * 1_000.0
    invariants = InvariantAudit(
        all_passed=(
            inv_breaches == 0
            and crossed_events == 0
            and max_cash_err < 1e-5
            and max_inv_err == 0
            and self_trades == 0
        ),
        max_inventory_breaches=inv_breaches,
        crossed_book_events=crossed_events,
        max_cash_conservation_error=round(max_cash_err, 9),
        max_inventory_conservation_error=max_inv_err,
        self_trade_events=self_trades,
    )

    # Downsample curves cleanly for API/JSON payloads while keeping exact start/end
    stride = max(1, cfg.n_steps // max(10, downsample_points))
    sample_idx = list(range(0, cfg.n_steps, stride))
    if sample_idx and sample_idx[-1] != cfg.n_steps - 1:
        sample_idx.append(cfg.n_steps - 1)

    return TournamentResult(
        regime=cfg.regime.value,
        seed=cfg.seed,
        n_steps=cfg.n_steps,
        elapsed_ms=elapsed_ms,
        leaderboard=leaderboard,
        invariants=invariants,
        timestamps=sample_idx,
        mid_prices=[round(mid_prices[i], 4) for i in sample_idx],
        fundamental_prices=[round(fundamental_prices[i], 4) for i in sample_idx],
        vpin_series=[vpin_series[i] for i in sample_idx],
        equity_curves={
            k: [round(v[i] - cfg.initial_cash, 2) for i in sample_idx]
            for k, v in equity_curves.items()
        },
        inventory_curves={k: [inventory_curves[k][i] for i in sample_idx] for k in inventory_curves},
    )


def run_multi_regime_benchmark(
    seeds: Sequence[int] = (42, 101, 2026),
    n_steps: int = 1500,
) -> Dict[str, Any]:
    """Run out-of-sample head-to-head tournaments across all market regimes and seeds."""
    regimes = [
        MarketRegime.BALANCED,
        MarketRegime.HIGH_VOLATILITY,
        MarketRegime.TOXIC_SNIPER,
        MarketRegime.FLASH_CRASH,
        MarketRegime.QUOTE_STUFFING,
        MarketRegime.MIXED_ADVERSARIAL,
    ]
    runs: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, float]] = {}

    for regime in regimes:
        regime_pnls: Dict[str, List[float]] = {}
        regime_sharpes: Dict[str, List[float]] = {}
        regime_dds: Dict[str, List[float]] = {}
        regime_mk5: Dict[str, List[float]] = {}
        regime_lat99: Dict[str, List[float]] = {}
        all_invs_ok = True

        for seed in seeds:
            res = run_tournament(SimulationConfig(n_steps=n_steps, seed=int(seed), regime=regime))
            all_invs_ok = all_invs_ok and res.invariants.all_passed
            for m in res.leaderboard:
                regime_pnls.setdefault(m.agent_id, []).append(m.net_pnl)
                regime_sharpes.setdefault(m.agent_id, []).append(m.sharpe_ratio)
                regime_dds.setdefault(m.agent_id, []).append(m.max_drawdown)
                regime_mk5.setdefault(m.agent_id, []).append(m.markout_5_bps)
                regime_lat99.setdefault(m.agent_id, []).append(m.latency_p99_us)

                agg = aggregate.setdefault(
                    m.agent_id,
                    {"total_pnl": 0.0, "wins": 0.0, "sharpe_sum": 0.0, "dd_max": 0.0, "runs": 0.0},
                )
                agg["total_pnl"] += m.net_pnl
                agg["sharpe_sum"] += m.sharpe_ratio
                agg["dd_max"] = max(agg["dd_max"], m.max_drawdown)
                agg["runs"] += 1.0
            if res.leaderboard:
                aggregate[res.leaderboard[0].agent_id]["wins"] += 1.0

        summary_rows = []
        for aid in regime_pnls:
            summary_rows.append(
                {
                    "agent_id": aid,
                    "mean_pnl": round(float(np.mean(regime_pnls[aid])), 2),
                    "mean_sharpe": round(float(np.mean(regime_sharpes[aid])), 3),
                    "mean_max_dd": round(float(np.mean(regime_dds[aid])), 2),
                    "mean_markout_5_bps": round(float(np.mean(regime_mk5[aid])), 3),
                    "mean_p99_us": round(float(np.mean(regime_lat99[aid])), 2),
                }
            )
        summary_rows.sort(key=lambda r: r["mean_pnl"], reverse=True)
        runs.append(
            {
                "regime": regime.value,
                "invariants_passed": all_invs_ok,
                "rankings": summary_rows,
            }
        )

    overall = []
    for aid, stats in aggregate.items():
        n = max(1.0, stats["runs"])
        overall.append(
            {
                "agent_id": aid,
                "cumulative_pnl": round(stats["total_pnl"], 2),
                "mean_pnl_per_run": round(stats["total_pnl"] / n, 2),
                "mean_sharpe": round(stats["sharpe_sum"] / n, 3),
                "worst_drawdown": round(stats["dd_max"], 2),
                "tournament_wins": int(stats["wins"]),
                "total_runs": int(n),
            }
        )
    overall.sort(key=lambda r: r["cumulative_pnl"], reverse=True)

    return {
        "seeds": list(seeds),
        "n_steps_per_run": n_steps,
        "overall_standings": overall,
        "by_regime": runs,
    }
