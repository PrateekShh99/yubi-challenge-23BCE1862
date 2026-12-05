"""Performance, risk, markout, and latency metrics for market-making evaluation."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Sequence
import numpy as np

from src.engine.types import AgentAccount, Side, Trade


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Comprehensive quantitative performance report for one agent in a run."""

    agent_id: str
    net_pnl: float
    realized_pnl: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    final_inventory: int
    max_abs_inventory: int
    rms_inventory: float
    volume_traded: int
    maker_volume: int
    taker_volume: int
    num_fills: int
    fees_paid: float
    avg_spread_capture_bps: float
    markout_1_bps: float
    markout_5_bps: float
    markout_20_bps: float
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    kill_switched: bool
    two_sided_uptime_pct: float = 0.0
    adverse_selection_cost: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_agent_metrics(
    agent_id: str,
    account: AgentAccount,
    equity_curve: Sequence[float],
    inventory_curve: Sequence[int],
    mid_prices: Sequence[float],
    trades: Sequence[Trade],
    latencies_ns: Sequence[int],
    two_sided_steps: Optional[int] = None,
    total_steps: Optional[int] = None,
) -> AgentMetrics:
    """Compute PnL, risk-adjusted ratios, markouts, and microsecond latencies."""
    eq = np.asarray(equity_curve, dtype=np.float64)
    inv = np.asarray(inventory_curve, dtype=np.float64)

    net_pnl = float(eq[-1] - account.initial_cash) if len(eq) > 0 else 0.0

    # Step-to-step PnL increments
    if len(eq) > 1:
        rets = np.diff(eq)
        mean_r = float(np.mean(rets))
        std_r = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        n_steps = len(rets)
        sharpe = (mean_r / std_r) * float(np.sqrt(n_steps)) if std_r > 1e-12 else 0.0

        downside = rets[rets < 0.0]
        down_std = float(np.sqrt(np.mean(downside * downside))) if len(downside) > 0 else 0.0
        sortino = (mean_r / down_std) * float(np.sqrt(n_steps)) if down_std > 1e-12 else sharpe
    else:
        sharpe = 0.0
        sortino = 0.0

    # Peak-to-trough drawdown across equity curve
    if len(eq) > 0:
        peaks = np.maximum.accumulate(eq)
        drawdowns = peaks - eq
        max_dd = float(np.max(drawdowns))
    else:
        max_dd = 0.0

    calmar = net_pnl / max(1.0, max_dd)

    max_abs_inv = int(np.max(np.abs(inv))) if len(inv) > 0 else 0
    rms_inv = float(np.sqrt(np.mean(inv * inv))) if len(inv) > 0 else 0.0

    # Maker fill spread capture & markout curves at t+1, t+5, t+20
    spread_cap_num = 0.0
    mk1_num = 0.0
    mk5_num = 0.0
    mk20_num = 0.0
    as_cost_dollars = 0.0
    mk1_den = 0.0
    mk5_den = 0.0
    mk20_den = 0.0
    cap_den = 0.0

    n_mids = len(mid_prices)
    for tr in trades:
        if tr.maker_id != agent_id:
            continue
        # Maker side is opposite of aggressor side
        maker_sign = -tr.aggressor_side.sign
        t = tr.timestamp
        fill_px = tr.price
        qty = float(tr.qty)
        notional = fill_px * qty
        if notional <= 0:
            continue

        # Instantaneous edge vs mid at fill
        mid_t = mid_prices[t] if 0 <= t < n_mids else tr.mid_at_fill
        spread_cap_num += maker_sign * (mid_t - fill_px) * qty
        cap_den += notional

        if t + 1 < n_mids:
            mk1_num += maker_sign * (mid_prices[t + 1] - fill_px) * qty
            mk1_den += notional
        if t + 5 < n_mids:
            mk5_delta = maker_sign * (mid_prices[t + 5] - fill_px) * qty
            mk5_num += mk5_delta
            mk5_den += notional
            # Positive adverse selection cost when mid moves against maker fill after 5 steps
            as_cost_dollars -= mk5_delta
        if t + 20 < n_mids:
            mk20_num += maker_sign * (mid_prices[t + 20] - fill_px) * qty
            mk20_den += notional

    avg_spread_bps = 10_000.0 * spread_cap_num / cap_den if cap_den > 0 else 0.0
    mk1_bps = 10_000.0 * mk1_num / mk1_den if mk1_den > 0 else 0.0
    mk5_bps = 10_000.0 * mk5_num / mk5_den if mk5_den > 0 else 0.0
    mk20_bps = 10_000.0 * mk20_num / mk20_den if mk20_den > 0 else 0.0

    if len(latencies_ns) > 0:
        lat_us = np.asarray(latencies_ns, dtype=np.float64) / 1_000.0
        p50 = float(np.percentile(lat_us, 50))
        p95 = float(np.percentile(lat_us, 95))
        p99 = float(np.percentile(lat_us, 99))
    else:
        p50 = p95 = p99 = 0.0

    if total_steps is not None and total_steps > 0 and two_sided_steps is not None:
        uptime_pct = max(0.0, min(100.0, 100.0 * float(two_sided_steps) / float(total_steps)))
    else:
        uptime_pct = 0.0

    return AgentMetrics(
        agent_id=agent_id,
        net_pnl=round(net_pnl, 2),
        realized_pnl=round(account.realized_pnl, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        calmar_ratio=round(calmar, 3),
        max_drawdown=round(max_dd, 2),
        final_inventory=account.inventory,
        max_abs_inventory=max_abs_inv,
        rms_inventory=round(rms_inv, 2),
        volume_traded=account.volume_traded,
        maker_volume=account.maker_volume,
        taker_volume=account.taker_volume,
        num_fills=account.num_fills,
        fees_paid=round(account.fees_paid, 2),
        avg_spread_capture_bps=round(avg_spread_bps, 3),
        markout_1_bps=round(mk1_bps, 3),
        markout_5_bps=round(mk5_bps, 3),
        markout_20_bps=round(mk20_bps, 3),
        latency_p50_us=round(p50, 2),
        latency_p95_us=round(p95, 2),
        latency_p99_us=round(p99, 2),
        kill_switched=account.kill_switched,
        two_sided_uptime_pct=round(uptime_pct, 2),
        adverse_selection_cost=round(as_cost_dollars, 2),
    )
