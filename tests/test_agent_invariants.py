"""Pre-trade risk guard, signal stability, and property-based agent invariant tests."""

from __future__ import annotations

import math
from hypothesis import given, settings
import hypothesis.strategies as st

from src.agents import AdversarialMM, MicrostructureSignalEngine, PreTradeRiskGuard
from src.engine.types import AgentAccount, BookSnapshot, PriceLevel, Quote, RiskLimits, Side, Trade


def _make_snapshot(
    timestamp: int = 1,
    bid_ticks: int = 9998,
    ask_ticks: int = 10002,
    bid_qty: int = 10,
    ask_qty: int = 10,
    trades: tuple[Trade, ...] = (),
    cancels: int = 4,
) -> BookSnapshot:
    tick = 0.01
    mid = 0.5 * (bid_ticks + ask_ticks) * tick
    micro = ((bid_ticks * tick) * ask_qty + (ask_ticks * tick) * bid_qty) / max(1, bid_qty + ask_qty)
    return BookSnapshot(
        timestamp=timestamp,
        tick_size=tick,
        best_bid_ticks=bid_ticks,
        best_ask_ticks=ask_ticks,
        best_bid_qty=bid_qty,
        best_ask_qty=ask_qty,
        mid_price=mid,
        microprice=micro,
        spread_ticks=ask_ticks - bid_ticks,
        bids=(PriceLevel(bid_ticks, bid_ticks * tick, bid_qty, 1),),
        asks=(PriceLevel(ask_ticks, ask_ticks * tick, ask_qty, 1),),
        recent_trades=trades,
        cancel_count_step=cancels,
        add_count_step=4,
    )


def test_risk_guard_enforces_hard_inventory_cap_and_no_cross() -> None:
    limits = RiskLimits(max_inventory=50, max_order_qty=15, min_spread_ticks=2, max_drawdown_limit=1000.0)
    guard = PreTradeRiskGuard(limits)

    # At max long inventory (+50), buying MUST be blocked (bid_qty == 0)
    acc_long = AgentAccount("mm", initial_cash=100_000.0, cash=95_000.0, inventory=50)
    q_raw = Quote(bid_ticks=10005, bid_qty=20, ask_ticks=10001, ask_qty=20)
    q_safe = guard.sanitize(q_raw, acc_long, mark_price=100.0)
    assert q_safe.bid_qty == 0 and q_safe.bid_ticks is None
    assert q_safe.ask_qty == 15
    assert acc_long.inventory + q_safe.bid_qty <= limits.max_inventory

    # Near max short inventory (-45), selling is capped at 5 so worst-case fill keeps |q| <= 50
    acc_short = AgentAccount("mm", initial_cash=100_000.0, cash=104_500.0, inventory=-45)
    q_raw2 = Quote(bid_ticks=10002, bid_qty=15, ask_ticks=10001, ask_qty=15)  # intentionally crossed!
    q_safe2 = guard.sanitize(q_raw2, acc_short, mark_price=100.0)
    assert q_safe2.ask_qty == 5
    assert q_safe2.bid_qty == 15
    assert q_safe2.bid_ticks is not None and q_safe2.ask_ticks is not None
    assert q_safe2.ask_ticks - q_safe2.bid_ticks >= limits.min_spread_ticks


def test_risk_guard_kill_switch_triggers_on_drawdown() -> None:
    limits = RiskLimits(max_drawdown_limit=500.0)
    guard = PreTradeRiskGuard(limits)
    acc = AgentAccount("mm", initial_cash=100_000.0, cash=99_400.0, inventory=0, peak_equity=100_000.0)
    q = guard.sanitize(Quote(10000, 5, 10002, 5), acc, mark_price=100.0)
    assert acc.kill_switched is True
    assert q.bid_qty == 0 and q.ask_qty == 0
    assert q.bid_ticks is None and q.ask_ticks is None

    # Non-flat kill-switched account must block risk-increasing buys and allow reduce-only sell
    acc_pos = AgentAccount("mm2", initial_cash=100_000.0, cash=97_400.0, inventory=20, peak_equity=100_000.0)
    q2 = guard.sanitize(
        Quote(10000, 5, 10002, 5),
        acc_pos,
        mark_price=100.0,
        book_best_bid_ticks=9999,
        book_best_ask_ticks=10001,
    )
    assert acc_pos.kill_switched is True
    assert q2.bid_qty == 0 and q2.bid_ticks is None
    assert q2.ask_qty > 0 and q2.ask_ticks is not None


def test_signal_engine_handles_extremes_and_quote_stuffing() -> None:
    sig_engine = MicrostructureSignalEngine()
    # Normal step
    s1 = sig_engine.update(_make_snapshot(timestamp=1, bid_ticks=9999, ask_ticks=10001, cancels=4))
    assert math.isfinite(s1.sigma_ticks) and 0.0 <= s1.vpin <= 1.0

    # Quote stuffing spike with extreme skewed L1 depth -> cancel_spike_ratio > 1.65 dampens microprice
    s2 = sig_engine.update(
        _make_snapshot(timestamp=2, bid_ticks=9999, ask_ticks=10001, bid_qty=500, ask_qty=1, cancels=50)
    )
    assert s2.cancel_spike_ratio > 2.0
    assert abs(s2.fair_ticks - s2.mid_ticks) < 0.3

    # Flash crash + heavy sell trades -> VPIN and sigma spike immediately
    sell_trades = tuple(
        Trade(i, 3, 9500, 95.0, 20, "sniper", "mm", Side.SELL, 0.1, -0.02, 95.5) for i in range(1, 5)
    )
    s3 = sig_engine.update(_make_snapshot(timestamp=3, bid_ticks=9495, ask_ticks=9505, trades=sell_trades))
    assert s3.vpin > 0.65
    assert s3.toxic_direction < -0.5
    assert s3.sigma_ticks > 10.0


@given(
    mid_ticks=st.integers(min_value=50, max_value=50_000),
    spread=st.integers(min_value=1, max_value=40),
    inventory=st.integers(min_value=-100, max_value=100),
    bid_qty=st.integers(min_value=1, max_value=200),
    ask_qty=st.integers(min_value=1, max_value=200),
)
@settings(max_examples=50)
def test_adversarial_mm_property_invariants(mid_ticks, spread, inventory, bid_qty, ask_qty) -> None:
    limits = RiskLimits(max_inventory=100, max_order_qty=15, min_spread_ticks=1)
    agent = AdversarialMM(limits=limits)
    acc = AgentAccount("AdversarialMM", initial_cash=100_000.0, cash=100_000.0, inventory=inventory)
    bb = max(1, mid_ticks - spread)
    ba = bb + max(1, 2 * spread)
    snap = _make_snapshot(bid_ticks=bb, ask_ticks=ba, bid_qty=bid_qty, ask_qty=ask_qty)

    q = agent.on_step(snap, acc)
    assert acc.inventory + q.bid_qty <= limits.max_inventory
    assert acc.inventory - q.ask_qty >= -limits.max_inventory
    assert 0 <= q.bid_qty <= limits.max_order_qty
    assert 0 <= q.ask_qty <= limits.max_order_qty
    if q.bid_ticks is not None and q.ask_ticks is not None:
        assert 1 <= q.bid_ticks < q.ask_ticks


def test_closed_loop_markout_calibration_and_queue_behavior() -> None:
    limits = RiskLimits(max_inventory=100, max_order_qty=15, min_spread_ticks=1)
    agent = AdversarialMM(agent_id="AdversarialMM", limits=limits)
    acc = AgentAccount("AdversarialMM", initial_cash=100_000.0, cash=100_000.0, inventory=0)

    # 1. Calm wide market -> queue stepping should tighten inside wide BBO (9997..10003)
    snap0 = _make_snapshot(timestamp=1, bid_ticks=9997, ask_ticks=10003, bid_qty=10, ask_qty=10, cancels=4)
    q_calm = agent.on_step(snap0, acc)
    assert q_calm.bid_ticks is not None and q_calm.ask_ticks is not None
    assert q_calm.bid_ticks >= 9998 and q_calm.ask_ticks <= 10002

    # 2. Simulate an adverse passive BUY fill of AdversarialMM at 99.98 followed by price drop to 99.50
    bad_fill = Trade(1, 2, 9998, 99.98, 5, "sniper", "AdversarialMM", Side.SELL, 0.05, -0.01, 100.0)
    agent.on_step(_make_snapshot(timestamp=2, bid_ticks=9997, ask_ticks=10003, trades=(bad_fill,)), acc)
    agent.on_step(_make_snapshot(timestamp=8, bid_ticks=9948, ask_ticks=9952), acc)
    assert agent._own_markout_ewma < -0.10
    assert agent._markout_spread_mult > 1.0
    agent.on_step(_make_snapshot(timestamp=18, bid_ticks=9940, ask_ticks=9944), acc)
    assert agent._own_markout_15_ewma < -0.10


def test_fee_floor_and_end_of_round_flattening() -> None:
    from src.agents import LiveExchangeAdapter

    limits = RiskLimits(max_inventory=100, max_order_qty=15, min_spread_ticks=1)
    agent = AdversarialMM(agent_id="AdversarialMM", limits=limits)
    acc = AgentAccount("AdversarialMM", initial_cash=100_000.0, cash=100_000.0, inventory=8)

    # Positive maker fee (+1.5 bps at $100 = 1.5 ticks per fill) must widen half-spread above fee floor
    snap_fee = BookSnapshot(
        timestamp=1,
        tick_size=0.01,
        best_bid_ticks=9998,
        best_ask_ticks=10002,
        best_bid_qty=10,
        best_ask_qty=10,
        mid_price=100.0,
        microprice=100.0,
        spread_ticks=4,
        bids=(PriceLevel(9998, 99.98, 10, 1),),
        asks=(PriceLevel(10002, 100.02, 10, 1),),
        recent_trades=(),
        maker_fee_bps=1.5,
        remaining_steps=5,
    )
    q_eod = agent.on_step(snap_fee, acc)
    # In final 5 steps with inventory=8, bid (inventory-increasing) must be suppressed
    assert q_eod.bid_qty == 0 and q_eod.bid_ticks is None
    assert q_eod.ask_qty > 0 and q_eod.ask_ticks is not None

    # Flat account under +1.5 bps maker fee must maintain spread >= 4 ticks (>= 2 * 1.5)
    acc_flat = AgentAccount("AdversarialMM", initial_cash=100_000.0, cash=100_000.0, inventory=0)
    snap_fee_open = BookSnapshot(
        timestamp=2,
        tick_size=0.01,
        best_bid_ticks=9999,
        best_ask_ticks=10001,
        best_bid_qty=10,
        best_ask_qty=10,
        mid_price=100.0,
        microprice=100.0,
        spread_ticks=2,
        bids=(PriceLevel(9999, 99.99, 10, 1),),
        asks=(PriceLevel(10001, 100.01, 10, 1),),
        recent_trades=(),
        maker_fee_bps=1.5,
        remaining_steps=None,
    )
    q_fee = agent.on_step(snap_fee_open, acc_flat)
    assert q_fee.bid_ticks is not None and q_fee.ask_ticks is not None
    assert (q_fee.ask_ticks - q_fee.bid_ticks) >= 4

    # LiveExchangeAdapter handles valid and malformed payloads safely
    adapter = LiveExchangeAdapter()
    ok = adapter.on_market_payload(
        {"best_bid": 99.98, "best_ask": 100.02, "inventory": 0, "cash": 100000.0, "tick_size": 0.01}
    )
    assert ok["bid_price"] < ok["ask_price"]
    bad = adapter.on_market_payload({"best_bid": "not-a-number"})
    assert bad["bid_qty"] == 0 and bad["ask_qty"] == 0
