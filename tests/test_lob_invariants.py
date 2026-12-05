"""Invariant, accounting, and price-time priority tests for LimitOrderBook."""

from __future__ import annotations

from hypothesis import given, settings
import hypothesis.strategies as st
import pytest

from src.engine.lob import LimitOrderBook
from src.engine.types import OrderType, Side


def test_price_time_fifo_and_zero_double_fill() -> None:
    lob = LimitOrderBook(tick_size=0.01, maker_fee_bps=-0.2, taker_fee_bps=1.0)
    lob.register_account("mm1", initial_cash=100_000.0, stp_enabled=True)
    lob.register_account("mm2", initial_cash=100_000.0, stp_enabled=True)
    lob.register_account("taker", initial_cash=100_000.0, stp_enabled=False)

    oid1, _ = lob.submit_order("mm1", Side.SELL, 5, OrderType.LIMIT, price_ticks=10_005)
    oid2, _ = lob.submit_order("mm2", Side.SELL, 5, OrderType.LIMIT, price_ticks=10_005)
    assert oid1 is not None and oid2 is not None

    # Aggressive buy of 7 shares must completely fill mm1 (5) first, then 2 of mm2
    _, fills = lob.submit_order("taker", Side.BUY, 7, OrderType.IOC, price_ticks=10_005)
    assert len(fills) == 2
    assert fills[0].maker_id == "mm1" and fills[0].qty == 5
    assert fills[1].maker_id == "mm2" and fills[1].qty == 2
    assert lob.accounts["mm1"].inventory == -5
    assert lob.accounts["mm2"].inventory == -2
    assert lob.accounts["taker"].inventory == 7

    # Subsequent buy of 10 shares can only fill the remaining 3 shares of mm2 (no double-fill)
    _, fills2 = lob.submit_order("taker", Side.BUY, 10, OrderType.IOC, price_ticks=10_005)
    assert len(fills2) == 1
    assert fills2[0].maker_id == "mm2" and fills2[0].qty == 3
    assert lob.best_ask_ticks() is None
    assert lob.total_inventory_imbalance() == 0
    assert abs(lob.cash_conservation_error()) < 1e-8


def test_self_trade_prevention_and_post_only() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.register_account("mm1", initial_cash=100_000.0, stp_enabled=True)
    lob.register_account("mm2", initial_cash=100_000.0, stp_enabled=True)

    # Rest ask for mm1 at 100.05
    oid_ask, _ = lob.submit_order("mm1", Side.SELL, 10, OrderType.LIMIT, price_ticks=10_005, post_only=True)
    assert oid_ask is not None

    # Post-only bid from mm2 crossing 100.05 must be rejected without trading
    oid_cross, fills_cross = lob.submit_order("mm2", Side.BUY, 5, OrderType.LIMIT, price_ticks=10_005, post_only=True)
    assert oid_cross is None
    assert fills_cross == []

    # Non-post-only buy from mm1 at 100.05 triggers STP: cancels own resting ask, zero self-trades!
    oid_stp, fills_stp = lob.submit_order("mm1", Side.BUY, 5, OrderType.LIMIT, price_ticks=10_005, post_only=False)
    assert fills_stp == []
    assert oid_stp is not None
    assert lob.best_ask_ticks() is None
    assert lob.accounts["mm1"].num_fills == 0


def test_cancel_prevents_execution() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.register_account("mm1", initial_cash=50_000.0)
    oid, _ = lob.submit_order("mm1", Side.BUY, 10, OrderType.LIMIT, price_ticks=9990)
    assert oid is not None
    assert lob.cancel_order(oid) is True
    assert lob.cancel_order(oid) is False  # Idempotent cancel

    _, fills = lob.submit_order("taker", Side.SELL, 10, OrderType.MARKET)
    assert fills == []
    assert lob.best_bid_ticks() is None


@given(
    actions=st.lists(
        st.tuples(
            st.sampled_from(["mm1", "mm2", "taker_a", "taker_b"]),
            st.sampled_from([Side.BUY, Side.SELL]),
            st.integers(min_value=1, max_value=20),
            st.sampled_from([OrderType.LIMIT, OrderType.IOC, OrderType.MARKET]),
            st.integers(min_value=9990, max_value=10010),
            st.booleans(),
        ),
        min_size=20,
        max_size=120,
    )
)
@settings(max_examples=40)
def test_random_order_stream_conservation_and_no_cross_invariants(actions) -> None:
    lob = LimitOrderBook(tick_size=0.01, maker_fee_bps=-0.25, taker_fee_bps=1.25)
    lob.register_account("mm1", initial_cash=100_000.0, stp_enabled=True)
    lob.register_account("mm2", initial_cash=100_000.0, stp_enabled=True)
    lob.register_account("taker_a", initial_cash=100_000.0, stp_enabled=False)
    lob.register_account("taker_b", initial_cash=100_000.0, stp_enabled=False)

    for agent, side, qty, otype, px_ticks, post_only in actions:
        lob.submit_order(agent, side, qty, otype, price_ticks=px_ticks, post_only=post_only)
        bb = lob.best_bid_ticks()
        ba = lob.best_ask_ticks()
        if bb is not None and ba is not None:
            assert bb < ba, f"Crossed book invariant broken: bid={bb}, ask={ba}"
        assert lob.total_inventory_imbalance() == 0
        assert abs(lob.cash_conservation_error()) < 1e-6
