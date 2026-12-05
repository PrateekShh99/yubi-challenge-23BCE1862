"""Abstract market-making agent interface and pre-trade invariant risk guard."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Optional

from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits


class PreTradeRiskGuard:
    """Enforces hard non-negotiable pre-trade risk and quoting invariants.

    Guarantees:
    1. Kill-switch triggers if drawdown >= max_drawdown_limit.
    2. Inventory never exceeds [-max_inventory, +max_inventory] even if
       both resting sides fill completely on the next tick.
    3. Spread >= min_spread_ticks and bid_ticks < ask_ticks whenever both active.
    4. All prices >= 1 tick and finite; zero NaN/Inf leakage.
    5. Optional post-only clamping against current book BBO.
    """

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits

    def sanitize(
        self,
        quote: Quote,
        account: AgentAccount,
        mark_price: float,
        book_best_bid_ticks: Optional[int] = None,
        book_best_ask_ticks: Optional[int] = None,
        tick_size: float = 0.01,
    ) -> Quote:
        dd = account.update_drawdown(mark_price)
        if account.kill_switched or dd >= self.limits.max_drawdown_limit:
            account.kill_switched = True
            ts = tick_size if tick_size > 0 else 0.01
            mark_ticks = max(2, int(round(mark_price / ts))) if math.isfinite(mark_price) and mark_price > 0 else 10_000
            # Reduce-only mode: halt all new risk; allow passive join-ask/join-bid unwind near mark/BBO
            if account.inventory > 0:
                ref_ask = (book_best_ask_ticks - 1) if book_best_ask_ticks is not None else mark_ticks
                min_safe = (book_best_bid_ticks + 1) if book_best_bid_ticks is not None else 2
                unwind_ask = max(2, min_safe, ref_ask)
                return Quote(
                    bid_ticks=None,
                    bid_qty=0,
                    ask_ticks=unwind_ask,
                    ask_qty=min(self.limits.max_order_qty, account.inventory),
                    reason="kill_switch_unwind",
                )
            if account.inventory < 0:
                ref_bid = (book_best_bid_ticks + 1) if book_best_bid_ticks is not None else mark_ticks
                max_safe = (book_best_ask_ticks - 1) if book_best_ask_ticks is not None else ref_bid
                unwind_bid = max(1, min(max_safe, ref_bid))
                return Quote(
                    bid_ticks=unwind_bid,
                    bid_qty=min(self.limits.max_order_qty, -account.inventory),
                    ask_ticks=None,
                    ask_qty=0,
                    reason="kill_switch_unwind",
                )
            return Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="kill_switch")

        inv = account.inventory
        max_inv = self.limits.max_inventory

        # Hard inventory headroom: sum of resting + existing cannot breach +-max_inv
        buy_headroom = max(0, max_inv - inv)
        sell_headroom = max(0, max_inv + inv)

        bid_qty = min(max(0, int(quote.bid_qty)), self.limits.max_order_qty, buy_headroom)
        ask_qty = min(max(0, int(quote.ask_qty)), self.limits.max_order_qty, sell_headroom)

        bid_ticks = quote.bid_ticks
        ask_ticks = quote.ask_ticks

        if bid_ticks is None or not math.isfinite(bid_ticks) or bid_ticks < 1:
            bid_ticks = None
            bid_qty = 0
        else:
            bid_ticks = int(bid_ticks)

        if ask_ticks is None or not math.isfinite(ask_ticks) or ask_ticks < 2:
            ask_ticks = None
            ask_qty = 0
        else:
            ask_ticks = int(ask_ticks)

        if bid_qty == 0:
            bid_ticks = None
        if ask_qty == 0:
            ask_ticks = None

        # Post-only clamping against other participants' resting quotes
        if self.limits.post_only:
            if bid_ticks is not None and book_best_ask_ticks is not None and bid_ticks >= book_best_ask_ticks:
                bid_ticks = max(1, book_best_ask_ticks - 1)
                if bid_ticks >= book_best_ask_ticks:
                    bid_ticks = None
                    bid_qty = 0
            if ask_ticks is not None and book_best_bid_ticks is not None and ask_ticks <= book_best_bid_ticks:
                ask_ticks = book_best_bid_ticks + 1

        # Enforce minimum spread and strict no-cross (bid < ask)
        if bid_ticks is not None and ask_ticks is not None:
            min_spread = max(1, self.limits.min_spread_ticks)
            if ask_ticks - bid_ticks < min_spread:
                mid = (bid_ticks + ask_ticks) // 2
                half = (min_spread + 1) // 2
                bid_ticks = max(1, mid - half)
                ask_ticks = bid_ticks + min_spread
                if self.limits.post_only:
                    if book_best_ask_ticks is not None and bid_ticks >= book_best_ask_ticks:
                        bid_ticks = None
                        bid_qty = 0
                    if book_best_bid_ticks is not None and ask_ticks <= book_best_bid_ticks:
                        ask_ticks = book_best_bid_ticks + 1

        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=quote.reason,
        )


class MarketMakerAgent(ABC):
    """Base class for all tournament and benchmark market-making agents."""

    def __init__(self, agent_id: str, limits: RiskLimits) -> None:
        self.agent_id = agent_id
        self.limits = limits
        self.risk_guard = PreTradeRiskGuard(limits)

    @abstractmethod
    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        """Compute raw bid/ask quote given public BookSnapshot and private account."""

    def on_step(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        """Compute quote and enforce pre-trade risk & invariant boundaries."""
        raw = self.compute_quote(snapshot, account)
        return self.risk_guard.sanitize(raw, account, snapshot.mid_price, tick_size=snapshot.tick_size)
