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
       both resting/pending sides fill completely (non-netted exposure).
    3. Spread >= min_spread_ticks and bid_ticks < ask_ticks whenever both active.
    4. All prices in [1, 100_000_000] ticks and finite; zero NaN/Inf/subnormal leakage.
    5. Optional post-only clamping against current book BBO.
    """

    _MIN_NORMAL_PRICE: float = 1e-6
    _MAX_NORMAL_PRICE: float = 1e8
    _MAX_VALID_TICKS: int = 100_000_000

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits

    @staticmethod
    def _safe_bounded_int(val: object, low: int, high: int) -> Optional[int]:
        if isinstance(val, bool) or val is None:
            return None
        try:
            fval = float(val)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(fval):
            return None
        if fval < low or fval > high:
            return None
        return int(fval)

    @staticmethod
    def _safe_nonneg_qty(val: object, cap: int) -> int:
        if isinstance(val, bool) or val is None or cap <= 0:
            return 0
        try:
            fval = float(val)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return 0
        if not math.isfinite(fval) or fval <= 0.0:
            return 0
        if fval >= cap:
            return cap
        return int(fval)

    def sanitize(
        self,
        quote: Quote,
        account: AgentAccount,
        mark_price: float,
        book_best_bid_ticks: Optional[int] = None,
        book_best_ask_ticks: Optional[int] = None,
        tick_size: float = 0.01,
        pending_buy_qty: int = 0,
        pending_sell_qty: int = 0,
    ) -> Quote:
        ts = float(tick_size) if (math.isfinite(tick_size) and 1e-6 <= tick_size <= 1e6) else 0.01
        if not math.isfinite(mark_price) or mark_price < self._MIN_NORMAL_PRICE or mark_price > self._MAX_NORMAL_PRICE:
            return Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="invalid_mark_price")

        dd = account.update_drawdown(mark_price)
        if account.kill_switched or dd >= self.limits.max_drawdown_limit:
            account.kill_switched = True
            mark_ticks = min(self._MAX_VALID_TICKS, max(2, int(round(mark_price / ts))))
            # Reduce-only mode: halt all new risk; allow passive join-ask/join-bid unwind near mark/BBO
            if account.inventory > 0:
                ref_ask = (book_best_ask_ticks - 1) if book_best_ask_ticks is not None else mark_ticks
                min_safe = (book_best_bid_ticks + 1) if book_best_bid_ticks is not None else 2
                unwind_ask = min(self._MAX_VALID_TICKS, max(2, min_safe, ref_ask))
                sell_headroom = max(0, account.inventory - max(0, int(pending_sell_qty)))
                unwind_qty = min(self.limits.max_order_qty, sell_headroom)
                if unwind_qty <= 0:
                    return Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="kill_switch_unwind")
                return Quote(
                    bid_ticks=None,
                    bid_qty=0,
                    ask_ticks=unwind_ask,
                    ask_qty=unwind_qty,
                    reason="kill_switch_unwind",
                )
            if account.inventory < 0:
                ref_bid = (book_best_bid_ticks + 1) if book_best_bid_ticks is not None else mark_ticks
                max_safe = (book_best_ask_ticks - 1) if book_best_ask_ticks is not None else ref_bid
                unwind_bid = min(self._MAX_VALID_TICKS - 1, max(1, min(max_safe, ref_bid)))
                buy_headroom = max(0, (-account.inventory) - max(0, int(pending_buy_qty)))
                unwind_qty = min(self.limits.max_order_qty, buy_headroom)
                if unwind_qty <= 0:
                    return Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="kill_switch_unwind")
                return Quote(
                    bid_ticks=unwind_bid,
                    bid_qty=unwind_qty,
                    ask_ticks=None,
                    ask_qty=0,
                    reason="kill_switch_unwind",
                )
            return Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="kill_switch")

        inv = account.inventory
        max_inv = self.limits.max_inventory
        pend_buy = max(0, int(pending_buy_qty))
        pend_sell = max(0, int(pending_sell_qty))

        # Hard non-netted inventory headroom: existing + resting + in-flight cannot breach +-max_inv
        buy_headroom = max(0, max_inv - inv - pend_buy)
        sell_headroom = max(0, max_inv + inv - pend_sell)

        bid_qty = self._safe_nonneg_qty(quote.bid_qty, min(self.limits.max_order_qty, buy_headroom))
        ask_qty = self._safe_nonneg_qty(quote.ask_qty, min(self.limits.max_order_qty, sell_headroom))

        bid_ticks = self._safe_bounded_int(quote.bid_ticks, 1, self._MAX_VALID_TICKS)
        ask_ticks = self._safe_bounded_int(quote.ask_ticks, 2, self._MAX_VALID_TICKS)

        if bid_ticks is None:
            bid_qty = 0
        if ask_ticks is None:
            ask_qty = 0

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

    def on_step(
        self,
        snapshot: BookSnapshot,
        account: AgentAccount,
        pending_buy_qty: int = 0,
        pending_sell_qty: int = 0,
    ) -> Quote:
        """Compute quote and enforce pre-trade risk & invariant boundaries."""
        raw = self.compute_quote(snapshot, account)
        return self.risk_guard.sanitize(
            raw,
            account,
            snapshot.mid_price,
            tick_size=snapshot.tick_size,
            pending_buy_qty=pending_buy_qty,
            pending_sell_qty=pending_sell_qty,
        )
