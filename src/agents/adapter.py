"""Live tournament exchange adapter bridging generic external feeds to AdversarialMM."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.agents.adversarial_mm import AdversarialMM
from src.engine.types import (
    AgentAccount,
    BookSnapshot,
    PriceLevel,
    Quote,
    RiskLimits,
    Side,
    Trade,
)


class LiveExchangeAdapter:
    """Stateless/stateful bridge for plugging AdversarialMM into external exchange SDKs or APIs."""

    def __init__(
        self,
        agent_id: str = "AdversarialMM",
        limits: Optional[RiskLimits] = None,
        initial_cash: float = 100_000.0,
    ) -> None:
        self._limits = limits or RiskLimits()
        self._initial_cash = float(initial_cash)
        self._agent_id = agent_id
        self.agent = AdversarialMM(agent_id=agent_id, limits=self._limits)
        self.account = AgentAccount(agent_id=agent_id, initial_cash=self._initial_cash, cash=self._initial_cash)
        self._last_safe_quote: Quote = Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="init")

    def reset(self, initial_cash: Optional[float] = None) -> Dict[str, Any]:
        """Reset online agent state and accounting cleanly for a new episode/session."""
        cash = float(initial_cash) if initial_cash is not None else self._initial_cash
        self._initial_cash = cash
        self.agent = AdversarialMM(agent_id=self._agent_id, limits=self._limits)
        self.account = AgentAccount(agent_id=self._agent_id, initial_cash=cash, cash=cash)
        self._last_safe_quote = Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="reset")
        return {"status": "reset", "agent_id": self._agent_id, "initial_cash": cash}

    def on_market_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Convert external exchange dict/JSON state into a risk-checked quote dictionary."""
        tick_size = float(payload.get("tick_size", 0.01) or 0.01)
        if tick_size <= 0:
            tick_size = 0.01

        try:
            inv = int(payload.get("inventory", self.account.inventory))
            cash = float(payload.get("cash", self.account.cash))
            self.account.inventory = inv
            self.account.cash = cash

            timestamp = int(payload.get("timestamp", 0))
            maker_fee_bps = float(payload.get("maker_fee_bps", -0.2))
            remaining_steps = payload.get("remaining_steps")
            rem = int(remaining_steps) if remaining_steps is not None else None

            bids_raw = payload.get("bids") or []
            asks_raw = payload.get("asks") or []
            bids = self._parse_levels(bids_raw, tick_size)
            asks = self._parse_levels(asks_raw, tick_size)

            bb_px = payload.get("best_bid")
            ba_px = payload.get("best_ask")
            bb_ticks = int(round(float(bb_px) / tick_size)) if bb_px is not None else (bids[0].price_ticks if bids else None)
            ba_ticks = int(round(float(ba_px) / tick_size)) if ba_px is not None else (asks[0].price_ticks if asks else None)
            bb_qty = int(payload.get("best_bid_qty", bids[0].total_qty if bids else 0))
            ba_qty = int(payload.get("best_ask_qty", asks[0].total_qty if asks else 0))

            if bb_ticks is not None and ba_ticks is not None:
                mid = 0.5 * (bb_ticks + ba_ticks) * tick_size
                spread_ticks: Optional[int] = max(1, ba_ticks - bb_ticks)
                denom = max(1, bb_qty + ba_qty)
                micro = ((bb_ticks * tick_size) * ba_qty + (ba_ticks * tick_size) * bb_qty) / denom
            else:
                mid = float(payload.get("mid_price", 100.0))
                spread_ticks = None
                micro = mid

            trades = self._parse_trades(payload.get("trades") or [], tick_size, timestamp, mid)

            snapshot = BookSnapshot(
                timestamp=timestamp,
                tick_size=tick_size,
                best_bid_ticks=bb_ticks,
                best_ask_ticks=ba_ticks,
                best_bid_qty=bb_qty,
                best_ask_qty=ba_qty,
                mid_price=mid,
                microprice=micro,
                spread_ticks=spread_ticks,
                bids=bids,
                asks=asks,
                recent_trades=trades,
                cancel_count_step=int(payload.get("cancel_count_step", 4)),
                add_count_step=int(payload.get("add_count_step", 4)),
                maker_fee_bps=maker_fee_bps,
                remaining_steps=rem,
            )

            pend_b = max(0, int(payload.get("pending_buy_qty", 0)))
            pend_s = max(0, int(payload.get("pending_sell_qty", 0)))
            raw = self.agent.compute_quote(snapshot, self.account)
            safe = self.agent.risk_guard.sanitize(
                raw,
                self.account,
                mark_price=snapshot.mid_price,
                book_best_bid_ticks=bb_ticks,
                book_best_ask_ticks=ba_ticks,
                tick_size=tick_size,
                pending_buy_qty=pend_b,
                pending_sell_qty=pend_s,
            )
            self._last_safe_quote = safe
        except Exception:
            safe = Quote(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="adapter_safe_halt")

        return {
            "agent_id": self.agent.agent_id,
            "bid_ticks": safe.bid_ticks,
            "bid_price": round(safe.bid_ticks * tick_size, 10) if safe.bid_ticks is not None else None,
            "bid_qty": safe.bid_qty,
            "ask_ticks": safe.ask_ticks,
            "ask_price": round(safe.ask_ticks * tick_size, 10) if safe.ask_ticks is not None else None,
            "ask_qty": safe.ask_qty,
            "kill_switched": self.account.kill_switched,
            "reason": safe.reason,
        }

    @staticmethod
    def _parse_levels(levels: Iterable[Any], tick_size: float) -> Tuple[PriceLevel, ...]:
        parsed: List[PriceLevel] = []
        for lvl in levels:
            if isinstance(lvl, dict):
                px = float(lvl["price"])
                qty = int(lvl["qty"])
                cnt = int(lvl.get("orders", 1))
            else:
                px = float(lvl[0])
                qty = int(lvl[1])
                cnt = 1
            if px > 0 and qty > 0:
                parsed.append(PriceLevel(int(round(px / tick_size)), px, qty, cnt))
        return tuple(parsed)

    @staticmethod
    def _parse_trades(trades: Iterable[Any], tick_size: float, ts: int, mid: float) -> Tuple[Trade, ...]:
        out: List[Trade] = []
        for idx, tr in enumerate(trades, start=1):
            px = float(tr["price"])
            qty = int(tr["qty"])
            side_str = str(tr.get("side", "BUY")).upper()
            side = Side.BUY if side_str == "BUY" else Side.SELL
            out.append(
                Trade(
                    trade_id=int(tr.get("trade_id", idx)),
                    timestamp=int(tr.get("timestamp", ts)),
                    price_ticks=max(1, int(round(px / tick_size))),
                    price=px,
                    qty=max(1, qty),
                    aggressor_id=str(tr.get("aggressor_id", "ext_taker")),
                    maker_id=str(tr.get("maker_id", "ext_maker")),
                    aggressor_side=side,
                    aggressor_fee=0.0,
                    maker_fee=0.0,
                    mid_at_fill=mid,
                )
            )
        return tuple(out)
