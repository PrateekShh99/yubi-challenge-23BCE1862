"""Deterministic price-time priority Limit Order Book (LOB) matching engine."""

from __future__ import annotations

import bisect
from collections import deque
import threading
from typing import Deque, Dict, List, Optional, Set, Tuple

from src.engine.types import (
    AgentAccount,
    BookSnapshot,
    Order,
    OrderType,
    PriceLevel,
    Side,
    Trade,
)


class LimitOrderBook:
    """Price-time priority CLOB with integer ticks, STP, and exact accounting.

    Invariants maintained after every mutating operation:
    1. If both bids and asks are non-empty, best_bid_ticks < best_ask_ticks.
    2. Global zero-sum inventory: sum(acc.inventory) == 0 across all accounts.
    3. Global cash + fee conservation:
       sum(acc.cash) + exchange_fees == sum(acc.initial_cash).
    4. No double-fills: each order's remaining_qty monotonically decreases
       from qty to 0 and is immediately evicted when 0.
    """

    def __init__(
        self,
        tick_size: float = 0.01,
        maker_fee_bps: float = -0.2,
        taker_fee_bps: float = 1.0,
        reference_price: float = 100.0,
    ) -> None:
        if tick_size <= 0:
            raise ValueError(f"tick_size must be positive, got {tick_size}")
        self.tick_size = float(tick_size)
        self.maker_fee_bps = float(maker_fee_bps)
        self.taker_fee_bps = float(taker_fee_bps)
        self.last_mid_price = float(reference_price)
        self.last_trade_price = float(reference_price)

        # Price level storage: price_ticks -> FIFO queue of resting Orders
        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}
        # Sorted ascending tick prices: best bid is _bid_prices[-1], best ask is _ask_prices[0]
        self._bid_prices: List[int] = []
        self._ask_prices: List[int] = []

        # O(1) lookup and cancellation indices
        self._orders: Dict[int, Order] = {}
        self._agent_orders: Dict[str, Set[int]] = {}

        # Accounts & STP registry
        self.accounts: Dict[str, AgentAccount] = {}
        self._stp_agents: Set[str] = set()

        # Sequence counters & tape
        self._lock = threading.RLock()
        self._next_order_id: int = 1
        self._next_trade_id: int = 1
        self._recorded_trade_ids: Set[int] = set()
        self.timestamp: int = 0
        self.exchange_fees: float = 0.0
        self.trades: List[Trade] = []
        self._step_trades: List[Trade] = []
        self._prev_step_trades: List[Trade] = []
        self._step_adds: int = 0
        self._prev_step_adds: int = 0
        self._step_cancels: int = 0
        self._prev_step_cancels: int = 0

    def register_account(
        self,
        agent_id: str,
        initial_cash: float = 100_000.0,
        stp_enabled: bool = True,
    ) -> AgentAccount:
        """Register a trading participant account if not already present."""
        with self._lock:
            if agent_id in self.accounts:
                return self.accounts[agent_id]
            account = AgentAccount(agent_id=agent_id, initial_cash=float(initial_cash), cash=float(initial_cash))
            self.accounts[agent_id] = account
            self._agent_orders.setdefault(agent_id, set())
            if stp_enabled:
                self._stp_agents.add(agent_id)
            return account

    def _ensure_account(self, agent_id: str) -> AgentAccount:
        if agent_id not in self.accounts:
            return self.register_account(agent_id, initial_cash=1_000_000.0, stp_enabled=False)
        return self.accounts[agent_id]

    def price_to_ticks(self, price: float) -> int:
        return max(1, int(round(price / self.tick_size)))

    def ticks_to_price(self, price_ticks: int) -> float:
        return round(price_ticks * self.tick_size, 10)

    def best_bid_ticks(self) -> Optional[int]:
        with self._lock:
            return self._bid_prices[-1] if self._bid_prices else None

    def best_ask_ticks(self) -> Optional[int]:
        with self._lock:
            return self._ask_prices[0] if self._ask_prices else None

    def best_bid_qty(self) -> int:
        with self._lock:
            bb = self._bid_prices[-1] if self._bid_prices else None
            if bb is None:
                return 0
            return sum(o.remaining_qty for o in self._bids[bb])

    def best_ask_qty(self) -> int:
        with self._lock:
            ba = self._ask_prices[0] if self._ask_prices else None
            if ba is None:
                return 0
            return sum(o.remaining_qty for o in self._asks[ba])

    def mid_price(self) -> float:
        with self._lock:
            bb = self._bid_prices[-1] if self._bid_prices else None
            ba = self._ask_prices[0] if self._ask_prices else None
            if bb is not None and ba is not None:
                self.last_mid_price = 0.5 * (bb + ba) * self.tick_size
            elif bb is not None:
                self.last_mid_price = bb * self.tick_size
            elif ba is not None:
                self.last_mid_price = ba * self.tick_size
            return self.last_mid_price

    def microprice(self) -> float:
        with self._lock:
            bb = self._bid_prices[-1] if self._bid_prices else None
            ba = self._ask_prices[0] if self._ask_prices else None
            if bb is None or ba is None:
                return self.mid_price()
            bid_qty = sum(o.remaining_qty for o in self._bids[bb])
            ask_qty = sum(o.remaining_qty for o in self._asks[ba])
            denom = bid_qty + ask_qty
            if denom <= 0:
                return self.mid_price()
            pb = bb * self.tick_size
            pa = ba * self.tick_size
            return (pb * ask_qty + pa * bid_qty) / denom

    def advance_step(self) -> None:
        """Advance discrete simulation clock and rotate completed step telemetry."""
        with self._lock:
            self.timestamp += 1
            self._prev_step_trades = list(self._step_trades)
            self._prev_step_adds = self._step_adds
            self._prev_step_cancels = self._step_cancels
            self._step_trades.clear()
            self._step_adds = 0
            self._step_cancels = 0

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        price_ticks: Optional[int] = None,
        post_only: bool = False,
    ) -> Tuple[Optional[int], List[Trade]]:
        """Submit a LIMIT, IOC, or MARKET order and return (resting_order_id, fills)."""
        if qty <= 0:
            return None, []
        with self._lock:
            self._ensure_account(agent_id)

            if order_type == OrderType.MARKET:
                # Market orders sweep up to extreme bounds
                effective_ticks = 10_000_000 if side is Side.BUY else 1
            else:
                if price_ticks is None or price_ticks <= 0:
                    raise ValueError(f"Non-market order requires positive price_ticks, got {price_ticks}")
                effective_ticks = int(price_ticks)

            # Post-only check: cancel/reject if limit price crosses or locks opposite top of book
            if post_only and order_type == OrderType.LIMIT:
                if side is Side.BUY:
                    ba = self.best_ask_ticks()
                    if ba is not None and effective_ticks >= ba:
                        return None, []
                else:
                    bb = self.best_bid_ticks()
                    if bb is not None and effective_ticks <= bb:
                        return None, []

            order_id = self._next_order_id
            self._next_order_id += 1
            incoming = Order(
                order_id=order_id,
                agent_id=agent_id,
                side=side,
                price_ticks=effective_ticks,
                qty=int(qty),
                timestamp=self.timestamp,
                post_only=post_only,
            )
            self._step_adds += 1

            fills = self._match_order(incoming, order_type)

            if incoming.remaining_qty > 0 and order_type == OrderType.LIMIT:
                self._rest_order(incoming)
                return incoming.order_id, fills
            return None, fills

    def _match_order(self, incoming: Order, order_type: OrderType) -> List[Trade]:
        fills: List[Trade] = []
        is_buy = incoming.side is Side.BUY
        opp_book = self._asks if is_buy else self._bids
        opp_prices = self._ask_prices if is_buy else self._bid_prices

        while incoming.remaining_qty > 0 and opp_prices:
            best_opp_tick = opp_prices[0] if is_buy else opp_prices[-1]
            if order_type != OrderType.MARKET:
                if is_buy and incoming.price_ticks < best_opp_tick:
                    break
                if (not is_buy) and incoming.price_ticks > best_opp_tick:
                    break

            level_queue = opp_book[best_opp_tick]
            while incoming.remaining_qty > 0 and level_queue:
                resting = level_queue[0]
                # Self-trade prevention for registered STP participants
                if (
                    resting.agent_id == incoming.agent_id
                    and incoming.agent_id in self._stp_agents
                ):
                    # Cancel resting order (STP Cancel-Oldest)
                    level_queue.popleft()
                    self._orders.pop(resting.order_id, None)
                    self._agent_orders.get(resting.agent_id, set()).discard(resting.order_id)
                    self._step_cancels += 1
                    continue

                fill_qty = min(incoming.remaining_qty, resting.remaining_qty)
                trade = self._execute_fill(incoming, resting, fill_qty)
                fills.append(trade)
                self.trades.append(trade)
                self._step_trades.append(trade)

                incoming.remaining_qty -= fill_qty
                resting.remaining_qty -= fill_qty

                if resting.remaining_qty == 0:
                    level_queue.popleft()
                    self._orders.pop(resting.order_id, None)
                    self._agent_orders.get(resting.agent_id, set()).discard(resting.order_id)

            if not level_queue:
                del opp_book[best_opp_tick]
                if is_buy:
                    opp_prices.pop(0)
                else:
                    opp_prices.pop()

        return fills

    def _execute_fill(self, aggressor: Order, resting: Order, fill_qty: int) -> Trade:
        exec_price = self.ticks_to_price(resting.price_ticks)
        notional = exec_price * fill_qty
        aggressor_fee = notional * (self.taker_fee_bps / 10_000.0)
        maker_fee = notional * (self.maker_fee_bps / 10_000.0)
        self.exchange_fees += aggressor_fee + maker_fee

        mid_before = self.mid_price()
        self.last_trade_price = exec_price

        agg_acc = self._ensure_account(aggressor.agent_id)
        mak_acc = self._ensure_account(resting.agent_id)

        self._apply_account_fill(agg_acc, aggressor.side, fill_qty, exec_price, aggressor_fee, is_maker=False)
        self._apply_account_fill(mak_acc, resting.side, fill_qty, exec_price, maker_fee, is_maker=True)

        trade_id = self._next_trade_id
        while trade_id in self._recorded_trade_ids:
            trade_id += 1
        self._next_trade_id = trade_id + 1
        self._recorded_trade_ids.add(trade_id)
        return Trade(
            trade_id=trade_id,
            timestamp=self.timestamp,
            price_ticks=resting.price_ticks,
            price=exec_price,
            qty=fill_qty,
            aggressor_id=aggressor.agent_id,
            maker_id=resting.agent_id,
            aggressor_side=aggressor.side,
            aggressor_fee=aggressor_fee,
            maker_fee=maker_fee,
            mid_at_fill=mid_before,
        )

    @staticmethod
    def _apply_account_fill(
        acc: AgentAccount,
        side: Side,
        qty: int,
        price: float,
        fee: float,
        is_maker: bool,
    ) -> None:
        signed_qty = qty if side is Side.BUY else -qty
        notional = price * qty

        if side is Side.BUY:
            acc.cash -= notional + fee
        else:
            acc.cash += notional - fee

        acc.fees_paid += fee
        acc.volume_traded += qty
        if is_maker:
            acc.maker_volume += qty
        else:
            acc.taker_volume += qty
        acc.num_fills += 1

        # Update inventory and realized PnL tracking
        old_inv = acc.inventory
        new_inv = old_inv + signed_qty

        if old_inv == 0 or (old_inv > 0 and signed_qty > 0) or (old_inv < 0 and signed_qty < 0):
            total_abs = abs(old_inv) + qty
            acc.avg_entry_price = (
                (abs(old_inv) * acc.avg_entry_price + qty * price) / total_abs
                if total_abs > 0
                else 0.0
            )
        else:
            closed_qty = min(abs(old_inv), qty)
            if old_inv > 0:
                acc.realized_pnl += closed_qty * (price - acc.avg_entry_price)
            else:
                acc.realized_pnl += closed_qty * (acc.avg_entry_price - price)
            if new_inv == 0:
                acc.avg_entry_price = 0.0
            elif (old_inv > 0 and new_inv < 0) or (old_inv < 0 and new_inv > 0):
                acc.avg_entry_price = price

        acc.realized_pnl -= fee
        acc.inventory = new_inv

    def _rest_order(self, order: Order) -> None:
        is_buy = order.side is Side.BUY
        book = self._bids if is_buy else self._asks
        prices = self._bid_prices if is_buy else self._ask_prices

        if order.price_ticks not in book:
            book[order.price_ticks] = deque()
            bisect.insort(prices, order.price_ticks)
        book[order.price_ticks].append(order)
        self._orders[order.order_id] = order
        self._agent_orders.setdefault(order.agent_id, set()).add(order.order_id)

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order by ID. Returns True if found and cancelled."""
        with self._lock:
            order = self._orders.pop(order_id, None)
            if order is None:
                return False

            is_buy = order.side is Side.BUY
            book = self._bids if is_buy else self._asks
            prices = self._bid_prices if is_buy else self._ask_prices
            level_queue = book.get(order.price_ticks)
            if level_queue is not None:
                try:
                    level_queue.remove(order)
                except ValueError:
                    pass
                if not level_queue:
                    del book[order.price_ticks]
                    idx = bisect.bisect_left(prices, order.price_ticks)
                    if idx < len(prices) and prices[idx] == order.price_ticks:
                        prices.pop(idx)

            self._agent_orders.get(order.agent_id, set()).discard(order_id)
            self._step_cancels += 1
            return True

    def cancel_all(self, agent_id: str) -> int:
        """Cancel all resting orders belonging to agent_id."""
        with self._lock:
            order_ids = list(self._agent_orders.get(agent_id, ()))
            cancelled = 0
            for oid in order_ids:
                if self.cancel_order(oid):
                    cancelled += 1
            return cancelled

    def resting_exposure(self, agent_id: str) -> Tuple[int, int]:
        """Return (resting_buy_qty, resting_sell_qty) currently live in book for agent_id."""
        with self._lock:
            buy_qty = 0
            sell_qty = 0
            for oid in self._agent_orders.get(agent_id, ()):
                order = self._orders.get(oid)
                if order is None or order.remaining_qty <= 0:
                    continue
                if order.side is Side.BUY:
                    buy_qty += order.remaining_qty
                else:
                    sell_qty += order.remaining_qty
            return buy_qty, sell_qty

    def queue_ahead_qty(self, order_id: int) -> Optional[int]:
        """Return total resting quantity strictly ahead of order_id at its price level."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                return None
            book = self._bids if order.side is Side.BUY else self._asks
            q = book.get(order.price_ticks)
            if q is None:
                return None
            ahead = 0
            for entry in q:
                if entry.order_id == order_id:
                    return ahead
                ahead += entry.remaining_qty
            return None

    def snapshot(self, depth: int = 5, remaining_steps: Optional[int] = None) -> BookSnapshot:
        """Build an immutable L1/L2 snapshot of the current book state."""
        with self._lock:
            bids: List[PriceLevel] = []
            for tick in reversed(self._bid_prices[-depth:]):
                q = self._bids[tick]
                bids.append(
                    PriceLevel(
                        price_ticks=tick,
                        price=self.ticks_to_price(tick),
                        total_qty=sum(o.remaining_qty for o in q),
                        order_count=len(q),
                    )
                )

            asks: List[PriceLevel] = []
            for tick in self._ask_prices[:depth]:
                q = self._asks[tick]
                asks.append(
                    PriceLevel(
                        price_ticks=tick,
                        price=self.ticks_to_price(tick),
                        total_qty=sum(o.remaining_qty for o in q),
                        order_count=len(q),
                    )
                )

            bb = self.best_bid_ticks()
            ba = self.best_ask_ticks()
            spread_ticks = (ba - bb) if (bb is not None and ba is not None) else None
            recent = tuple(self._prev_step_trades) + tuple(self._step_trades)
            return BookSnapshot(
                timestamp=self.timestamp,
                tick_size=self.tick_size,
                best_bid_ticks=bb,
                best_ask_ticks=ba,
                best_bid_qty=self.best_bid_qty(),
                best_ask_qty=self.best_ask_qty(),
                mid_price=self.mid_price(),
                microprice=self.microprice(),
                spread_ticks=spread_ticks,
                bids=tuple(bids),
                asks=tuple(asks),
                recent_trades=recent,
                cancel_count_step=self._prev_step_cancels + self._step_cancels,
                add_count_step=self._prev_step_adds + self._step_adds,
                maker_fee_bps=self.maker_fee_bps,
                remaining_steps=remaining_steps,
            )

    def total_inventory_imbalance(self) -> int:
        """Diagnostic invariant check: must equal 0."""
        with self._lock:
            return sum(acc.inventory for acc in self.accounts.values())

    def cash_conservation_error(self) -> float:
        """Diagnostic invariant check: sum(cash) + exchange_fees - sum(initial_cash)."""
        with self._lock:
            total_cash = sum(acc.cash for acc in self.accounts.values())
            total_init = sum(acc.initial_cash for acc in self.accounts.values())
            return (total_cash + self.exchange_fees) - total_init
