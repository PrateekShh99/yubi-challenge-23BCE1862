"""Order Lifecycle FSM, non-netted exposure tracking, FIFO hysteresis & rate limiter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional, Set, Tuple

from src.engine.types import Quote, Side


class OrderStatus(str, Enum):
    """Strict order lifecycle state transitions."""

    PENDING_NEW = "PENDING_NEW"
    OPEN = "OPEN"
    PENDING_CANCEL = "PENDING_CANCEL"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


@dataclass(slots=True)
class ManagedOrder:
    """Tracked order entry inside OrderLifecycleManager."""

    client_id: int
    exchange_order_id: Optional[int]
    side: Side
    price_ticks: int
    qty: int
    filled_qty: int = 0
    status: OrderStatus = OrderStatus.PENDING_NEW
    created_step: int = 0

    @property
    def remaining_qty(self) -> int:
        if self.status in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED):
            return 0
        return max(0, self.qty - self.filled_qty)


class OrderLifecycleManager:
    """Maintains order FSM, trade_id deduplication, worst-case pending exposure,
    token-bucket rate limiting, and FIFO-preserving hysteresis replacement.
    """

    def __init__(
        self,
        max_msgs_per_window: int = 40,
        window_steps: int = 10,
        qty_hysteresis: int = 2,
    ) -> None:
        self.max_msgs_per_window = max(2, int(max_msgs_per_window))
        self.window_steps = max(1, int(window_steps))
        self.qty_hysteresis = max(0, int(qty_hysteresis))

        self._orders: Dict[int, ManagedOrder] = {}
        self._exch_to_client: Dict[int, int] = {}
        self._seen_trade_ids: Set[int] = set()
        self._next_client_id: int = 1
        self._msg_steps: Deque[int] = deque()

    def reset(self) -> None:
        self._orders.clear()
        self._exch_to_client.clear()
        self._seen_trade_ids.clear()
        self._msg_steps.clear()
        self._next_client_id = 1

    def can_send_messages(self, step: int, count: int = 1) -> bool:
        while self._msg_steps and (step - self._msg_steps[0]) >= self.window_steps:
            self._msg_steps.popleft()
        return (len(self._msg_steps) + count) <= self.max_msgs_per_window

    def record_messages(self, step: int, count: int = 1) -> None:
        for _ in range(max(0, count)):
            self._msg_steps.append(step)

    def register_new(
        self, side: Side, price_ticks: int, qty: int, step: int, exchange_order_id: Optional[int] = None
    ) -> int:
        cid = self._next_client_id
        self._next_client_id += 1
        status = OrderStatus.OPEN if exchange_order_id is not None else OrderStatus.PENDING_NEW
        mo = ManagedOrder(
            client_id=cid,
            exchange_order_id=exchange_order_id,
            side=side,
            price_ticks=price_ticks,
            qty=qty,
            status=status,
            created_step=step,
        )
        self._orders[cid] = mo
        if exchange_order_id is not None:
            self._exch_to_client[exchange_order_id] = cid
        return cid

    def on_ack(self, client_id: int, exchange_order_id: int) -> None:
        mo = self._orders.get(client_id)
        if mo is None or mo.status != OrderStatus.PENDING_NEW:
            return
        mo.exchange_order_id = exchange_order_id
        mo.status = OrderStatus.OPEN
        self._exch_to_client[exchange_order_id] = client_id

    def on_reject(self, client_id: int) -> None:
        mo = self._orders.get(client_id)
        if mo is not None and mo.status in (OrderStatus.PENDING_NEW, OrderStatus.OPEN):
            mo.status = OrderStatus.REJECTED

    def mark_pending_cancel(self, client_id: int) -> None:
        """Keep exposure reserved until cancel ack/confirmation arrives (non-netted invariant)."""
        mo = self._orders.get(client_id)
        if mo is not None and mo.status in (OrderStatus.PENDING_NEW, OrderStatus.OPEN):
            mo.status = OrderStatus.PENDING_CANCEL

    def on_cancel_ack(self, client_id: Optional[int] = None, exchange_order_id: Optional[int] = None) -> None:
        cid = client_id if client_id is not None else self._exch_to_client.get(exchange_order_id or -1)
        if cid is None:
            return
        mo = self._orders.get(cid)
        if mo is not None and mo.status not in (OrderStatus.FILLED, OrderStatus.REJECTED):
            mo.status = OrderStatus.CANCELED

    def on_cancel_reject(self, client_id: int) -> None:
        """Rejected cancel does NOT release exposure; restore OPEN if still alive."""
        mo = self._orders.get(client_id)
        if mo is not None and mo.status == OrderStatus.PENDING_CANCEL and mo.remaining_qty > 0:
            mo.status = OrderStatus.OPEN

    def on_fill(self, trade_id: int, fill_qty: int, exchange_order_id: Optional[int] = None, client_id: Optional[int] = None) -> bool:
        """Idempotent fill processing; returns False if trade_id was already processed."""
        if trade_id in self._seen_trade_ids:
            return False
        self._seen_trade_ids.add(trade_id)

        cid = client_id if client_id is not None else self._exch_to_client.get(exchange_order_id or -1)
        if cid is not None and cid in self._orders:
            mo = self._orders[cid]
            mo.filled_qty = min(mo.qty, mo.filled_qty + max(0, fill_qty))
            if mo.filled_qty >= mo.qty:
                mo.status = OrderStatus.FILLED
        return True

    def pending_exposure(self) -> Tuple[int, int]:
        """Return (total_buy_exposure, total_sell_exposure) across OPEN, PENDING_NEW, PENDING_CANCEL."""
        buy_exp = 0
        sell_exp = 0
        for mo in self._orders.values():
            rem = mo.remaining_qty
            if rem <= 0:
                continue
            if mo.side is Side.BUY:
                buy_exp += rem
            else:
                sell_exp += rem
        return buy_exp, sell_exp

    def active_quote(self) -> Tuple[Optional[int], int, Optional[int], int]:
        """Return (active_bid_ticks, active_bid_qty, active_ask_ticks, active_ask_qty)."""
        b_px: Optional[int] = None
        b_qty = 0
        a_px: Optional[int] = None
        a_qty = 0
        for mo in self._orders.values():
            if mo.status in (OrderStatus.OPEN, OrderStatus.PENDING_NEW) and mo.remaining_qty > 0:
                if mo.side is Side.BUY:
                    if b_px is None or mo.price_ticks > b_px:
                        b_px = mo.price_ticks
                    b_qty += mo.remaining_qty
                else:
                    if a_px is None or mo.price_ticks < a_px:
                        a_px = mo.price_ticks
                    a_qty += mo.remaining_qty
        return b_px, b_qty, a_px, a_qty

    def should_replace_side(
        self, side: Side, target_ticks: Optional[int], target_qty: int, force: bool = False
    ) -> bool:
        """FIFO-preserving hysteresis check avoiding churn when price unchanged."""
        if force:
            return True
        b_px, b_qty, a_px, a_qty = self.active_quote()
        cur_px = b_px if side is Side.BUY else a_px
        cur_qty = b_qty if side is Side.BUY else a_qty

        if target_ticks is None or target_qty <= 0:
            return cur_px is not None
        if cur_px is None:
            return True
        if cur_px != target_ticks:
            return True
        return abs(cur_qty - target_qty) > self.qty_hysteresis

    def prune_terminal(self) -> None:
        dead = [
            cid
            for cid, mo in self._orders.items()
            if mo.status in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED)
        ]
        for cid in dead:
            mo = self._orders.pop(cid)
            if mo.exchange_order_id is not None:
                self._exch_to_client.pop(mo.exchange_order_id, None)
