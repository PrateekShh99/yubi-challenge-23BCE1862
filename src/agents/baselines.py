"""Competing baseline market-making agents for head-to-head tournament evaluation."""

from __future__ import annotations

import math
from typing import Optional

from src.agents.base import MarketMakerAgent
from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits


class NaiveSymmetricMM(MarketMakerAgent):
    """Fixed-spread symmetric market maker with basic inventory clipping only."""

    def __init__(
        self,
        agent_id: str = "NaiveSymmetricMM",
        limits: Optional[RiskLimits] = None,
        half_spread_ticks: int = 2,
        base_qty: int = 8,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.half_spread_ticks = max(1, half_spread_ticks)
        self.base_qty = base_qty

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        mid_ticks = snapshot.mid_price / max(1e-9, snapshot.tick_size)
        bid_ticks = max(1, int(math.floor(mid_ticks - self.half_spread_ticks)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(mid_ticks + self.half_spread_ticks)))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=self.base_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.base_qty,
            reason="fixed_symmetric",
        )


class VanillaASMM(MarketMakerAgent):
    """Standard Avellaneda-Stoikov MM using slow realized vol and no toxicity signals."""

    def __init__(
        self,
        agent_id: str = "VanillaASMM",
        limits: Optional[RiskLimits] = None,
        gamma: float = 0.03,
        kappa: float = 1.1,
        horizon_tau: float = 1.0,
        base_qty: int = 8,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.gamma = gamma
        self.kappa = kappa
        self.horizon_tau = horizon_tau
        self.base_qty = base_qty
        self._prev_mid_ticks: Optional[float] = None
        self._var_slow: float = 1.5

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        mid_ticks = snapshot.mid_price / max(1e-9, snapshot.tick_size)
        if self._prev_mid_ticks is not None:
            ret = mid_ticks - self._prev_mid_ticks
            if math.isfinite(ret):
                self._var_slow = 0.96 * self._var_slow + 0.04 * min(ret * ret, 900.0)
        self._prev_mid_ticks = mid_ticks

        sigma = max(0.7, math.sqrt(max(0.0, self._var_slow)))
        var = sigma * sigma
        q = float(account.inventory)

        reservation = mid_ticks - q * self.gamma * var * self.horizon_tau
        half_spread = (1.0 / self.gamma) * math.log1p(self.gamma / self.kappa) + 0.5 * self.gamma * var * self.horizon_tau
        half_spread = max(1.0, half_spread)

        bid_ticks = max(1, int(math.floor(reservation - half_spread)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation + half_spread)))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=self.base_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.base_qty,
            reason=f"vanilla_as,sig={sigma:.2f}",
        )


class PennyJumperMM(MarketMakerAgent):
    """Aggressive queue-priority jumper that improves BBO by 1 tick with mild skew."""

    def __init__(
        self,
        agent_id: str = "PennyJumperMM",
        limits: Optional[RiskLimits] = None,
        base_qty: int = 7,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.base_qty = base_qty

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        mid_ticks = snapshot.mid_price / max(1e-9, snapshot.tick_size)
        bb = snapshot.best_bid_ticks
        ba = snapshot.best_ask_ticks

        inv_skew = int(round(account.inventory * 0.05))
        if bb is not None and ba is not None and (ba - bb) >= 3:
            bid_ticks = max(1, bb + 1 - max(0, inv_skew))
            ask_ticks = max(bid_ticks + 1, ba - 1 - min(0, inv_skew))
        else:
            bid_ticks = max(1, int(math.floor(mid_ticks - 1 - max(0, inv_skew))))
            ask_ticks = max(bid_ticks + 1, int(math.ceil(mid_ticks + 1 - min(0, inv_skew))))

        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=self.base_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.base_qty,
            reason="penny_jumper",
        )


class AggressiveASMM(MarketMakerAgent):
    """Competitive rival Avellaneda-Stoikov agent with fast volatility and microprice skew."""

    def __init__(
        self,
        agent_id: str = "AggressiveASMM",
        limits: Optional[RiskLimits] = None,
        gamma: float = 0.025,
        kappa: float = 1.35,
        base_qty: int = 8,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.gamma = gamma
        self.kappa = kappa
        self.base_qty = base_qty
        self._prev_mid: Optional[float] = None
        self._var_fast: float = 1.0

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        tick = max(1e-9, snapshot.tick_size)
        mid_ticks = snapshot.mid_price / tick
        micro_ticks = snapshot.microprice / tick
        if self._prev_mid is not None:
            ret = mid_ticks - self._prev_mid
            if math.isfinite(ret):
                self._var_fast = 0.85 * self._var_fast + 0.15 * min(ret * ret, 900.0)
        self._prev_mid = mid_ticks

        sigma = max(0.65, math.sqrt(max(0.0, self._var_fast)))
        fair = 0.5 * mid_ticks + 0.5 * micro_ticks
        q = float(account.inventory)
        reservation = fair - max(-15.0, min(15.0, q * self.gamma * sigma * sigma))
        half_spread = max(1.0, (1.0 / self.gamma) * math.log1p(self.gamma / self.kappa) + 0.5 * self.gamma * sigma * sigma)

        bid_ticks = max(1, int(math.floor(reservation - half_spread)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation + half_spread)))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=self.base_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.base_qty,
            reason=f"agg_as,sig={sigma:.2f}",
        )


class PredatoryBaiterMM(MarketMakerAgent):
    """Predatory competitor exploiting L1 book imbalance and widening aggressively on fills."""

    def __init__(
        self,
        agent_id: str = "PredatoryBaiterMM",
        limits: Optional[RiskLimits] = None,
        base_qty: int = 7,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.base_qty = base_qty

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        tick = max(1e-9, snapshot.tick_size)
        mid_ticks = snapshot.mid_price / tick
        qb = max(1, snapshot.best_bid_qty)
        qa = max(1, snapshot.best_ask_qty)
        imb = (qb - qa) / float(qb + qa)

        # Skew sharply with L1 imbalance and shade away from heavy side
        lean = 1.6 * imb - 0.08 * float(account.inventory)
        center = mid_ticks + max(-10.0, min(10.0, lean))
        bid_ticks = max(1, int(math.floor(center - (1.0 if imb > 0.2 else 2.0))))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(center + (1.0 if imb < -0.2 else 2.0))))

        bid_qty = max(1, int(round(self.base_qty * (1.2 if imb > 0 else 0.7))))
        ask_qty = max(1, int(round(self.base_qty * (1.2 if imb < 0 else 0.7))))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=f"baiter,imb={imb:+.2f}",
        )


class LatencyArbMM(MarketMakerAgent):
    """Short-horizon momentum/latency-arbitrage rival exploiting stale passive quotes."""

    def __init__(
        self,
        agent_id: str = "LatencyArbMM",
        limits: Optional[RiskLimits] = None,
        base_qty: int = 8,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.base_qty = base_qty
        self._m1: Optional[float] = None
        self._m2: Optional[float] = None

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        tick = max(1e-9, snapshot.tick_size)
        mid = snapshot.mid_price / tick
        momentum = (mid - self._m2) if self._m2 is not None else 0.0
        self._m2 = self._m1
        self._m1 = mid

        # Lean aggressively in momentum direction + inventory unwind
        lean = max(-12.0, min(12.0, 0.7 * momentum - 0.06 * float(account.inventory)))
        center = mid + lean
        half = 1.5 if abs(momentum) < 1.5 else 2.5

        bid_ticks = max(1, int(math.floor(center - half)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(center + half)))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=self.base_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.base_qty,
            reason=f"lat_arb,mom={momentum:+.2f}",
        )
