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
