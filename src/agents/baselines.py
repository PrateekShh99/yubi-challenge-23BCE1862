"""Competing baseline market-making agents for head-to-head tournament evaluation."""

from __future__ import annotations

import math
from typing import Optional

from src.agents.base import MarketMakerAgent
from src.agents.phase2_mm import AdversarialMM_Phase2
from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits, Side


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


class KalmanSkewRival(MarketMakerAgent):
    """Competitor archetype: 1D Kalman microprice trend + symmetric AS + raw VPIN widening.

    Models common top Problem 3 public implementations (Kalman + OFI + VPIN) without
    ex-own VAMP_3 stripping, signed Kyle/Hawkes decomposition, or per-side logit gating.
    """

    def __init__(
        self,
        agent_id: str = "KalmanSkewRival",
        limits: Optional[RiskLimits] = None,
        gamma: float = 0.032,
        kappa: float = 1.20,
        base_qty: int = 8,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.gamma = gamma
        self.kappa = kappa
        self.base_qty = base_qty
        self._x_fair: Optional[float] = None
        self._p_var: float = 1.0
        self._var_ewma: float = 1.1
        self._ofi_ewma: float = 0.0
        self._vol_ewma: float = 10.0

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        tick = max(1e-9, snapshot.tick_size)
        mid = snapshot.mid_price / tick
        micro = snapshot.microprice / tick
        obs = 0.55 * mid + 0.45 * micro
        if self._x_fair is None:
            self._x_fair = obs
        else:
            ret = mid - self._x_fair
            if math.isfinite(ret):
                self._var_ewma = 0.90 * self._var_ewma + 0.10 * min(ret * ret, 400.0)
            p_pred = self._p_var + 0.35
            r_meas = max(0.25, 0.4 * self._var_ewma)
            gain = p_pred / (p_pred + r_meas)
            self._x_fair = self._x_fair + gain * (obs - self._x_fair)
            self._p_var = (1.0 - gain) * p_pred

        buy_v = sum(tr.qty for tr in snapshot.recent_trades if tr.aggressor_side is Side.BUY)
        sell_v = sum(tr.qty for tr in snapshot.recent_trades if tr.aggressor_side is Side.SELL)
        tot_v = float(buy_v + sell_v)
        self._ofi_ewma = 0.72 * self._ofi_ewma + 0.28 * float(buy_v - sell_v)
        self._vol_ewma = 0.72 * self._vol_ewma + 0.28 * max(1.0, tot_v)
        ofi_n = max(-1.0, min(1.0, self._ofi_ewma / max(1.0, self._vol_ewma)))
        raw_imb = abs(buy_v - sell_v) / tot_v if tot_v > 0 else 0.15

        sigma = max(0.60, math.sqrt(max(0.0, self._var_ewma)))
        q = float(account.inventory)
        reservation = self._x_fair - max(-16.0, min(16.0, q * self.gamma * sigma * sigma)) + 0.75 * ofi_n * sigma
        half_base = (1.0 / self.gamma) * math.log1p(self.gamma / self.kappa) + 0.5 * self.gamma * sigma * sigma
        half_spread = max(1.0, half_base * (1.0 + 1.35 * max(0.0, raw_imb - 0.25)))

        bid_ticks = max(1, int(math.floor(reservation - half_spread)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation + half_spread)))
        inv_r = q / max(1.0, float(self.limits.max_inventory))
        bid_qty = max(1, int(round(self.base_qty * max(0.2, 1.0 - max(0.0, inv_r)))))
        ask_qty = max(1, int(round(self.base_qty * max(0.2, 1.0 - max(0.0, -inv_r)))))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=f"kalman_rival,ofi={ofi_n:+.2f}",
        )


class GLFTBetaRival(MarketMakerAgent):
    """Competitor archetype: closed-form GLFT c1/c2 + exponential inventory fade.

    Models published academic GLFT/Poisson implementations lacking signed Kyle lambda,
    ex-own median-clipped VAMP_3, or action-independent directional toxicity calibration.
    """

    def __init__(
        self,
        agent_id: str = "GLFTBetaRival",
        limits: Optional[RiskLimits] = None,
        gamma: float = 0.04,
        kappa: float = 1.25,
        arrival_a: float = 0.35,
        base_qty: int = 8,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.gamma = gamma
        self.kappa = kappa
        self.arrival_a = arrival_a
        self.base_qty = base_qty
        self._prev_mid: Optional[float] = None
        self._var: float = 1.2
        self._hawkes: float = 0.0

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        tick = max(1e-9, snapshot.tick_size)
        mid = snapshot.mid_price / tick
        if self._prev_mid is not None:
            ret = mid - self._prev_mid
            if math.isfinite(ret):
                self._var = 0.88 * self._var + 0.12 * min(ret * ret, 400.0)
        self._prev_mid = mid

        signed_n = sum(tr.aggressor_side.sign * tr.qty for tr in snapshot.recent_trades)
        self._hawkes = 0.80 * self._hawkes + 0.20 * float(signed_n)

        sigma = max(0.60, math.sqrt(max(0.0, self._var)))
        x = self.gamma / max(0.15, self.kappa)
        c1 = (1.0 / self.gamma) * math.log1p(x)
        glft_factor = math.e if x < 1e-9 else math.exp((1.0 / x + 1.0) * math.log1p(x))
        c2 = math.sqrt(max(0.0, (self.gamma / (2.0 * self.arrival_a * self.kappa)) * glft_factor)) * sigma

        q = float(account.inventory)
        half = max(1.0, c1 + 0.5 * abs(c2) * 0.4 + 0.18 * abs(self._hawkes))
        skew = max(-18.0, min(18.0, q * c2 * 0.55 - 0.12 * self._hawkes))
        fair = 0.65 * mid + 0.35 * (snapshot.microprice / tick)

        bid_ticks = max(1, int(math.floor(fair - skew - half)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(fair - skew + half)))

        inv_ratio = q / max(1.0, float(self.limits.max_inventory))
        bid_qty = max(1, int(round(self.base_qty * math.exp(-1.4 * max(0.0, inv_ratio)))))
        ask_qty = max(1, int(round(self.base_qty * math.exp(-1.4 * max(0.0, -inv_ratio)))))
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=f"glft_rival,c2={c2:.2f}",
        )


__all__ = [
    "AdversarialMM_Phase2",
    "AggressiveASMM",
    "GLFTBetaRival",
    "KalmanSkewRival",
    "LatencyArbMM",
    "NaiveSymmetricMM",
    "PennyJumperMM",
    "PredatoryBaiterMM",
    "VanillaASMM",
]
