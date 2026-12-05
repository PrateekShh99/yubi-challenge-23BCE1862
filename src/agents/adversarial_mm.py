"""Adversarial-resilient Avellaneda-Stoikov market-making agent with VPIN/OFI defense."""

from __future__ import annotations

import math
from typing import Optional

from src.agents.base import MarketMakerAgent
from src.agents.signals import MicrostructureSignalEngine, SignalState
from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits


class AdversarialMM(MarketMakerAgent):
    """Adversarial Market-Making Agent combining Avellaneda-Stoikov inventory control
    with online VPIN toxicity widening, directional OFI skew, and size shading.

    Core formulation:
    1. Dynamic risk aversion:
       gamma_eff = gamma_0 * (1 + 1.8 * (q / Q_max)^2) * (1 + 2.4 * vpin)
    2. Reservation price with informed-flow drift lean:
       r_t = fair_t - q * gamma_eff * sigma_t^2 * tau + drift_lean
    3. Optimal Avellaneda-Stoikov half-spread + asymmetric toxicity buffer:
       delta_base = (1 / gamma_eff) * ln(1 + gamma_eff / kappa) + 0.5 * gamma_eff * sigma_t^2 * tau
       delta_bid = delta_base * (1 + tox_widen * vpin) * (1 + asym_widen * bid_toxicity)
       delta_ask = delta_base * (1 + tox_widen * vpin) * (1 + asym_widen * ask_toxicity)
    4. Inventory & toxicity size shading on threatened side.
    """

    def __init__(
        self,
        agent_id: str = "AdversarialMM",
        limits: Optional[RiskLimits] = None,
        base_gamma: float = 0.035,
        horizon_tau: float = 1.0,
        base_qty: int = 8,
        tox_widen_coef: float = 2.1,
        asym_widen_coef: float = 1.85,
        skew_coef: float = 0.95,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        self.base_gamma = base_gamma
        self.horizon_tau = horizon_tau
        self.base_qty = base_qty
        self.tox_widen_coef = tox_widen_coef
        self.asym_widen_coef = asym_widen_coef
        self.skew_coef = skew_coef
        self.signals = MicrostructureSignalEngine()
        self.last_signal: Optional[SignalState] = None

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        sig = self.signals.update(snapshot)
        self.last_signal = sig

        q = float(account.inventory)
        max_inv = float(max(1, self.limits.max_inventory))
        inv_ratio = q / max_inv

        # 1. Non-linear risk aversion scaling with inventory squared and VPIN toxicity
        gamma_eff = max(
            1e-4,
            self.base_gamma * (1.0 + 1.8 * inv_ratio * inv_ratio) * (1.0 + 2.4 * sig.vpin),
        )

        sigma = sig.sigma_ticks
        var = sigma * sigma

        # 2. Avellaneda-Stoikov inventory reservation skew + informed-flow drift lean
        inv_skew = q * gamma_eff * var * self.horizon_tau
        max_skew = min(18.0, float(self.limits.max_quote_skew_ticks))
        inv_skew = max(-max_skew, min(max_skew, inv_skew))

        drift_lean = (
            self.skew_coef * (0.55 * sig.ofi_norm + 0.45 * sig.vpin * sig.toxic_direction) * max(1.0, sigma)
        )
        reservation = sig.fair_ticks - inv_skew + drift_lean

        # 3. Optimal base half-spread
        as_half_spread = (1.0 / gamma_eff) * math.log1p(gamma_eff / max(0.1, sig.kappa)) + 0.5 * gamma_eff * var * self.horizon_tau
        # Floor spread at volatility-scaled minimum to stay competitive in calm regimes yet safe in vol spikes
        min_vol_spread = max(1.0, 0.72 * sigma)
        base_half = max(min_vol_spread, as_half_spread)

        # Asymmetric directional toxicity protection:
        # positive toxic_direction => buyers sweeping asks => widen ask & reduce ask size
        # negative toxic_direction => sellers sweeping bids => widen bid & reduce bid size
        ask_tox = max(0.0, sig.toxic_direction) * (0.45 + 0.75 * sig.vpin)
        bid_tox = max(0.0, -sig.toxic_direction) * (0.45 + 0.75 * sig.vpin)

        tox_mult = 1.0 + self.tox_widen_coef * max(0.0, sig.vpin - 0.34)
        delta_bid = base_half * tox_mult * (1.0 + self.asym_widen_coef * bid_tox)
        delta_ask = base_half * tox_mult * (1.0 + self.asym_widen_coef * ask_tox)

        # Clamp spreads inside configured bounds
        max_half = 0.5 * float(self.limits.max_spread_ticks)
        delta_bid = min(max_half, delta_bid)
        delta_ask = min(max_half, delta_ask)

        bid_ticks = max(1, int(math.floor(reservation - delta_bid)))
        ask_ticks = max(bid_ticks + self.limits.min_spread_ticks, int(math.ceil(reservation + delta_ask)))

        # 4. Inventory-aware & toxicity-aware quote size shading
        inv_scale_bid = max(0.15, 1.0 - max(0.0, inv_ratio))
        inv_scale_ask = max(0.15, 1.0 - max(0.0, -inv_ratio))

        tox_scale_bid = max(0.15, 1.0 - 0.75 * bid_tox - 0.35 * max(0.0, sig.vpin - 0.55))
        tox_scale_ask = max(0.15, 1.0 - 0.75 * ask_tox - 0.35 * max(0.0, sig.vpin - 0.55))

        bid_qty = max(1, int(round(self.base_qty * inv_scale_bid * tox_scale_bid)))
        ask_qty = max(1, int(round(self.base_qty * inv_scale_ask * tox_scale_ask)))

        # Extreme panic defense: pull the toxic inventory-increasing side completely
        # when one-sided toxic flow is confirmed and inventory already leans that way.
        if sig.vpin >= 0.68 and bid_tox >= 0.50 and account.inventory >= 5:
            bid_ticks = None
            bid_qty = 0
        elif sig.vpin >= 0.78 and bid_tox >= 0.60:
            bid_ticks = None
            bid_qty = 0

        if sig.vpin >= 0.68 and ask_tox >= 0.50 and account.inventory <= -5:
            ask_ticks = None
            ask_qty = 0
        elif sig.vpin >= 0.78 and ask_tox >= 0.60:
            ask_ticks = None
            ask_qty = 0

        # Inventory soft-cap fade: stop adding to position past 65% of max_inventory during volatile regimes
        if sig.sigma_ticks > 2.2:
            soft_cap = int(0.60 * self.limits.max_inventory)
            if account.inventory >= soft_cap:
                bid_ticks = None
                bid_qty = 0
            elif account.inventory <= -soft_cap:
                ask_ticks = None
                ask_qty = 0

        reason = f"vpin={sig.vpin:.2f},ofi={sig.ofi_norm:+.2f},sig={sigma:.2f}"
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=reason,
        )
