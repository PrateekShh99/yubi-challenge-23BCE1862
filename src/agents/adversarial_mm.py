"""Adversarial-resilient Avellaneda-Stoikov market-making agent with VPIN/OFI defense."""

from __future__ import annotations

from collections import deque
import math
from typing import Deque, Optional, Tuple

from src.agents.base import MarketMakerAgent
from src.agents.signals import MicrostructureSignalEngine, SignalState
from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits


class AdversarialMM(MarketMakerAgent):
    """Adversarial Market-Making Agent combining Avellaneda-Stoikov inventory control
    with online VPIN/OFI toxicity defense, BBO queue-aware stepping, and closed-loop
    self-markout calibration.

    Core formulation:
    1. Dynamic risk aversion (with inventory-age urgency):
       gamma_eff = gamma_0 * (1 + 1.8 * (q / Q_max)^2) * (1 + 2.4 * vpin) * age_mult
    2. Reservation price with probe-resistant informed-flow drift lean:
       r_t = fair_t - clip(q * gamma_eff * sigma_t^2 * tau) + drift_lean
    3. Optimal Avellaneda-Stoikov half-spread + closed-loop own-markout multiplier:
       delta_base = max(min_vol_spread, as_half) * markout_spread_mult
    4. Regime-gated BBO queue stepping (step inside in calm, hide behind herd in toxic).
    5. Inventory & toxicity size shading with panic-side quote pulling.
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

        # Closed-loop dual-horizon (5t + 15t) own-fill markout feedback & inventory-age tracking
        self._pending_markouts: Deque[Tuple[int, int, float]] = deque(maxlen=64)
        self._pending_markouts_15: Deque[Tuple[int, int, float]] = deque(maxlen=128)
        self._own_markout_ewma: float = 0.0
        self._own_markout_15_ewma: float = 0.0
        self._markout_spread_mult: float = 1.0
        self._own_vol_ewma: float = 2.0
        self._mkt_vol_ewma: float = 15.0
        self._inv_hold_steps: int = 0
        self._prev_inv_sign: int = 0

    def _update_closed_loop_calibration(
        self, snapshot: BookSnapshot, mid_ticks: float, inv: int, vpin: float
    ) -> None:
        tick = snapshot.tick_size if snapshot.tick_size > 0 else 0.01

        # Inventory holding age tracking
        inv_sign = 1 if inv > 0 else (-1 if inv < 0 else 0)
        if inv_sign != 0 and inv_sign == self._prev_inv_sign:
            self._inv_hold_steps = min(200, self._inv_hold_steps + 1)
        else:
            self._inv_hold_steps = 0
        self._prev_inv_sign = inv_sign

        # Record own maker fills & fill-share from public trade tape
        own_step_vol = 0.0
        mkt_step_vol = 0.0
        for tr in snapshot.recent_trades:
            q = float(max(0, tr.qty))
            mkt_step_vol += q
            if tr.maker_id == self.agent_id:
                own_step_vol += q
                maker_sign = -tr.aggressor_side.sign
                entry = (tr.timestamp, maker_sign, tr.price / tick)
                self._pending_markouts.append(entry)
                self._pending_markouts_15.append(entry)

        self._own_vol_ewma = 0.90 * self._own_vol_ewma + 0.10 * own_step_vol
        self._mkt_vol_ewma = 0.90 * self._mkt_vol_ewma + 0.10 * max(1.0, mkt_step_vol)
        fill_share = self._own_vol_ewma / max(1.0, self._mkt_vol_ewma)

        # Short-horizon (5-tick) markout evaluation for immediate sniper detection
        while self._pending_markouts and (snapshot.timestamp - self._pending_markouts[0][0]) >= 5:
            _, side_sign, fill_px_ticks = self._pending_markouts.popleft()
            mk_ticks = side_sign * (mid_ticks - fill_px_ticks)
            if math.isfinite(mk_ticks):
                clamped_mk = max(-10.0, min(10.0, mk_ticks))
                self._own_markout_ewma = 0.85 * self._own_markout_ewma + 0.15 * clamped_mk

        # Medium-horizon (15-tick) markout evaluation for sustained directional waves
        while self._pending_markouts_15 and (snapshot.timestamp - self._pending_markouts_15[0][0]) >= 15:
            _, side_sign, fill_px_ticks = self._pending_markouts_15.popleft()
            mk15_ticks = side_sign * (mid_ticks - fill_px_ticks)
            if math.isfinite(mk15_ticks):
                clamped_15 = max(-15.0, min(15.0, mk15_ticks))
                self._own_markout_15_ewma = 0.85 * self._own_markout_15_ewma + 0.15 * clamped_15

        # Self-calibrate spread multiplier from worst-case dual-horizon markout & fill share
        effective_mk = min(self._own_markout_ewma, 0.70 * self._own_markout_15_ewma)
        if effective_mk < -0.10:
            self._markout_spread_mult = min(1.80, 1.0 + 0.65 * (-effective_mk - 0.10))
        elif effective_mk > 0.25 or (fill_share < 0.07 and effective_mk > 0.05 and vpin < 0.38):
            self._markout_spread_mult = max(0.85, 1.0 - 0.20 * max(0.0, effective_mk - 0.05))
        else:
            self._markout_spread_mult = 1.0

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        sig = self.signals.update(snapshot)
        self.last_signal = sig
        self._update_closed_loop_calibration(snapshot, sig.mid_ticks, account.inventory, sig.vpin)

        q = float(account.inventory)
        max_inv = float(max(1, self.limits.max_inventory))
        inv_ratio = q / max_inv

        # 1. Non-linear risk aversion scaling with inventory^2, VPIN, wave decay, age & EOD flatten
        age_mult = 1.0 + min(0.75, 0.012 * self._inv_hold_steps)
        wave_mult = 1.0 + min(0.85, 0.55 * max(0.0, -self._own_markout_15_ewma - 0.10))
        eod_mult = 1.0
        if snapshot.remaining_steps is not None and 0 < snapshot.remaining_steps <= 25 and account.inventory != 0:
            eod_mult = 1.0 + 2.5 * (1.0 - snapshot.remaining_steps / 25.0)
        gamma_eff = max(
            1e-4,
            self.base_gamma * (1.0 + 1.8 * inv_ratio * inv_ratio) * (1.0 + 2.4 * sig.vpin) * age_mult * wave_mult * eod_mult,
        )

        sigma = sig.sigma_ticks
        var = sigma * sigma

        # 2. Avellaneda-Stoikov inventory reservation skew + probe-resistant drift lean
        inv_skew = q * gamma_eff * var * self.horizon_tau
        max_skew = min(18.0, float(self.limits.max_quote_skew_ticks))
        inv_skew = max(-max_skew, min(max_skew, inv_skew))

        step_vol = sum(tr.qty for tr in snapshot.recent_trades)
        probe_damp = 0.35 if step_vol <= 2 else 1.0
        drift_lean = (
            probe_damp
            * self.skew_coef
            * (0.55 * sig.ofi_norm + 0.45 * sig.vpin * sig.toxic_direction)
            * max(1.0, sigma)
        )
        reservation = sig.fair_ticks - inv_skew + drift_lean

        # 3. Fee-aware optimal half-spread + closed-loop markout calibration
        fee_ticks = max(0.0, (snapshot.maker_fee_bps / 10_000.0) * sig.mid_ticks)
        fee_floor = fee_ticks + (0.30 if fee_ticks > 0.0 else 0.0)
        as_half_spread = (1.0 / gamma_eff) * math.log1p(gamma_eff / max(0.1, sig.kappa)) + 0.5 * gamma_eff * var * self.horizon_tau
        min_vol_spread = max(1.0, fee_floor, 0.72 * sigma)
        base_half = max(min_vol_spread, as_half_spread * self._markout_spread_mult)

        # Asymmetric directional toxicity protection
        ask_tox = max(0.0, sig.toxic_direction) * (0.45 + 0.75 * sig.vpin)
        bid_tox = max(0.0, -sig.toxic_direction) * (0.45 + 0.75 * sig.vpin)

        tox_mult = 1.0 + self.tox_widen_coef * max(0.0, sig.vpin - 0.34)
        delta_bid = max(fee_floor, base_half * tox_mult * (1.0 + self.asym_widen_coef * bid_tox))
        delta_ask = max(fee_floor, base_half * tox_mult * (1.0 + self.asym_widen_coef * ask_tox))

        max_half = 0.5 * float(self.limits.max_spread_ticks)
        delta_bid = min(max_half, delta_bid)
        delta_ask = min(max_half, delta_ask)

        bid_ticks: Optional[int] = max(1, int(math.floor(reservation - delta_bid)))
        ask_ticks: Optional[int] = max(bid_ticks + self.limits.min_spread_ticks, int(math.ceil(reservation + delta_ask)))

        # 4. Regime-gated BBO queue awareness ("join/step inside in calm, hide behind herd in toxic")
        bb = snapshot.best_bid_ticks
        ba = snapshot.best_ask_ticks
        safe_edge = max(1.0 + fee_ticks, fee_floor, 0.78 * sigma)
        if sig.vpin < 0.36 and sigma < 1.35 and self._own_markout_ewma >= -0.05 and self._own_markout_15_ewma >= -0.15 and bb is not None and ba is not None:
            if (ba - bb) >= 3:
                if (reservation - (bb + 1)) >= safe_edge and bid_ticks is not None and bid_ticks < bb + 1:
                    bid_ticks = bb + 1
                if ((ba - 1) - reservation) >= safe_edge and ask_ticks is not None and ask_ticks > ba - 1:
                    ask_ticks = max(bid_ticks + 1 if bid_ticks is not None else 2, ba - 1)
        elif sig.vpin >= 0.48 and bb is not None and ba is not None:
            # Hide behind aggressive bots on the threatened side during toxic surges
            if bid_tox > 0.25 and bid_ticks is not None and bid_ticks >= bb:
                bid_ticks = max(1, bb - 1)
            if ask_tox > 0.25 and ask_ticks is not None and ask_ticks <= ba:
                ask_ticks = max((bid_ticks + 1) if bid_ticks is not None else 2, ba + 1)

        # 5. Inventory-aware & toxicity-aware quote size shading
        inv_scale_bid = max(0.15, 1.0 - max(0.0, inv_ratio))
        inv_scale_ask = max(0.15, 1.0 - max(0.0, -inv_ratio))

        tox_scale_bid = max(0.15, 1.0 - 0.75 * bid_tox - 0.35 * max(0.0, sig.vpin - 0.55))
        tox_scale_ask = max(0.15, 1.0 - 0.75 * ask_tox - 0.35 * max(0.0, sig.vpin - 0.55))

        bid_qty = max(1, int(round(self.base_qty * inv_scale_bid * tox_scale_bid)))
        ask_qty = max(1, int(round(self.base_qty * inv_scale_ask * tox_scale_ask)))

        # 6. Panic defense, soft-cap fade & end-of-round flatten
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

        if sig.sigma_ticks > 2.2:
            soft_cap = int(0.60 * self.limits.max_inventory)
            if account.inventory >= soft_cap:
                bid_ticks = None
                bid_qty = 0
            elif account.inventory <= -soft_cap:
                ask_ticks = None
                ask_qty = 0

        if snapshot.remaining_steps is not None and 0 < snapshot.remaining_steps <= 10:
            if account.inventory >= 3:
                bid_ticks = None
                bid_qty = 0
            elif account.inventory <= -3:
                ask_ticks = None
                ask_qty = 0

        reason = f"vpin={sig.vpin:.2f},mk={self._own_markout_ewma:+.2f},sig={sigma:.2f}"
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=reason,
        )
