"""Frozen Phase 2 reference implementation (commit bc51a7f) for direct before-vs-after benchmarking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

from src.agents.base import MarketMakerAgent
from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits, Side


@dataclass(frozen=True, slots=True)
class _Phase2SignalState:
    mid_ticks: float
    fair_ticks: float
    sigma_ticks: float
    ofi_norm: float
    vpin: float
    toxic_direction: float
    kappa: float
    cancel_spike_ratio: float


class _Phase2SignalEngine:
    """Exact Phase 2 EWMA volatility, microprice, OFI, and VPIN engine."""

    def __init__(
        self,
        alpha_vol_fast: float = 0.22,
        alpha_vol_slow: float = 0.04,
        alpha_ofi: float = 0.28,
        alpha_cancel: float = 0.08,
        vpin_bucket_vol: float = 24.0,
        vpin_n_buckets: int = 10,
        min_sigma_ticks: float = 0.6,
    ) -> None:
        self.alpha_vol_fast = alpha_vol_fast
        self.alpha_vol_slow = alpha_vol_slow
        self.alpha_ofi = alpha_ofi
        self.alpha_cancel = alpha_cancel
        self.vpin_bucket_vol = max(1.0, float(vpin_bucket_vol))
        self.vpin_n_buckets = max(2, int(vpin_n_buckets))
        self.min_sigma_ticks = min_sigma_ticks

        self._prev_mid_ticks: Optional[float] = None
        self._var_fast: float = min_sigma_ticks**2
        self._var_slow: float = min_sigma_ticks**2

        self._ofi_ewma: float = 0.0
        self._vol_ewma: float = 10.0
        self._cancel_ewma: float = 4.0

        self._buckets: Deque[float] = deque(maxlen=self.vpin_n_buckets)
        self._bucket_buy: float = 0.0
        self._bucket_sell: float = 0.0
        self._toxic_dir_ewma: float = 0.0

    def update(self, snapshot: BookSnapshot) -> _Phase2SignalState:
        tick = snapshot.tick_size if snapshot.tick_size > 0 else 0.01
        raw_mid = snapshot.mid_price / tick
        if not math.isfinite(raw_mid) or raw_mid <= 0:
            raw_mid = self._prev_mid_ticks if self._prev_mid_ticks is not None else 100.0 / tick

        raw_micro = snapshot.microprice / tick
        if not math.isfinite(raw_micro) or raw_micro <= 0:
            raw_micro = raw_mid

        cancels = float(max(0, snapshot.cancel_count_step))
        cancel_spike_ratio = cancels / max(1.0, self._cancel_ewma)
        self._cancel_ewma = (1.0 - self.alpha_cancel) * self._cancel_ewma + self.alpha_cancel * cancels

        micro_weight = 0.45 if cancel_spike_ratio < 1.65 else 0.12
        micro_delta = max(-1.5, min(1.5, raw_micro - raw_mid))
        fair_ticks = raw_mid + micro_weight * micro_delta

        if self._prev_mid_ticks is not None:
            ret_ticks = raw_mid - self._prev_mid_ticks
            if math.isfinite(ret_ticks):
                sq = min(ret_ticks * ret_ticks, 2500.0)
                self._var_fast = (1.0 - self.alpha_vol_fast) * self._var_fast + self.alpha_vol_fast * sq
                self._var_slow = (1.0 - self.alpha_vol_slow) * self._var_slow + self.alpha_vol_slow * sq
        self._prev_mid_ticks = raw_mid

        blended_var = max(self._var_fast, 0.65 * self._var_slow + 0.35 * self._var_fast)
        sigma_ticks = max(self.min_sigma_ticks, math.sqrt(max(0.0, blended_var)))

        step_buy = 0.0
        step_sell = 0.0
        for tr in snapshot.recent_trades:
            q = float(max(0, tr.qty))
            if tr.aggressor_side is Side.BUY:
                step_buy += q
            else:
                step_sell += q

        signed_vol = step_buy - step_sell
        total_vol = step_buy + step_sell

        self._ofi_ewma = (1.0 - self.alpha_ofi) * self._ofi_ewma + self.alpha_ofi * signed_vol
        self._vol_ewma = (1.0 - self.alpha_ofi) * self._vol_ewma + self.alpha_ofi * max(1.0, total_vol)
        ofi_norm = max(-1.0, min(1.0, self._ofi_ewma / max(1.0, self._vol_ewma)))

        self._ingest_vpin_volume(step_buy, step_sell)

        bucket_vpin = sum(self._buckets) / len(self._buckets) if self._buckets else 0.25
        instant_tox = 0.0
        if total_vol >= 8.0:
            imb_ratio = abs(signed_vol) / total_vol
            vol_surge = min(1.0, total_vol / max(12.0, 2.0 * self._vol_ewma))
            instant_tox = imb_ratio * vol_surge

        vpin = max(0.0, min(1.0, max(bucket_vpin, 0.75 * instant_tox + 0.25 * bucket_vpin)))

        if total_vol > 0:
            step_dir = signed_vol / total_vol
            self._toxic_dir_ewma = 0.65 * self._toxic_dir_ewma + 0.35 * step_dir
        else:
            self._toxic_dir_ewma *= 0.90
        toxic_direction = max(-1.0, min(1.0, 0.55 * ofi_norm + 0.45 * self._toxic_dir_ewma))
        kappa = max(0.30, min(2.20, 1.35 / max(0.75, sigma_ticks * (1.0 + 0.9 * vpin))))

        return _Phase2SignalState(
            mid_ticks=raw_mid,
            fair_ticks=fair_ticks,
            sigma_ticks=sigma_ticks,
            ofi_norm=ofi_norm,
            vpin=vpin,
            toxic_direction=toxic_direction,
            kappa=kappa,
            cancel_spike_ratio=cancel_spike_ratio,
        )

    def _ingest_vpin_volume(self, buy_vol: float, sell_vol: float) -> None:
        total = buy_vol + sell_vol
        if total <= 0.0:
            return
        buy_frac = buy_vol / total
        sell_frac = sell_vol / total
        remaining = total
        while remaining > 1e-9:
            cur_total = self._bucket_buy + self._bucket_sell
            space = self.vpin_bucket_vol - cur_total
            take = min(remaining, space)
            self._bucket_buy += take * buy_frac
            self._bucket_sell += take * sell_frac
            remaining -= take
            if self._bucket_buy + self._bucket_sell >= self.vpin_bucket_vol - 1e-9:
                denom = self._bucket_buy + self._bucket_sell
                imb = abs(self._bucket_buy - self._bucket_sell) / max(1e-9, denom)
                self._buckets.append(imb)
                self._bucket_buy = 0.0
                self._bucket_sell = 0.0


class AdversarialMM_Phase2(MarketMakerAgent):
    """Preserved Phase 2 agent (commit bc51a7f) used as an ablation & benchmark rival."""

    def __init__(
        self,
        agent_id: str = "AdversarialMM_Phase2",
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
        self.signals = _Phase2SignalEngine()
        self.last_signal: Optional[_Phase2SignalState] = None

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
        inv_sign = 1 if inv > 0 else (-1 if inv < 0 else 0)
        if inv_sign != 0 and inv_sign == self._prev_inv_sign:
            self._inv_hold_steps = min(200, self._inv_hold_steps + 1)
        else:
            self._inv_hold_steps = 0
        self._prev_inv_sign = inv_sign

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

        while self._pending_markouts and (snapshot.timestamp - self._pending_markouts[0][0]) >= 5:
            _, side_sign, fill_px_ticks = self._pending_markouts.popleft()
            mk_ticks = side_sign * (mid_ticks - fill_px_ticks)
            if math.isfinite(mk_ticks):
                clamped_mk = max(-10.0, min(10.0, mk_ticks))
                self._own_markout_ewma = 0.85 * self._own_markout_ewma + 0.15 * clamped_mk

        while self._pending_markouts_15 and (snapshot.timestamp - self._pending_markouts_15[0][0]) >= 15:
            _, side_sign, fill_px_ticks = self._pending_markouts_15.popleft()
            mk15_ticks = side_sign * (mid_ticks - fill_px_ticks)
            if math.isfinite(mk15_ticks):
                clamped_15 = max(-15.0, min(15.0, mk15_ticks))
                self._own_markout_15_ewma = 0.85 * self._own_markout_15_ewma + 0.15 * clamped_15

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

        fee_ticks = max(0.0, (snapshot.maker_fee_bps / 10_000.0) * sig.mid_ticks)
        fee_floor = fee_ticks + (0.30 if fee_ticks > 0.0 else 0.0)
        as_half_spread = (1.0 / gamma_eff) * math.log1p(gamma_eff / max(0.1, sig.kappa)) + 0.5 * gamma_eff * var * self.horizon_tau
        min_vol_spread = max(1.0, fee_floor, 0.72 * sigma)
        base_half = max(min_vol_spread, as_half_spread * self._markout_spread_mult)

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
            if bid_tox > 0.25 and bid_ticks is not None and bid_ticks >= bb:
                bid_ticks = max(1, bb - 1)
            if ask_tox > 0.25 and ask_ticks is not None and ask_ticks <= ba:
                ask_ticks = max((bid_ticks + 1) if bid_ticks is not None else 2, ba + 1)

        inv_scale_bid = max(0.15, 1.0 - max(0.0, inv_ratio))
        inv_scale_ask = max(0.15, 1.0 - max(0.0, -inv_ratio))

        tox_scale_bid = max(0.15, 1.0 - 0.75 * bid_tox - 0.35 * max(0.0, sig.vpin - 0.55))
        tox_scale_ask = max(0.15, 1.0 - 0.75 * ask_tox - 0.35 * max(0.0, sig.vpin - 0.55))

        bid_qty = max(1, int(round(self.base_qty * inv_scale_bid * tox_scale_bid)))
        ask_qty = max(1, int(round(self.base_qty * inv_scale_ask * tox_scale_ask)))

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

        reason = f"p2_vpin={sig.vpin:.2f},mk={self._own_markout_ewma:+.2f},sig={sigma:.2f}"
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=reason,
        )
