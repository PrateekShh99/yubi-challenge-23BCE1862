"""Phase 3 Adversarial-Resilient Market-Making Agent (GLFT + Kalman + Logit + Order FSM)."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

from src.agents.base import MarketMakerAgent
from src.agents.order_manager import OrderLifecycleManager
from src.agents.signals import MicrostructureSignalEngine, SignalState
from src.engine.types import AgentAccount, BookSnapshot, Quote, RiskLimits, Side

DEFAULT_CALIBRATED_PARAMS: Dict[str, Any] = {
    "base_gamma": 0.024,
    "horizon_tau": 1.0,
    "base_qty": 8,
    "tox_widen_coef": 1.35,
    "asym_widen_coef": 2.3,
    "skew_coef": 0.85,
    "tox_margin": 0.03,
    "barrier_coef": 2.6,
    "compete_max_ticks": 2,
    "vol_lot_scale": 1.25,
    "kalman_unc_coef": 0.45,
    "benign_surplus_mult": 1.2,
    "enable_surplus_lots": True,
    "enable_tape_gm_anchor": True,
    "enable_spoof_gate": False,
    "enable_smooth_compression": True,
    "enable_reduce_only_immunity": True,
}

DEFAULT_CALIBRATED_PATH = Path(__file__).resolve().parents[2] / "config" / "calibrated.json"


def load_calibrated_params(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load calibrated parameters from JSON if present, falling back to safe defaults."""
    params = dict(DEFAULT_CALIBRATED_PARAMS)
    path = Path(config_path) if config_path is not None else DEFAULT_CALIBRATED_PATH
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw = payload.get("params", payload) if isinstance(payload, dict) else {}
            if isinstance(raw, dict):
                for key, default_val in DEFAULT_CALIBRATED_PARAMS.items():
                    if key in raw:
                        val = raw[key]
                        if isinstance(default_val, bool):
                            params[key] = bool(val)
                        elif isinstance(default_val, int):
                            params[key] = int(val)
                        else:
                            fval = float(val)
                            if math.isfinite(fval):
                                params[key] = fval
        except (OSError, ValueError, TypeError):
            pass
    return params


class AdversarialMM(MarketMakerAgent):
    """Phase 3 Adversarial Market-Making Agent combining:

    1. Ex-own median-clipped VAMP_3 + 2-state Kalman fair-value & drift filter.
    2. Signed online Kyle's lambda, bivariate Hawkes asymmetry, trade-sign autocorr,
       adaptive VPIN + z-score, and per-side calibrated logit (`score_bid`, `score_ask`)
       with baseline deadband (`score_base`) to avoid widening on balanced two-way vol.
    3. Exact log-space GLFT closed-form (`c1, c2`) using online Bayesian intensity `(A, k)`,
       quartic inventory barrier `(q/Q_max)^4`, and Kalman uncertainty premium.
    4. Dual-horizon winsorized self-markout feedback with idle decay preventing lockouts.
    5. Capped queue-aware BBO stepping, vol/toxicity lot scaling, and `OrderLifecycleManager`.
    """

    def __init__(
        self,
        agent_id: str = "AdversarialMM",
        limits: Optional[RiskLimits] = None,
        base_gamma: Optional[float] = None,
        horizon_tau: Optional[float] = None,
        base_qty: Optional[int] = None,
        tox_widen_coef: Optional[float] = None,
        asym_widen_coef: Optional[float] = None,
        skew_coef: Optional[float] = None,
        tox_margin: Optional[float] = None,
        barrier_coef: Optional[float] = None,
        compete_max_ticks: Optional[int] = None,
        vol_lot_scale: Optional[float] = None,
        kalman_unc_coef: Optional[float] = None,
        benign_surplus_mult: Optional[float] = None,
        enable_surplus_lots: Optional[bool] = None,
        enable_tape_gm_anchor: Optional[bool] = None,
        enable_spoof_gate: Optional[bool] = None,
        enable_smooth_compression: Optional[bool] = None,
        enable_reduce_only_immunity: Optional[bool] = None,
        load_calibrated: bool = True,
        config_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__(agent_id=agent_id, limits=limits or RiskLimits())
        cfg = load_calibrated_params(config_path) if load_calibrated else dict(DEFAULT_CALIBRATED_PARAMS)

        self.base_gamma: float = float(cfg["base_gamma"] if base_gamma is None else base_gamma)
        self.horizon_tau: float = float(cfg["horizon_tau"] if horizon_tau is None else horizon_tau)
        self.base_qty: int = max(1, int(cfg["base_qty"] if base_qty is None else base_qty))
        self.tox_widen_coef: float = float(cfg["tox_widen_coef"] if tox_widen_coef is None else tox_widen_coef)
        self.asym_widen_coef: float = float(cfg["asym_widen_coef"] if asym_widen_coef is None else asym_widen_coef)
        self.skew_coef: float = float(cfg["skew_coef"] if skew_coef is None else skew_coef)
        self.tox_margin: float = float(cfg["tox_margin"] if tox_margin is None else tox_margin)
        self.barrier_coef: float = float(cfg["barrier_coef"] if barrier_coef is None else barrier_coef)
        self.compete_max_ticks: int = max(0, int(cfg["compete_max_ticks"] if compete_max_ticks is None else compete_max_ticks))
        self.vol_lot_scale: float = float(cfg["vol_lot_scale"] if vol_lot_scale is None else vol_lot_scale)
        self.kalman_unc_coef: float = float(cfg["kalman_unc_coef"] if kalman_unc_coef is None else kalman_unc_coef)
        self.benign_surplus_mult: float = max(1.0, float(cfg["benign_surplus_mult"] if benign_surplus_mult is None else benign_surplus_mult))
        self.enable_surplus_lots: bool = bool(cfg["enable_surplus_lots"] if enable_surplus_lots is None else enable_surplus_lots)
        self.enable_tape_gm_anchor: bool = bool(cfg["enable_tape_gm_anchor"] if enable_tape_gm_anchor is None else enable_tape_gm_anchor)
        self.enable_spoof_gate: bool = bool(cfg["enable_spoof_gate"] if enable_spoof_gate is None else enable_spoof_gate)
        self.enable_smooth_compression: bool = bool(cfg["enable_smooth_compression"] if enable_smooth_compression is None else enable_smooth_compression)
        self.enable_reduce_only_immunity: bool = bool(cfg["enable_reduce_only_immunity"] if enable_reduce_only_immunity is None else enable_reduce_only_immunity)

        self.signals = MicrostructureSignalEngine()
        self.order_manager = OrderLifecycleManager(max_msgs_per_window=40, window_steps=10, qty_hysteresis=2)
        self.last_signal: Optional[SignalState] = None

        # Previous active quote state for ex-own reflection filtering & fill-intensity calibration
        self._last_bid_ticks: Optional[int] = None
        self._last_bid_qty: int = 0
        self._last_ask_ticks: Optional[int] = None
        self._last_ask_qty: int = 0
        self._last_mid_ticks: Optional[float] = None

        # Closed-loop dual-horizon (5t + 15t) winsorized own-fill markout feedback
        self._pending_markouts: Deque[Tuple[int, int, float]] = deque(maxlen=64)
        self._pending_markouts_15: Deque[Tuple[int, int, float]] = deque(maxlen=128)
        self._own_markout_ewma: float = 0.0
        self._own_markout_15_ewma: float = 0.0
        self._markout_spread_mult: float = 1.0
        self._own_vol_ewma: float = 2.0
        self._mkt_vol_ewma: float = 15.0
        self._inv_hold_steps: int = 0
        self._prev_inv_sign: int = 0
        self._gm_fill_offset: float = 0.0
        self._mk_eff_n: float = 0.0

    def _update_closed_loop_calibration(
        self, snapshot: BookSnapshot, mid_ticks: float, inv: int, tox_level: float
    ) -> Tuple[bool, bool]:
        tick = snapshot.tick_size if snapshot.tick_size > 0 else 0.01

        inv_sign = 1 if inv > 0 else (-1 if inv < 0 else 0)
        if inv_sign != 0 and inv_sign == self._prev_inv_sign:
            self._inv_hold_steps = min(200, self._inv_hold_steps + 1)
        else:
            self._inv_hold_steps = 0
        self._prev_inv_sign = inv_sign

        own_step_vol = 0.0
        mkt_step_vol = 0.0
        net_aggr_vol = 0.0
        got_bid_fill = False
        got_ask_fill = False
        for tr in snapshot.recent_trades:
            q = float(max(0, tr.qty))
            mkt_step_vol += q
            if tr.maker_id == self.agent_id:
                own_step_vol += q
                maker_sign = -tr.aggressor_side.sign
                net_aggr_vol += float(tr.aggressor_side.sign) * q
                if maker_sign > 0:
                    got_bid_fill = True
                else:
                    got_ask_fill = True
                entry = (tr.timestamp, maker_sign, tr.price / tick)
                self._pending_markouts.append(entry)
                self._pending_markouts_15.append(entry)

        self._gm_fill_offset = 0.88 * self._gm_fill_offset + 0.04 * net_aggr_vol
        self._gm_fill_offset = max(-3.5, min(3.5, self._gm_fill_offset))

        # Update online Bayesian intensity (A, k) with own quote exposures from previous step
        if self._last_mid_ticks is not None:
            if self._last_bid_ticks is not None and self._last_bid_qty > 0:
                self.signals.record_quote_outcome(self._last_mid_ticks - self._last_bid_ticks, got_bid_fill)
            if self._last_ask_ticks is not None and self._last_ask_qty > 0:
                self.signals.record_quote_outcome(self._last_ask_ticks - self._last_mid_ticks, got_ask_fill)

        self._own_vol_ewma = 0.90 * self._own_vol_ewma + 0.10 * own_step_vol
        self._mkt_vol_ewma = 0.90 * self._mkt_vol_ewma + 0.10 * max(1.0, mkt_step_vol)
        fill_share = self._own_vol_ewma / max(1.0, self._mkt_vol_ewma)

        matured_5 = False
        while self._pending_markouts and (snapshot.timestamp - self._pending_markouts[0][0]) >= 5:
            _, side_sign, fill_px_ticks = self._pending_markouts.popleft()
            mk_ticks = side_sign * (mid_ticks - fill_px_ticks)
            if math.isfinite(mk_ticks):
                clamped_mk = max(-6.0, min(6.0, mk_ticks))
                self._own_markout_ewma = 0.85 * self._own_markout_ewma + 0.15 * clamped_mk
                self._mk_eff_n = 0.85 * self._mk_eff_n + 1.0
                matured_5 = True

        matured_15 = False
        while self._pending_markouts_15 and (snapshot.timestamp - self._pending_markouts_15[0][0]) >= 15:
            _, side_sign, fill_px_ticks = self._pending_markouts_15.popleft()
            mk15_ticks = side_sign * (mid_ticks - fill_px_ticks)
            if math.isfinite(mk15_ticks):
                clamped_15 = max(-10.0, min(10.0, mk15_ticks))
                self._own_markout_15_ewma = 0.85 * self._own_markout_15_ewma + 0.15 * clamped_15
                matured_15 = True

        # Idle decay breaks absorbing-state lockout when agent stops filling
        idle_5 = 0.965 if self.enable_smooth_compression else 0.992
        idle_15 = 0.975 if self.enable_smooth_compression else 0.994
        if not matured_5:
            self._own_markout_ewma *= idle_5
            self._mk_eff_n *= idle_5
        if not matured_15:
            self._own_markout_15_ewma *= idle_15

        effective_mk = min(self._own_markout_ewma, 0.70 * self._own_markout_15_ewma)
        if self.enable_smooth_compression:
            mk_se = 0.90 / math.sqrt(max(1.0, self._mk_eff_n))
            widen_thresh = -0.10 - 0.35 * mk_se
            if (effective_mk < widen_thresh and self._mk_eff_n >= 2.0) or effective_mk < -0.45:
                self._markout_spread_mult = min(1.65, 1.0 + 0.60 * max(0.0, -effective_mk - 0.10))
            elif effective_mk > 0.12 or (fill_share < 0.08 and effective_mk > -0.02 and tox_level < 0.45):
                self._markout_spread_mult = max(0.84, 1.0 - 0.22 * max(0.0, effective_mk))
            else:
                self._markout_spread_mult = 1.0
        else:
            if effective_mk < -0.10:
                self._markout_spread_mult = min(1.75, 1.0 + 0.65 * (-effective_mk - 0.10))
            elif effective_mk > 0.20 or (fill_share < 0.08 and effective_mk > 0.02 and tox_level < 0.40):
                self._markout_spread_mult = max(0.84, 1.0 - 0.22 * max(0.0, effective_mk - 0.02))
            else:
                self._markout_spread_mult = 1.0

        return got_bid_fill, got_ask_fill

    def _own_quote_for_ex_own(self) -> Tuple[Optional[int], int, Optional[int], int]:
        if len(self.order_manager._orders) > 0:
            return self.order_manager.active_quote()
        return (self._last_bid_ticks, self._last_bid_qty, self._last_ask_ticks, self._last_ask_qty)

    def compute_quote(self, snapshot: BookSnapshot, account: AgentAccount) -> Quote:
        own_b_px, own_b_q, own_a_px, own_a_q = self._own_quote_for_ex_own()
        sig = self.signals.update(
            snapshot,
            own_bid_ticks=own_b_px,
            own_bid_qty=own_b_q,
            own_ask_ticks=own_a_px,
            own_ask_qty=own_a_q,
        )
        self.last_signal = sig
        self._update_closed_loop_calibration(snapshot, sig.mid_ticks, account.inventory, sig.vpin)

        q = float(account.inventory)
        max_inv = float(max(1, self.limits.max_inventory))
        inv_ratio = q / max_inv

        # 1. Separate true directional toxicity from symmetric two-way volatility
        excess_bid = max(0.0, sig.score_bid - sig.score_base - self.tox_margin)
        excess_ask = max(0.0, sig.score_ask - sig.score_base - self.tox_margin)
        dir_cluster = max(0.0, 0.55 * sig.hawkes_asym + 0.45 * max(0.0, sig.sign_autocorr) - 0.28)
        vpin_excess = max(0.0, sig.vpin - 0.36) * (0.40 + 0.90 * max(sig.hawkes_asym, min(1.0, 1.5 * dir_cluster)))

        bid_tox = max(
            0.0,
            2.15 * excess_bid + max(0.0, -sig.toxic_direction) * (0.35 + 0.70 * dir_cluster + 0.55 * sig.vpin),
        )
        ask_tox = max(
            0.0,
            2.15 * excess_ask + max(0.0, sig.toxic_direction) * (0.35 + 0.70 * dir_cluster + 0.55 * sig.vpin),
        )

        # 2. Quartic inventory barrier + dynamic risk aversion
        inv_sq = inv_ratio * inv_ratio
        barrier_mult = 1.0 + 1.40 * inv_sq + self.barrier_coef * (inv_sq * inv_sq)
        age_mult = 1.0 + min(0.65, 0.010 * self._inv_hold_steps)
        wave_mult = 1.0 + min(0.80, 0.50 * max(0.0, -self._own_markout_15_ewma - 0.10))
        eod_mult = 1.0
        if snapshot.remaining_steps is not None and 0 < snapshot.remaining_steps <= 25 and account.inventory != 0:
            eod_mult = 1.0 + 2.5 * (1.0 - snapshot.remaining_steps / 25.0)

        gamma_eff = max(
            1e-4,
            self.base_gamma
            * barrier_mult
            * (1.0 + 1.85 * vpin_excess + 0.95 * dir_cluster)
            * age_mult
            * wave_mult
            * eod_mult,
        )

        sigma = sig.sigma_ticks
        var = sigma * sigma

        # 3. Exact log-space GLFT closed form (c1, c2)
        kappa = max(0.25, sig.kappa)
        x = gamma_eff / kappa
        c1 = (1.0 / gamma_eff) * math.log1p(x)
        glft_exp = 1.0 if x < 1e-9 else min(40.0, (1.0 / x + 1.0) * math.log1p(x))
        glft_factor = math.e if x < 1e-9 else math.exp(glft_exp)
        c2 = math.sqrt(max(0.0, (gamma_eff / (2.0 * max(0.08, sig.arrival_a) * kappa)) * glft_factor)) * sigma

        # 4. Kalman fair-value anchor + GLFT/AS inventory skew + signed Kyle drift lean
        fair_anchor = 0.65 * sig.kalman_fair_ticks + 0.35 * sig.fair_ticks
        if self.enable_tape_gm_anchor:
            if sig.step_trade_vol >= 2.0 and sig.trade_vwap_ticks > 0.0:
                jump_z = abs(sig.trade_vwap_ticks - fair_anchor) / max(0.75, 2.0 * sigma)
                tape_wt = min(0.45, 0.14 + 0.24 * min(1.0, max(vpin_excess, jump_z)))
                fair_anchor = (1.0 - tape_wt) * fair_anchor + tape_wt * sig.trade_vwap_ticks
            gm_cap = min(3.0, 2.2 * max(0.5, sigma))
            fair_anchor += max(-gm_cap, min(gm_cap, self._gm_fill_offset))
        inv_skew = q * (0.42 * min(4.0, c2) + 0.58 * gamma_eff * var * self.horizon_tau)
        max_skew = min(20.0, float(self.limits.max_quote_skew_ticks))
        inv_skew = max(-max_skew, min(max_skew, inv_skew))

        step_vol = sum(tr.qty for tr in snapshot.recent_trades)
        probe_damp = 0.35 if step_vol <= 2 else 1.0
        # When signed Kyle's lambda is negative (choppy mean-reversion), dampen drift chasing
        rev_damp = 0.45 if sig.kyle_lambda < -0.03 else 1.0
        spoof_div = max(0.0, sig.book_vs_trade_div - 0.90)
        spoof_damp = (
            1.0 / (1.0 + 0.90 * spoof_div + 0.35 * max(0.0, sig.cancel_spike_ratio - 1.85))
            if self.enable_spoof_gate
            else 1.0
        )
        drift_signal = (
            0.35 * sig.ofi_norm
            + 0.25 * spoof_damp * sig.cki_ofi_norm
            + 0.25 * sig.hawkes_dir
            + 0.15 * sig.vpin * sig.toxic_direction
        )
        drift_lean = (
            probe_damp * rev_damp * self.skew_coef * drift_signal * max(0.9, min(3.0, sigma))
            + 0.25 * probe_damp * sig.kalman_alpha_ticks
        )
        drift_lean = max(-6.0, min(6.0, drift_lean))
        reservation = fair_anchor - inv_skew + drift_lean

        # 5. Half-spread: GLFT + Kalman uncertainty + fee floor + asymmetric directional widening
        fee_ticks = max(0.0, (snapshot.maker_fee_bps / 10_000.0) * sig.mid_ticks)
        fee_floor = fee_ticks + (0.55 if fee_ticks > 0.0 else 0.0)
        glft_half = (
            c1
            + 0.5 * min(0.07, gamma_eff) * min(25.0, var) * self.horizon_tau * 0.55
            + self.kalman_unc_coef * min(2.0, sig.kalman_std_ticks)
        )
        settled_post_shock = (
            self.enable_smooth_compression
            and sig.vol_ratio < 1.25
            and vpin_excess < 0.08
            and dir_cluster < 0.12
            and self._own_markout_ewma >= 0.0
        )
        eff_vol_sigma = min(sigma, 2.50) if settled_post_shock else sigma
        min_vol_spread = max(1.0, fee_floor, 0.72 * eff_vol_sigma)
        base_half = max(min_vol_spread, glft_half * self._markout_spread_mult)

        tox_mult = 1.0 + self.tox_widen_coef * (vpin_excess + 0.45 * dir_cluster)
        delta_bid = max(fee_floor, base_half * tox_mult * (1.0 + self.asym_widen_coef * bid_tox))
        delta_ask = max(fee_floor, base_half * tox_mult * (1.0 + self.asym_widen_coef * ask_tox))

        max_half = 0.5 * float(self.limits.max_spread_ticks)
        delta_bid = min(max_half, delta_bid)
        delta_ask = min(max_half, delta_ask)

        bid_ticks: Optional[int] = max(1, int(math.floor(reservation - delta_bid)))
        ask_ticks: Optional[int] = max(
            bid_ticks + self.limits.min_spread_ticks, int(math.ceil(reservation + delta_ask))
        )

        unwinding_bid = self.enable_reduce_only_immunity and account.inventory <= -3
        unwinding_ask = self.enable_reduce_only_immunity and account.inventory >= 3

        # 6. Capped queue-aware BBO stepping & ex-own BBO join ("compete in calm, hide in toxic")
        bb = snapshot.best_bid_ticks
        ba = snapshot.best_ask_ticks
        ex_bb = sig.ex_best_bid_ticks if sig.ex_best_bid_ticks is not None else bb
        ex_ba = sig.ex_best_ask_ticks if sig.ex_best_ask_ticks is not None else ba
        safe_edge = max(1.0 + fee_ticks, fee_floor, 0.78 * sigma)
        if self.enable_smooth_compression:
            vol_denom = 2.20 if settled_post_shock else 0.95
            calm_score = (
                math.exp(-(max(0.0, sigma - 0.95) ** 2) / vol_denom)
                * max(0.0, 1.0 - 1.80 * vpin_excess)
                * max(0.0, 1.0 - 1.80 * dir_cluster)
                * max(0.0, 1.0 - 2.20 * max(excess_bid, excess_ask))
            )
            step_budget = int(round(self.compete_max_ticks * calm_score)) if (calm_score > 0.20 and self._own_markout_ewma >= -0.22) else 0
            if step_budget > 0 and ex_bb is not None and ex_ba is not None:
                eff_safe = max(0.80 + fee_ticks, fee_floor, 0.62 * eff_vol_sigma)
                ex_spread = ex_ba - ex_bb
                target_b = (ex_bb + 1) if ex_spread >= 3 else (ex_bb if ex_spread == 2 else None)
                target_a = (ex_ba - 1) if ex_spread >= 3 else (ex_ba if ex_spread == 2 else None)
                if target_b is not None and (reservation - target_b) >= eff_safe and bid_ticks is not None and bid_ticks < target_b:
                    bid_ticks = min(target_b, bid_ticks + step_budget)
                if target_a is not None and (target_a - reservation) >= eff_safe and ask_ticks is not None and ask_ticks > target_a:
                    min_a = (bid_ticks + 1) if bid_ticks is not None else 2
                    ask_ticks = max(min_a, max(target_a, ask_ticks - step_budget))
            elif (dir_cluster >= 0.25 or sig.vpin >= 0.50) and bb is not None and ba is not None:
                if not unwinding_bid and bid_tox > 0.28 and bid_ticks is not None and bid_ticks >= bb:
                    bid_ticks = max(1, bb - 1)
                if not unwinding_ask and ask_tox > 0.28 and ask_ticks is not None and ask_ticks <= ba:
                    ask_ticks = max((bid_ticks + 1) if bid_ticks is not None else 2, ba + 1)
        else:
            calm_market = (
                vpin_excess < 0.14
                and dir_cluster < 0.16
                and excess_bid < 0.12
                and excess_ask < 0.12
                and sigma < 1.35
                and self._own_markout_ewma >= -0.05
                and self._own_markout_15_ewma >= -0.15
            )
            if calm_market and bb is not None and ba is not None and (ba - bb) >= 3:
                if self.compete_max_ticks > 0:
                    if (reservation - (bb + 1)) >= safe_edge and bid_ticks is not None and bid_ticks < bb + 1:
                        step_b = min(bb + 1, bid_ticks + self.compete_max_ticks)
                        bid_ticks = step_b
                    if ((ba - 1) - reservation) >= safe_edge and ask_ticks is not None and ask_ticks > ba - 1:
                        min_a = (bid_ticks + 1) if bid_ticks is not None else 2
                        step_a = max(ba - 1, ask_ticks - self.compete_max_ticks)
                        ask_ticks = max(min_a, step_a)
            elif (dir_cluster >= 0.25 or sig.vpin >= 0.50) and bb is not None and ba is not None:
                if not unwinding_bid and bid_tox > 0.28 and bid_ticks is not None and bid_ticks >= bb:
                    bid_ticks = max(1, bb - 1)
                if not unwinding_ask and ask_tox > 0.28 and ask_ticks is not None and ask_ticks <= ba:
                    ask_ticks = max((bid_ticks + 1) if bid_ticks is not None else 2, ba + 1)

        # 7. Volatility- & toxicity-aware lot sizing (preserve full size when unwinding inventory)
        surplus_scale = 1.0
        if self.enable_surplus_lots:
            mk_healthy = self._own_markout_ewma >= 0.0 and self._own_markout_15_ewma >= -0.05
            if mk_healthy and sigma < 1.32 and sig.vol_ratio < 1.18 and vpin_excess <= 0.02 and abs(inv_ratio) < 0.25:
                benign_conf = (
                    max(0.0, 1.0 - 2.6 * dir_cluster)
                    * max(0.0, 1.0 - 2.2 * max(bid_tox, ask_tox))
                )
                vol_calm = math.exp(-(max(0.0, sigma - 0.90) ** 2) / 0.20)
                surplus_scale = 1.0 + (self.benign_surplus_mult - 1.0) * benign_conf * vol_calm

        vol_size_scale = min(1.0, max(0.45, self.vol_lot_scale / math.sqrt(max(1.0, eff_vol_sigma))))
        bid_vol_scale = 1.0 if account.inventory < -2 else vol_size_scale
        ask_vol_scale = 1.0 if account.inventory > 2 else vol_size_scale
        inv_scale_bid = max(0.15, 1.0 - max(0.0, inv_ratio))
        inv_scale_ask = max(0.15, 1.0 - max(0.0, -inv_ratio))

        tox_scale_bid = 1.0 if unwinding_bid else max(0.15, 1.0 - 0.68 * bid_tox - 0.30 * max(0.0, sig.vpin - 0.55))
        tox_scale_ask = 1.0 if unwinding_ask else max(0.15, 1.0 - 0.68 * ask_tox - 0.30 * max(0.0, sig.vpin - 0.55))

        max_qty = max(1, int(self.limits.max_order_qty))
        eff_base_bid = self.base_qty * (surplus_scale if inv_ratio < 0.30 else 1.0)
        eff_base_ask = self.base_qty * (surplus_scale if inv_ratio > -0.30 else 1.0)
        bid_qty = min(max_qty, max(1, int(round(eff_base_bid * bid_vol_scale * inv_scale_bid * tox_scale_bid))))
        ask_qty = min(max_qty, max(1, int(round(eff_base_ask * ask_vol_scale * inv_scale_ask * tox_scale_ask))))

        if unwinding_bid and account.inventory <= -15:
            bid_qty = min(max_qty, max(bid_qty, abs(account.inventory) // 2))
        if unwinding_ask and account.inventory >= 15:
            ask_qty = min(max_qty, max(ask_qty, account.inventory // 2))

        # 8. Selective panic side pull, vol soft-cap fade & EOD flatten
        if (sig.vpin >= 0.68 or excess_bid >= 0.25) and bid_tox >= 0.52 and account.inventory >= 5:
            bid_ticks = None
            bid_qty = 0
        elif not unwinding_bid and sig.vpin >= 0.78 and bid_tox >= 0.65:
            bid_ticks = None
            bid_qty = 0

        if (sig.vpin >= 0.68 or excess_ask >= 0.25) and ask_tox >= 0.52 and account.inventory <= -5:
            ask_ticks = None
            ask_qty = 0
        elif not unwinding_ask and sig.vpin >= 0.78 and ask_tox >= 0.65:
            ask_ticks = None
            ask_qty = 0

        if sig.sigma_ticks > 2.2:
            soft_cap = int(0.55 * self.limits.max_inventory)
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

        # Track outgoing intent for standalone ex-own + intensity calls
        self._last_bid_ticks = bid_ticks
        self._last_bid_qty = bid_qty
        self._last_ask_ticks = ask_ticks
        self._last_ask_qty = ask_qty
        self._last_mid_ticks = sig.mid_ticks

        reason = (
            f"vpin={sig.vpin:.2f},sb={sig.score_bid:.2f},sa={sig.score_ask:.2f},"
            f"lam={sig.kyle_lambda:+.2f},mk={self._own_markout_ewma:+.2f},sig={sigma:.2f}"
        )
        return Quote(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            reason=reason,
        )
