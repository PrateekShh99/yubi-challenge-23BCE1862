"""Online O(1)-per-tick microstructure and toxicity signal estimators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional

from src.engine.types import BookSnapshot, Side


@dataclass(frozen=True, slots=True)
class SignalState:
    """Computed public-data microstructure state at tick t."""

    mid_ticks: float
    fair_ticks: float
    sigma_ticks: float
    ofi_norm: float
    vpin: float
    toxic_direction: float
    kappa: float
    cancel_spike_ratio: float


class MicrostructureSignalEngine:
    """Computes EWMA volatility, spoof-resistant microprice, OFI, and VPIN.

    All updates run in O(1) amortized time per tick using only public
    BookSnapshot observations (no latent ground-truth leakage).
    """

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

        # VPIN rolling buckets
        self._buckets: Deque[float] = deque(maxlen=self.vpin_n_buckets)
        self._bucket_buy: float = 0.0
        self._bucket_sell: float = 0.0
        self._toxic_dir_ewma: float = 0.0
        self._last_state: Optional[SignalState] = None

    def update(self, snapshot: BookSnapshot) -> SignalState:
        tick = snapshot.tick_size if snapshot.tick_size > 0 else 0.01
        raw_mid = snapshot.mid_price / tick
        if not math.isfinite(raw_mid) or raw_mid <= 0:
            raw_mid = self._prev_mid_ticks if self._prev_mid_ticks is not None else 100.0 / tick

        raw_micro = snapshot.microprice / tick
        if not math.isfinite(raw_micro) or raw_micro <= 0:
            raw_micro = raw_mid

        # 1. Cancel-burst / quote-stuffing detector
        cancels = float(max(0, snapshot.cancel_count_step))
        cancel_spike_ratio = cancels / max(1.0, self._cancel_ewma)
        self._cancel_ewma = (1.0 - self.alpha_cancel) * self._cancel_ewma + self.alpha_cancel * cancels

        # Spoof-dampened fair price: suppress microprice weight during abnormal cancel bursts
        micro_weight = 0.45 if cancel_spike_ratio < 1.65 else 0.12
        micro_delta = max(-1.5, min(1.5, raw_micro - raw_mid))
        fair_ticks = raw_mid + micro_weight * micro_delta

        # 2. Dual-timescale EWMA realized volatility
        if self._prev_mid_ticks is not None:
            ret_ticks = raw_mid - self._prev_mid_ticks
            if math.isfinite(ret_ticks):
                sq = min(ret_ticks * ret_ticks, 2500.0)
                self._var_fast = (1.0 - self.alpha_vol_fast) * self._var_fast + self.alpha_vol_fast * sq
                self._var_slow = (1.0 - self.alpha_vol_slow) * self._var_slow + self.alpha_vol_slow * sq
        self._prev_mid_ticks = raw_mid

        blended_var = max(self._var_fast, 0.65 * self._var_slow + 0.35 * self._var_fast)
        sigma_ticks = max(self.min_sigma_ticks, math.sqrt(max(0.0, blended_var)))

        # 3. Trade-driven Order Flow Imbalance (OFI) and VPIN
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

        # Feed volume into VPIN buckets cleanly
        self._ingest_vpin_volume(step_buy, step_sell)

        bucket_vpin = sum(self._buckets) / len(self._buckets) if self._buckets else 0.25
        # Instantaneous intra-step one-sided sweep spike for zero-lag crash/sniper defense
        instant_tox = 0.0
        if total_vol >= 8.0:
            imb_ratio = abs(signed_vol) / total_vol
            vol_surge = min(1.0, total_vol / max(12.0, 2.0 * self._vol_ewma))
            instant_tox = imb_ratio * vol_surge

        vpin = max(0.0, min(1.0, max(bucket_vpin, 0.75 * instant_tox + 0.25 * bucket_vpin)))

        # Directional toxicity score in [-1, 1]
        if total_vol > 0:
            step_dir = signed_vol / total_vol
            self._toxic_dir_ewma = 0.65 * self._toxic_dir_ewma + 0.35 * step_dir
        else:
            self._toxic_dir_ewma *= 0.90
        toxic_direction = max(-1.0, min(1.0, 0.55 * ofi_norm + 0.45 * self._toxic_dir_ewma))

        # 4. Adaptive book depth/arrival decay kappa (higher in calm liquid markets)
        kappa = max(0.30, min(2.20, 1.35 / max(0.75, sigma_ticks * (1.0 + 0.9 * vpin))))

        state = SignalState(
            mid_ticks=raw_mid,
            fair_ticks=fair_ticks,
            sigma_ticks=sigma_ticks,
            ofi_norm=ofi_norm,
            vpin=vpin,
            toxic_direction=toxic_direction,
            kappa=kappa,
            cancel_spike_ratio=cancel_spike_ratio,
        )
        self._last_state = state
        return state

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

    @property
    def last_state(self) -> Optional[SignalState]:
        return self._last_state
