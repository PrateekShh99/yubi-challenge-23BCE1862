"""SOTA O(1) microstructure signals: Ex-Own VAMP_3, Kalman Fair Value, Signed Kyle's Lambda,
Bivariate Hawkes Clustering, Lag-1 Autocorrelation, VPIN, Per-Side Calibrated Logit, and Online GLFT Intensity."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

from src.engine.types import BookSnapshot, PriceLevel, Side

_EXP = math.exp
_SQRT = math.sqrt
_LOG = math.log


@dataclass(frozen=True, slots=True)
class SignalState:
    """Computed causal public-data microstructure state at tick t."""

    mid_ticks: float
    fair_ticks: float
    kalman_fair_ticks: float
    kalman_alpha_ticks: float
    kalman_std_ticks: float
    sigma_ticks: float
    sigma_slow_ticks: float
    vol_ratio: float
    ofi_norm: float
    cki_ofi_norm: float
    vpin: float
    vpin_zscore: float
    toxic_direction: float
    kyle_lambda: float
    kyle_ratio: float
    hawkes_asym: float
    hawkes_dir: float
    sign_autocorr: float
    toxicity_score: float
    score_bid: float
    score_ask: float
    score_base: float
    kappa: float
    arrival_a: float
    cancel_spike_ratio: float
    step_trade_vol: float = 0.0
    trade_vwap_ticks: float = 0.0
    book_vs_trade_div: float = 0.0
    ex_best_bid_ticks: Optional[int] = None
    ex_best_ask_ticks: Optional[int] = None


class _RollingMedianClipper:
    """O(log W) rolling median top-of-book depth clipper (50% breakdown point vs spoofing)."""

    __slots__ = ("window", "_fifo", "_sorted", "_default")

    def __init__(self, window: int = 128, default: int = 10) -> None:
        self.window = max(5, int(window))
        self._fifo: Deque[int] = deque()
        self._sorted: list[int] = []
        self._default = default

    def push(self, qty: int) -> None:
        if qty <= 0:
            return
        self._fifo.append(qty)
        insort(self._sorted, qty)
        if len(self._fifo) > self.window:
            old = self._fifo.popleft()
            del self._sorted[bisect_left(self._sorted, old)]

    @property
    def clip_limit(self) -> int:
        if not self._sorted:
            return self._default * 2
        med = self._sorted[len(self._sorted) // 2]
        return max(3, 2 * med)


class _AnchoredRollingVol:
    """O(1) reference-anchored rolling variance preventing float catastrophic cancellation."""

    __slots__ = ("maxlen", "buf", "count", "sum_x", "sum_x2", "anchor")

    def __init__(self, maxlen: int = 20) -> None:
        self.maxlen = max(2, int(maxlen))
        self.buf: Deque[float] = deque(maxlen=self.maxlen)
        self.count = 0
        self.sum_x = 0.0
        self.sum_x2 = 0.0
        self.anchor: Optional[float] = None

    def push(self, value: float) -> float:
        if not math.isfinite(value):
            return 0.0
        if self.anchor is None:
            self.anchor = value
            x = 0.0
        else:
            x = max(-5000.0, min(5000.0, value - self.anchor))

        if self.count == self.maxlen:
            oldest = self.buf[0]
            self.sum_x += x - oldest
            self.sum_x2 += x * x - oldest * oldest
        else:
            self.count += 1
            self.sum_x += x
            self.sum_x2 += x * x

        self.buf.append(x)
        if self.count < 2:
            return 0.0
        inv_n = 1.0 / self.count
        mean_x = self.sum_x * inv_n
        var = (self.sum_x2 * inv_n) - (mean_x * mean_x)
        return _SQRT(var) if var > 0.0 else 0.0


class KalmanFairValueFilter:
    """2-state causal Kalman filter [fair_ticks, alpha_ticks] with spoof-adaptive noise."""

    __slots__ = ("x0", "x1", "p00", "p01", "p10", "p11", "initialized")

    def __init__(self) -> None:
        self.x0 = 10_000.0
        self.x1 = 0.0
        self.p00 = 2.0
        self.p01 = 0.0
        self.p10 = 0.0
        self.p11 = 0.25
        self.initialized = False

    def step(
        self,
        obs_fair_ticks: float,
        cancel_spike_ratio: float,
        spread_ticks: int,
        trade_impact_ticks: float,
        sigma_ticks: float,
    ) -> Tuple[float, float, float]:
        if not math.isfinite(obs_fair_ticks) or obs_fair_ticks <= 0.0:
            return self.x0, self.x1, _SQRT(max(0.01, self.p00))

        if not self.initialized:
            self.x0 = obs_fair_ticks
            self.x1 = 0.0
            self.initialized = True
            return self.x0, self.x1, _SQRT(self.p00)

        # State transition: F = [[1, 1], [0, 0.85]]
        f11 = 0.85
        pred0 = self.x0 + self.x1 + 0.35 * trade_impact_ticks
        pred1 = f11 * self.x1

        q0 = max(0.05, 0.35 * sigma_ticks * sigma_ticks)
        q1 = 0.04

        np00 = self.p00 + self.p01 + self.p10 + self.p11 + q0
        np01 = f11 * (self.p01 + self.p11)
        np10 = f11 * (self.p10 + self.p11)
        np11 = (f11 * f11) * self.p11 + q1

        # Observation noise inflates during cancel bursts or wide spreads
        r_obs = 0.45 * (1.0 + 3.5 * max(0.0, cancel_spike_ratio - 1.5)) * (1.0 + 0.15 * max(0, spread_ticks - 2))
        s = np00 + r_obs
        k0 = np00 / s
        k1 = np10 / s

        innov = max(-25.0, min(25.0, obs_fair_ticks - pred0))
        self.x0 = pred0 + k0 * innov
        self.x1 = max(-2.5, min(2.5, pred1 + k1 * innov))

        self.p00 = max(1e-4, (1.0 - k0) * np00)
        self.p01 = (1.0 - k0) * np01
        self.p10 = np10 - k1 * np00
        self.p11 = max(1e-4, np11 - k1 * np01)

        return self.x0, self.x1, _SQRT(self.p00)


class OnlineToxicityLogit:
    """Online L2-regularized logistic predictor of P(fill is informed) with structural prior."""

    __slots__ = ("weights", "prior", "lr", "l2", "updates")

    # Features: [kyle_ratio-1, vpin_z, |cki_ofi|, |trade_imb|, hawkes_asym, max(0, rho1), vol_ratio-1]
    DEFAULT_PRIOR = (-1.35, 0.35, 0.45, 0.40, 0.75, 0.65, 0.55, 0.20)

    def __init__(self, lr: float = 0.04, l2: float = 0.005) -> None:
        self.prior = list(self.DEFAULT_PRIOR)
        self.weights = list(self.DEFAULT_PRIOR)
        self.lr = lr
        self.l2 = l2
        self.updates = 0

    def predict(self, feats: Tuple[float, ...]) -> float:
        z = self.weights[0]
        for wi, xi in zip(self.weights[1:], feats):
            z += wi * xi
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + _EXP(-z))

    def update(self, feats: Tuple[float, ...], toxic: bool) -> None:
        y = 1.0 if toxic else 0.0
        g = self.predict(feats) - y
        step_lr = self.lr / _SQRT(1.0 + self.updates / 400.0)
        self.weights[0] -= step_lr * (g + self.l2 * (self.weights[0] - self.prior[0]))
        for idx in range(len(feats)):
            wi = self.weights[idx + 1]
            pi = self.prior[idx + 1]
            self.weights[idx + 1] = wi - step_lr * (g * feats[idx] + self.l2 * (wi - pi))
        self.updates += 1


class IntensityEstimator:
    """Bayesian smoothed WLS fit of exponential fill-intensity lambda(d) = A * exp(-k * d)."""

    __slots__ = ("max_dist", "prior_a", "prior_k", "prior_w", "decay", "expo", "hits", "a", "k", "_step_count")

    def __init__(
        self,
        max_dist: int = 12,
        prior_a: float = 0.55,
        prior_k: float = 1.25,
        prior_w: float = 20.0,
        decay: float = 0.96,
    ) -> None:
        self.max_dist = max_dist
        self.prior_a = prior_a
        self.prior_k = prior_k
        self.prior_w = prior_w
        self.decay = decay
        self.expo = [0.0] * (max_dist + 1)
        self.hits = [0.0] * (max_dist + 1)
        self.a = prior_a
        self.k = prior_k
        self._step_count = 0

    def record(self, dist_ticks: float, hit: bool) -> None:
        if not math.isfinite(dist_ticks):
            return
        d = int(min(self.max_dist, max(1, round(dist_ticks))))
        self.expo[d] += 1.0
        if hit:
            self.hits[d] += 1.0

    def maybe_refit(self, force: bool = False) -> Tuple[float, float]:
        self._step_count += 1
        if not force and (self._step_count % 25 != 0):
            return self.a, self.k

        sw = 0.0
        mx = 0.0
        my = 0.0
        xs = []
        ys = []
        ws = []
        for d in range(1, self.max_dist + 1):
            # Exclude sparse empty buckets unless supported by prior
            prior_rate = self.prior_a * _EXP(-self.prior_k * d)
            e = self.expo[d] + self.prior_w
            h = self.hits[d] + self.prior_w * prior_rate
            y = _LOG(max(1e-6, h / e))
            x = float(d)
            xs.append(x)
            ys.append(y)
            ws.append(e)
            sw += e
            mx += e * x
            my += e * y

        if sw > 0.0:
            mx /= sw
            my /= sw
            sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
            sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
            slope = sxy / sxx if sxx > 1e-9 else -self.prior_k
            self.k = min(2.8, max(0.45, -slope))
            self.a = min(4.0, max(0.05, _EXP(my + self.k * mx)))

        for d in range(1, self.max_dist + 1):
            self.expo[d] *= self.decay
            self.hits[d] *= self.decay
        return self.a, self.k


class MicrostructureSignalEngine:
    """Slotted O(1)-amortized Phase 3 signal engine for AdversarialMM."""

    __slots__ = (
        "alpha_vol_fast",
        "alpha_vol_slow",
        "alpha_ofi",
        "alpha_cancel",
        "vpin_bucket_vol",
        "vpin_n_buckets",
        "min_sigma_ticks",
        "_prev_mid_ticks",
        "_var_fast",
        "_var_slow",
        "_rolling_std_fast",
        "_rolling_std_slow",
        "_median_clipper",
        "_kalman",
        "_ofi_ewma",
        "_vol_ewma",
        "_cancel_ewma",
        "_cki_signed",
        "_cki_abs",
        "_prev_ex_bid",
        "_prev_ex_ask",
        "_k_ex",
        "_k_ey",
        "_k_exy",
        "_k_exx",
        "_k_baseline",
        "_kyle_lambda",
        "_hawkes_buy",
        "_hawkes_sell",
        "_last_trade_sign",
        "_autocorr_ewma",
        "_buckets",
        "_bucket_buy",
        "_bucket_sell",
        "_vpin_abs_mean",
        "_vpin_abs_var",
        "_vpin_count",
        "_toxic_dir_ewma",
        "_logit",
        "_score_base",
        "_pending_labels",
        "_intensity",
        "_last_state",
    )

    def __init__(
        self,
        alpha_vol_fast: float = 0.22,
        alpha_vol_slow: float = 0.04,
        alpha_ofi: float = 0.28,
        alpha_cancel: float = 0.08,
        vpin_bucket_vol: float = 24.0,
        vpin_n_buckets: int = 12,
        min_sigma_ticks: float = 0.55,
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
        self._rolling_std_fast = _AnchoredRollingVol(15)
        self._rolling_std_slow = _AnchoredRollingVol(90)
        self._median_clipper = _RollingMedianClipper(window=128, default=10)
        self._kalman = KalmanFairValueFilter()

        self._ofi_ewma: float = 0.0
        self._vol_ewma: float = 10.0
        self._cancel_ewma: float = 4.0

        # CKS L1 OFI
        self._cki_signed: float = 0.0
        self._cki_abs: float = 1.0
        self._prev_ex_bid: Optional[Tuple[int, int]] = None
        self._prev_ex_ask: Optional[Tuple[int, int]] = None

        # Signed Kyle's lambda
        self._k_ex: float = 0.0
        self._k_ey: float = 0.0
        self._k_exy: float = 0.0
        self._k_exx: float = 0.0
        self._k_baseline: float = 0.02
        self._kyle_lambda: float = 0.0

        # Bivariate Hawkes & sign autocorrelation
        self._hawkes_buy: float = 0.0
        self._hawkes_sell: float = 0.0
        self._last_trade_sign: int = 0
        self._autocorr_ewma: float = 0.0

        # Signed VPIN buckets
        self._buckets: Deque[float] = deque(maxlen=self.vpin_n_buckets)
        self._bucket_buy: float = 0.0
        self._bucket_sell: float = 0.0
        self._vpin_abs_mean: float = 0.25
        self._vpin_abs_var: float = 0.02
        self._vpin_count: int = 0
        self._toxic_dir_ewma: float = 0.0

        # Online calibrated logit + action-independent future move labels
        self._logit = OnlineToxicityLogit()
        self._score_base: float = 0.25
        self._pending_labels: Deque[Tuple[int, float, int, Tuple[float, ...]]] = deque(maxlen=64)

        self._intensity = IntensityEstimator()
        self._last_state: Optional[SignalState] = None

    @staticmethod
    def _ex_own_book(
        bids: Tuple[PriceLevel, ...],
        asks: Tuple[PriceLevel, ...],
        own_bid_ticks: Optional[int],
        own_bid_qty: int,
        own_ask_ticks: Optional[int],
        own_ask_qty: int,
    ) -> Tuple[list[Tuple[int, int]], list[Tuple[int, int]]]:
        ex_bids: list[Tuple[int, int]] = []
        for lv in bids:
            q = lv.total_qty - (own_bid_qty if own_bid_ticks == lv.price_ticks else 0)
            if q > 0:
                ex_bids.append((lv.price_ticks, q))
        ex_asks: list[Tuple[int, int]] = []
        for lv in asks:
            q = lv.total_qty - (own_ask_qty if own_ask_ticks == lv.price_ticks else 0)
            if q > 0:
                ex_asks.append((lv.price_ticks, q))
        return ex_bids, ex_asks

    def record_quote_outcome(self, dist_ticks: Optional[float], hit: bool) -> None:
        if dist_ticks is not None and dist_ticks > 0.0:
            self._intensity.record(dist_ticks, hit)

    def update(
        self,
        snapshot: BookSnapshot,
        own_bid_ticks: Optional[int] = None,
        own_bid_qty: int = 0,
        own_ask_ticks: Optional[int] = None,
        own_ask_qty: int = 0,
    ) -> SignalState:
        tick = snapshot.tick_size if snapshot.tick_size > 0.0 else 0.01

        # 1. Ex-own filtering so agent never chases its own reflection
        ex_bids, ex_asks = self._ex_own_book(
            snapshot.bids, snapshot.asks, own_bid_ticks, own_bid_qty, own_ask_ticks, own_ask_qty
        )
        if ex_bids and ex_asks:
            bb_t, bb_q = ex_bids[0]
            ba_t, ba_q = ex_asks[0]
            raw_mid = 0.5 * (bb_t + ba_t)
            spread_t = max(1, ba_t - bb_t)
            self._median_clipper.push(bb_q)
            self._median_clipper.push(ba_q)
        else:
            raw_mid = snapshot.mid_price / tick
            if not math.isfinite(raw_mid) or raw_mid <= 0.0:
                raw_mid = self._prev_mid_ticks if self._prev_mid_ticks is not None else 100.0 / tick
            bb_t = snapshot.best_bid_ticks or int(raw_mid)
            ba_t = snapshot.best_ask_ticks or int(raw_mid) + 1
            bb_q = snapshot.best_bid_qty
            ba_q = snapshot.best_ask_qty
            spread_t = max(1, ba_t - bb_t)

        # 2. Cancel-burst / spoofing detection
        cancels = float(max(0, snapshot.cancel_count_step))
        cancel_spike_ratio = cancels / max(1.0, self._cancel_ewma)
        self._cancel_ewma = (1.0 - self.alpha_cancel) * self._cancel_ewma + self.alpha_cancel * cancels

        # Median-clipped top-3 VAMP_3 (50% breakdown point vs spoofing walls)
        clip = self._median_clipper.clip_limit
        if ex_bids and ex_asks:
            b_q_sum = 0
            b_pv = 0
            for px_t, q_t in ex_bids[:3]:
                qc = q_t if q_t <= clip else clip
                b_q_sum += qc
                b_pv += px_t * qc
            a_q_sum = 0
            a_pv = 0
            for px_t, q_t in ex_asks[:3]:
                qc = q_t if q_t <= clip else clip
                a_q_sum += qc
                a_pv += px_t * qc
            tot_q = b_q_sum + a_q_sum
            if b_q_sum > 0 and a_q_sum > 0:
                b_vwap = b_pv / b_q_sum
                a_vwap = a_pv / a_q_sum
                vamp3 = (b_vwap * a_q_sum + a_vwap * b_q_sum) / tot_q
            else:
                vamp3 = raw_mid
        else:
            vamp3 = raw_mid

        micro_weight = 0.60 if cancel_spike_ratio < 1.65 else 0.15
        vamp_delta = max(-1.5, min(1.5, vamp3 - raw_mid))
        obs_fair = raw_mid + micro_weight * vamp_delta

        # 3. CKS L1 OFI on ex-own touch
        if ex_bids and ex_asks:
            cur_b = ex_bids[0]
            cur_a = ex_asks[0]
            if self._prev_ex_bid is not None and self._prev_ex_ask is not None:
                pb_t, pb_q = self._prev_ex_bid
                pa_t, pa_q = self._prev_ex_ask
                eb = cur_b[1] if cur_b[0] > pb_t else ((cur_b[1] - pb_q) if cur_b[0] == pb_t else -pb_q)
                ea = -pa_q if cur_a[0] > pa_t else ((cur_a[1] - pa_q) if cur_a[0] == pa_t else cur_a[1])
                cks_raw = float(eb - ea)
                self._cki_signed = 0.72 * self._cki_signed + 0.28 * cks_raw
                self._cki_abs = 0.72 * self._cki_abs + 0.28 * abs(cks_raw)
            self._prev_ex_bid = cur_b
            self._prev_ex_ask = cur_a
        cki_ofi_norm = max(-1.0, min(1.0, self._cki_signed / max(1.0, self._cki_abs)))

        # 4. Jump-winsorized dual-EWMA volatility + anchored rolling vol ratio
        dprice = 0.0
        step_trade_vol = sum(max(0, tr.qty) for tr in snapshot.recent_trades)
        if self._prev_mid_ticks is not None:
            raw_ret = raw_mid - self._prev_mid_ticks
            if math.isfinite(raw_ret):
                dprice = max(-50.0, min(50.0, raw_ret))
                cur_sig = max(self.min_sigma_ticks, _SQRT(max(0.0, self._var_slow)))
                if step_trade_vol >= 5 or abs(raw_ret) >= 12.0:
                    sq = min(dprice * dprice, 2500.0)
                else:
                    sq = min(dprice * dprice, max(9.0, (4.5 * cur_sig) ** 2))
                self._var_fast = (1.0 - self.alpha_vol_fast) * self._var_fast + self.alpha_vol_fast * sq
                self._var_slow = (1.0 - self.alpha_vol_slow) * self._var_slow + self.alpha_vol_slow * sq
        self._prev_mid_ticks = raw_mid

        self._rolling_std_fast.push(raw_mid)
        self._rolling_std_slow.push(raw_mid)

        sigma_slow = max(self.min_sigma_ticks, _SQRT(max(0.0, self._var_slow)))
        blended_var = max(self._var_fast, 0.70 * self._var_slow + 0.30 * self._var_fast)
        sigma_ticks = max(self.min_sigma_ticks, _SQRT(max(0.0, blended_var)))
        vol_ratio = max(0.4, min(4.0, sigma_ticks / max(0.3, sigma_slow)))

        # 5. Trade tape: OFI, VPIN, Bivariate Hawkes, Sign Autocorrelation & Signed Kyle Lambda
        step_buy = 0.0
        step_sell = 0.0
        trade_pq = 0.0
        for tr in snapshot.recent_trades:
            q = float(max(0, tr.qty))
            if q > 0.0:
                px_t = float(tr.price_ticks) if tr.price_ticks > 0 else (tr.price / tick)
                if math.isfinite(px_t) and px_t > 0.0:
                    trade_pq += px_t * q
            if tr.aggressor_side is Side.BUY:
                step_buy += q
                sgn = 1
            else:
                step_sell += q
                sgn = -1
            if self._last_trade_sign != 0:
                self._autocorr_ewma = 0.85 * self._autocorr_ewma + 0.15 * float(sgn * self._last_trade_sign)
            self._last_trade_sign = sgn

        if not snapshot.recent_trades:
            self._autocorr_ewma *= 0.90

        signed_vol = step_buy - step_sell
        total_vol = step_buy + step_sell
        if total_vol > 0.0 and trade_pq > 0.0:
            raw_vwap = trade_pq / total_vol
            trade_vwap = max(raw_mid - 60.0, min(raw_mid + 60.0, raw_vwap))
        else:
            trade_vwap = raw_mid

        self._ofi_ewma = (1.0 - self.alpha_ofi) * self._ofi_ewma + self.alpha_ofi * signed_vol
        self._vol_ewma = (1.0 - self.alpha_ofi) * self._vol_ewma + self.alpha_ofi * max(1.0, total_vol)
        ofi_norm = max(-1.0, min(1.0, self._ofi_ewma / max(1.0, self._vol_ewma)))

        # Bivariate Hawkes decay (beta ~ 0.30/step)
        decay_h = 0.74
        self._hawkes_buy = self._hawkes_buy * decay_h + step_buy
        self._hawkes_sell = self._hawkes_sell * decay_h + step_sell
        h_tot = self._hawkes_buy + self._hawkes_sell
        hawkes_asym = abs(self._hawkes_buy - self._hawkes_sell) / max(1.0, h_tot)
        hawkes_dir = (self._hawkes_buy - self._hawkes_sell) / max(1.0, h_tot)

        # Signed Kyle's lambda (unclamped sign so mean-reversion can be learned!)
        a_k = 0.04
        self._k_ex = (1.0 - a_k) * self._k_ex + a_k * signed_vol
        self._k_ey = (1.0 - a_k) * self._k_ey + a_k * dprice
        self._k_exy = (1.0 - a_k) * self._k_exy + a_k * (signed_vol * dprice)
        self._k_exx = (1.0 - a_k) * self._k_exx + a_k * (signed_vol * signed_vol)
        k_var = self._k_exx - self._k_ex * self._k_ex
        if k_var > 1e-4:
            k_cov = self._k_exy - self._k_ex * self._k_ey
            self._kyle_lambda = max(-0.8, min(0.8, k_cov / (k_var + 1.0)))
            self._k_baseline = 0.985 * self._k_baseline + 0.015 * abs(self._kyle_lambda)
        kyle_ratio = min(4.0, abs(self._kyle_lambda) / max(0.01, self._k_baseline))

        # Kalman Fair-Value + Drift Filter update
        trade_impact = self._kyle_lambda * signed_vol
        kalman_fair, kalman_alpha, kalman_std = self._kalman.step(
            obs_fair, cancel_spike_ratio, spread_t, trade_impact, sigma_ticks
        )

        # Adaptive VPIN buckets
        self._ingest_vpin_volume(step_buy, step_sell)
        bucket_vpin = sum(abs(x) for x in self._buckets) / len(self._buckets) if self._buckets else 0.25
        vpin_signed = (sum(self._buckets) / len(self._buckets)) if self._buckets else 0.0

        instant_tox = 0.0
        if total_vol >= 8.0:
            imb_ratio = abs(signed_vol) / total_vol
            vol_surge = min(1.0, total_vol / max(12.0, 2.0 * self._vol_ewma))
            instant_tox = imb_ratio * vol_surge

        vpin = max(0.0, min(1.0, max(bucket_vpin, 0.72 * instant_tox + 0.28 * bucket_vpin)))
        vpin_std = _SQRT(max(0.0025, self._vpin_abs_var))
        vpin_z = max(-3.0, min(3.0, (vpin - self._vpin_abs_mean) / vpin_std))

        if total_vol > 0.0:
            step_dir = signed_vol / total_vol
            self._toxic_dir_ewma = 0.65 * self._toxic_dir_ewma + 0.35 * step_dir
        else:
            self._toxic_dir_ewma *= 0.90
        toxic_direction = max(-1.0, min(1.0, 0.40 * ofi_norm + 0.30 * self._toxic_dir_ewma + 0.30 * hawkes_dir))

        # 6. Per-side calibrated OnlineLogit + action-independent 15-step label resolution
        feats = (
            max(-1.0, min(3.0, kyle_ratio - 1.0)),
            vpin_z / 1.5,
            abs(cki_ofi_norm),
            abs(ofi_norm),
            hawkes_asym,
            max(0.0, self._autocorr_ewma),
            max(-1.0, min(3.0, vol_ratio - 1.0)),
        )
        while self._pending_labels and (snapshot.timestamp - self._pending_labels[0][0]) >= 15:
            _, ref_m, ref_dir, ref_feats = self._pending_labels.popleft()
            move = (raw_mid - ref_m) * ref_dir
            is_toxic = move > max(1.2, 1.35 * sigma_slow)
            self._logit.update(ref_feats, is_toxic)

        if abs(signed_vol) >= 2.0:
            dir_s = 1 if signed_vol > 0 else -1
            self._pending_labels.append((snapshot.timestamp, raw_mid, dir_s, feats))

        tox_score = self._logit.predict(feats)
        self._score_base = 0.985 * self._score_base + 0.015 * tox_score
        dir_mix = max(-1.0, min(1.0, 0.35 * ofi_norm + 0.25 * cki_ofi_norm + 0.25 * hawkes_dir + 0.15 * vpin_signed))
        score_bid = max(0.0, min(1.0, tox_score * (1.0 - dir_mix)))
        score_ask = max(0.0, min(1.0, tox_score * (1.0 + dir_mix)))

        # 7. Bayesian WLS fill intensity (A, k)
        arr_a, arr_k = self._intensity.maybe_refit()

        state = SignalState(
            mid_ticks=raw_mid,
            fair_ticks=obs_fair,
            kalman_fair_ticks=kalman_fair,
            kalman_alpha_ticks=kalman_alpha,
            kalman_std_ticks=kalman_std,
            sigma_ticks=sigma_ticks,
            sigma_slow_ticks=sigma_slow,
            vol_ratio=vol_ratio,
            ofi_norm=ofi_norm,
            cki_ofi_norm=cki_ofi_norm,
            vpin=vpin,
            vpin_zscore=vpin_z,
            toxic_direction=toxic_direction,
            kyle_lambda=self._kyle_lambda,
            kyle_ratio=kyle_ratio,
            hawkes_asym=hawkes_asym,
            hawkes_dir=hawkes_dir,
            sign_autocorr=self._autocorr_ewma,
            toxicity_score=tox_score,
            score_bid=score_bid,
            score_ask=score_ask,
            score_base=self._score_base,
            kappa=arr_k,
            arrival_a=arr_a,
            cancel_spike_ratio=cancel_spike_ratio,
            step_trade_vol=total_vol,
            trade_vwap_ticks=trade_vwap,
            book_vs_trade_div=abs(cki_ofi_norm - ofi_norm),
            ex_best_bid_ticks=ex_bids[0][0] if ex_bids else None,
            ex_best_ask_ticks=ex_asks[0][0] if ex_asks else None,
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
                signed_imb = (self._bucket_buy - self._bucket_sell) / max(1e-9, denom)
                abs_imb = abs(signed_imb)
                self._buckets.append(signed_imb)

                # Update running VPIN mean/variance baseline
                self._vpin_count += 1
                delta = abs_imb - self._vpin_abs_mean
                self._vpin_abs_mean = 0.97 * self._vpin_abs_mean + 0.03 * abs_imb
                self._vpin_abs_var = 0.97 * self._vpin_abs_var + 0.03 * (delta * delta)

                self._bucket_buy = 0.0
                self._bucket_sell = 0.0

    @property
    def last_state(self) -> Optional[SignalState]:
        return self._last_state
