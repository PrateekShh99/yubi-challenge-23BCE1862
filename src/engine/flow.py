"""Adversarial order-flow and latent fundamental price simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.engine.lob import LimitOrderBook
from src.engine.types import MarketRegime, OrderType, Side, SimulationConfig


@dataclass(slots=True)
class FlowTelemetry:
    """Ground-truth latent market telemetry recorded per step for evaluation only."""

    timestamp: int
    fundamental_price: float
    fundamental_ticks: int
    active_regime: str
    sigma_ticks: float
    sniper_volume: int
    noise_volume: int
    stuff_cancels: int


class AdversarialFlowEngine:
    """Generates realistic and adversarial order flow against a LimitOrderBook.

    Notice: The latent fundamental value V_t and regime state are NEVER exposed
    to market-making agents; agents observe only public BookSnapshot data.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.fundamental_ticks_f: float = config.initial_price / config.tick_size
        self.latent_drift_ticks: float = 0.0
        self.current_sub_regime: str = config.regime.value
        self._sub_regime_ttl: int = 0
        self._informed_wave_side: Optional[Side] = None
        self._informed_wave_ttl: int = 0
        self._bg_order_ids: List[int] = []
        self._noise_resting_ids: List[int] = []

    def reset(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(self.config.seed if seed is None else seed)
        self.fundamental_ticks_f = self.config.initial_price / self.config.tick_size
        self.latent_drift_ticks = 0.0
        self.current_sub_regime = self.config.regime.value
        self._sub_regime_ttl = 0
        self._informed_wave_side = None
        self._informed_wave_ttl = 0
        self._bg_order_ids.clear()
        self._noise_resting_ids.clear()

    def register_flow_accounts(self, lob: LimitOrderBook) -> None:
        """Register background and adversarial counterparties with large capital."""
        for acc_id in (
            "bg_lp_bid",
            "bg_lp_ask",
            "noise_passive_bid",
            "noise_passive_ask",
            "noise_taker",
            "informed_sniper",
            "quote_stuffer",
        ):
            lob.register_account(acc_id, initial_cash=10_000_000.0, stp_enabled=False)

    def seed_initial_book(self, lob: LimitOrderBook) -> None:
        """Populate initial multi-level liquidity before tick 0."""
        self.register_flow_accounts(lob)
        self._refresh_background_liquidity(lob)

    def _select_sub_regime(self, step: int) -> Tuple[str, float]:
        """Determine effective regime and volatility multiplier at current step."""
        regime = self.config.regime
        if regime == MarketRegime.BALANCED:
            return "balanced", 1.0
        if regime == MarketRegime.HIGH_VOLATILITY:
            return "high_volatility", 2.6
        if regime == MarketRegime.TOXIC_SNIPER:
            return "toxic_sniper", 1.55
        if regime == MarketRegime.QUOTE_STUFFING:
            return "quote_stuffing", 1.35
        if regime == MarketRegime.FLASH_CRASH:
            frac = step / max(1, self.config.n_steps)
            if 0.28 <= frac <= 0.34 or 0.65 <= frac <= 0.70:
                return "flash_crash", 4.4
            if 0.34 < frac <= 0.42 or 0.70 < frac <= 0.78:
                return "post_crash_recovery", 2.4
            return "balanced", 1.05

        # MIXED_ADVERSARIAL: Markov regime switching across out-of-sample phases
        if self._sub_regime_ttl <= 0:
            choices = [
                "balanced",
                "high_volatility",
                "toxic_sniper",
                "quote_stuffing",
                "flash_crash",
            ]
            probs = [0.34, 0.20, 0.24, 0.14, 0.08]
            self.current_sub_regime = str(self.rng.choice(choices, p=probs))
            self._sub_regime_ttl = int(self.rng.integers(40, 120))
        self._sub_regime_ttl -= 1

        vol_mult = {
            "balanced": 1.0,
            "high_volatility": 2.6,
            "toxic_sniper": 1.6,
            "quote_stuffing": 1.35,
            "flash_crash": 4.2,
        }[self.current_sub_regime]
        return self.current_sub_regime, vol_mult

    def step_fundamental(self, step: int) -> Tuple[str, float]:
        """Advance latent fundamental value V_t and return (sub_regime, sigma_ticks)."""
        sub_regime, vol_mult = self._select_sub_regime(step)
        sigma = self.config.base_sigma_ticks * vol_mult

        # Trigger or sustain informed directional waves (child-order toxicity)
        if self._informed_wave_ttl <= 0:
            wave_prob = 0.02 if sub_regime == "balanced" else (0.10 if sub_regime == "toxic_sniper" else 0.05)
            if self.rng.random() < wave_prob:
                self._informed_wave_side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
                self._informed_wave_ttl = int(self.rng.integers(10, 32))
                self.latent_drift_ticks = self._informed_wave_side.sign * float(self.rng.uniform(0.35, 0.85))
            else:
                self._informed_wave_side = None
                self.latent_drift_ticks *= 0.85
        else:
            self._informed_wave_ttl -= 1

        shock = float(self.rng.normal(0.0, sigma))
        if sub_regime == "flash_crash":
            # Sharp downward skew during crash bursts
            shock -= float(self.rng.uniform(0.8, 2.2)) * self.config.base_sigma_ticks
        elif sub_regime == "post_crash_recovery":
            shock += float(self.rng.uniform(0.2, 0.9)) * self.config.base_sigma_ticks

        # Weak anchor to avoid hitting tick 1 or drifting off to infinity over very long runs
        anchor_ticks = self.config.initial_price / self.config.tick_size
        mean_rev = -0.0005 * (self.fundamental_ticks_f - anchor_ticks)

        self.fundamental_ticks_f = max(20.0, self.fundamental_ticks_f + self.latent_drift_ticks + shock + mean_rev)
        return sub_regime, sigma

    def _refresh_background_liquidity(self, lob: LimitOrderBook) -> None:
        """Maintain deep passive outer-book liquidity around latent fundamental."""
        for oid in self._bg_order_ids:
            lob.cancel_order(oid)
        self._bg_order_ids.clear()

        center = max(20, int(round(self.fundamental_ticks_f)))
        offset = self.config.background_lp_offset_ticks
        depth_qty = self.config.background_lp_depth

        for level in range(3):
            bid_px = max(1, center - offset - level * 3)
            ask_px = center + offset + level * 3
            oid_b, _ = lob.submit_order(
                "bg_lp_bid", Side.BUY, depth_qty, OrderType.LIMIT, price_ticks=bid_px, post_only=True
            )
            oid_a, _ = lob.submit_order(
                "bg_lp_ask", Side.SELL, depth_qty, OrderType.LIMIT, price_ticks=ask_px, post_only=True
            )
            if oid_b is not None:
                self._bg_order_ids.append(oid_b)
            if oid_a is not None:
                self._bg_order_ids.append(oid_a)

    def execute_market_flow(self, lob: LimitOrderBook, step: int) -> FlowTelemetry:
        """Advance V_t, refresh deep liquidity, and execute noise/sniper/stuffer flow."""
        sub_regime, sigma = self.step_fundamental(step)
        self._refresh_background_liquidity(lob)

        # Clean up stale passive noise orders periodically
        if len(self._noise_resting_ids) > 40:
            for oid in self._noise_resting_ids[:20]:
                lob.cancel_order(oid)
            self._noise_resting_ids = self._noise_resting_ids[20:]

        center_ticks = int(round(self.fundamental_ticks_f))
        sniper_vol = 0
        noise_vol = 0
        stuff_cancels = 0

        # 1. Optional Quote-Stuffing / Spoofing Burst (attempts to distort naive microprice)
        if sub_regime == "quote_stuffing" or (
            self.config.quote_stuff_intensity > 0 and self.rng.random() < 0.15 * self.config.quote_stuff_intensity
        ):
            n_stuff = int(self.rng.integers(3, 9))
            bait_side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            for _ in range(n_stuff):
                bb = lob.best_bid_ticks() or (center_ticks - 2)
                ba = lob.best_ask_ticks() or (center_ticks + 2)
                px = max(1, bb - int(self.rng.integers(0, 2))) if bait_side is Side.BUY else (ba + int(self.rng.integers(0, 2)))
                qty = int(self.rng.integers(25, 65))
                oid, _ = lob.submit_order(
                    "quote_stuffer", bait_side, qty, OrderType.LIMIT, price_ticks=px, post_only=True
                )
                if oid is not None and lob.cancel_order(oid):
                    stuff_cancels += 1

        # 2. Uninformed Noise Flow (passive + aggressive orders)
        n_noise = int(self.rng.poisson(self.config.noise_arrival_rate))
        for _ in range(n_noise):
            side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            qty = int(self.rng.integers(1, 10))
            if self.rng.random() < 0.72:
                # Aggressive uninformed market/IOC taker (spread revenue source for MMs)
                _, fills = lob.submit_order("noise_taker", side, qty, OrderType.MARKET)
                noise_vol += sum(f.qty for f in fills)
            else:
                # Passive uninformed limit order near fundamental
                offset = int(self.rng.integers(1, 5))
                px = max(1, center_ticks - offset) if side is Side.BUY else (center_ticks + offset)
                acc = "noise_passive_bid" if side is Side.BUY else "noise_passive_ask"
                oid, fills = lob.submit_order(acc, side, qty, OrderType.LIMIT, price_ticks=px, post_only=True)
                if oid is not None:
                    self._noise_resting_ids.append(oid)
                noise_vol += sum(f.qty for f in fills)

        # 3. Informed Directional Wave (child orders sweeping in wave direction)
        if self._informed_wave_side is not None:
            wave_qty = int(self.rng.integers(3, 9))
            _, fills = lob.submit_order("informed_sniper", self._informed_wave_side, wave_qty, OrderType.MARKET)
            sniper_vol += sum(f.qty for f in fills)

        # 4. Latency-Advantaged Informed Snipers & Arbitrageurs (keep LOB anchored near V_t)
        sniper_active_prob = 0.16 if sub_regime == "balanced" else (0.90 if sub_regime in ("toxic_sniper", "flash_crash") else 0.45)
        sniper_active_prob = min(1.0, sniper_active_prob * self.config.sniper_intensity)
        perceived_v = self.fundamental_ticks_f + 0.5 * self.latent_drift_ticks
        edge_threshold = 0.85

        ba = lob.best_ask_ticks()
        bb = lob.best_bid_ticks()
        # Hard arbitrage bound: if any quote is > 4 ticks stale vs V_t, arbitrage sweeps immediately
        large_mispricing = (
            (ba is not None and (perceived_v - ba) > 4.0)
            or (bb is not None and (bb - perceived_v) > 4.0)
        )
        if large_mispricing or self.rng.random() < sniper_active_prob:
            if ba is not None and (perceived_v - ba) > edge_threshold:
                sweep_limit = max(ba, int(np.floor(perceived_v)))
                sniper_qty = int(self.rng.integers(30, 80)) if (perceived_v - ba) > 4.0 else int(self.rng.integers(6, 16))
                _, fills = lob.submit_order(
                    "informed_sniper", Side.BUY, sniper_qty, OrderType.IOC, price_ticks=sweep_limit
                )
                sniper_vol += sum(f.qty for f in fills)

            bb = lob.best_bid_ticks()
            if bb is not None and (bb - perceived_v) > edge_threshold:
                sweep_limit = max(1, min(bb, int(np.ceil(perceived_v))))
                sniper_qty = int(self.rng.integers(30, 80)) if (bb - perceived_v) > 4.0 else int(self.rng.integers(6, 16))
                _, fills = lob.submit_order(
                    "informed_sniper", Side.SELL, sniper_qty, OrderType.IOC, price_ticks=sweep_limit
                )
                sniper_vol += sum(f.qty for f in fills)

        # 5. Flash-Crash Directional Liquidation Sweeps
        if sub_regime == "flash_crash" and self.rng.random() < 0.75:
            crash_qty = int(self.rng.integers(8, 20))
            _, fills = lob.submit_order("informed_sniper", Side.SELL, crash_qty, OrderType.MARKET)
            sniper_vol += sum(f.qty for f in fills)

        # Refresh outer-book anchor liquidity at end of flow step as well
        self._refresh_background_liquidity(lob)

        return FlowTelemetry(
            timestamp=lob.timestamp,
            fundamental_price=round(self.fundamental_ticks_f * lob.tick_size, 6),
            fundamental_ticks=center_ticks,
            active_regime=sub_regime,
            sigma_ticks=sigma,
            sniper_volume=sniper_vol,
            noise_volume=noise_vol,
            stuff_cancels=stuff_cancels,
        )
