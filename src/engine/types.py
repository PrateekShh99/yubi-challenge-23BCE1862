"""Core data structures and configuration types for the LOB and market-making simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class Side(str, Enum):
    """Order side in the Limit Order Book."""

    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(str, Enum):
    """Supported order execution types."""

    LIMIT = "LIMIT"
    IOC = "IOC"       # Immediate-or-Cancel (sweeps book, cancels remainder)
    MARKET = "MARKET" # Sweeps book up to available depth


class MarketRegime(str, Enum):
    """Market microstructure regimes for out-of-sample and adversarial evaluation."""

    BALANCED = "balanced"
    HIGH_VOLATILITY = "high_volatility"
    TOXIC_SNIPER = "toxic_sniper"
    FLASH_CRASH = "flash_crash"
    QUOTE_STUFFING = "quote_stuffing"
    MIXED_ADVERSARIAL = "mixed_adversarial"


@dataclass(slots=True)
class Order:
    """Internal Limit Order Book order representation using integer price ticks."""

    order_id: int
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    timestamp: int
    remaining_qty: int = field(init=False)
    post_only: bool = False

    def __post_init__(self) -> None:
        if self.qty <= 0:
            raise ValueError(f"Order qty must be positive, got {self.qty}")
        if self.price_ticks <= 0:
            raise ValueError(f"Order price_ticks must be positive, got {self.price_ticks}")
        self.remaining_qty = self.qty


@dataclass(frozen=True, slots=True)
class Trade:
    """Executed fill record produced by the matching engine."""

    trade_id: int
    timestamp: int
    price_ticks: int
    price: float
    qty: int
    aggressor_id: str
    maker_id: str
    aggressor_side: Side
    aggressor_fee: float
    maker_fee: float
    mid_at_fill: float


@dataclass(frozen=True, slots=True)
class PriceLevel:
    """Aggregated L2 depth at a single integer tick price."""

    price_ticks: int
    price: float
    total_qty: int
    order_count: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Immutable L1/L2 order book snapshot observable by agents at tick t."""

    timestamp: int
    tick_size: float
    best_bid_ticks: Optional[int]
    best_ask_ticks: Optional[int]
    best_bid_qty: int
    best_ask_qty: int
    mid_price: float
    microprice: float
    spread_ticks: Optional[int]
    bids: Tuple[PriceLevel, ...]
    asks: Tuple[PriceLevel, ...]
    recent_trades: Tuple[Trade, ...]
    cancel_count_step: int = 0
    add_count_step: int = 0
    maker_fee_bps: float = -0.2
    remaining_steps: Optional[int] = None


@dataclass(frozen=True, slots=True)
class Quote:
    """Two-sided (or one-sided when qty == 0) market maker quote."""

    bid_ticks: Optional[int]
    bid_qty: int
    ask_ticks: Optional[int]
    ask_qty: int
    reason: str = ""


@dataclass(slots=True)
class AgentAccount:
    """Exact financial accounting state for a single market participant."""

    agent_id: str
    initial_cash: float
    cash: float
    inventory: int = 0
    fees_paid: float = 0.0
    volume_traded: int = 0
    maker_volume: int = 0
    taker_volume: int = 0
    num_fills: int = 0
    realized_pnl: float = 0.0
    avg_entry_price: float = 0.0
    peak_equity: float = 0.0
    max_drawdown: float = 0.0
    kill_switched: bool = False

    def __post_init__(self) -> None:
        if self.peak_equity == 0.0:
            self.peak_equity = self.initial_cash

    def mark_to_market(self, mark_price: float) -> float:
        """Compute exact net equity = cash + inventory * mark_price."""
        return self.cash + self.inventory * mark_price

    def net_pnl(self, mark_price: float) -> float:
        """Compute total PnL relative to initial cash."""
        return self.mark_to_market(mark_price) - self.initial_cash

    def update_drawdown(self, mark_price: float) -> float:
        """Update peak equity and maximum drawdown tracking."""
        equity = self.mark_to_market(mark_price)
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = self.peak_equity - equity
        if dd > self.max_drawdown:
            self.max_drawdown = dd
        return dd


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Pre-trade risk & invariant boundaries enforced on every MM quote."""

    max_inventory: int = 100
    max_order_qty: int = 15
    min_spread_ticks: int = 1
    max_spread_ticks: int = 200
    max_drawdown_limit: float = 2500.0
    max_quote_skew_ticks: int = 80
    post_only: bool = True


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Deterministic configuration for a simulation or tournament run."""

    n_steps: int = 2000
    seed: int = 42
    initial_price: float = 100.0
    tick_size: float = 0.01
    initial_cash: float = 100_000.0
    maker_fee_bps: float = -0.2  # -0.2 bps maker rebate
    taker_fee_bps: float = 1.0   # +1.0 bps taker fee
    regime: MarketRegime = MarketRegime.MIXED_ADVERSARIAL
    base_sigma_ticks: float = 0.90
    noise_arrival_rate: float = 3.2
    sniper_intensity: float = 1.0
    quote_stuff_intensity: float = 1.0
    background_lp_depth: int = 40
    background_lp_offset_ticks: int = 12
    mm_latency_steps: int = 0
    risk_limits: RiskLimits = field(default_factory=RiskLimits)
