"""Head-to-head multi-agent tournament and out-of-sample benchmark runner."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.agents import (
    AdversarialMM,
    AdversarialMM_Phase2,
    AggressiveASMM,
    GLFTBetaRival,
    KalmanSkewRival,
    LatencyArbMM,
    MarketMakerAgent,
    NaiveSymmetricMM,
    OrderLifecycleManager,
    PennyJumperMM,
    PredatoryBaiterMM,
    VanillaASMM,
)
from src.agents.order_manager import OrderStatus
from src.engine.flow import AdversarialFlowEngine
from src.engine.lob import LimitOrderBook
from src.engine.types import MarketRegime, OrderType, RiskLimits, Side, SimulationConfig
from src.tournament.metrics import AgentMetrics, compute_agent_metrics

AgentFactory = Callable[[RiskLimits], MarketMakerAgent]


@dataclass(frozen=True, slots=True)
class InvariantAudit:
    """Runtime invariant verification summary over the entire episode."""

    all_passed: bool
    max_inventory_breaches: int
    crossed_book_events: int
    max_cash_conservation_error: float
    max_inventory_conservation_error: int
    self_trade_events: int


@dataclass(slots=True)
class TournamentResult:
    """Complete result from a multi-agent head-to-head simulation run."""

    regime: str
    seed: int
    n_steps: int
    elapsed_ms: float
    leaderboard: List[AgentMetrics]
    invariants: InvariantAudit
    timestamps: List[int]
    mid_prices: List[float]
    fundamental_prices: List[float]
    vpin_series: List[float]
    equity_curves: Dict[str, List[float]]
    inventory_curves: Dict[str, List[int]]
    replay_digest: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime,
            "seed": self.seed,
            "n_steps": self.n_steps,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "leaderboard": [m.to_dict() for m in self.leaderboard],
            "invariants": asdict(self.invariants),
            "timestamps": self.timestamps,
            "mid_prices": self.mid_prices,
            "fundamental_prices": self.fundamental_prices,
            "vpin_series": self.vpin_series,
            "equity_curves": self.equity_curves,
            "inventory_curves": self.inventory_curves,
            "replay_digest": self.replay_digest,
        }


def default_agent_factories() -> List[AgentFactory]:
    """Standard tournament lineup: our AdversarialMM vs 3 distinct baselines."""
    return [
        lambda limits: AdversarialMM(agent_id="AdversarialMM", limits=limits),
        lambda limits: VanillaASMM(agent_id="VanillaASMM", limits=limits),
        lambda limits: PennyJumperMM(agent_id="PennyJumperMM", limits=limits),
        lambda limits: NaiveSymmetricMM(agent_id="NaiveSymmetricMM", limits=limits),
    ]


def final_round_factories() -> List[AgentFactory]:
    """6-agent Live Final Round lineup including aggressive and predatory rivals."""
    return [
        lambda limits: AdversarialMM(agent_id="AdversarialMM", limits=limits),
        lambda limits: AggressiveASMM(agent_id="AggressiveASMM", limits=limits),
        lambda limits: PredatoryBaiterMM(agent_id="PredatoryBaiterMM", limits=limits),
        lambda limits: VanillaASMM(agent_id="VanillaASMM", limits=limits),
        lambda limits: PennyJumperMM(agent_id="PennyJumperMM", limits=limits),
        lambda limits: NaiveSymmetricMM(agent_id="NaiveSymmetricMM", limits=limits),
    ]


def self_play_factories() -> List[AgentFactory]:
    """6-agent self-play stress lineup: AdversarialMM vs clones, LatencyArb, and Predators."""
    return [
        lambda limits: AdversarialMM(agent_id="AdversarialMM", limits=limits),
        lambda limits: AdversarialMM(
            agent_id="AdversarialMM_Tight", limits=limits, base_gamma=0.022, tox_widen_coef=1.45
        ),
        lambda limits: AdversarialMM(
            agent_id="AdversarialMM_Wide", limits=limits, base_gamma=0.052, tox_widen_coef=2.40
        ),
        lambda limits: LatencyArbMM(agent_id="LatencyArbMM", limits=limits),
        lambda limits: PredatoryBaiterMM(agent_id="PredatoryBaiterMM", limits=limits),
        lambda limits: AggressiveASMM(agent_id="AggressiveASMM", limits=limits),
    ]


def grand_tournament_factories(
    phase3_params: Optional[Dict[str, Any]] = None,
    load_calibrated: bool = True,
) -> List[AgentFactory]:
    """Full 10-agent Grand Ranking lineup including Phase 3, Phase 2, and all rival archetypes."""
    p = dict(phase3_params) if phase3_params is not None else {}
    return [
        lambda limits: AdversarialMM(
            agent_id="AdversarialMM",
            limits=limits,
            load_calibrated=load_calibrated,
            **p,
        ),
        lambda limits: AdversarialMM_Phase2(agent_id="AdversarialMM_Phase2", limits=limits),
        lambda limits: KalmanSkewRival(agent_id="KalmanSkewRival", limits=limits),
        lambda limits: GLFTBetaRival(agent_id="GLFTBetaRival", limits=limits),
        lambda limits: AggressiveASMM(agent_id="AggressiveASMM", limits=limits),
        lambda limits: PredatoryBaiterMM(agent_id="PredatoryBaiterMM", limits=limits),
        lambda limits: LatencyArbMM(agent_id="LatencyArbMM", limits=limits),
        lambda limits: VanillaASMM(agent_id="VanillaASMM", limits=limits),
        lambda limits: PennyJumperMM(agent_id="PennyJumperMM", limits=limits),
        lambda limits: NaiveSymmetricMM(agent_id="NaiveSymmetricMM", limits=limits),
    ]


def _sync_order_manager_from_lob(om: OrderLifecycleManager, lob: LimitOrderBook, prev_trades: Sequence[Any], agent_id: str) -> None:
    """Reconcile resting OrderLifecycleManager state with actual LOB resting queue and fills."""
    for tr in prev_trades:
        if tr.maker_id == agent_id:
            om.on_fill(tr.trade_id, tr.qty)

    for cid, mo in list(om._orders.items()):
        if mo.exchange_order_id is None:
            continue
        resting = lob._orders.get(mo.exchange_order_id)
        if resting is not None:
            mo.filled_qty = max(mo.filled_qty, mo.qty - resting.remaining_qty)
            if mo.filled_qty >= mo.qty:
                mo.status = OrderStatus.FILLED
        elif mo.status in (OrderStatus.OPEN, OrderStatus.PENDING_CANCEL):
            # Gone from book without client cancel ack -> filled against aggressor
            mo.filled_qty = mo.qty
            mo.status = OrderStatus.FILLED
    om.prune_terminal()


def _cancel_side_orders(om: OrderLifecycleManager, lob: LimitOrderBook, side: Side) -> None:
    for cid, mo in list(om._orders.items()):
        if mo.side is side and mo.status in (OrderStatus.OPEN, OrderStatus.PENDING_NEW, OrderStatus.PENDING_CANCEL):
            if mo.exchange_order_id is not None:
                lob.cancel_order(mo.exchange_order_id)
            om.on_cancel_ack(client_id=cid)
    om.prune_terminal()


def run_tournament(
    config: Optional[SimulationConfig] = None,
    factories: Optional[Sequence[AgentFactory]] = None,
    downsample_points: int = 250,
) -> TournamentResult:
    """Execute a deterministic head-to-head market-making tournament."""
    cfg = config or SimulationConfig()
    agent_factories = list(factories) if factories is not None else default_agent_factories()

    t_start = time.perf_counter()
    lob = LimitOrderBook(
        tick_size=cfg.tick_size,
        maker_fee_bps=cfg.maker_fee_bps,
        taker_fee_bps=cfg.taker_fee_bps,
        reference_price=cfg.initial_price,
    )
    flow = AdversarialFlowEngine(cfg)
    flow.seed_initial_book(lob)

    agents: List[MarketMakerAgent] = [factory(cfg.risk_limits) for factory in agent_factories]
    for ag in agents:
        lob.register_account(ag.agent_id, initial_cash=cfg.initial_cash, stp_enabled=True)

    order_rng = np.random.default_rng(cfg.seed + 10_007)

    mid_prices: List[float] = []
    fundamental_prices: List[float] = []
    vpin_series: List[float] = []
    equity_curves: Dict[str, List[float]] = {ag.agent_id: [] for ag in agents}
    inventory_curves: Dict[str, List[int]] = {ag.agent_id: [] for ag in agents}
    latencies_ns: Dict[str, List[int]] = {ag.agent_id: [] for ag in agents}
    two_sided_steps: Dict[str, int] = {ag.agent_id: 0 for ag in agents}

    order_managers: Dict[str, OrderLifecycleManager] = {}
    for ag in agents:
        existing_om = getattr(ag, "order_manager", None)
        if isinstance(existing_om, OrderLifecycleManager):
            existing_om.reset()
            order_managers[ag.agent_id] = existing_om
        else:
            order_managers[ag.agent_id] = OrderLifecycleManager(max_msgs_per_window=80, window_steps=10, qty_hysteresis=0)

    mm_latency = max(0, int(cfg.mm_latency_steps))
    latency_pipe: Dict[int, List[Tuple[str, str, Dict[str, Any]]]] = {}

    inv_breaches = 0
    crossed_events = 0
    max_cash_err = 0.0
    max_inv_err = 0
    last_trade_idx = 0

    for step in range(cfg.n_steps):
        # 0. Deliver any in-flight cancels/orders maturing at `step` (for mm_latency_steps > 0)
        due_events = latency_pipe.pop(step, [])
        for ag_id, action, payload in due_events:
            om = order_managers[ag_id]
            if action == "CANCEL":
                cid = int(payload["cid"])
                exch_id = payload.get("exch_id")
                if exch_id is not None:
                    lob.cancel_order(int(exch_id))
                om.on_cancel_ack(client_id=cid)
            elif action == "SUBMIT":
                cid = int(payload["cid"])
                mo = om._orders.get(cid)
                if mo is None or mo.status != OrderStatus.PENDING_NEW:
                    continue
                side = payload["side"]
                qty = int(payload["qty"])
                px_ticks = int(payload["px_ticks"])
                acc_cur = lob.accounts[ag_id]
                # Final safety headroom guard at exchange arrival
                if side is Side.BUY and acc_cur.inventory + lob.resting_exposure(ag_id)[0] + qty > cfg.risk_limits.max_inventory:
                    om.on_reject(cid)
                    continue
                if side is Side.SELL and acc_cur.inventory - lob.resting_exposure(ag_id)[1] - qty < -cfg.risk_limits.max_inventory:
                    om.on_reject(cid)
                    continue
                exch_id, fills = lob.submit_order(
                    ag_id,
                    side,
                    qty,
                    OrderType.LIMIT,
                    price_ticks=px_ticks,
                    post_only=cfg.risk_limits.post_only,
                )
                for tr in fills:
                    om.on_fill(tr.trade_id, tr.qty, client_id=cid)
                if exch_id is not None:
                    om.on_ack(cid, exch_id)
                elif not fills:
                    om.on_reject(cid)
                else:
                    mo.filled_qty = mo.qty
                    mo.status = OrderStatus.FILLED

        step_recent_trades = lob.trades[last_trade_idx:]
        last_trade_idx = len(lob.trades)
        for ag in agents:
            _sync_order_manager_from_lob(order_managers[ag.agent_id], lob, step_recent_trades, ag.agent_id)

        # Randomize agent quote refresh order per step to eliminate positional latency bias
        order_idx = order_rng.permutation(len(agents))
        snapshot = lob.snapshot(depth=5, remaining_steps=cfg.n_steps - step)

        for idx in order_idx:
            ag = agents[int(idx)]
            acc = lob.accounts[ag.agent_id]
            om = order_managers[ag.agent_id]

            t0_ns = time.perf_counter_ns()
            raw_quote = ag.compute_quote(snapshot, acc)

            if mm_latency == 0:
                if om.qty_hysteresis > 0 and not acc.kill_switched:
                    # FIFO-preserving hysteresis on unchanged price/qty sides
                    pre_safe = ag.risk_guard.sanitize(
                        raw_quote,
                        acc,
                        mark_price=snapshot.mid_price,
                        book_best_bid_ticks=None,
                        book_best_ask_ticks=None,
                        tick_size=cfg.tick_size,
                    )
                    cur_b_px, cur_b_q, cur_a_px, cur_a_q = om.active_quote()
                    buy_headroom = max(0, cfg.risk_limits.max_inventory - acc.inventory)
                    sell_headroom = max(0, cfg.risk_limits.max_inventory + acc.inventory)
                    rep_bid = acc.kill_switched or om.should_replace_side(Side.BUY, pre_safe.bid_ticks, pre_safe.bid_qty) or (cur_b_q > buy_headroom)
                    rep_ask = acc.kill_switched or om.should_replace_side(Side.SELL, pre_safe.ask_ticks, pre_safe.ask_qty) or (cur_a_q > sell_headroom)

                    # Avoid self-cross or post-only breach against our kept opposite quote
                    if not rep_bid and pre_safe.ask_ticks is not None and cur_b_px is not None and pre_safe.ask_ticks <= cur_b_px:
                        rep_bid = True
                    if not rep_ask and pre_safe.bid_ticks is not None and cur_a_px is not None and pre_safe.bid_ticks >= cur_a_px:
                        rep_ask = True

                    if rep_bid:
                        _cancel_side_orders(om, lob, Side.BUY)
                    if rep_ask:
                        _cancel_side_orders(om, lob, Side.SELL)

                    rem_b, rem_s = lob.resting_exposure(ag.agent_id)
                    safe_quote = ag.risk_guard.sanitize(
                        raw_quote,
                        acc,
                        mark_price=snapshot.mid_price,
                        book_best_bid_ticks=lob.best_bid_ticks(),
                        book_best_ask_ticks=lob.best_ask_ticks(),
                        tick_size=cfg.tick_size,
                        pending_buy_qty=rem_b,
                        pending_sell_qty=rem_s,
                    )
                    t1_ns = time.perf_counter_ns()
                    latencies_ns[ag.agent_id].append(t1_ns - t0_ns)

                    if rep_bid and safe_quote.bid_ticks is not None and safe_quote.bid_qty > 0:
                        oid_b, _ = lob.submit_order(
                            ag.agent_id,
                            Side.BUY,
                            safe_quote.bid_qty,
                            OrderType.LIMIT,
                            price_ticks=safe_quote.bid_ticks,
                            post_only=cfg.risk_limits.post_only,
                        )
                        if oid_b is not None:
                            om.register_new(Side.BUY, safe_quote.bid_ticks, safe_quote.bid_qty, step, exchange_order_id=oid_b)
                    if rep_ask and safe_quote.ask_ticks is not None and safe_quote.ask_qty > 0:
                        oid_a, _ = lob.submit_order(
                            ag.agent_id,
                            Side.SELL,
                            safe_quote.ask_qty,
                            OrderType.LIMIT,
                            price_ticks=safe_quote.ask_ticks,
                            post_only=cfg.risk_limits.post_only,
                        )
                        if oid_a is not None:
                            om.register_new(Side.SELL, safe_quote.ask_ticks, safe_quote.ask_qty, step, exchange_order_id=oid_a)
                else:
                    lob.cancel_all(ag.agent_id)
                    safe_quote = ag.risk_guard.sanitize(
                        raw_quote,
                        acc,
                        mark_price=snapshot.mid_price,
                        book_best_bid_ticks=lob.best_bid_ticks(),
                        book_best_ask_ticks=lob.best_ask_ticks(),
                        tick_size=cfg.tick_size,
                    )
                    t1_ns = time.perf_counter_ns()
                    latencies_ns[ag.agent_id].append(t1_ns - t0_ns)

                    if safe_quote.bid_ticks is not None and safe_quote.bid_qty > 0:
                        lob.submit_order(
                            ag.agent_id,
                            Side.BUY,
                            safe_quote.bid_qty,
                            OrderType.LIMIT,
                            price_ticks=safe_quote.bid_ticks,
                            post_only=cfg.risk_limits.post_only,
                        )
                    if safe_quote.ask_ticks is not None and safe_quote.ask_qty > 0:
                        lob.submit_order(
                            ag.agent_id,
                            Side.SELL,
                            safe_quote.ask_qty,
                            OrderType.LIMIT,
                            price_ticks=safe_quote.ask_ticks,
                            post_only=cfg.risk_limits.post_only,
                        )
            else:
                # Realistic delayed order & cancel acknowledgement pipeline (non-netted exposure invariant)
                for cid, mo in list(om._orders.items()):
                    if mo.status == OrderStatus.OPEN:
                        should_cxl = (
                            (mo.side is Side.BUY and om.should_replace_side(Side.BUY, raw_quote.bid_ticks, raw_quote.bid_qty, force=acc.kill_switched))
                            or (mo.side is Side.SELL and om.should_replace_side(Side.SELL, raw_quote.ask_ticks, raw_quote.ask_qty, force=acc.kill_switched))
                        )
                        if should_cxl and om.can_send_messages(step, 1):
                            om.mark_pending_cancel(cid)
                            om.record_messages(step, 1)
                            latency_pipe.setdefault(step + mm_latency, []).append(
                                (ag.agent_id, "CANCEL", {"cid": cid, "exch_id": mo.exchange_order_id})
                            )

                pend_b, pend_s = om.pending_exposure()
                safe_quote = ag.risk_guard.sanitize(
                    raw_quote,
                    acc,
                    mark_price=snapshot.mid_price,
                    book_best_bid_ticks=lob.best_bid_ticks(),
                    book_best_ask_ticks=lob.best_ask_ticks(),
                    tick_size=cfg.tick_size,
                    pending_buy_qty=pend_b,
                    pending_sell_qty=pend_s,
                )
                t1_ns = time.perf_counter_ns()
                latencies_ns[ag.agent_id].append(t1_ns - t0_ns)

                cur_b_px, cur_b_q, cur_a_px, cur_a_q = om.active_quote()
                if cur_b_px is None and safe_quote.bid_ticks is not None and safe_quote.bid_qty > 0 and om.can_send_messages(step, 1):
                    cid_b = om.register_new(Side.BUY, safe_quote.bid_ticks, safe_quote.bid_qty, step, exchange_order_id=None)
                    om.record_messages(step, 1)
                    latency_pipe.setdefault(step + mm_latency, []).append(
                        (ag.agent_id, "SUBMIT", {"cid": cid_b, "side": Side.BUY, "px_ticks": safe_quote.bid_ticks, "qty": safe_quote.bid_qty})
                    )
                if cur_a_px is None and safe_quote.ask_ticks is not None and safe_quote.ask_qty > 0 and om.can_send_messages(step, 1):
                    cid_a = om.register_new(Side.SELL, safe_quote.ask_ticks, safe_quote.ask_qty, step, exchange_order_id=None)
                    om.record_messages(step, 1)
                    latency_pipe.setdefault(step + mm_latency, []).append(
                        (ag.agent_id, "SUBMIT", {"cid": cid_a, "side": Side.SELL, "px_ticks": safe_quote.ask_ticks, "qty": safe_quote.ask_qty})
                    )

            live_b, live_s = lob.resting_exposure(ag.agent_id)
            if live_b > 0 and live_s > 0:
                two_sided_steps[ag.agent_id] += 1

        # Execute external market and adversarial order flow against resting MM quotes
        telemetry = flow.execute_market_flow(lob, step=step)

        # Rotate step telemetry and advance simulation clock
        lob.advance_step()
        mark_mid = lob.mid_price()
        mid_prices.append(mark_mid)
        fundamental_prices.append(telemetry.fundamental_price)

        # Record VPIN from AdversarialMM if present (for visualization)
        vpin_val = 0.0
        for ag in agents:
            if isinstance(ag, AdversarialMM) and ag.last_signal is not None:
                vpin_val = ag.last_signal.vpin
                break
        vpin_series.append(round(vpin_val, 4))

        # Verify invariants and record curves
        bb = lob.best_bid_ticks()
        ba = lob.best_ask_ticks()
        if bb is not None and ba is not None and bb >= ba:
            crossed_events += 1

        max_cash_err = max(max_cash_err, abs(lob.cash_conservation_error()))
        max_inv_err = max(max_inv_err, abs(lob.total_inventory_imbalance()))

        for ag in agents:
            acc = lob.accounts[ag.agent_id]
            if abs(acc.inventory) > cfg.risk_limits.max_inventory:
                inv_breaches += 1
            equity_curves[ag.agent_id].append(acc.mark_to_market(mark_mid))
            inventory_curves[ag.agent_id].append(acc.inventory)

    # Check zero self-trades among registered MM agents
    mm_ids = {ag.agent_id for ag in agents}
    self_trades = sum(
        1 for tr in lob.trades if tr.aggressor_id == tr.maker_id and tr.aggressor_id in mm_ids
    )

    leaderboard: List[AgentMetrics] = []
    for ag in agents:
        metrics = compute_agent_metrics(
            agent_id=ag.agent_id,
            account=lob.accounts[ag.agent_id],
            equity_curve=equity_curves[ag.agent_id],
            inventory_curve=inventory_curves[ag.agent_id],
            mid_prices=mid_prices,
            trades=lob.trades,
            latencies_ns=latencies_ns[ag.agent_id],
            two_sided_steps=two_sided_steps[ag.agent_id],
            total_steps=cfg.n_steps,
        )
        leaderboard.append(metrics)

    # Rank primarily by Net PnL (descending), tie-break by Sharpe
    leaderboard.sort(key=lambda m: (m.net_pnl, m.sharpe_ratio), reverse=True)

    hasher = hashlib.sha256()
    hasher.update(f"{cfg.regime.value}:{cfg.seed}:{cfg.n_steps}:{mm_latency}".encode("utf-8"))
    for tr in lob.trades:
        hasher.update(f"|{tr.trade_id},{tr.timestamp},{tr.price_ticks},{tr.qty},{tr.aggressor_id},{tr.maker_id}".encode("utf-8"))
    for m in leaderboard:
        hasher.update(f"|{m.agent_id}:{m.net_pnl:.2f}:{m.num_fills}".encode("utf-8"))
    replay_digest = hasher.hexdigest()[:16]

    elapsed_ms = (time.perf_counter() - t_start) * 1_000.0
    invariants = InvariantAudit(
        all_passed=(
            inv_breaches == 0
            and crossed_events == 0
            and max_cash_err < 1e-5
            and max_inv_err == 0
            and self_trades == 0
        ),
        max_inventory_breaches=inv_breaches,
        crossed_book_events=crossed_events,
        max_cash_conservation_error=round(max_cash_err, 9),
        max_inventory_conservation_error=max_inv_err,
        self_trade_events=self_trades,
    )

    # Downsample curves cleanly for API/JSON payloads while keeping exact start/end
    stride = max(1, cfg.n_steps // max(10, downsample_points))
    sample_idx = list(range(0, cfg.n_steps, stride))
    if sample_idx and sample_idx[-1] != cfg.n_steps - 1:
        sample_idx.append(cfg.n_steps - 1)

    return TournamentResult(
        regime=cfg.regime.value,
        seed=cfg.seed,
        n_steps=cfg.n_steps,
        elapsed_ms=elapsed_ms,
        leaderboard=leaderboard,
        invariants=invariants,
        timestamps=sample_idx,
        mid_prices=[round(mid_prices[i], 4) for i in sample_idx],
        fundamental_prices=[round(fundamental_prices[i], 4) for i in sample_idx],
        vpin_series=[vpin_series[i] for i in sample_idx],
        equity_curves={
            k: [round(v[i] - cfg.initial_cash, 2) for i in sample_idx]
            for k, v in equity_curves.items()
        },
        inventory_curves={k: [inventory_curves[k][i] for i in sample_idx] for k in inventory_curves},
        replay_digest=replay_digest,
    )


def run_multi_regime_benchmark(
    seeds: Sequence[int] = (42, 101, 2026),
    n_steps: int = 1500,
    factories_fn: Optional[Callable[[], Sequence[AgentFactory]]] = None,
) -> Dict[str, Any]:
    """Run out-of-sample head-to-head tournaments across all market regimes and seeds."""
    regimes = [
        MarketRegime.BALANCED,
        MarketRegime.HIGH_VOLATILITY,
        MarketRegime.TOXIC_SNIPER,
        MarketRegime.FLASH_CRASH,
        MarketRegime.QUOTE_STUFFING,
        MarketRegime.MIXED_ADVERSARIAL,
    ]
    runs: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, float]] = {}

    for regime in regimes:
        regime_pnls: Dict[str, List[float]] = {}
        regime_sharpes: Dict[str, List[float]] = {}
        regime_dds: Dict[str, List[float]] = {}
        regime_mk5: Dict[str, List[float]] = {}
        regime_lat99: Dict[str, List[float]] = {}
        regime_uptimes: Dict[str, List[float]] = {}
        regime_as_costs: Dict[str, List[float]] = {}
        all_invs_ok = True

        for seed in seeds:
            active_factories = list(factories_fn()) if factories_fn is not None else default_agent_factories()
            res = run_tournament(SimulationConfig(n_steps=n_steps, seed=int(seed), regime=regime), factories=active_factories)
            all_invs_ok = all_invs_ok and res.invariants.all_passed
            for m in res.leaderboard:
                regime_pnls.setdefault(m.agent_id, []).append(m.net_pnl)
                regime_sharpes.setdefault(m.agent_id, []).append(m.sharpe_ratio)
                regime_dds.setdefault(m.agent_id, []).append(m.max_drawdown)
                regime_mk5.setdefault(m.agent_id, []).append(m.markout_5_bps)
                regime_lat99.setdefault(m.agent_id, []).append(m.latency_p99_us)
                regime_uptimes.setdefault(m.agent_id, []).append(m.two_sided_uptime_pct)
                regime_as_costs.setdefault(m.agent_id, []).append(m.adverse_selection_cost)

                agg = aggregate.setdefault(
                    m.agent_id,
                    {"total_pnl": 0.0, "wins": 0.0, "sharpe_sum": 0.0, "dd_max": 0.0, "uptime_sum": 0.0, "as_cost_sum": 0.0, "runs": 0.0},
                )
                agg["total_pnl"] += m.net_pnl
                agg["sharpe_sum"] += m.sharpe_ratio
                agg["dd_max"] = max(agg["dd_max"], m.max_drawdown)
                agg["uptime_sum"] += m.two_sided_uptime_pct
                agg["as_cost_sum"] += m.adverse_selection_cost
                agg["runs"] += 1.0
            if res.leaderboard:
                aggregate[res.leaderboard[0].agent_id]["wins"] += 1.0

        summary_rows = []
        for aid in regime_pnls:
            summary_rows.append(
                {
                    "agent_id": aid,
                    "mean_pnl": round(float(np.mean(regime_pnls[aid])), 2),
                    "mean_sharpe": round(float(np.mean(regime_sharpes[aid])), 3),
                    "mean_max_dd": round(float(np.mean(regime_dds[aid])), 2),
                    "mean_markout_5_bps": round(float(np.mean(regime_mk5[aid])), 3),
                    "mean_uptime_pct": round(float(np.mean(regime_uptimes[aid])), 1),
                    "mean_as_cost": round(float(np.mean(regime_as_costs[aid])), 2),
                    "mean_p99_us": round(float(np.mean(regime_lat99[aid])), 2),
                }
            )
        summary_rows.sort(key=lambda r: r["mean_pnl"], reverse=True)
        runs.append(
            {
                "regime": regime.value,
                "invariants_passed": all_invs_ok,
                "rankings": summary_rows,
            }
        )

    overall = []
    for aid, stats in aggregate.items():
        n = max(1.0, stats["runs"])
        overall.append(
            {
                "agent_id": aid,
                "cumulative_pnl": round(stats["total_pnl"], 2),
                "mean_pnl_per_run": round(stats["total_pnl"] / n, 2),
                "mean_sharpe": round(stats["sharpe_sum"] / n, 3),
                "worst_drawdown": round(stats["dd_max"], 2),
                "mean_uptime_pct": round(stats["uptime_sum"] / n, 1),
                "mean_as_cost": round(stats["as_cost_sum"] / n, 2),
                "tournament_wins": int(stats["wins"]),
                "total_runs": int(n),
            }
        )
    overall.sort(key=lambda r: r["cumulative_pnl"], reverse=True)

    return {
        "seeds": list(seeds),
        "n_steps_per_run": n_steps,
        "overall_standings": overall,
        "by_regime": runs,
    }
