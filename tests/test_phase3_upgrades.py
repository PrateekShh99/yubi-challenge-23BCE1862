"""Comprehensive Phase 3 unit, stateful fuzzing, concurrency, live-parity, and ranking tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from fastapi.testclient import TestClient
from hypothesis import given, settings
import hypothesis.strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant, Bundle
import numpy as np
import pytest

from src.agents import (
    AdversarialMM,
    AdversarialMM_Phase2,
    GLFTBetaRival,
    KalmanSkewRival,
    LiveExchangeAdapter,
    MicrostructureSignalEngine,
    OrderLifecycleManager,
    OrderStatus,
    PreTradeRiskGuard,
)
from src.agents.live_cli import process_jsonl_stream
from src.agents.signals import IntensityEstimator, KalmanFairValueFilter, OnlineToxicityLogit
from src.api.app import app
from src.engine.lob import LimitOrderBook
from src.engine.types import (
    AgentAccount,
    BookSnapshot,
    MarketRegime,
    OrderType,
    PriceLevel,
    Quote,
    RiskLimits,
    Side,
    SimulationConfig,
    Trade,
)
from src.tournament.calibration import bootstrap_mean_ci, compute_ece_brier, evaluate_toxicity_calibration
from src.tournament.exploit import run_red_team_suite
from src.tournament.runner import grand_tournament_factories, run_multi_regime_benchmark, run_tournament


def _snap(
    ts: int = 1,
    bb: int = 9998,
    ba: int = 10002,
    bq: int = 12,
    aq: int = 12,
    trades: tuple[Trade, ...] = (),
    cancels: int = 4,
    bids_extra: tuple[PriceLevel, ...] = (),
    asks_extra: tuple[PriceLevel, ...] = (),
) -> BookSnapshot:
    tick = 0.01
    mid = 0.5 * (bb + ba) * tick
    micro = ((bb * tick) * aq + (ba * tick) * bq) / max(1, bq + aq)
    bids = (PriceLevel(bb, bb * tick, bq, 1),) + bids_extra
    asks = (PriceLevel(ba, ba * tick, aq, 1),) + asks_extra
    return BookSnapshot(
        timestamp=ts,
        tick_size=tick,
        best_bid_ticks=bb,
        best_ask_ticks=ba,
        best_bid_qty=bq,
        best_ask_qty=aq,
        mid_price=mid,
        microprice=micro,
        spread_ticks=ba - bb,
        bids=bids,
        asks=asks,
        recent_trades=trades,
        cancel_count_step=cancels,
        add_count_step=4,
    )


def test_kalman_filter_converges_on_known_jump_and_rejects_spoof() -> None:
    kf = KalmanFairValueFilter()
    kf.step(10_000.0, cancel_spike_ratio=1.0, spread_ticks=2, trade_impact_ticks=0.0, sigma_ticks=1.0)
    for _ in range(25):
        fair, alpha, std = kf.step(10_012.0, cancel_spike_ratio=1.0, spread_ticks=2, trade_impact_ticks=0.3, sigma_ticks=1.0)
    assert abs(fair - 10_012.0) < 0.75
    assert std > 0.0 and math.isfinite(alpha)

    # Massive cancel burst (spoof attack) with outlier observation -> Kalman uncertainty R spikes & ignores outlier
    fair_before = fair
    fair_spoof, _, std_spoof = kf.step(10_060.0, cancel_spike_ratio=6.5, spread_ticks=8, trade_impact_ticks=0.0, sigma_ticks=1.0)
    assert abs(fair_spoof - fair_before) < 15.0
    assert std_spoof > 0.0


def test_signed_kyle_lambda_learns_negative_and_positive_regimes() -> None:
    eng_pos = MicrostructureSignalEngine()
    mid = 10_000
    for t in range(1, 50):
        mid += 1
        tr = (Trade(t, t, mid, mid * 0.01, 10, "t", "m", Side.BUY, 0.0, 0.0, mid * 0.01),)
        s_pos = eng_pos.update(_snap(ts=t, bb=mid - 1, ba=mid + 1, trades=tr))
    assert s_pos.kyle_lambda > 0.0

    # Mean-reverting / negative price-impact relationship must remain negative (unclamped!)
    eng_neg = MicrostructureSignalEngine()
    mid = 10_000
    for t in range(1, 50):
        step_dir = 1 if (t % 2 == 0) else -1
        # Buy volume precedes drop (inverse sign) to verify negative lambda capability
        tr_side = Side.BUY if step_dir > 0 else Side.SELL
        mid -= 2 * step_dir
        tr = (Trade(t, t, mid, mid * 0.01, 10, "t", "m", tr_side, 0.0, 0.0, mid * 0.01),)
        s_neg = eng_neg.update(_snap(ts=t, bb=mid - 1, ba=mid + 1, trades=tr))
    assert s_neg.kyle_lambda < 0.0


def test_bivariate_hawkes_and_sign_autocorrelation() -> None:
    eng = MicrostructureSignalEngine()
    for t in range(1, 20):
        tr = (Trade(t, t, 10001, 100.01, 8, "sniper", "m", Side.BUY, 0.0, 0.0, 100.0),)
        st = eng.update(_snap(ts=t, bb=9999, ba=10001, trades=tr))
    assert st.hawkes_asym > 0.75
    assert st.hawkes_dir > 0.75
    assert st.sign_autocorr > 0.40


def test_ex_own_filtering_removes_own_spoof_reflection() -> None:
    eng_clean = MicrostructureSignalEngine()
    eng_own = MicrostructureSignalEngine()
    s_clean = eng_clean.update(_snap(ts=1, bb=9998, ba=10002, bq=10, aq=10))
    # Own resting bid inflates best_bid_qty to 510 -> ex-own stripping recovers exact clean fair price
    s_own = eng_own.update(
        _snap(ts=1, bb=9998, ba=10002, bq=510, aq=10),
        own_bid_ticks=9998,
        own_bid_qty=500,
    )
    assert abs(s_own.fair_ticks - s_clean.fair_ticks) < 1e-6


def test_glft_log_space_no_overflow_at_extremes() -> None:
    limits = RiskLimits(max_inventory=100)
    agent = AdversarialMM(limits=limits, base_gamma=1e-10)
    acc = AgentAccount("AdversarialMM", 100_000.0, 100_000.0, inventory=0)
    q_tiny = agent.on_step(_snap(ts=1), acc)
    assert q_tiny.bid_ticks is not None and q_tiny.ask_ticks is not None

    agent_huge = AdversarialMM(limits=limits, base_gamma=50.0)
    acc_max = AgentAccount("AdversarialMM", 100_000.0, 100_000.0, inventory=99)
    q_huge = agent_huge.on_step(_snap(ts=1), acc_max)
    assert math.isfinite(q_huge.ask_ticks or 0)


def test_intensity_estimator_wls_and_logit_calibration() -> None:
    est = IntensityEstimator(prior_a=0.45, prior_k=1.2)
    rng = np.random.default_rng(7)
    for _ in range(300):
        for d in (1, 2, 3, 4, 5):
            prob = 0.55 * math.exp(-1.1 * d)
            hit = bool(rng.random() < prob)
            est.record(float(d), hit)
    a_fit, k_fit = est.maybe_refit(force=True)
    assert 0.05 <= a_fit <= 4.0 and 0.4 <= k_fit <= 2.5

    logit = OnlineToxicityLogit()
    pos_feats = (2.0, 2.0, 0.9, 0.9, 0.85, 0.7, 1.5)
    neg_feats = (-0.5, -0.5, 0.1, 0.1, 0.05, 0.0, -0.3)
    for _ in range(60):
        logit.update(pos_feats, True)
        logit.update(neg_feats, False)
    assert logit.predict(pos_feats) > logit.predict(neg_feats)


def test_markout_idle_decay_breaks_lockout() -> None:
    agent = AdversarialMM(agent_id="AdversarialMM", limits=RiskLimits())
    acc = AgentAccount("AdversarialMM", 100_000.0, 100_000.0, inventory=0)
    bad = Trade(1, 2, 9998, 99.98, 5, "sniper", "AdversarialMM", Side.SELL, 0.05, -0.01, 100.0)
    agent.on_step(_snap(ts=2, trades=(bad,)), acc)
    agent.on_step(_snap(ts=10, bb=9950, ba=9954), acc)
    agent.on_step(_snap(ts=20, bb=9948, ba=9952), acc)
    assert agent._markout_spread_mult > 1.25

    # Idle decay across 300 quiet fill-less steps gently restores multiplier toward ~1.0
    for step in range(21, 321):
        agent.on_step(_snap(ts=step, bb=9949, ba=9951), acc)
    assert agent._markout_spread_mult < 1.10


@pytest.mark.parametrize(
    ("bad_mark", "bad_bid", "bad_ask"),
    [
        (2.225e-309, 10000, 10002),
        (1.89e306, 10000, 10002),
        (float("nan"), 10000, 10002),
        (100.0, 1.89e306, 10002),
        (100.0, 10000, 2.225e-309),
        (100.0, float("inf"), float("-inf")),
    ],
)
def test_subnormal_and_extreme_float_safety(bad_mark: float, bad_bid: float, bad_ask: float) -> None:
    guard = PreTradeRiskGuard(RiskLimits())
    acc = AgentAccount("mm", 100_000.0, 100_000.0, inventory=0)
    q = Quote(bid_ticks=bad_bid, bid_qty=5, ask_ticks=bad_ask, ask_qty=5)  # type: ignore[arg-type]
    safe = guard.sanitize(q, acc, mark_price=bad_mark)
    if safe.bid_ticks is not None:
        assert 1 <= safe.bid_ticks <= 100_000_000
    if safe.ask_ticks is not None:
        assert 2 <= safe.ask_ticks <= 100_000_000


def test_order_lifecycle_non_netted_exposure_and_cancel_reject() -> None:
    om = OrderLifecycleManager(max_msgs_per_window=4, window_steps=5, qty_hysteresis=2)
    cid = om.register_new(Side.BUY, 9998, 10, step=1, exchange_order_id=None)
    assert om.pending_exposure() == (10, 0)
    om.on_ack(cid, exchange_order_id=501)
    assert om._orders[cid].status == OrderStatus.OPEN

    # Pending cancel must KEEP exposure reserved; cancel reject restores OPEN without releasing exposure!
    om.mark_pending_cancel(cid)
    assert om._orders[cid].status == OrderStatus.PENDING_CANCEL
    assert om.pending_exposure() == (10, 0)
    om.on_cancel_reject(cid)
    assert om._orders[cid].status == OrderStatus.OPEN
    assert om.pending_exposure() == (10, 0)

    # Duplicate trade_id must be ignored idempotently
    assert om.on_fill(trade_id=9001, fill_qty=4, client_id=cid) is True
    assert om.on_fill(trade_id=9001, fill_qty=4, client_id=cid) is False
    assert om.pending_exposure() == (6, 0)

    # Hysteresis inactive check bug fix: empty book vs target None must NOT trigger replace
    om2 = OrderLifecycleManager(qty_hysteresis=2)
    assert om2.should_replace_side(Side.BUY, None, 0) is False
    assert om2.should_replace_side(Side.BUY, 9998, 5) is True


def test_rate_limiter_token_bucket_window() -> None:
    om = OrderLifecycleManager(max_msgs_per_window=3, window_steps=4)
    assert om.can_send_messages(step=1, count=3) is True
    om.record_messages(step=1, count=3)
    assert om.can_send_messages(step=2, count=1) is False
    assert om.can_send_messages(step=5, count=2) is True


def test_fifo_queue_preservation_under_hysteresis() -> None:
    lob = LimitOrderBook(tick_size=0.01)
    lob.register_account("mm_hyst", initial_cash=100_000.0, stp_enabled=True)
    lob.register_account("rival_lp", initial_cash=100_000.0, stp_enabled=False)

    oid_mm, _ = lob.submit_order("mm_hyst", Side.BUY, 8, OrderType.LIMIT, price_ticks=9998)
    oid_rival, _ = lob.submit_order("rival_lp", Side.BUY, 15, OrderType.LIMIT, price_ticks=9998)
    assert oid_mm is not None and oid_rival is not None
    assert lob.queue_ahead_qty(oid_mm) == 0
    assert lob.queue_ahead_qty(oid_rival) == 8

    om = OrderLifecycleManager(qty_hysteresis=2)
    om.register_new(Side.BUY, 9998, 8, step=1, exchange_order_id=oid_mm)
    # Within qty_hysteresis=2 at unchanged price 9998 -> keep exact FIFO queue priority ahead of rival!
    assert om.should_replace_side(Side.BUY, 9998, 7) is False
    assert lob.queue_ahead_qty(oid_mm) == 0


def test_mm_latency_steps_zero_inventory_breaches() -> None:
    cfg = SimulationConfig(
        n_steps=450,
        seed=42,
        mm_latency_steps=2,
        noise_arrival_rate=4.8,
        regime=MarketRegime.MIXED_ADVERSARIAL,
        risk_limits=RiskLimits(max_inventory=30, max_order_qty=10),
    )
    res = run_tournament(cfg, factories=grand_tournament_factories())
    assert res.invariants.all_passed is True
    assert res.invariants.max_inventory_breaches == 0
    assert res.invariants.crossed_book_events == 0
    assert res.invariants.self_trade_events == 0


def test_concurrent_50_session_thread_safety() -> None:
    def _worker(seed: int) -> bool:
        lob = LimitOrderBook(tick_size=0.01)
        lob.register_account("a", 100_000.0, stp_enabled=True)
        lob.register_account("b", 100_000.0, stp_enabled=False)
        lob.submit_order("a", Side.BUY, 10, OrderType.LIMIT, price_ticks=9999)
        lob.submit_order("a", Side.SELL, 10, OrderType.LIMIT, price_ticks=10001)
        lob.submit_order("b", Side.BUY if (seed % 2 == 0) else Side.SELL, 5, OrderType.MARKET)
        snap = lob.snapshot(depth=5)
        b_exp, s_exp = lob.resting_exposure("a")
        return (
            snap.best_bid_ticks is None or snap.best_ask_ticks is None or snap.best_bid_ticks < snap.best_ask_ticks
        ) and (b_exp >= 0 and s_exp >= 0) and (abs(lob.cash_conservation_error()) < 1e-6)

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(_worker, range(50)))
    assert len(outcomes) == 50 and all(outcomes)


class LOBStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis property test verifying LOB invariants across arbitrary transitions."""

    def __init__(self) -> None:
        super().__init__()
        self.lob = LimitOrderBook(tick_size=0.01, maker_fee_bps=-0.2, taker_fee_bps=1.0)
        for ag, stp in (("mm1", True), ("mm2", True), ("taker", False)):
            self.lob.register_account(ag, initial_cash=100_000.0, stp_enabled=stp)

    order_ids = Bundle("order_ids")

    @rule(
        target=order_ids,
        agent=st.sampled_from(["mm1", "mm2", "taker"]),
        side=st.sampled_from([Side.BUY, Side.SELL]),
        qty=st.integers(min_value=1, max_value=12),
        otype=st.sampled_from([OrderType.LIMIT, OrderType.IOC, OrderType.MARKET]),
        px=st.integers(min_value=9992, max_value=10008),
        post_only=st.booleans(),
    )
    def submit(self, agent, side, qty, otype, px, post_only):
        oid, _ = self.lob.submit_order(agent, side, qty, otype, price_ticks=px, post_only=post_only)
        return oid

    @rule(oid=order_ids)
    def cancel(self, oid):
        if oid is not None:
            self.lob.cancel_order(oid)

    @rule()
    def step_clock(self):
        self.lob.advance_step()

    @invariant()
    def check_book_invariants(self) -> None:
        bb = self.lob.best_bid_ticks()
        ba = self.lob.best_ask_ticks()
        if bb is not None and ba is not None:
            assert bb < ba
        assert self.lob.total_inventory_imbalance() == 0
        assert abs(self.lob.cash_conservation_error()) < 1e-5
        for aid in ("mm1", "mm2", "taker"):
            b, s = self.lob.resting_exposure(aid)
            assert b >= 0 and s >= 0


TestLOBStateful = LOBStateMachine.TestCase
TestLOBStateful.settings = settings(max_examples=25, stateful_step_count=20)


def test_replay_digest_and_extended_metrics() -> None:
    cfg = SimulationConfig(n_steps=250, seed=555, regime=MarketRegime.BALANCED)
    r1 = run_tournament(cfg, factories=grand_tournament_factories())
    r2 = run_tournament(cfg, factories=grand_tournament_factories())
    assert len(r1.replay_digest) == 16 and r1.replay_digest == r2.replay_digest
    for m in r1.leaderboard:
        assert 0.0 <= m.two_sided_uptime_pct <= 100.0
        assert math.isfinite(m.adverse_selection_cost)


def test_live_cli_jsonl_and_websocket_parity() -> None:
    tick_msg = {
        "timestamp": 10,
        "best_bid": 99.98,
        "best_ask": 100.02,
        "best_bid_qty": 12,
        "best_ask_qty": 10,
        "inventory": 4,
        "cash": 99600.0,
        "tick_size": 0.01,
    }
    reset_msg = {"cmd": "reset", "initial_cash": 100000.0}

    cli_lines = list(process_jsonl_stream([json.dumps(reset_msg), json.dumps(tick_msg), "{bad json"]))
    assert len(cli_lines) == 3
    r_reset = json.loads(cli_lines[0])
    r_quote = json.loads(cli_lines[1])
    r_err = json.loads(cli_lines[2])
    assert r_reset["status"] == "reset"
    assert r_quote["bid_price"] < r_quote["ask_price"]
    assert r_err["bid_qty"] == 0 and r_err["ask_qty"] == 0

    client = TestClient(app)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json(reset_msg)
        ws_reset = ws.receive_json()
        assert ws_reset["status"] == "reset"
        ws.send_json(tick_msg)
        ws_quote = ws.receive_json()
        assert ws_quote["bid_ticks"] == r_quote["bid_ticks"]
        assert ws_quote["ask_ticks"] == r_quote["ask_ticks"]
        assert ws_quote["bid_qty"] == r_quote["bid_qty"]
        assert ws_quote["ask_qty"] == r_quote["ask_qty"]


def test_grand_tournament_api_and_red_team_endpoints() -> None:
    client = TestClient(app)
    r_grand = client.post(
        "/api/tournament/run",
        json={"arena": "grand_tournament", "regime": "mixed_adversarial", "seed": 42, "n_steps": 250},
    )
    assert r_grand.status_code == 200
    payload = r_grand.json()
    assert payload["invariants"]["all_passed"] is True
    assert len(payload["leaderboard"]) == 10
    assert len(payload["replay_digest"]) == 16

    red = run_red_team_suite(n_steps=250, seed=31337)
    assert len(red["scenarios"]) == 4
    p3_summary = next(x for x in red["summary"] if x["defender_id"] == "AdversarialMM")
    assert p3_summary["passed"] >= 3


def test_calibration_statistics_and_ece_helpers() -> None:
    ci = bootstrap_mean_ci([10.0, 12.0, 14.0, 8.0, 16.0, -5.0, 11.0, 13.0, 9.0, 15.0], n_resamples=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert ci["cvar_5pct"] == -5.0

    ece = compute_ece_brier([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1], n_bins=5)
    assert 0.0 <= ece["brier"] < 0.05 and 0.0 <= ece["ece"] < 0.25

    cal_diag = evaluate_toxicity_calibration(seeds=(1000, 1001), n_steps=200)
    assert 0.0 <= cal_diag["brier"] <= 0.45 and cal_diag["n_samples"] > 0


def test_phase3_wins_grand_ranking_and_beats_phase2() -> None:
    bm = run_multi_regime_benchmark(
        seeds=(42, 101),
        n_steps=600,
        factories_fn=lambda: grand_tournament_factories(),
    )
    standings = bm["overall_standings"]
    by_id = {row["agent_id"]: row for row in standings}
    assert standings[0]["agent_id"] == "AdversarialMM", f"Expected AdversarialMM #1, got {standings[:3]}"
    assert by_id["AdversarialMM"]["cumulative_pnl"] > by_id["AdversarialMM_Phase2"]["cumulative_pnl"]
    assert by_id["AdversarialMM"]["cumulative_pnl"] > by_id["KalmanSkewRival"]["cumulative_pnl"]
    assert by_id["AdversarialMM"]["mean_uptime_pct"] > 50.0


def test_vamp3_median_clipper_resists_deep_l1_spoof() -> None:
    eng_clean = MicrostructureSignalEngine()
    eng_spoof = MicrostructureSignalEngine()
    for t in range(1, 15):
        s_clean = eng_clean.update(_snap(ts=t, bb=9999, ba=10001, bq=10, aq=10))
        eng_spoof.update(_snap(ts=t, bb=9999, ba=10001, bq=10, aq=10))
    # Inject a huge L1 bid wall (5000 qty) on tick 15 -> rolling median clipper caps distortion
    s_spoof = eng_spoof.update(_snap(ts=15, bb=9999, ba=10001, bq=5000, aq=10))
    assert abs(s_spoof.fair_ticks - s_clean.fair_ticks) < 0.75


def test_kalman_uncertainty_premium_widens_high_uncertainty_spread() -> None:
    ag_low = AdversarialMM(load_calibrated=False, kalman_unc_coef=0.0)
    ag_high = AdversarialMM(load_calibrated=False, kalman_unc_coef=1.8)
    acc = AgentAccount("AdversarialMM", 100_000.0, 100_000.0, inventory=0)
    snap = _snap(ts=1, bb=9995, ba=10005, bq=10, aq=10, cancels=55)
    q_low = ag_low.on_step(snap, acc)
    q_high = ag_high.on_step(snap, acc)
    assert q_low.bid_ticks is not None and q_low.ask_ticks is not None
    assert q_high.bid_ticks is not None and q_high.ask_ticks is not None
    assert (q_high.ask_ticks - q_high.bid_ticks) >= (q_low.ask_ticks - q_low.bid_ticks)


def test_calibrated_config_loader_fallback_and_override(tmp_path) -> None:
    from src.agents.adversarial_mm import DEFAULT_CALIBRATED_PARAMS, load_calibrated_params

    missing = load_calibrated_params(tmp_path / "does_not_exist.json")
    assert missing["base_gamma"] == DEFAULT_CALIBRATED_PARAMS["base_gamma"]

    cfg_file = tmp_path / "cal.json"
    cfg_file.write_text(json.dumps({"params": {"base_gamma": 0.044, "tox_margin": 0.09}}), encoding="utf-8")
    loaded = load_calibrated_params(cfg_file)
    assert loaded["base_gamma"] == 0.044 and loaded["tox_margin"] == 0.09
    ag = AdversarialMM(config_path=cfg_file, base_gamma=0.055)
    assert ag.base_gamma == 0.055 and ag.tox_margin == 0.09


def test_phase4_toggles_gm_shift_spoof_div_and_unwind_immunity() -> None:
    # Verify SignalState computes ex-own touch, trade VWAP, and book-vs-trade divergence
    eng = MicrostructureSignalEngine()
    tr = (Trade(1, 1, 10_004, 100.04, 10, "t", "m", Side.BUY, 0.0, 0.0, 100.04),)
    st = eng.update(_snap(ts=1, bb=9999, ba=10001, bq=10, aq=10, trades=tr), own_bid_ticks=9999, own_bid_qty=4)
    assert st.ex_best_bid_ticks == 9999 and st.ex_best_ask_ticks == 10001
    assert st.step_trade_vol == 10.0 and abs(st.trade_vwap_ticks - 10_004.0) < 1e-6
    assert st.book_vs_trade_div >= 0.0

    # Verify Glosten-Milgrom own-fill offset responds directionally when buyer aggressors lift our ask
    ag = AdversarialMM(load_calibrated=False, enable_tape_gm_anchor=True)
    acc_long = AgentAccount("AdversarialMM", 100_000.0, 100_000.0, inventory=12)
    ask_hit = (Trade(2, 2, 10_002, 100.02, 6, "t", "AdversarialMM", Side.BUY, 0.0, 0.0, 100.02),)
    q_gm = ag.compute_quote(_snap(ts=2, bb=9999, ba=10001, bq=10, aq=10, trades=ask_hit), acc_long)
    assert ag._gm_fill_offset > 0.0
    assert q_gm.ask_ticks is not None and q_gm.ask_qty > 0

    # Verify reduce-only immunity keeps unwinding ask active under extreme bid/ask toxicity
    acc_unwind = AgentAccount("AdversarialMM", 100_000.0, 100_000.0, inventory=20)
    ag_imm = AdversarialMM(load_calibrated=False, enable_reduce_only_immunity=True)
    heavy_buys = tuple(Trade(10 + i, 10 + i, 10_010, 100.10, 12, "t", "m", Side.BUY, 0.0, 0.0, 100.10) for i in range(5))
    q_imm = ag_imm.on_step(_snap(ts=10, bb=10_000, ba=10_002, bq=10, aq=10, trades=heavy_buys), acc_unwind)
    assert q_imm.ask_ticks is not None and q_imm.ask_qty >= 5


