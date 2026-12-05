"""One-command end-to-end execution routine: Verification, Phase 3 vs Phase 2, and Grand Ranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import pytest

from src.agents.adversarial_mm import DEFAULT_CALIBRATED_PATH
from src.engine.types import MarketRegime, SimulationConfig
from src.tournament.exploit import run_red_team_suite
from src.tournament.runner import (
    grand_tournament_factories,
    run_multi_regime_benchmark,
    run_tournament,
    self_play_factories,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Yubi Adversarial Market-Making Challenge Runner")
    parser.add_argument("--quick", action="store_true", help="Run compact CI smoke suite (<15s)")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    print("=" * 88)
    print("YUBI ENGINEERING CAMPUS CHALLENGE - PROBLEM 3: ADVERSARIAL MARKET-MAKING (PHASE 3)")
    print("=" * 88)

    # 1. Automated unit, invariant & adversarial test suite
    print("\n[1/6] Running Automated Invariant, State-Machine & Adversarial Test Suite (pytest)...")
    exit_code = pytest.main(["-q", "tests"])
    if exit_code != 0:
        print("ERROR: Invariant test suite failed!", file=sys.stderr)
        return int(exit_code)

    feat_steps = 500 if args.quick else 2000
    multi_steps = 400 if args.quick else 1200
    multi_seeds = (42,) if args.quick else (42, 101, 2026)

    # 2. Featured Grand Ranking Arena (All 10 Available Models Head-to-Head!)
    print(f"\n[2/6] Running Featured 10-Model Grand Arena (Mixed Adversarial, {feat_steps} ticks, zero latency)...")
    grand_featured = run_tournament(
        SimulationConfig(
            n_steps=feat_steps,
            seed=2026,
            noise_arrival_rate=5.6,
            regime=MarketRegime.MIXED_ADVERSARIAL,
        ),
        factories=grand_tournament_factories(),
    )
    print(
        f"Elapsed: {grand_featured.elapsed_ms:.1f} ms | Invariants: {grand_featured.invariants.all_passed} "
        f"| SHA256 #{grand_featured.replay_digest}"
    )
    print(
        f"{'Rank':<5} {'Agent':<22} {'Net PnL ($)':>12} {'Sharpe':>8} "
        f"{'MaxDD ($)':>10} {'Mk+5(bps)':>10} {'Uptime%':>8} {'AS Cost':>9} {'p99(us)':>8}"
    )
    print("-" * 100)
    for idx, m in enumerate(grand_featured.leaderboard, start=1):
        print(
            f"{idx:<5} {m.agent_id:<22} {m.net_pnl:>12.2f} {m.sharpe_ratio:>8.3f} "
            f"{m.max_drawdown:>10.2f} {m.markout_5_bps:>10.3f} {m.two_sided_uptime_pct:>7.1f}% "
            f"{m.adverse_selection_cost:>9.2f} {m.latency_p99_us:>8.2f}"
        )

    # 3. Latency Stress Check (mm_latency_steps = 2)
    print(f"\n[3/6] Running Delayed-Cancel Latency Stress Check (mm_latency_steps=2, {feat_steps // 2} ticks)...")
    latency_stress = run_tournament(
        SimulationConfig(
            n_steps=feat_steps // 2,
            seed=42,
            noise_arrival_rate=4.8,
            mm_latency_steps=2,
            regime=MarketRegime.TOXIC_SNIPER,
        ),
        factories=grand_tournament_factories(),
    )
    l_top = latency_stress.leaderboard[0]
    print(
        f"Elapsed: {latency_stress.elapsed_ms:.1f} ms | Invariants: {latency_stress.invariants.all_passed} "
        f"| Breaches: {latency_stress.invariants.max_inventory_breaches} "
        f"| #1 {l_top.agent_id} (${l_top.net_pnl:+.2f})"
    )

    # 4. 6-Agent Clone Self-Play & Latency-Arb Arena
    print(f"\n[4/6] Running 6-Agent Clone Self-Play & Latency-Arb Arena ({feat_steps} ticks)...")
    self_play = run_tournament(
        SimulationConfig(
            n_steps=feat_steps, seed=77, noise_arrival_rate=4.8, regime=MarketRegime.MIXED_ADVERSARIAL
        ),
        factories=self_play_factories(),
    )
    print(f"Elapsed: {self_play.elapsed_ms:.1f} ms | Invariants: {self_play.invariants.all_passed}")
    for idx, m in enumerate(self_play.leaderboard, start=1):
        print(
            f"  #{idx} {m.agent_id:<22} PnL=${m.net_pnl:>8.2f} | Sharpe={m.sharpe_ratio:>6.2f} "
            f"| MaxDD=${m.max_drawdown:>6.2f} | Uptime={m.two_sided_uptime_pct:>5.1f}%"
        )

    # 5. Overall Multi-Regime Grand Ranking (All 10 Models across 6 Regimes)
    print(f"\n[5/6] Running Multi-Regime Grand Ranking (10 Models x 6 Regimes x {len(multi_seeds)} Seeds, {multi_steps} ticks)...")
    grand_multi = run_multi_regime_benchmark(
        seeds=multi_seeds,
        n_steps=multi_steps,
        factories_fn=lambda: grand_tournament_factories(),
    )

    print("\n=== OVERALL GRAND RANKING ACROSS ALL AVAILABLE MODELS ===")
    print(
        f"{'Rank':<5} {'Agent':<22} {'Cum PnL ($)':>12} {'Mean PnL':>10} "
        f"{'Sharpe':>8} {'Worst DD':>10} {'Uptime%':>8} {'AS Cost':>9} {'Wins':>7}"
    )
    print("-" * 100)
    for idx, row in enumerate(grand_multi["overall_standings"], start=1):
        print(
            f"{idx:<5} {row['agent_id']:<22} {row['cumulative_pnl']:>12.2f} {row['mean_pnl_per_run']:>10.2f} "
            f"{row['mean_sharpe']:>8.3f} {row['worst_drawdown']:>10.2f} {row['mean_uptime_pct']:>7.1f}% "
            f"{row['mean_as_cost']:>9.2f} {row['tournament_wins']:>4}/{row['total_runs']}"
        )

    print("\n=== DIRECT BEFORE-vs-AFTER BY REGIME: Phase 3 (AdversarialMM) vs Phase 2 (AdversarialMM_Phase2) ===")
    for reg in grand_multi["by_regime"]:
        by_id = {r["agent_id"]: r for r in reg["rankings"]}
        p3 = by_id["AdversarialMM"]
        p2 = by_id["AdversarialMM_Phase2"]
        kr = by_id["KalmanSkewRival"]
        delta = p3["mean_pnl"] - p2["mean_pnl"]
        top = reg["rankings"][0]
        print(
            f"  - {reg['regime']:<18} Phase3: ${p3['mean_pnl']:>+7.2f} (Sh {p3['mean_sharpe']:>+.2f}) | "
            f"Phase2: ${p2['mean_pnl']:>+7.2f} | KalmanRival: ${kr['mean_pnl']:>+7.2f} | "
            f"Delta(P3-P2): ${delta:>+7.2f} | Winner: #1 {top['agent_id']}"
        )

    # 6. Red-Team Adversarial Exploit Suite + Held-Out Calibration Summary
    red_steps = 250 if args.quick else 450
    print(f"\n[6/6] Running Red-Team Adversarial Exploit Suite ({red_steps} ticks/attack)...")
    red_team = run_red_team_suite(n_steps=red_steps, seed=31337)
    for s in red_team["summary"]:
        print(
            f"  Defender {s['defender_id']:<22} CumPnL=${s['cumulative_pnl']:>+8.2f} | "
            f"WorstDD=${s['worst_dd']:>6.2f} | Defense Passed={s['passed']}/{s['attacks']}"
        )

    cal_summary = None
    if DEFAULT_CALIBRATED_PATH.exists():
        cal_data = json.loads(DEFAULT_CALIBRATED_PATH.read_text(encoding="utf-8"))
        cal_summary = cal_data.get("heldout_summary")
        tox_cal = cal_data.get("toxicity_calibration")
        if cal_summary:
            p_st = cal_summary["pnl_stats"]
            d2 = cal_summary.get("delta_vs_phase2_ci") or {}
            print(
                f"\nHeld-Out Verification ({cal_summary['episodes']} untouched episodes, seeds 1000..1029): "
                f"Mean PnL=${p_st['mean']:+.2f} [95% CI {p_st['ci_low']:+.2f}, {p_st['ci_high']:+.2f}], "
                f"Worst-5% CVaR=${p_st['cvar_5pct']:+.2f}, Wins={cal_summary['wins']}/{cal_summary['episodes']}, "
                f"Delta vs Phase 2=${d2.get('mean', 0):+.2f} [{d2.get('ci_low', 0):+.2f}, {d2.get('ci_high', 0):+.2f}]"
            )
        if tox_cal:
            print(f"Toxicity Logit Diagnostics: Brier={tox_cal['brier']:.4f}, ECE={tox_cal['ece']:.4f}")

    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "featured_grand_tournament": grand_featured.to_dict(),
        "latency_stress_tournament": latency_stress.to_dict(),
        "self_play_arena": self_play.to_dict(),
        "grand_multi_regime": grand_multi,
        "red_team": red_team,
        "heldout_calibration": cal_summary,
    }
    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    total_sec = time.perf_counter() - t0
    print(f"\nReport saved to {report_path} | Total execution time: {total_sec:.2f}s")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
