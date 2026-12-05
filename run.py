"""One-command end-to-end execution routine for the Yubi Market-Making Challenge."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

from src.engine.types import MarketRegime, SimulationConfig
from src.tournament.runner import (
    final_round_factories,
    run_multi_regime_benchmark,
    run_tournament,
    self_play_factories,
)


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 78)
    print("YUBI ENGINEERING CAMPUS CHALLENGE - PROBLEM 3: ADVERSARIAL MARKET-MAKING AGENT")
    print("=" * 78)

    # 1. Execute automated unit, edge-case & invariant test suite
    print("\n[1/5] Running Automated Invariant & Edge-Case Verification Suite (pytest)...")
    exit_code = pytest.main(["-q", "tests"])
    if exit_code != 0:
        print("ERROR: Invariant test suite failed!", file=sys.stderr)
        return int(exit_code)

    # 2. Run featured Head-to-Head Tournament (Mixed Adversarial Regime)
    print("\n[2/5] Running Featured Head-to-Head Tournament (Mixed Adversarial, 2000 ticks)...")
    featured = run_tournament(SimulationConfig(n_steps=2000, seed=42, regime=MarketRegime.MIXED_ADVERSARIAL))
    print(f"Elapsed: {featured.elapsed_ms:.1f} ms | Invariants Passed: {featured.invariants.all_passed}")
    print(
        f"{'Rank':<5} {'Agent':<18} {'Net PnL ($)':>12} {'Sharpe':>8} "
        f"{'MaxDD ($)':>10} {'Mk+5(bps)':>10} {'Mk+20(bps)':>11} {'p99(us)':>9}"
    )
    print("-" * 88)
    for idx, m in enumerate(featured.leaderboard, start=1):
        print(
            f"{idx:<5} {m.agent_id:<18} {m.net_pnl:>12.2f} {m.sharpe_ratio:>8.3f} "
            f"{m.max_drawdown:>10.2f} {m.markout_5_bps:>10.3f} {m.markout_20_bps:>11.3f} {m.latency_p99_us:>9.2f}"
        )

    # 3. Run 6-Agent Live Final Round Simulation (proportional liquidity 4.8 for 6 MMs)
    print("\n[3/5] Running 6-Agent Live Final Arena (Predatory & Aggressive Rivals, 2000 ticks)...")
    final_arena = run_tournament(
        SimulationConfig(
            n_steps=2000, seed=2026, noise_arrival_rate=4.8, regime=MarketRegime.MIXED_ADVERSARIAL
        ),
        factories=final_round_factories(),
    )
    print(f"Elapsed: {final_arena.elapsed_ms:.1f} ms | Invariants Passed: {final_arena.invariants.all_passed}")
    print(
        f"{'Rank':<5} {'Agent':<18} {'Net PnL ($)':>12} {'Sharpe':>8} "
        f"{'MaxDD ($)':>10} {'Mk+5(bps)':>10} {'p99(us)':>9}"
    )
    print("-" * 76)
    for idx, m in enumerate(final_arena.leaderboard, start=1):
        print(
            f"{idx:<5} {m.agent_id:<18} {m.net_pnl:>12.2f} {m.sharpe_ratio:>8.3f} "
            f"{m.max_drawdown:>10.2f} {m.markout_5_bps:>10.3f} {m.latency_p99_us:>9.2f}"
        )

    # 4. Run 6-Agent Self-Play Arena (Clones + LatencyArbMM + PredatoryBaiterMM)
    print("\n[4/5] Running 6-Agent Clone Self-Play & Latency-Arb Arena (2000 ticks)...")
    self_play = run_tournament(
        SimulationConfig(
            n_steps=2000, seed=77, noise_arrival_rate=4.8, regime=MarketRegime.MIXED_ADVERSARIAL
        ),
        factories=self_play_factories(),
    )
    print(f"Elapsed: {self_play.elapsed_ms:.1f} ms | Invariants Passed: {self_play.invariants.all_passed}")
    for idx, m in enumerate(self_play.leaderboard, start=1):
        print(
            f"  #{idx} {m.agent_id:<20} PnL=${m.net_pnl:>8.2f} | Sharpe={m.sharpe_ratio:>6.2f} "
            f"| MaxDD=${m.max_drawdown:>6.2f} | Mk+5={m.markout_5_bps:>6.2f}bps"
        )

    # 5. Run Out-of-Sample Multi-Regime Benchmark (6 regimes x 3 unseen seeds)
    print("\n[5/5] Running Out-of-Sample Multi-Regime Stress Benchmark (6 Regimes x 3 Seeds)...")
    benchmark = run_multi_regime_benchmark(seeds=(42, 101, 2026), n_steps=1500)

    print("\nOverall Multi-Regime Standings (18 Tournaments):")
    print(
        f"{'Rank':<5} {'Agent':<18} {'Cum PnL ($)':>12} {'Mean PnL':>10} "
        f"{'Mean Sharpe':>12} {'Worst DD ($)':>13} {'Wins':>7}"
    )
    print("-" * 84)
    for idx, row in enumerate(benchmark["overall_standings"], start=1):
        print(
            f"{idx:<5} {row['agent_id']:<18} {row['cumulative_pnl']:>12.2f} {row['mean_pnl_per_run']:>10.2f} "
            f"{row['mean_sharpe']:>12.3f} {row['worst_drawdown']:>13.2f} {row['tournament_wins']:>4}/{row['total_runs']}"
        )

    print("\nPer-Regime Breakdown:")
    for reg in benchmark["by_regime"]:
        top = reg["rankings"][0]
        runner_up = reg["rankings"][1] if len(reg["rankings"]) > 1 else None
        ru_str = f" | #2 {runner_up['agent_id']} (${runner_up['mean_pnl']:.2f})" if runner_up else ""
        print(
            f"  - {reg['regime']:<18} [invariants={'PASS' if reg['invariants_passed'] else 'FAIL'}] "
            f"#1 {top['agent_id']} (${top['mean_pnl']:.2f}, Sharpe {top['mean_sharpe']:.2f}, "
            f"Mk+5 {top['mean_markout_5_bps']:.2f}bps){ru_str}"
        )

    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "featured_tournament": featured.to_dict(),
        "final_round_arena": final_arena.to_dict(),
        "self_play_arena": self_play.to_dict(),
        "multi_regime_benchmark": benchmark,
    }
    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    total_sec = time.perf_counter() - t0
    print(f"\nReport saved to {report_path} | Total execution time: {total_sec:.2f}s")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
