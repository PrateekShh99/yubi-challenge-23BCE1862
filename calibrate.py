"""Disjoint Train (0..19) -> Held-Out (1000..1029) calibration CLI."""

from __future__ import annotations

import json
import time

from src.agents.adversarial_mm import DEFAULT_CALIBRATED_PATH
from src.tournament.calibration import calibrate_and_evaluate


def main() -> None:
    t0 = time.perf_counter()
    report = calibrate_and_evaluate(save_path=DEFAULT_CALIBRATED_PATH)
    elapsed = time.perf_counter() - t0
    ho = report["heldout_summary"]
    tox = report["toxicity_calibration"]
    print(f"=== Calibrated Phase 3 AdversarialMM saved -> {DEFAULT_CALIBRATED_PATH} ({elapsed:.1f}s) ===")
    print(f"Params: {json.dumps(report['params'])}")
    print(
        f"Held-Out ({ho['episodes']} episodes): mean PnL ${ho['pnl_stats']['mean']:+.2f} "
        f"[95% CI {ho['pnl_stats']['ci_low']:+.2f}, {ho['pnl_stats']['ci_high']:+.2f}] | "
        f"Worst-5% CVaR ${ho['pnl_stats']['cvar_5pct']:+.2f} | Sharpe {ho['mean_sharpe']:.3f} | "
        f"Uptime {ho['mean_uptime_pct']:.1f}% | Wins {ho['wins']}/{ho['episodes']} ({ho['win_rate_pct']}%)"
    )
    if ho["delta_vs_phase2_ci"]:
        d2 = ho["delta_vs_phase2_ci"]
        print(f"Delta vs Phase 2 (180 ep): ${d2['mean']:+.2f} [95% CI {d2['ci_low']:+.2f}, {d2['ci_high']:+.2f}]")
    if ho["delta_vs_kalman_ci"]:
        dk = ho["delta_vs_kalman_ci"]
        print(f"Delta vs KalmanSkewRival : ${dk['mean']:+.2f} [95% CI {dk['ci_low']:+.2f}, {dk['ci_high']:+.2f}]")
    print(f"Toxicity Logit (Held-Out): Brier={tox['brier']:.4f}, ECE={tox['ece']:.4f} (n={tox['n_samples']})")


if __name__ == "__main__":
    main()
