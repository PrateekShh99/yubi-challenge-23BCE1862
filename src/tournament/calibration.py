"""Out-of-sample calibration, bootstrap CIs, CVaR, and ECE/Brier toxicity audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.agents import (
    AdversarialMM,
    AdversarialMM_Phase2,
    AggressiveASMM,
    GLFTBetaRival,
    KalmanSkewRival,
    VanillaASMM,
)
from src.agents.adversarial_mm import DEFAULT_CALIBRATED_PARAMS, DEFAULT_CALIBRATED_PATH
from src.agents.signals import MicrostructureSignalEngine
from src.engine.flow import AdversarialFlowEngine
from src.engine.lob import LimitOrderBook
from src.engine.types import MarketRegime, RiskLimits, SimulationConfig
from src.tournament.runner import run_tournament

DEFAULT_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(0, 20))
DEFAULT_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(1000, 1030))
ALL_REGIMES: Tuple[MarketRegime, ...] = (
    MarketRegime.BALANCED,
    MarketRegime.HIGH_VOLATILITY,
    MarketRegime.TOXIC_SNIPER,
    MarketRegime.FLASH_CRASH,
    MarketRegime.QUOTE_STUFFING,
    MarketRegime.MIXED_ADVERSARIAL,
)


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 999,
) -> Dict[str, float]:
    """Compute mean, 95% two-sided bootstrap CI, and Worst-5% CVaR."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "cvar_5pct": 0.0}
    mean_v = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    k_tail = max(1, int(math.ceil(0.05 * arr.size)))
    sorted_vals = np.sort(arr)
    cvar_5 = float(np.mean(sorted_vals[:k_tail]))
    return {
        "mean": round(mean_v, 3),
        "ci_low": round(float(ci_low), 3),
        "ci_high": round(float(ci_high), 3),
        "cvar_5pct": round(cvar_5, 3),
    }


def compute_ece_brier(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> Dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE) over probability predictions."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0 or y.size != p.size:
        return {"brier": 0.25, "ece": 0.0, "n_samples": 0}
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            frac = float(np.sum(mask)) / float(p.size)
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += frac * abs(acc - conf)
    return {
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "n_samples": int(p.size),
    }


def evaluate_toxicity_calibration(
    seeds: Sequence[int] = (1000, 1001, 1002, 1003, 1004),
    n_steps: int = 450,
) -> Dict[str, float]:
    """Measure out-of-sample ECE & Brier score of OnlineToxicityLogit across toxic & calm regimes."""
    probs: List[float] = []
    labels: List[int] = []
    regimes = (MarketRegime.MIXED_ADVERSARIAL, MarketRegime.TOXIC_SNIPER, MarketRegime.BALANCED)
    for reg in regimes:
        for seed in seeds:
            cfg = SimulationConfig(n_steps=n_steps, seed=int(seed), regime=reg)
            lob = LimitOrderBook(reference_price=cfg.initial_price)
            flow = AdversarialFlowEngine(cfg)
            flow.seed_initial_book(lob)
            sig_eng = MicrostructureSignalEngine()
            mids: List[float] = []
            preds: List[Tuple[int, float, int]] = []
            for step in range(n_steps):
                snap = lob.snapshot(depth=5, remaining_steps=n_steps - step)
                st = sig_eng.update(snap)
                mids.append(st.mid_ticks)
                if snap.recent_trades:
                    signed_v = sum(tr.aggressor_side.sign * tr.qty for tr in snap.recent_trades)
                    if abs(signed_v) >= 2:
                        dir_s = 1 if signed_v > 0 else -1
                        preds.append((step, st.toxicity_score, dir_s))
                flow.execute_market_flow(lob, step=step)
                lob.advance_step()
            for step, p_tox, dir_s in preds:
                if step + 15 < len(mids):
                    move = (mids[step + 15] - mids[step]) * dir_s
                    is_tox = 1 if move > 1.25 else 0
                    probs.append(float(p_tox))
                    labels.append(is_tox)
    return compute_ece_brier(probs, labels, n_bins=10)


def evaluate_params_on_split(
    params: Dict[str, Any],
    seeds: Sequence[int],
    n_steps: int = 500,
    regimes: Sequence[MarketRegime] = ALL_REGIMES,
    include_phase2_and_rivals: bool = True,
) -> Dict[str, Any]:
    """Evaluate candidate AdversarialMM parameters across (seeds x regimes)."""
    p3_pnls: List[float] = []
    p3_sharpes: List[float] = []
    p3_dds: List[float] = []
    p3_uptimes: List[float] = []
    p3_as_costs: List[float] = []
    delta_vs_p2: List[float] = []
    delta_vs_kalman: List[float] = []
    per_regime: Dict[str, Dict[str, List[float]]] = {r.value: {"p3": [], "p2": [], "kalman": []} for r in regimes}
    invariants_ok = True
    wins_p3 = 0
    total_episodes = 0

    for reg in regimes:
        for seed in seeds:
            if include_phase2_and_rivals:
                factories = [
                    lambda lim, prm=params: AdversarialMM(agent_id="AdversarialMM", limits=lim, load_calibrated=False, **prm),
                    lambda lim: AdversarialMM_Phase2(agent_id="AdversarialMM_Phase2", limits=lim),
                    lambda lim: KalmanSkewRival(agent_id="KalmanSkewRival", limits=lim),
                    lambda lim: GLFTBetaRival(agent_id="GLFTBetaRival", limits=lim),
                    lambda lim: AggressiveASMM(agent_id="AggressiveASMM", limits=lim),
                    lambda lim: VanillaASMM(agent_id="VanillaASMM", limits=lim),
                ]
            else:
                factories = [
                    lambda lim, prm=params: AdversarialMM(agent_id="AdversarialMM", limits=lim, load_calibrated=False, **prm),
                    lambda lim: VanillaASMM(agent_id="VanillaASMM", limits=lim),
                ]

            res = run_tournament(
                SimulationConfig(n_steps=n_steps, seed=int(seed), regime=reg),
                factories=factories,
                downsample_points=50,
            )
            invariants_ok = invariants_ok and res.invariants.all_passed
            by_id = {m.agent_id: m for m in res.leaderboard}
            m3 = by_id["AdversarialMM"]
            p3_pnls.append(m3.net_pnl)
            p3_sharpes.append(m3.sharpe_ratio)
            p3_dds.append(m3.max_drawdown)
            p3_uptimes.append(m3.two_sided_uptime_pct)
            p3_as_costs.append(m3.adverse_selection_cost)
            per_regime[reg.value]["p3"].append(m3.net_pnl)

            if res.leaderboard and res.leaderboard[0].agent_id == "AdversarialMM":
                wins_p3 += 1
            total_episodes += 1

            if "AdversarialMM_Phase2" in by_id:
                m2 = by_id["AdversarialMM_Phase2"]
                delta_vs_p2.append(m3.net_pnl - m2.net_pnl)
                per_regime[reg.value]["p2"].append(m2.net_pnl)
            if "KalmanSkewRival" in by_id:
                mk = by_id["KalmanSkewRival"]
                delta_vs_kalman.append(m3.net_pnl - mk.net_pnl)
                per_regime[reg.value]["kalman"].append(mk.net_pnl)

    pnl_ci = bootstrap_mean_ci(p3_pnls, seed=101)
    p2_ci = bootstrap_mean_ci(delta_vs_p2, seed=202) if delta_vs_p2 else None
    kalman_ci = bootstrap_mean_ci(delta_vs_kalman, seed=303) if delta_vs_kalman else None

    regime_summary: Dict[str, Dict[str, float]] = {}
    for rname, buckets in per_regime.items():
        p3_m = float(np.mean(buckets["p3"])) if buckets["p3"] else 0.0
        p2_m = float(np.mean(buckets["p2"])) if buckets["p2"] else 0.0
        k_m = float(np.mean(buckets["kalman"])) if buckets["kalman"] else 0.0
        regime_summary[rname] = {
            "phase3_mean_pnl": round(p3_m, 2),
            "phase2_mean_pnl": round(p2_m, 2),
            "kalman_mean_pnl": round(k_m, 2),
            "delta_vs_phase2": round(p3_m - p2_m, 2),
        }

    mean_pnl = pnl_ci["mean"]
    mean_sharpe = float(np.mean(p3_sharpes)) if p3_sharpes else 0.0
    mean_uptime = float(np.mean(p3_uptimes)) if p3_uptimes else 0.0
    mean_as_cost = float(np.mean(p3_as_costs)) if p3_as_costs else 0.0
    worst_dd = max(p3_dds) if p3_dds else 0.0
    cvar_5 = pnl_ci["cvar_5pct"]

    # Penalize low uptime (<70%) so optimizer cannot win merely by turning off quoting
    uptime_pen = 0.35 * max(0.0, 72.0 - mean_uptime)
    score = mean_pnl + 1.5 * mean_sharpe + 0.12 * cvar_5 - 0.05 * max(0.0, worst_dd - 25.0) - uptime_pen

    return {
        "episodes": total_episodes,
        "invariants_passed": invariants_ok,
        "wins": wins_p3,
        "win_rate_pct": round(100.0 * wins_p3 / max(1, total_episodes), 1),
        "objective_score": round(score, 3),
        "pnl_stats": pnl_ci,
        "mean_sharpe": round(mean_sharpe, 3),
        "worst_drawdown": round(worst_dd, 2),
        "mean_uptime_pct": round(mean_uptime, 2),
        "mean_as_cost": round(mean_as_cost, 2),
        "delta_vs_phase2_ci": p2_ci,
        "delta_vs_kalman_ci": kalman_ci,
        "by_regime": regime_summary,
    }


def calibrate_and_evaluate(
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    heldout_seeds: Sequence[int] = DEFAULT_HELD_OUT_SEEDS,
    train_steps: int = 400,
    heldout_steps: int = 500,
    save_path: Path = DEFAULT_CALIBRATED_PATH,
) -> Dict[str, Any]:
    """Coordinate search strictly on `train_seeds`, followed by single untouched `heldout_seeds` audit."""
    best_params = dict(DEFAULT_CALIBRATED_PARAMS)
    # Fast coordinate search on disjoint train subset (never touches heldout_seeds 1000..1029)
    tune_seeds = tuple(train_seeds)[:4] if len(train_seeds) > 4 else tuple(train_seeds)
    tune_steps = min(350, train_steps)

    best_eval = evaluate_params_on_split(
        best_params, seeds=tune_seeds, n_steps=tune_steps, include_phase2_and_rivals=False
    )
    best_score = best_eval["objective_score"]

    search_grid: List[Tuple[str, Sequence[Any]]] = [
        ("base_gamma", (0.024, 0.028, 0.032, 0.038)),
        ("tox_widen_coef", (1.35, 1.65, 1.95)),
        ("asym_widen_coef", (1.60, 1.95, 2.30)),
        ("tox_margin", (0.03, 0.06, 0.10)),
        ("barrier_coef", (2.0, 2.6, 3.4)),
        ("vol_lot_scale", (1.05, 1.25, 1.45)),
        ("kalman_unc_coef", (0.25, 0.45, 0.65)),
        ("benign_surplus_mult", (1.20, 1.35, 1.50)),
    ]

    for key, candidates in search_grid:
        for val in candidates:
            if val == best_params[key]:
                continue
            cand = dict(best_params)
            cand[key] = val
            res = evaluate_params_on_split(
                cand, seeds=tune_seeds, n_steps=tune_steps, include_phase2_and_rivals=False
            )
            if res["invariants_passed"] and res["objective_score"] > best_score:
                best_score = res["objective_score"]
                best_params = cand

    # Full 20-seed train verification
    train_report = evaluate_params_on_split(
        best_params, seeds=train_seeds, n_steps=train_steps, include_phase2_and_rivals=True
    )
    # Untouched 30-seed x 6-regime = 180-episode held-out evaluation
    heldout_report = evaluate_params_on_split(
        best_params, seeds=heldout_seeds, n_steps=heldout_steps, include_phase2_and_rivals=True
    )
    calibration_diag = evaluate_toxicity_calibration(
        seeds=tuple(heldout_seeds)[:6], n_steps=heldout_steps
    )

    payload: Dict[str, Any] = {
        "schema_version": "4.0",
        "train_seeds": list(train_seeds),
        "heldout_seeds": list(heldout_seeds),
        "steps_per_episode": heldout_steps,
        "params": best_params,
        "train_summary": train_report,
        "heldout_summary": heldout_report,
        "toxicity_calibration": calibration_diag,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
