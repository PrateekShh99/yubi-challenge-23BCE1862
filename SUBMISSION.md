Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Prateek Sahoo
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BCE1862
GitHub Repository Link: https://github.com/PrateekShh99/yubi-challenge-23BCE1862

## 1. Problem Definition
Automated market makers capture bid-ask spreads from uninformed flow while defending against toxic informed sweeps, flash crashes, and spoofing/quote-stuffing bursts. Static inventory models suffer severe adverse selection under one-sided waves, yet naive VPIN widening unnecessarily surrenders spread during balanced high volatility. We build a deterministic, sub-millisecond market-making architecture with non-netted order-lifecycle risk governance, red-team exploit validation, and multi-agent tournament infrastructure.

## 2. Solution Approach & Live Interfaces
Running `python run.py` executes 42 automated invariant/property tests, a 10-model Grand Ranking tournament, delayed-cancel stress checks, clone self-play, multi-regime benchmarks, and the Red-Team Exploit Suite:
1. **Thread-Safe CLOB (`src/engine/lob.py`)**: Integer-tick price-time FIFO matching with Self-Trade Prevention, `RLock` thread safety, exact `resting_exposure`, and FIFO `queue_ahead_qty`.
2. **Causal Signal Engine (`src/agents/signals.py`)**: Ex-own top-3 `VAMP_3` median clipper, 2-state Kalman fair/drift filter (inflating observation variance on cancel bursts), Cont-Kukanov L1 OFI, signed online Kyle $\lambda_K \in [-0.8, 0.8]$, bivariate Hawkes asymmetry, trade-sign autocorrelation $\rho_1$, adaptive VPIN z-score, online L2 toxicity logit (`score_bid`, `score_ask`, baseline `score_base`), and Bayesian WLS fill intensity $(A, \kappa)$.
3. **GLFT Agent (`src/agents/adversarial_mm.py`)**: Exact log-space GLFT closed-form $(c_1, c_2)$ with quartic inventory barrier, Kalman uncertainty premium, per-side excess toxicity deadband, capped BBO stepping, and winsorized dual-horizon markout calibration with idle decay preventing lockouts.
4. **Order FSM & Adapters (`order_manager.py`, `adapter.py`, `live_cli.py`)**: Strict order FSM, `trade_id` deduplication, non-netted exposure headroom across delayed cancels, token-bucket throttling, FIFO hysteresis, REST/WebSocket (`/ws/live`), and stdin/stdout JSONL streaming.

**Design Trade-Off**: Explicit Kalman + GLFT + online L2 logit beats black-box RL by guaranteeing causal explainability, disjoint train/held-out calibration (`calibrate.py`), and `<400 µs` p99 latency in 10-agent arenas (`~140 µs` in 4-agent arenas).

## 3. User Interface Design
FastAPI (`src/api/app.py`) renders a live Canvas tournament dashboard supporting Grand Ranking (10 models), Final Round, Standard, and Self-Play arenas across all six regimes plus `mm_latency_steps`. Interactive replay scrubbing tracks equity, inventory, VPIN surges, mid/fundamental curves, Uptime %, AS Cost, and SHA-256 digests alongside `/api/red-team/run` and `/ws/live`.

## 4. Mathematical Architecture
Given ex-own Kalman fair value $\hat{x}_t$, uncertainty $s_t$, volatility $\sigma_t$, intensity $(A, \kappa)$, inventory $q_t$, holding-age $a_t$, and EOD urgency $e_t$, quartic barrier risk aversion scales smoothly:
$$\gamma_{\text{eff}} = \gamma_0 \bigl(1 + 1.4 r^2 + b r^4\bigr)\bigl(1 + 1.85\,\text{vpin}_{\text{ex}} + 0.95\,\text{dir}_{\text{clust}}\bigr) a_t w_t e_t, \quad r = q_t / Q_{\max}$$
Log-space GLFT coefficients $c_1 = \gamma_{\text{eff}}^{-1}\ln(1+x)$ and $c_2 = \sqrt{(\gamma_{\text{eff}} / 2A\kappa)\exp((1/x+1)\ln(1+x))}\,\sigma_t$ ($x = \gamma_{\text{eff}}/\kappa$, $x < 10^{-9}\!\to\!e$) eliminate overflow. Half-spreads widen asymmetrically by per-side excess logit probability `(score_side - score_base - margin)+`, preserving liquidity during balanced two-way volatility while retreating on one-sided snipers.

## 5. Invariants & Edge-Case Verification
- **Exchange Conservation**: Zero-sum inventory (`0` imbalance), cash + fee conservation (`err < 1e-5`), strict `best_bid < best_ask`, STP cancel-oldest, and idempotent `trade_id` handling.
- **Non-Netted Pre-Trade Guard (`base.py`)**: Accounts for `inventory + resting + PENDING_NEW + PENDING_CANCEL` across multi-step latency (`mm_latency_steps=2`), guards subnormal/extreme floats (`2.225e-309`, `1.89e306`, `NaN/Inf`), and enforces reduce-only drawdown kill-switches.
- **42 Automated Tests (`tests/`)**: Includes Hypothesis `RuleBasedStateMachine` LOB fuzzing, 50-thread concurrency stress, FIFO queue preservation under hysteresis, WebSocket/JSONL parity, and CI verification (`.github/workflows/ci.yml`).

## 6. Empirical Benchmarks & Regressions
Evaluated cleanly via `python calibrate.py` and `python run.py` (`Q_max=100`, maker `-0.2 bps`, taker `+1.0 bps`):
- **Disjoint Held-Out Evaluation (`180 untouched episodes`, seeds `1000..1029` calibrated solely on seeds `0..19`)**:
  - `AdversarialMM` (Phase 3): **+$5.37** mean PnL **[95% CI: +$4.34, +$6.48]**, Worst-5% CVaR **-$11.63**, Mean Sharpe **3.065**, Uptime **91.2%**, Wins **147/180 (81.7%)**, Logit Brier **0.2749**, ECE **0.1596**.
  - **Before-vs-After vs Phase 2**: **+$7.10** paired PnL gain **[+$6.30, +$7.82]** (wins `6/6` regimes) and **+$22.90** **[+$20.05, +$26.71]** over `KalmanSkewRival`.
- **10-Model Multi-Regime Grand Ranking (18 tournaments)**:
  - **#1 `AdversarialMM`**: **+$37.08** Cum PnL (`15/18` wins, `1.507` Sharpe, `-1.34` AS Cost) vs. `#2 AdversarialMM_Phase2` (**-$145.93**, `2/18`), `#3 GLFTBetaRival` (**-$197.46**), `#4 LatencyArbMM` (**-$508.98**), `#5 PredatoryBaiterMM` (**-$859.19**), `#6 KalmanSkewRival` (**-$1,104.29**), `#7 VanillaASMM` (**-$1,692.34**), `#8 AggressiveASMM` (**-$1,758.78**), `#9 NaiveSymmetricMM` (**-$1,958.23**), `#10 PennyJumperMM` (**-$1,994.78**).
- **Featured Mixed Arena (`seed=2026`)**: **#1 `AdversarialMM` (+$2.43)**; **`mm_latency_steps=2`**: **0 breaches, #1 (+$10.03)**; **Red-Team**: **4/4** defended (**+$106.25**, `$2.74` DD).

## 7. Scalability Limits & AI Audit Log
At `>50k msgs/sec`, Python's GIL and linear price-list pops limit throughput; scaling moves matching into a Rust/Cython order book with partitioned async workers.

**AI Assistance Audit Log**: Used Antigravity for architecture, competitor mining, and test drafting. During Phase 3 pytest runs, we caught three failures: (1) volatility Huber clipping initially clamped flash-crash moves below `10` ticks until volume/jump gating was added, (2) a low `IntensityEstimator` decay prior (`0.55`) caused over-wide rebound spreads in `FLASH_CRASH` before raising prior `k=1.25`, and (3) `App` default arena nearly broke an existing 4-agent test. All were resolved with verified re-runs.
