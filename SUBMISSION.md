Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Prateek Sahoo
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BCE1862
GitHub Repository Link: https://github.com/PrateekShh99/yubi-challenge-23BCE1862
Target Commit Hash: 5aa12f9

## 1. Problem Definition
Automated market makers capture bid-ask spreads from uninformed flow while defending against toxic informed sweeps, flash crashes, and spoofing/quote-stuffing bursts. Static inventory models suffer severe adverse selection during directional waves, while naive VPIN widening forfeits spread during balanced volatility. We build a deterministic, sub-millisecond market-making architecture with non-netted order-lifecycle governance, red-team validation, and multi-agent tournament infrastructure.

## 2. Solution Approach with usecase
Running `python run.py` (`make run`) executes 43 invariant/property tests, multi-model arenas, delayed-cancel stress checks, clone self-play, and Red-Team exploits:
1. **Exchange Ingestion (`src/engine/lob.py`)**: Integer-tick price-time FIFO CLOB with Self-Trade Prevention, `RLock` thread safety, exact `resting_exposure`, and FIFO `queue_ahead_qty`.
2. **Causal Signal Filtering (`src/agents/signals.py`)**: Ex-own top-3 `VAMP_3` median clipper, 2-state Kalman fair/drift filter, Cont-Kukanov L1 OFI, signed Kyle $\lambda_K \in [-0.8, 0.8]$, bivariate Hawkes asymmetry, trade-sign autocorrelation $\rho_1$, adaptive VPIN, online L2 toxicity logit, trade VWAP divergence, and Bayesian WLS fill intensity $(A, \kappa)$.
3. **Adversarial Quoting (`src/agents/adversarial_mm.py`)**: Log-space GLFT $(c_1, c_2)$ with quartic inventory barrier, Glosten-Milgrom own-fill offset, smooth spread compression, reduce-only unwind immunity, and winsorized dual-horizon markout calibration.
4. **FSM & Live Adapters (`order_manager.py`, `adapter.py`, `live_cli.py`)**: Non-netted exposure headroom, token-bucket throttling, FIFO hysteresis, REST/WebSocket (`/ws/live`), and stdin/stdout JSONL sidecar.
- **Decision Trade-Off**: Explicit Kalman + GLFT + online logit beats black-box RL by guaranteeing causal explainability, disjoint out-of-sample calibration (`calibrate.py`), and `<400 µs` p99 latency.

## 3. User Interface Design
FastAPI (`src/api/app.py`) serves a Canvas tournament dashboard supporting Grand Ranking (10 models), Final Round, Standard, and Self-Play arenas across all six regimes plus `mm_latency_steps`. Interactive replay scrubbing visualizes equity, inventory, VPIN surges, mid/fundamental paths, Uptime %, AS Cost, and SHA-256 digests via `/api/red-team/run` and `/ws/live`.

## 4. System Architecture & Technical Approach
Using ex-own Kalman fair value $\hat{x}_t$, uncertainty $s_t$, volatility $\sigma_t$, intensity $(A, \kappa)$, inventory $q_t$, holding age $a_t$, and EOD urgency $e_t$, effective risk aversion scales via a quartic barrier:
$$\gamma_{\text{eff}} = \gamma_0 \bigl(1 + 1.4 r^2 + b r^4\bigr)\bigl(1 + 1.85\,\text{vpin}_{\text{ex}} + 0.95\,\text{dir}_{\text{clust}}\bigr) a_t w_t e_t, \quad r = q_t / Q_{\max}$$
Log-space GLFT formulas $c_1 = \gamma_{\text{eff}}^{-1}\ln(1+x)$ and $c_2 = \sqrt{(\gamma_{\text{eff}} / 2A\kappa)\exp((1/x+1)\ln(1+x))}\,\sigma_t$ ($x = \gamma_{\text{eff}}/\kappa$) avoid overflow. Fixed-size integer arrays/deques keep per-tick memory $O(1)$ without heap churn. Half-spreads widen asymmetrically by excess logit score `(score_side - score_base - margin)+`, preserving liquidity in balanced volatility while pulling toxic sides while exempting reduce-only unwinds.

## 5. Invariants, Concurrency & Edge Conditions
- **Exchange Conservation**: Zero inventory imbalance (`0`), cash + fee conservation (`err < 1e-5`), strict `best_bid < best_ask`, STP cancel-oldest, and idempotent `trade_id` deduplication.
- **Pre-Trade Guard (`base.py`)**: Tracks `inventory + resting + PENDING_NEW + PENDING_CANCEL` under multi-step latency (`mm_latency_steps=2`), clamps subnormal/extreme floats (`2.225e-309`, `1.89e306`, `NaN/Inf`), and enforces drawdown kill-switches.
- **43 Automated Tests (`tests/`)**: Includes Hypothesis `RuleBasedStateMachine` LOB fuzzing, 50-thread concurrency stress, FIFO hysteresis preservation, Phase 4 signal/unwind guards, and WebSocket/JSONL parity.

## 6. Empirical Benchmarks & Performance Metrics
Calibrated on `seeds 0..19` (`Q_max=100`, maker `-0.2 bps`, taker `+1.0 bps`, tick `$0.01`):
- **Disjoint Held-Out (`180 episodes`, seeds `1000..1029`)**: Mean PnL **+$8.773** **[95% CI: +$7.727, +$9.833]**, Worst-5% CVaR **-$9.957**, Sharpe **5.028**, Uptime **91.13%**, Wins **172/180 (95.6%)**, Brier **0.2749**, ECE **0.1596**. Paired gain over Phase 2: **+$11.133** **[+$10.330, +$11.879]**; over `KalmanSkewRival`: **+$30.372**.
- **10-Model Grand Ranking (`run.py --quick`, 6 regimes)**: **#1 `AdversarialMM`** (**+$34.07** Cum PnL, **6/6** wins, `4.246` Sharpe, `$2.19` Worst DD, `-2.89` AS Cost) beating `#2 GLFTBetaRival` (**-$6.45**), `#3 AdversarialMM_Phase2` (**-$14.35**), down to `#10 VanillaASMM` (**-$180.40**); `p99 = 367.83 µs` in mixed arena (`+$16.35`), `0` breaches at `mm_latency_steps=2`, `4/4` Red-Team defenses (**+$54.81**, `$3.12` DD).
- **6-Agent Clone Self-Play (`500 ticks`)**: **#1 `AdversarialMM`** (**+$10.60**, Sharpe `4.05`, DD `$2.42`, Uptime `91.2%`) ahead of `AdversarialMM_Tight` (`+$9.48`), `LatencyArbMM` (`+$8.13`), and `PredatoryBaiterMM` (`-$20.32`).

## 7. Trade-Off Analysis & Scalability Limits
Choosing deterministic Kalman/GLFT microstructure modeling over deep RL sacrifices arbitrary non-linear pattern capacity in exchange for `<400 µs` determinism and zero training drift. At `>50k msgs/sec` (`10×` throughput), Python's GIL and linear book scans become bottlenecks; remediation moves matching and signal filters to Rust/Cython with partitioned async order-book workers.

## 8. AI Assistance Audit Log
Used Antigravity for architecture, test drafting, and invariant verification. Three verified defects from AI-generated drafts were caught and resolved: (1) volatility Huber clipping originally capped flash-crash spikes under `10` ticks before adding volume/jump gating, (2) low `IntensityEstimator` decay priors (`0.55`) caused over-wide rebound spreads until raising prior `k=1.25`, and (3) `src/api/app.py` default 10-agent arena sizing broke an existing 4-agent invariant test before restoring backward-compatible arena defaults.
