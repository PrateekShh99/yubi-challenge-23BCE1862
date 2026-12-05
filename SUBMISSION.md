Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Prateek Sahoo
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BCE1862
GitHub Repository Link: https://github.com/PrateekShh99/yubi-challenge-23BCE1862
Target Commit Hash: [Update to final frozen HEAD SHA prior to Sunday 5:00 PM IST]

## 1. Problem Definition
Automated market makers earn bid-ask spread on uninformed order flow while facing adverse selection from latency-advantaged informed traders ("toxic flow") and predatory rival bots who snipe stale quotes. Naive symmetric and static inventory models suffer severe markout losses during volatility spikes, directional meta-orders, flash crashes, and quote-stuffing bursts. We engineer a deterministic, sub-millisecond market-making agent and head-to-head Limit Order Book (LOB) tournament platform that captures spread profitably on benign flow while strictly enforcing inventory, drawdown, and conservation invariants under adversarial conditions.

## 2. Solution Approach with Usecase
Operators run end-to-end verification via one command (`python run.py`) or live via the web dashboard:
1. **Market Simulation**: A deterministic CLOB matches competing bots against noise flow, informed snipers, directional child waves, and quote stuffers across six regimes.
2. **Microstructure Inference**: `MicrostructureSignalEngine` computes dual-EWMA volatility, spoof-dampened microprice, Order Flow Imbalance (OFI), and volume-bucketed VPIN in `O(1)` per tick.
3. **Adaptive Quoting**: `AdversarialMM` pairs Avellaneda-Stoikov inventory skew with closed-loop own-markout calibration, regime-gated BBO queue stepping, asymmetric VPIN widening, and panic-side quote pulling.
4. **Pre-Trade Risk & Scoring**: `PreTradeRiskGuard` sanitizes every quote; the tournament ranks agents on Net PnL, Sharpe, Drawdown, and `+1/+5/+20` tick markouts.

**Decision Trade-Off**: Choosing an explicit self-calibrating Avellaneda-Stoikov + VPIN/OFI policy over deep RL guarantees deterministic explainability, zero training overfit, and `<140 µs` p99 latency.

## 3. User Interface Design
A FastAPI service (`src/api/app.py`) renders a live dark-theme HTML5/Canvas dashboard (`GET /`). Users switch between Standard (4-agent) and Final Round (6-agent) arenas, regimes, horizons, and seeds (`POST /api/tournament/run`) to inspect a real-time leaderboard, invariant status badge, cumulative PnL curves, and inventory trajectories shaded by VPIN spikes.

## 4. System Architecture & Technical Approach
**Mathematical Formulation**: Using spoof-filtered fair price $\hat{s}_t$, inventory $q_t$, holding-age multiplier $a_t$, and dual-timescale volatility $\sigma_t = \sqrt{\max(\sigma^2_{\text{fast}}, 0.65\sigma^2_{\text{slow}} + 0.35\sigma^2_{\text{fast}})}$, effective risk aversion scales non-linearly:
$$\gamma_{\text{eff}} = \gamma_0 (1 + 1.8 (q_t / Q_{\max})^2)(1 + 2.4 \cdot \text{VPIN}_t) a_t$$
Reservation center adds probe-dampened informed drift lean:
$$r_t = \hat{s}_t - \text{clip}(q_t \gamma_{\text{eff}} \sigma_t^2 \tau, \pm 18) + \beta (\text{OFI}_t + \text{VPIN}_t \cdot d_t)\sigma_t$$
Half-spreads scale by an online EWMA of own 5-tick post-fill markouts; in calm regimes (`VPIN < 0.36`), quotes step inside wide BBOs for queue priority, whereas under toxic spikes (`VPIN >= 0.48`), threatened sides retreat behind aggressive bots or pull completely.

**Data Structures & Primitives**: The CLOB stores integer-tick price levels via sorted arrays, `collections.deque` FIFO queues, and `dict` order indices (`O(1)` cancel lookup, zero float rounding drift). Signals and markout windows use bounded `deque` buffers (`O(1)` per tick).

## 5. Invariants, Concurrency & Edge Conditions
- **CLOB Accounting**: Zero-sum inventory (`sum(q_i) == 0`), exact cash + fee conservation (`error < 1e-5`), strict `best_bid < best_ask`, and Self-Trade Prevention (STP).
- **Risk Boundaries**: `PreTradeRiskGuard` caps `q_t + bid_qty <= Q_max` and `q_t - ask_qty >= -Q_max`, enforces post-only non-crossing, blocks `NaN`/`Inf`, and triggers reduce-only unwind past `$2,500` drawdown.
- **Verification**: Fourteen `pytest` and `hypothesis` tests fuzz random order streams, thin/crossed books, quote-stuffing spikes, non-standard tick/fee settings, and crash transitions.

## 6. Empirical Benchmarks & Performance Metrics
Tested on Windows (Python 3.12.6, `tick=$0.01`, `Q_max=100`, maker `-0.2 bps`, taker `+1.0 bps`):
- **Featured Mixed Adversarial (2,000 ticks, seed 42)**: `AdversarialMM` **#1 (+$8.61, Sharpe 1.521, MaxDD $7.44, Mk+5 +0.218 bps, p99 138.02 µs)** vs. `NaiveSymmetricMM` (-$14.56), `VanillaASMM` (-$26.56), `PennyJumperMM` (-$149.07).
- **6-Agent Final Arena (seed 2026)**: `AdversarialMM` **#1 (-$10.27, MaxDD $13.60)** vs. `PredatoryBaiterMM` (-$54.90), `VanillaASMM` (-$87.55), `AggressiveASMM` (-$121.92), `PennyJumperMM` (-$137.20), `NaiveSymmetricMM` (-$297.29).
- **18-Run Multi-Regime Suite**: `AdversarialMM` won **16/18** runs (**+$216.86** cumulative PnL, **3.243** mean Sharpe, **$14.82** worst DD) vs. `VanillaASMM` (-$305.06, 2/18 wins, $51.98 DD).

## 7. Trade-Off Analysis & Scalability Limits
In pure undirected `high_volatility`, `AdversarialMM` widens conservatively (`-$12.15` vs. `VanillaASMM` `-$2.05`), trading spread capture for `$14.82` worst-case DD control. At `10×` scale (>50k msgs/sec or multi-symbol books), Python's GIL and `O(L)` level pops bottleneck throughput; remediation moves matching into a Rust/Cython B-tree core with partitioned asyncio symbol workers.

## 8. AI Assistance Audit Log (Mandatory)
Used Antigravity for module scaffolding and test generation. On seed `101`, `AdversarialMM` unexpectedly hit `$2,753` drawdown despite a `$2,500` limit. Per-tick tracing uncovered two bugs: (1) `kill_switch_unwind` priced asks at `best_bid + 1`, dumping shares at `$0.02` when bids thinned, and (2) missing full-depth arbitrage allowed LOB mids to spiral to `$0.015` while fundamental stayed `$96.60`. Fixed via BBO/mark-anchored reduce-only pricing and arbitrage sweeps, lowering worst-case drawdown across 18 runs to `$14.82`.
