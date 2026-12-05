Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Prateek Sahoo
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BCE1862
GitHub Repository Link: https://github.com/PrateekShh99/yubi-challenge-23BCE1862
Target Commit Hash: [Set on final submission freeze]

## 1. Problem Definition
Automated market makers earn bid-ask spread on uninformed order flow while facing adverse selection from latency-advantaged informed traders ("toxic flow") who snipe stale quotes before price updates. Naive symmetric and static inventory models suffer severe markout losses during volatility spikes, informed directional meta-orders, flash crashes, and quote-stuffing bursts. We engineer a deterministic, sub-millisecond market-making agent and head-to-head Limit Order Book (LOB) tournament platform that captures spread profitably on benign flow while strictly enforcing inventory, drawdown, and financial conservation invariants under adversarial regimes.

## 2. Solution Approach with Usecase
Operators execute end-to-end validation via one command (`python run.py`) or live via the web dashboard:
1. **Market Simulation**: A deterministic CLOB matches competing agents against uninformed noise, informed snipers, directional child waves, and quote stuffers across six regimes.
2. **Microstructure Inference**: `MicrostructureSignalEngine` computes dual-EWMA volatility, spoof-dampened microprice, Order Flow Imbalance (OFI), and volume-bucketed VPIN in `O(1)` time per tick.
3. **Adaptive Quoting**: `AdversarialMM` combines Avellaneda-Stoikov inventory skew with asymmetric VPIN spread widening, directional size shading, and toxic-side quote pulling.
4. **Pre-Trade Risk & Scoring**: `PreTradeRiskGuard` validates every quote; the tournament ranks agents by Net PnL, Sharpe, Drawdown, and `+1/+5/+20` tick markouts.

**Decision Trade-Off**: Choosing an explicit Avellaneda-Stoikov + VPIN/OFI policy over deep RL guarantees deterministic behavior, zero training overfit, and `<115 µs` p99 latency.

## 3. User Interface Design
A FastAPI service (`src/api/app.py`) renders a live dark-theme HTML5/Canvas dashboard (`GET /`). Users configure regime, horizon, and seed (`POST /api/tournament/run`) to inspect a real-time leaderboard, invariant status badge, cumulative PnL curves, and inventory trajectories shaded by VPIN toxicity spikes.

## 4. System Architecture & Technical Approach
**Mathematical Formulation**: Using spoof-filtered fair price $\hat{s}_t$, inventory $q_t$, and dual-timescale volatility $\sigma_t = \sqrt{\max(\sigma^2_{\text{fast}}, 0.65\sigma^2_{\text{slow}} + 0.35\sigma^2_{\text{fast}})}$, effective risk aversion scales non-linearly:
$$\gamma_{\text{eff}} = \gamma_0 (1 + 1.8 (q_t / Q_{\max})^2)(1 + 2.4 \cdot \text{VPIN}_t)$$
Reservation price adds informed-flow drift lean:
$$r_t = \hat{s}_t - \text{clip}(q_t \gamma_{\text{eff}} \sigma_t^2 \tau, \pm 18) + \beta (\text{OFI}_t + \text{VPIN}_t \cdot d_t)\sigma_t$$
Half-spreads combine Avellaneda-Stoikov optimal width with asymmetric directional multipliers, while threatened-side sizes shade down or pull completely when $\text{VPIN}_t \ge 0.68$ aligns with existing inventory.

**Data Structures & Primitives**: The CLOB stores integer-tick price levels using sorted price arrays, `collections.deque` FIFO queues, and `dict` order indices (`O(1)` cancel lookup, zero float rounding drift). Signal estimators use bounded `deque(maxlen=10)` volume buckets and scalar EWMA state (`O(1)` per tick).

## 5. Invariants, Concurrency & Edge Conditions
- **CLOB Accounting**: Zero-sum inventory (`sum(q_i) == 0`), exact cash + fee conservation (`error < 1e-5`), strict `best_bid < best_ask`, and Self-Trade Prevention (STP).
- **Risk Boundaries**: `PreTradeRiskGuard` caps `q_t + bid_qty <= Q_max` and `q_t - ask_qty >= -Q_max`, enforces post-only non-crossing, blocks `NaN`/`Inf`, and triggers reduce-only unwind past `$2,500` drawdown.
- **Verification**: Twelve `pytest` and `hypothesis` tests fuzz random order streams, thin/crossed books, quote-stuffing spikes, and crash transitions.

## 6. Empirical Benchmarks & Performance Metrics
Tested on Windows (Python 3.12.6, `tick=$0.01`, `Q_max=100`, maker `-0.2 bps`, taker `+1.0 bps`, `2,000` ticks featured; `6 regimes × 3 seeds × 1,500 ticks`):
- **Featured Mixed Adversarial**: `AdversarialMM` **#1 (+$6.19, Sharpe 1.021, MaxDD $6.25, Mk+5 +0.236 bps, p99 112.82 µs)** vs. `VanillaASMM` (-$26.32), `PennyJumperMM` (-$176.56), `NaiveSymmetricMM` (-$352.00).
- **18-Run Multi-Regime Suite**: `AdversarialMM` won **16/18** runs (**+$194.34** total PnL, **3.042** mean Sharpe, **$23.90** worst DD) vs. `VanillaASMM` (-$330.77, 2/18 wins, $51.30 DD), `PennyJumperMM` (-$1,231.63), `NaiveSymmetricMM` (-$1,932.03).

## 7. Trade-Off Analysis & Scalability Limits
In pure undirected `high_volatility`, `AdversarialMM` widens conservatively (`-$15.73` vs. `VanillaASMM` `-$7.29`), trading calm-spread capture for `$23.90` worst-case DD protection. At `10×` scale (multi-asset books or >50k msgs/sec), Python's GIL and `O(L)` level pops bottleneck throughput; remediation moves matching into a Rust/Cython B-tree core with partitioned per-symbol asyncio processes.

## 8. AI Assistance Audit Log (Mandatory)
Used Antigravity for module scaffolding and test generation. On seed `101`, `AdversarialMM` unexpectedly hit `$2,753` drawdown despite a `$2,500` limit. Per-tick tracing uncovered two bugs: (1) `kill_switch_unwind` priced asks at `best_bid + 1`, dumping shares at `$0.02` when bids thinned, and (2) missing full-depth arbitrage allowed LOB mids to spiral to `$0.015` while fundamental stayed `$96.60`. Fixed via BBO/mark-anchored reduce-only pricing and arbitrage sweeps, reducing worst-case drawdown to `$23.90`.
