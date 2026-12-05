Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Prateek Sahoo
Institution & Roll Identifier: Vellore Institute of Technology, Chennai | 23BCE1862
GitHub Repository Link: https://github.com/PrateekShh99/yubi-challenge-23BCE1862
Target Commit Hash: [Update to final frozen HEAD SHA prior to Sunday 5:00 PM IST]

## 1. Problem Definition
Automated market makers earn bid-ask spread on uninformed order flow while facing adverse selection from latency-advantaged informed traders ("toxic flow") and predatory rival bots. Naive symmetric and static inventory models suffer severe markout losses during volatility spikes, directional meta-orders, flash crashes, and quote-stuffing bursts. We engineer a deterministic, sub-millisecond market-making agent and head-to-head Limit Order Book (LOB) tournament platform that captures spread profitably while strictly enforcing inventory, drawdown, and conservation invariants under adversarial conditions.

## 2. Solution Approach with Usecase
Operators execute end-to-end validation via one command (`python run.py`) or live via FastAPI UI and exchange adapter:
1. **Market Simulation**: A deterministic CLOB matches competing bots against noise flow, informed snipers, directional child waves, and quote stuffers across six regimes.
2. **Microstructure Inference**: `MicrostructureSignalEngine` computes dual-EWMA volatility, spoof-dampened microprice, Order Flow Imbalance (OFI), and volume-bucketed VPIN in `O(1)` per tick.
3. **Adaptive Quoting**: `AdversarialMM` pairs Avellaneda-Stoikov skew with closed-loop own-markout & fill-share calibration, fee-aware spread floors, BBO queue stepping, end-of-round flattening, and panic-side pulling.
4. **Risk Guard & Adapter**: `PreTradeRiskGuard` sanitizes quotes; `LiveExchangeAdapter` (`POST /api/adapter/quote`) bridges external feeds.

**Decision Trade-Off**: Choosing an explicit self-calibrating Avellaneda-Stoikov + VPIN/OFI policy over deep RL guarantees deterministic explainability, zero overfitting, and `<110 µs` p99 latency.

## 3. User Interface Design
A FastAPI service (`src/api/app.py`) serves a live dark-theme HTML5/Canvas dashboard (`GET /`). Users switch across Standard, Final Round, and Clone Self-Play arenas, regimes, horizons, and seeds (`POST /api/tournament/run`) to view ranked leaderboards, invariant pills, PnL curves, and inventory trajectories shaded by VPIN spikes.

## 4. System Architecture & Technical Approach
**Mathematical Formulation**: Using spoof-filtered fair price $\hat{s}_t$, inventory $q_t$, holding-age/horizon urgency $a_t e_t$, and dual-timescale volatility $\sigma_t = \sqrt{\max(\sigma^2_{\text{fast}}, 0.65\sigma^2_{\text{slow}} + 0.35\sigma^2_{\text{fast}})}$, effective risk aversion scales non-linearly:
$$\gamma_{\text{eff}} = \gamma_0 (1 + 1.8 (q_t / Q_{\max})^2)(1 + 2.4 \cdot \text{VPIN}_t) a_t e_t$$
Reservation center adds probe-dampened informed drift lean:
$$r_t = \hat{s}_t - \text{clip}(q_t \gamma_{\text{eff}} \sigma_t^2 \tau, \pm 18) + \beta (\text{OFI}_t + \text{VPIN}_t \cdot d_t)\sigma_t$$
Half-spreads enforce a maker-fee breakeven floor and scale by online 5-tick own-markout and fill-share EWMAs; in calm regimes (`VPIN < 0.36`), quotes step inside wide BBOs for queue priority, whereas under toxic spikes (`VPIN >= 0.48`), threatened sides retreat or pull completely.

**Data Structures**: The CLOB stores integer-tick price levels via sorted arrays, `collections.deque` FIFO queues, and `dict` order indices (`O(1)` cancel lookup, zero float rounding drift).

## 5. Invariants, Concurrency & Edge Conditions
- **CLOB Accounting**: Zero-sum inventory (`sum(q_i) == 0`), exact cash + fee conservation (`error < 1e-5`), strict `best_bid < best_ask`, and Self-Trade Prevention (STP).
- **Risk Boundaries**: `PreTradeRiskGuard` enforces `q_t + bid_qty <= Q_max`, `q_t - ask_qty >= -Q_max`, post-only non-crossing, `NaN`/`Inf` sanitization, and reduce-only unwind past `$2,500` drawdown.
- **Verification**: Fifteen `pytest` + `hypothesis` tests cover randomized order streams, coarse ticks (`0.05`, `0.25`), positive maker fees (`+1.5 bps`), end-of-round flattening, and malformed adapter payloads.

## 6. Empirical Benchmarks & Performance Metrics
Tested on Windows (Python 3.12.6, `tick=$0.01`, `Q_max=100`, maker `-0.2 bps`, taker `+1.0 bps`):
- **Featured Mixed Adversarial (2,000 ticks, seed 42)**: `AdversarialMM` **#1 (+$20.13, Sharpe 3.676, MaxDD $5.00, Mk+5 +0.413 bps, p99 104.70 µs)** vs. `VanillaASMM` (-$39.61), `NaiveSymmetricMM` (-$151.56), `PennyJumperMM` (-$208.55).
- **6-Agent Final Arena (seed 2026)**: `AdversarialMM` **#1 (-$6.63, MaxDD $9.70, Mk+5 +0.171 bps)** vs. `PredatoryBaiterMM` (-$65.52), `VanillaASMM` (-$78.80), `AggressiveASMM` (-$124.34), `PennyJumperMM` (-$127.64), `NaiveSymmetricMM` (-$354.72).
- **18-Run Multi-Regime Suite**: `AdversarialMM` won **15/18** runs (**+$232.24** cumulative PnL, **3.432** mean Sharpe, **$15.93** worst DD) vs. `VanillaASMM` (-$228.25, 3/18 wins, $50.48 DD).

## 7. Trade-Off Analysis & Scalability Limits
In pure undirected `high_volatility`, `AdversarialMM` widens conservatively (`-$6.74` vs. `VanillaASMM` `+$4.37`), trading spread capture for `$15.93` worst-case DD control; in 6-agent clone self-play, `AdversarialMM_Wide` topped the board (-$14.82 vs. -$16.05). At `10×` scale (>50k msgs/sec), Python's GIL and `O(L)` level pops bottleneck throughput; remediation moves matching into a Rust/Cython B-tree core with partitioned asyncio workers.

## 8. AI Assistance Audit Log (Mandatory)
Used Antigravity for module scaffolding and test drafting. On seed `101`, `AdversarialMM` hit `$2,753` drawdown despite a `$2,500` limit. Per-tick tracing uncovered two bugs: (1) `kill_switch_unwind` priced asks at `best_bid + 1`, dumping shares at `$0.02` when bids thinned, and (2) missing full-depth arbitrage allowed LOB mids to spiral to `$0.015` while fundamental stayed `$96.60`. Fixed via BBO/mark-anchored reduce-only pricing and arbitrage sweeps, cutting worst-case drawdown across 18 runs to `$15.93`.
