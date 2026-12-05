# Adversarial Market-Making Agent (`yubi-challenge`)

Phase 3 solution for **Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent (Bonus Track Tournament)**.

## Architecture & Execution Flow

```
Market & Adversarial Flow (Noise, Informed Snipers, Flash Crash, Quote Stuffing)
        │
        ▼
Thread-Safe LimitOrderBook (RLock, Integer-tick CLOB, Price-Time FIFO, STP, Conservation)
        │  BookSnapshot (Ex-Own L1/L2 + Trade Tape + Cancel Counts)
        ▼
MicrostructureSignalEngine (Ex-Own VAMP_3, 2-State Kalman Filter, Signed Kyle λ_K,
                            Bivariate Hawkes & ρ_1, Adaptive VPIN, Per-Side Calibrated Logit)
        │
        ▼
AdversarialMM (Exact Log-Space GLFT c1/c2 + Quartic Barrier + Winsorized Markout w/ Idle Decay)
        │
        ▼
OrderLifecycleManager + PreTradeRiskGuard (Non-Netted Exposure, FIFO Hysteresis,
                                           Rate Limiter, Hard |q|<=Q_max, Reduce-Only Kill-Switch)
        │
        ▼
Grand Ranking Arena, Red-Team Suite, JSONL CLI & FastAPI WS/Canvas Live Dashboard
```

## Repository Layout

```
yubi-challenge/
├── .github/workflows/ci.yml   # Automated CI: pytest -v, <=800-word check, run.py --quick
├── config/calibrated.json     # Out-of-sample calibrated params (Train 0..19 -> Held-Out 1000..1029)
├── calibrate.py               # Disjoint train/held-out optimizer + Bootstrap CI, CVaR & ECE/Brier
├── run.py                     # One-command full suite: pytest, Grand Ranking, Latency Stress & Red-Team
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── README.md
├── SUBMISSION.md              # Strictly <= 800 words technical brief
├── src/
│   ├── engine/
│   │   ├── types.py           # Immutable snapshots, accounts, risk limits, mm_latency_steps
│   │   ├── lob.py             # Thread-safe (RLock) CLOB, resting_exposure, queue_ahead_qty
│   │   └── flow.py            # Multi-regime & adversarial order-flow generator
│   ├── agents/
│   │   ├── signals.py         # Ex-Own VAMP_3, Kalman, Signed Kyle λ_K, Hawkes, Per-Side Logit, WLS (A, k)
│   │   ├── order_manager.py   # Order FSM, trade_id dedup, non-netted pending exposure & FIFO hysteresis
│   │   ├── base.py            # PreTradeRiskGuard w/ non-netted headroom & subnormal overflow bounds
│   │   ├── adapter.py         # LiveExchangeAdapter bridging JSON/dict payloads
│   │   ├── live_cli.py        # Universal JSONL stdin/stdout competition sidecar
│   │   ├── phase2_mm.py       # Preserved Phase 2 reference (bc51a7f) for direct regression comparison
│   │   ├── adversarial_mm.py  # Phase 3 GLFT + Kalman + Logit + Markout Idle-Decay MM agent
│   │   └── baselines.py       # KalmanSkewRival, GLFTBetaRival, AggressiveAS, PredatoryBaiter, LatencyArb, etc.
│   ├── tournament/
│   │   ├── metrics.py         # PnL, Sharpe, Sortino, Calmar, MaxDD, Markouts, Uptime %, AS Cost, p99
│   │   ├── runner.py          # Delayed-cancel mm_latency_steps, FIFO hysteresis, Grand Ranking, SHA-256 digest
│   │   ├── calibration.py     # Coordinate search on train seeds, 95% Bootstrap CIs, CVaR & ECE/Brier
│   │   └── exploit.py         # Parameterized Red-Team Attack Suite (Spoof, Iceberg, Stuffing, Squeeze)
│   └── api/
│       └── app.py             # FastAPI REST, WS /ws/live, Red-Team API & Replay Scrubber Canvas UI
└── tests/
    ├── test_lob_invariants.py
    ├── test_agent_invariants.py
    ├── test_tournament_adversarial.py
    └── test_phase3_upgrades.py
```

## One-Command Execution & Live Interfaces

### Python Virtual Environment (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\pip.exe install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe calibrate.py   # optional: refreshes config/calibrated.json (~3.5m)
.\.venv\Scripts\python.exe run.py         # runs all 42 tests, 10-model Grand Ranking & Red-Team (~54s)
```

```bash
# Linux / macOS:
.venv/bin/pip install --no-cache-dir -r requirements.txt
.venv/bin/python run.py
```

### Additional Commands & Live Sidecars

- **Automated Test Suite (`42/42` incl. Hypothesis Stateful LOB & Concurrency):** `pytest -v`
- **Live Tournament UI + REST/WebSocket Adapter:** `uvicorn src.api.app:app --host 0.0.0.0 --port 8000` (`http://localhost:8000`, `POST /api/adapter/quote`, `WS /ws/live`, `GET /api/red-team/run`)
- **Universal JSONL CLI Sidecar:** `python -m src.agents.live_cli`
- **Docker:** `docker build -t yubi-adversarial-mm . && docker run --rm yubi-adversarial-mm`

## Verified Phase 3 Benchmarks

- **Automated Verification (`pytest -v`):** `42/42` tests passed in `24.01s`, including Hypothesis `RuleBasedStateMachine` stateful LOB fuzzing, `mm_latency_steps=2` delayed-cancel safety (`0` breaches), 50-concurrent-session `RLock` thread safety, FIFO queue preservation, subnormal/extreme float guards (`2.225e-309`, `1.89e306`), JSONL/WebSocket schema parity, and Red-Team exploit defense.
- **Disjoint Held-Out Verification (`30 unseen seeds 1000..1029 × 6 regimes = 180 episodes`):**
  - `AdversarialMM` (Phase 3): **+$5.37** mean PnL **[95% CI: +$4.34, +$6.48]** | Worst-5% CVaR **-$11.63** | Sharpe **3.065** | Two-Sided Uptime **91.2%** | Wins **147/180 (81.7%)**
  - Paired improvement over Phase 2 (`bc51a7f`): **+$7.10** **[95% CI: +$6.30, +$7.82]** (outperforms in 6/6 regimes)
  - Paired improvement over `KalmanSkewRival`: **+$22.90** **[95% CI: +$20.05, +$26.71]**
- **10-Model Multi-Regime Grand Ranking (`18 runs`, 6 regimes × 3 seeds):**
  1. **#1 `AdversarialMM` (Phase 3)**: **+$37.08** Cum PnL (`+$2.06`/run) | Sharpe **1.507** | Uptime **88.7%** | AS Cost **-$1.34** | **15/18 Wins**
  2. `#2 AdversarialMM_Phase2`: **-$145.93** Cum PnL | `2/18` wins
  3. `#3 GLFTBetaRival`: **-$197.46** | `#4 LatencyArbMM`: **-$508.98** | `#5 PredatoryBaiterMM`: **-$859.19** | `#6 KalmanSkewRival`: **-$1,104.29** | `#7 VanillaASMM`: **-$1,692.34** | `#8 AggressiveASMM`: **-$1,758.78** | `#9 NaiveSymmetricMM`: **-$1,958.23** | `#10 PennyJumperMM`: **-$1,994.78**
- **Featured 10-Model Mixed Adversarial Arena (2,000 ticks, seed 2026, SHA256 `#d7d24ecab254edd9`):** `#1 AdversarialMM` **+$2.43** (`Sharpe 0.706`, `MaxDD $3.78`, `Uptime 95.2%`) ahead of `#2 GLFTBetaRival` (-$0.23), `#3 AdversarialMM_Phase2` (-$20.12), ..., `#10 NaiveSymmetricMM` (-$591.88).
- **Delayed-Cancel Latency Stress (`mm_latency_steps=2`, Toxic Sniper):** `Invariants=True`, **0 inventory breaches**, `#1 AdversarialMM` (**+$10.03**).
- **Red-Team Exploit Suite (`spoof_wall_flood`, `stealth_iceberg_sweep`, `quote_stuff_whipsaw`, `inventory_trap_squeeze`):** `4/4` attacks passed (**+$106.25** cumulative PnL, **$2.74** worst DD vs `VanillaASMM` **$20.39** DD).
