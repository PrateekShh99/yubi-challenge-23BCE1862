# Adversarial Market-Making Agent (`yubi-challenge`)

Solution for **Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent (Bonus Track Tournament)**.

## Architecture & Execution Flow

```
Market & Adversarial Flow (Noise, Informed Snipers, Flash Crash, Quote Stuffing)
        │
        ▼
LimitOrderBook (Integer-tick CLOB, Price-Time FIFO, STP, Exact Conservation)
        │  BookSnapshot (L1/L2 + Trade Tape + Cancel Counts)
        ▼
MicrostructureSignalEngine (O(1) Dual-EWMA Vol, Spoof-Dampened Microprice, OFI, VPIN)
        │
        ▼
AdversarialMM (Avellaneda-Stoikov + Asymmetric VPIN/OFI Skew & Toxic-Side Fade)
        │
        ▼
PreTradeRiskGuard (Hard |q|<=Q_max, bid<ask, Post-Only, Reduce-Only Kill-Switch)
        │
        ▼
Tournament Leaderboard & FastAPI Live UI (PnL, Sharpe, Drawdown, Markouts, p99 Latency)
```

## Repository Layout

```
yubi-challenge/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── run.py
├── src/
│   ├── engine/
│   │   ├── types.py          # Immutable snapshots, accounts, risk limits, configs
│   │   ├── lob.py            # Price-time priority Limit Order Book & accounting
│   │   └── flow.py           # Multi-regime & adversarial order-flow generator
│   ├── agents/
│   │   ├── signals.py        # O(1) VPIN, OFI, spoof-resistant microprice, EWMA vol
│   │   ├── base.py           # Abstract agent interface & PreTradeRiskGuard
│   │   ├── adapter.py        # Generic live-exchange dict/JSON quoting bridge
│   │   ├── adversarial_mm.py # Fee-aware, queue-stepping & self-calibrating MM
│   │   └── baselines.py      # Naive, VanillaAS, PennyJumper, AggressiveAS, Baiter, LatencyArb
│   ├── tournament/
│   │   ├── metrics.py        # Net PnL, Sharpe/Sortino, MaxDD, Markouts (+1/+5/+20), p99
│   │   └── runner.py         # Deterministic multi-agent tournament & regime suite
│   └── api/
│       └── app.py            # FastAPI backend & live HTML5/Canvas tournament dashboard
└── tests/
    ├── test_lob_invariants.py
    ├── test_agent_invariants.py
    └── test_tournament_adversarial.py
```

## One-Command Execution Routine

Run the entire automated test suite, featured 2,000-tick head-to-head tournament, and 18-run out-of-sample multi-regime benchmark (~22 seconds total):

### Using Python Virtual Environment (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\pip.exe install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

```bash
# Linux / macOS:
.venv/bin/pip install --no-cache-dir -r requirements.txt
.venv/bin/python run.py
```

### Using Docker

```bash
docker build -t yubi-adversarial-mm . && docker run --rm yubi-adversarial-mm
```

### Additional Commands

- **Run automated test suite only:** `pytest -v`
- **Launch Live Tournament Dashboard & Adapter Sidecar:** `uvicorn src.api.app:app --host 0.0.0.0 --port 8000` (open `http://localhost:8000`, adapter at `POST /api/adapter/quote`)

## Latest Verified Benchmark Summary

- **Invariant Verification:** `15/15` `pytest` tests passing (including `hypothesis` fuzzing, `LiveExchangeAdapter`, positive maker-fee floor, and end-of-round flattening); `0` inventory breaches, `0` crossed books, `0` self-trades, cash conservation error `< 1e-5`.
- **Featured Mixed Adversarial Tournament (2,000 ticks, seed 42):**
  - `#1 AdversarialMM`: **+$20.13** Net PnL | Sharpe **3.676** | MaxDD **$5.00** | Markout +5 **+0.413 bps** | p99 latency **104.70 µs**
  - `#2 VanillaASMM`: **-$39.61** | Sharpe **-3.303** | MaxDD **$42.13**
  - `#3 NaiveSymmetricMM`: **-$151.56** | Sharpe **-2.915** | MaxDD **$179.74**
  - `#4 PennyJumperMM`: **-$208.55** | Sharpe **-5.941** | MaxDD **$219.33**
- **6-Agent Live Final Arena (Mixed Adversarial, seed 2026, incl. Predatory & Aggressive Rivals):**
  - `#1 AdversarialMM` (**-$6.63**, MaxDD **$9.70**, Mk+5 **+0.171 bps**, p99 **105.51 µs**) vs. `#2 PredatoryBaiterMM` (**-$65.52**), `#3 VanillaASMM` (**-$78.80**), `#4 AggressiveASMM` (**-$124.34**), `#5 PennyJumperMM` (**-$127.64**), `#6 NaiveSymmetricMM` (**-$354.72**).
- **Multi-Regime Suite (6 regimes × 3 unseen seeds = 18 tournaments):** `AdversarialMM` won **15/18** runs with **+$232.24** cumulative PnL, **3.432** mean Sharpe, and **$15.93** worst-case drawdown (vs. -$228.25 cumulative PnL and $50.48 worst DD for `VanillaASMM`).
