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
│   │   ├── adversarial_mm.py # Toxicity-adaptive, queue-aware & self-calibrating MM
│   │   └── baselines.py      # Naive, VanillaAS, PennyJumper, AggressiveAS, PredatoryBaiter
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
- **Launch Live Tournament Dashboard UI:** `uvicorn src.api.app:app --host 0.0.0.0 --port 8000` (open `http://localhost:8000`)

## Latest Verified Benchmark Summary

- **Invariant Verification:** `14/14` `pytest` tests passing (including `hypothesis` property-based fuzzing); `0` inventory breaches, `0` crossed books, `0` self-trades, cash conservation error `< 1e-5`.
- **Featured Mixed Adversarial Tournament (2,000 ticks, seed 42):**
  - `#1 AdversarialMM`: **+$8.61** Net PnL | Sharpe **1.521** | MaxDD **$7.44** | Markout +5 **+0.218 bps** | p99 latency **138.02 µs**
  - `#2 NaiveSymmetricMM`: **-$14.56** | Sharpe **-0.290** | MaxDD **$130.11**
  - `#3 VanillaASMM`: **-$26.56** | Sharpe **-2.221** | MaxDD **$34.69**
  - `#4 PennyJumperMM`: **-$149.07** | Sharpe **-3.954** | MaxDD **$156.84**
- **6-Agent Live Final Arena (Mixed Adversarial, seed 2026, incl. Predatory & Aggressive Rivals):**
  - `#1 AdversarialMM` (**-$10.27**, MaxDD **$13.60**, p99 **121.70 µs**) vs. `#2 PredatoryBaiterMM` (**-$54.90**), `#3 VanillaASMM` (**-$87.55**), `#4 AggressiveASMM` (**-$121.92**), `#5 PennyJumperMM` (**-$137.20**), `#6 NaiveSymmetricMM` (**-$297.29**).
- **Multi-Regime Suite (6 regimes × 3 unseen seeds = 18 tournaments):** `AdversarialMM` won **16/18** runs with **+$216.86** cumulative PnL, **3.243** mean Sharpe, and **$14.82** worst-case drawdown (vs. -$305.06 cumulative PnL and $51.98 worst DD for `VanillaASMM`).
