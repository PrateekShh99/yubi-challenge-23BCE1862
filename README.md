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
  - `#1 AdversarialMM`: **+$10.50** Net PnL | Sharpe **2.282** | MaxDD **$5.15** | Markout +5 **+0.245 bps** | p99 latency **142.06 µs**
  - `#2 VanillaASMM`: **-$37.64** | Sharpe **-3.010** | MaxDD **$48.01**
  - `#3 PennyJumperMM`: **-$79.41** | Sharpe **-4.182** | MaxDD **$86.69**
  - `#4 NaiveSymmetricMM`: **-$82.06** | Sharpe **-1.766** | MaxDD **$112.96**
- **6-Agent Live Final Arena (Mixed Adversarial, seed 2026, incl. Predatory & Aggressive Rivals):**
  - `#1 AdversarialMM` (**+$2.71**, Sharpe **0.549**, MaxDD **$7.10**, Mk+5 **+0.104 bps**, p99 **151.12 µs**) vs. `#2 VanillaASMM` (**-$47.11**), `#3 AggressiveASMM` (**-$85.82**), `#4 PredatoryBaiterMM` (**-$96.21**), `#5 PennyJumperMM` (**-$227.96**), `#6 NaiveSymmetricMM` (**-$401.10**).
- **6-Agent Clone Self-Play Arena (seed 77):** `#1 AdversarialMM_Wide` (**+$16.60**, Sharpe **3.31**), `#2 AdversarialMM` (**+$1.21**) ahead of `AdversarialMM_Tight` (-$6.03), `LatencyArbMM` (-$9.71), `AggressiveASMM` (-$62.89), `PredatoryBaiterMM` (-$117.75).
- **Multi-Regime Suite (6 regimes × 3 unseen seeds = 18 tournaments):** `AdversarialMM` won **15/18** runs with **+$204.05** cumulative PnL, **3.186** mean Sharpe, and **$17.66** worst-case drawdown (vs. -$208.27 cumulative PnL and $55.63 worst DD for `VanillaASMM`).
