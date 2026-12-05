"""FastAPI live leaderboard and telemetry dashboard for the Yubi Market-Making Challenge."""

from __future__ import annotations

from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agents.adapter import LiveExchangeAdapter
from src.engine.types import MarketRegime, SimulationConfig
from src.tournament.exploit import run_red_team_suite
from src.tournament.runner import (
    TournamentResult,
    default_agent_factories,
    final_round_factories,
    grand_tournament_factories,
    run_tournament,
    self_play_factories,
)

app = FastAPI(
    title="Yubi Adversarial Market-Making Tournament",
    version="3.0.0",
    description="Real-time head-to-head leaderboard, WebSocket streaming adapter, and microstructure telemetry.",
)

_LATEST_RESULT: Optional[TournamentResult] = None
_LIVE_ADAPTER = LiveExchangeAdapter()


class TournamentRequest(BaseModel):
    regime: MarketRegime = MarketRegime.MIXED_ADVERSARIAL
    seed: int = Field(default=42, ge=0, le=1_000_000)
    n_steps: int = Field(default=1500, ge=100, le=20_000)
    arena: str = Field(default="standard", pattern="^(standard|final_round|self_play|grand_tournament)$")
    mm_latency_steps: int = Field(default=0, ge=0, le=5)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "yubi-adversarial-mm", "version": "3.0.0"}


@app.post("/api/adapter/quote")
def api_adapter_quote(payload: Dict[str, Any]) -> dict:
    """Live exchange sidecar endpoint translating external book state into safe quotes."""
    return _LIVE_ADAPTER.on_market_payload(payload)


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    """Full-duplex WebSocket streaming adapter matching REST/JSONL schema parity."""
    await ws.accept()
    try:
        while True:
            payload = await ws.receive_json()
            if isinstance(payload, dict) and payload.get("cmd") == "reset":
                await ws.send_json(_LIVE_ADAPTER.reset(initial_cash=payload.get("initial_cash")))
            elif isinstance(payload, dict):
                await ws.send_json(_LIVE_ADAPTER.on_market_payload(payload))
            else:
                await ws.send_json({"error": "payload must be a JSON object"})
    except WebSocketDisconnect:
        return


@app.get("/api/red-team/run")
def api_red_team(n_steps: int = 400, seed: int = 31337) -> dict:
    """Execute parameterized red-team adversarial attacks comparing Phase 3 vs rivals."""
    return run_red_team_suite(n_steps=max(100, min(2000, n_steps)), seed=seed)


@app.post("/api/tournament/run")
def api_run_tournament(req: TournamentRequest) -> dict:
    global _LATEST_RESULT
    try:
        if req.arena == "grand_tournament":
            factories = grand_tournament_factories()
            noise_rate = 5.6
        elif req.arena == "final_round":
            factories = final_round_factories()
            noise_rate = 4.8
        elif req.arena == "self_play":
            factories = self_play_factories()
            noise_rate = 4.8
        else:
            factories = default_agent_factories()
            noise_rate = 3.2
        cfg = SimulationConfig(
            n_steps=req.n_steps,
            seed=req.seed,
            noise_arrival_rate=noise_rate,
            mm_latency_steps=req.mm_latency_steps,
            regime=req.regime,
        )
        _LATEST_RESULT = run_tournament(cfg, factories=factories)
        return _LATEST_RESULT.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/tournament/latest")
def api_latest_tournament() -> dict:
    global _LATEST_RESULT
    if _LATEST_RESULT is None:
        _LATEST_RESULT = run_tournament(
            SimulationConfig(n_steps=1500, seed=42, noise_arrival_rate=5.6),
            factories=grand_tournament_factories(),
        )
    return _LATEST_RESULT.to_dict()


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Yubi Adversarial Market-Making Challenge</title>
  <style>
    :root {
      --bg: #0b1020; --panel: #131a2e; --border: #232d4b;
      --text: #e6ecff; --muted: #8b98b8; --accent: #4cc9f0;
      --good: #2ec4b6; --bad: #ff595e; --warn: #ffca3a;
    }
    * { box-sizing: border-box; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1240px; margin: 0 auto; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 1.45rem; letter-spacing: -0.02em; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; background: var(--panel); padding: 10px 14px; border-radius: 10px; border: 1px solid var(--border); }
    select, input, button { background: #0e1426; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 0.88rem; }
    button { background: var(--accent); color: #08111e; font-weight: 700; cursor: pointer; border: none; }
    button:hover { opacity: 0.92; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-val { font-size: 1.4rem; font-weight: 700; margin-top: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { padding: 10px 12px; text-align: right; border-bottom: 1px solid var(--border); }
    th:first-child, td:first-child { text-align: left; }
    th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }
    .pill { padding: 3px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .ok { background: rgba(46, 196, 182, 0.18); color: var(--good); }
    .fail { background: rgba(255, 89, 94, 0.18); color: var(--bad); }
    .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 18px; }
    @media (max-width: 900px) { .charts { grid-template-columns: 1fr; } }
    canvas { width: 100%; height: 260px; display: block; }
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Yubi Adversarial Market-Making Challenge</h1>
      <div class="sub">VPIN + OFI Toxicity Defense vs. Competing Algorithmic Market Makers</div>
    </div>
    <div class="controls">
      <select id="arena">
        <option value="grand_tournament" selected>Grand Ranking (All 10 Models)</option>
        <option value="standard">Standard Arena (4 Agents)</option>
        <option value="final_round">Final Round (6 Agents)</option>
        <option value="self_play">Self-Play Clones (6 Agents)</option>
      </select>
      <select id="regime">
        <option value="mixed_adversarial" selected>Mixed Adversarial</option>
        <option value="toxic_sniper">Toxic Sniper</option>
        <option value="flash_crash">Flash Crash</option>
        <option value="high_volatility">High Volatility</option>
        <option value="quote_stuffing">Quote Stuffing</option>
        <option value="balanced">Balanced</option>
      </select>
      <input id="steps" type="number" value="1500" min="200" max="10000" style="width:90px" title="Steps" />
      <input id="seed" type="number" value="42" min="0" max="99999" style="width:80px" title="Seed" />
      <input id="latency" type="number" value="0" min="0" max="5" style="width:65px" title="Latency Steps" />
      <button onclick="runTournament()">Run Tournament</button>
    </div>
  </header>

  <div class="grid">
    <div class="card"><div class="kpi-label">Tournament Leader</div><div id="kpi-leader" class="kpi-val">-</div></div>
    <div class="card"><div class="kpi-label">Leader Net PnL</div><div id="kpi-pnl" class="kpi-val">-</div></div>
    <div class="card"><div class="kpi-label">AdversarialMM p99 Latency</div><div id="kpi-lat" class="kpi-val">-</div></div>
    <div class="card"><div class="kpi-label">Invariants &amp; Digest</div><div id="kpi-inv" class="kpi-val">-</div></div>
  </div>

  <div class="card" style="margin-bottom:18px; display:flex; align-items:center; gap:14px;">
    <span class="kpi-label" style="min-width:120px;">Replay Scrubber</span>
    <input id="scrubber" type="range" min="1" max="100" value="100" style="flex:1" oninput="scrubReplay(this.value)" />
    <span id="scrub-label" style="font-family:monospace; color:var(--accent); font-size:0.85rem;">Step: -</span>
  </div>

  <div class="card">
    <h3 style="margin-top:0">Live Head-to-Head Leaderboard</h3>
    <table>
      <thead>
        <tr>
          <th>Agent</th><th>Net PnL ($)</th><th>Sharpe</th><th>Max DD ($)</th>
          <th>Markout +5 (bps)</th><th>Uptime (%)</th><th>AS Cost ($)</th>
          <th>Max |Inv|</th><th>Volume</th><th>p99 (us)</th>
        </tr>
      </thead>
      <tbody id="lb-body"></tbody>
    </table>
  </div>

  <div class="charts">
    <div class="card"><h3 style="margin-top:0">Cumulative Net PnL ($)</h3><canvas id="pnl-chart"></canvas></div>
    <div class="card"><h3 style="margin-top:0">Inventory Trajectory &amp; VPIN</h3><canvas id="inv-chart"></canvas></div>
    <div class="card" style="grid-column: 1 / -1;"><h3 style="margin-top:0">Mid Price vs Latent Fundamental &amp; Synthetic L2 Spread</h3><canvas id="mid-chart"></canvas></div>
  </div>
</div>

<script>
const COLORS = {
  AdversarialMM: '#4cc9f0',
  AdversarialMM_Phase2: '#94a3b8',
  KalmanSkewRival: '#38bdf8',
  GLFTBetaRival: '#818cf8',
  AdversarialMM_Tight: '#06b6d4',
  AdversarialMM_Wide: '#6366f1',
  LatencyArbMM: '#f472b6',
  AggressiveASMM: '#2ec4b6',
  PredatoryBaiterMM: '#f77f00',
  VanillaASMM: '#ffca3a',
  PennyJumperMM: '#a78bfa',
  NaiveSymmetricMM: '#ff595e'
};
let CURRENT_DATA = null;

function drawLines(canvasId, seriesMap, vpinSeries) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = 260;
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const keys = Object.keys(seriesMap);
  let allVals = keys.flatMap(k => seriesMap[k]);
  let minV = Math.min(...allVals, 0), maxV = Math.max(...allVals, 1);
  if (Math.abs(maxV - minV) < 1e-6) { maxV += 1; minV -= 1; }
  const pad = { l: 54, r: 16, t: 14, b: 24 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  // Grid & zero line
  ctx.strokeStyle = '#232d4b'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ph * i / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const val = maxV - (maxV - minV) * (i / 4);
    ctx.fillStyle = '#8b98b8'; ctx.font = '11px monospace';
    ctx.fillText(val.toFixed(0), 6, y + 4);
  }

  // Optional VPIN shaded background
  if (vpinSeries && vpinSeries.length > 1) {
    ctx.fillStyle = 'rgba(255, 89, 94, 0.14)';
    const n = vpinSeries.length;
    for (let i = 0; i < n; i++) {
      if (vpinSeries[i] > 0.55) {
        const x = pad.l + (pw * i / (n - 1));
        ctx.fillRect(x, pad.t, Math.max(2, pw / n), ph);
      }
    }
  }

  keys.forEach((k, idx) => {
    const arr = seriesMap[k];
    if (!arr || arr.length < 2) return;
    ctx.strokeStyle = COLORS[k] || '#94a3b8';
    ctx.lineWidth = k === 'AdversarialMM' ? 2.4 : 1.5;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = pad.l + (pw * i / (arr.length - 1));
      const y = pad.t + ph * (1 - (v - minV) / (maxV - minV));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = COLORS[k] || '#94a3b8';
    ctx.font = '11px sans-serif';
    ctx.fillText(k, pad.l + 8 + idx * 125, h - 6);
  });
}

function sliceMap(seriesMap, endCount) {
  const out = {};
  Object.keys(seriesMap).forEach(k => { out[k] = seriesMap[k].slice(0, endCount); });
  return out;
}

function scrubReplay(pct) {
  if (!CURRENT_DATA) return;
  const total = CURRENT_DATA.timestamps.length;
  const count = Math.max(2, Math.round(total * (parseInt(pct, 10) / 100.0)));
  const stepVal = CURRENT_DATA.timestamps[Math.min(total - 1, count - 1)];
  document.getElementById('scrub-label').textContent = `Step: ${stepVal} / ${CURRENT_DATA.n_steps}`;
  drawLines('pnl-chart', sliceMap(CURRENT_DATA.equity_curves, count), null);
  drawLines('inv-chart', sliceMap(CURRENT_DATA.inventory_curves, count), CURRENT_DATA.vpin_series.slice(0, count));
  drawLines('mid-chart', { MidPrice: CURRENT_DATA.mid_prices.slice(0, count), Fundamental: CURRENT_DATA.fundamental_prices.slice(0, count) }, null);
}

function render(data) {
  CURRENT_DATA = data;
  const lb = data.leaderboard;
  if (lb.length > 0) {
    document.getElementById('kpi-leader').textContent = lb[0].agent_id;
    document.getElementById('kpi-pnl').textContent = '$' + lb[0].net_pnl.toFixed(2);
  }
  const adv = lb.find(x => x.agent_id === 'AdversarialMM') || lb[0];
  document.getElementById('kpi-lat').textContent = adv ? adv.latency_p99_us.toFixed(1) + ' us' : '-';
  const sha = data.replay_digest ? ` <span style="font-size:0.75rem;color:var(--muted)">#${data.replay_digest.slice(0,8)}</span>` : '';
  document.getElementById('kpi-inv').innerHTML = (data.invariants.all_passed
    ? '<span class="pill ok">ALL INVARIANTS PASS</span>'
    : '<span class="pill fail">VIOLATION</span>') + sha;

  const tbody = document.getElementById('lb-body');
  tbody.innerHTML = lb.map(m => `
    <tr>
      <td><strong style="color:${COLORS[m.agent_id] || '#fff'}">${m.agent_id}</strong></td>
      <td style="color:${m.net_pnl >= 0 ? 'var(--good)' : 'var(--bad)'}">${m.net_pnl.toFixed(2)}</td>
      <td>${m.sharpe_ratio.toFixed(2)}</td>
      <td>${m.max_drawdown.toFixed(2)}</td>
      <td>${m.markout_5_bps.toFixed(2)}</td>
      <td>${(m.two_sided_uptime_pct || 0).toFixed(1)}%</td>
      <td>${(m.adverse_selection_cost || 0).toFixed(2)}</td>
      <td>${m.max_abs_inventory}</td>
      <td>${m.volume_traded}</td>
      <td>${m.latency_p99_us.toFixed(1)}</td>
    </tr>
  `).join('');

  document.getElementById('scrubber').value = 100;
  scrubReplay(100);
}

async function runTournament() {
  const payload = {
    arena: document.getElementById('arena').value,
    regime: document.getElementById('regime').value,
    n_steps: parseInt(document.getElementById('steps').value, 10),
    seed: parseInt(document.getElementById('seed').value, 10),
    mm_latency_steps: parseInt(document.getElementById('latency').value, 10) || 0
  };
  const res = await fetch('/api/tournament/run', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  render(await res.json());
}

fetch('/api/tournament/latest').then(r => r.json()).then(render);
</script>
</body>
</html>"""
