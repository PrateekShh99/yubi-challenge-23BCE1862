"""End-to-end tournament, adversarial resilience, determinism, latency, and API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app
from src.engine.types import MarketRegime, SimulationConfig
from src.tournament.runner import final_round_factories, run_tournament, self_play_factories


def test_tournament_deterministic_replay_parity() -> None:
    cfg = SimulationConfig(n_steps=400, seed=777, regime=MarketRegime.MIXED_ADVERSARIAL)
    r1 = run_tournament(cfg)
    r2 = run_tournament(cfg)

    assert r1.invariants.all_passed is True
    assert r2.invariants.all_passed is True
    assert [m.net_pnl for m in r1.leaderboard] == [m.net_pnl for m in r2.leaderboard]
    assert r1.equity_curves == r2.equity_curves
    assert r1.mid_prices == r2.mid_prices


def test_all_regimes_preserve_invariants_and_latency_sla() -> None:
    for regime in MarketRegime:
        res = run_tournament(SimulationConfig(n_steps=500, seed=123, regime=regime))
        assert res.invariants.all_passed is True, f"Invariants failed in regime {regime}: {res.invariants}"
        assert res.invariants.max_inventory_breaches == 0
        assert res.invariants.crossed_book_events == 0
        assert res.invariants.self_trade_events == 0
        assert res.invariants.max_inventory_conservation_error == 0
        assert res.invariants.max_cash_conservation_error < 1e-5

        adv = next(m for m in res.leaderboard if m.agent_id == "AdversarialMM")
        assert adv.latency_p99_us < 1000.0, f"p99 latency exceeded 1ms: {adv.latency_p99_us}us"


def test_adversarial_mm_outperforms_baselines_under_toxic_regimes() -> None:
    # Evaluate across out-of-sample seeds on toxic sniper + flash crash regimes
    for regime in (MarketRegime.TOXIC_SNIPER, MarketRegime.FLASH_CRASH):
        adv_pnls = []
        naive_pnls = []
        vanilla_pnls = []
        for seed in (11, 29, 42):
            res = run_tournament(SimulationConfig(n_steps=1000, seed=seed, regime=regime))
            by_id = {m.agent_id: m for m in res.leaderboard}
            adv_pnls.append(by_id["AdversarialMM"].net_pnl)
            naive_pnls.append(by_id["NaiveSymmetricMM"].net_pnl)
            vanilla_pnls.append(by_id["VanillaASMM"].net_pnl)

        assert sum(adv_pnls) > sum(naive_pnls), f"AdversarialMM should beat Naive in {regime}"
        assert sum(adv_pnls) > sum(vanilla_pnls), f"AdversarialMM should beat VanillaAS in {regime}"


def test_fastapi_dashboard_and_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_run = client.post(
        "/api/tournament/run",
        json={"regime": "toxic_sniper", "seed": 42, "n_steps": 300},
    )
    assert r_run.status_code == 200
    data = r_run.json()
    assert data["invariants"]["all_passed"] is True
    assert len(data["leaderboard"]) == 4

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Yubi Adversarial Market-Making Challenge" in r_ui.text

    r_final = client.post(
        "/api/tournament/run",
        json={"arena": "final_round", "regime": "mixed_adversarial", "seed": 42, "n_steps": 300},
    )
    assert r_final.status_code == 200
    assert len(r_final.json()["leaderboard"]) == 6

    r_adapter = client.post(
        "/api/adapter/quote",
        json={"best_bid": 99.98, "best_ask": 100.02, "inventory": 0, "cash": 100000.0, "tick_size": 0.01},
    )
    assert r_adapter.status_code == 200
    assert r_adapter.json()["bid_price"] < r_adapter.json()["ask_price"]


def test_final_round_six_agents_and_fee_tick_generalization() -> None:
    # Verify 6-agent final round and self-play across varied ticks and positive maker fees
    for tick_size, maker_bps in ((0.05, 0.0), (0.25, 0.8), (0.01, -0.2)):
        res = run_tournament(
            SimulationConfig(
                n_steps=600,
                seed=99,
                tick_size=tick_size,
                maker_fee_bps=maker_bps,
                noise_arrival_rate=4.8,
                regime=MarketRegime.MIXED_ADVERSARIAL,
            ),
            factories=self_play_factories(),
        )
        assert res.invariants.all_passed is True
        assert len(res.leaderboard) == 6
        adv = next(m for m in res.leaderboard if m.agent_id == "AdversarialMM")
        assert adv.latency_p99_us < 1000.0
