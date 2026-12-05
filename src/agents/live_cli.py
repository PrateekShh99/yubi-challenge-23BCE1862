"""Universal stdin/stdout JSONL sidecar adapter for external competition runners."""

from __future__ import annotations

import json
import sys
from typing import Iterable, Iterator, Optional

from src.agents.adapter import LiveExchangeAdapter
from src.engine.types import RiskLimits


def process_jsonl_stream(
    lines: Iterable[str],
    adapter: Optional[LiveExchangeAdapter] = None,
) -> Iterator[str]:
    """Process streaming JSONL tick/reset payloads and yield JSONL quote responses."""
    live = adapter or LiveExchangeAdapter(agent_id="AdversarialMM", limits=RiskLimits())
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("Payload must be a JSON object")
            if payload.get("cmd") == "reset":
                out = live.reset(initial_cash=payload.get("initial_cash"))
            else:
                out = live.on_market_payload(payload)
        except Exception as exc:
            out = {
                "agent_id": live.agent.agent_id,
                "bid_ticks": None,
                "bid_price": None,
                "bid_qty": 0,
                "ask_ticks": None,
                "ask_price": None,
                "ask_qty": 0,
                "kill_switched": live.account.kill_switched,
                "reason": f"error:{type(exc).__name__}",
            }
        yield json.dumps(out)


def main() -> int:
    for out_line in process_jsonl_stream(sys.stdin):
        sys.stdout.write(out_line + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
