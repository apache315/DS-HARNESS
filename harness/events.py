"""Log JSONL degli eventi (una riga per evento) e calcolo di costi e metriche per agente.

Interfaccia: `EventLog.log(kind, **data)`, `cost_usd(...)`, `summarize(path)`.
Eventi principali: agent_start, model_call, tool_call, agent_end, error; script_start e
script_run attorno a ogni script; l'orchestratore aggiunge quelli delle fasi (stage_start,
stage_end, sent_back, pipeline_end). Li legge `run_state.RunReader` per la vista dal vivo.
"""

import json
import time
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from harness.models import Usage


class ModelPrice(BaseModel):
    input_per_mtok: float
    output_per_mtok: float


def load_prices(path: Path) -> dict[str, ModelPrice]:
    # File assente = nessun prezzo noto: i costi restano None invece di essere inventati.
    if not path.exists():
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)
    return {name: ModelPrice(**p) for name, p in data.get("models", {}).items()}


def cost_usd(model: str, usage: Usage, prices: dict[str, ModelPrice]) -> float | None:
    price = prices.get(model)
    if price is None:
        return None
    return (
        usage.input_tokens * price.input_per_mtok + usage.output_tokens * price.output_per_mtok
    ) / 1_000_000


class EventLog:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self._clock = clock

    def log(self, kind: str, **data: Any) -> None:
        ts = datetime.fromtimestamp(self._clock(), UTC).isoformat(timespec="milliseconds")
        line = json.dumps({**data, "ts": ts, "kind": kind}, default=str, ensure_ascii=False)
        # Apertura in append a ogni evento: un crash non perde mai righe già scritte.
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_events(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class AgentStats(BaseModel):
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    duration_s: float = 0.0


def summarize(path: Path) -> dict[str, AgentStats]:
    stats: dict[str, AgentStats] = {}
    for ev in read_events(path):
        agent = ev.get("agent")
        if agent is None:
            continue
        s = stats.setdefault(agent, AgentStats())
        if ev["kind"] == "model_call":
            s.steps += 1
            s.input_tokens += ev["input_tokens"]
            s.output_tokens += ev["output_tokens"]
            if ev.get("cost_usd") is not None:
                s.cost_usd = (s.cost_usd or 0.0) + ev["cost_usd"]
        elif ev["kind"] == "agent_end":
            s.duration_s += ev["duration_s"]
    return stats
