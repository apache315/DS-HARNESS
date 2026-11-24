"""Stato di un run letto da `events.jsonl`, per la vista dal vivo (CLI dal vivo, C.1).

Separato dalla grafica e testabile: `RunReader(root).update() -> RunState`. Legge solo le righe
nuove del log a ogni giro; una riga a metà (scritta mentre si legge) aspetta il giro dopo. Non
scrive niente nel run: apre i file in sola lettura e non usa `Run`, che può creare cartelle.
Da `state.json` prende le verifiche e l'esito, da `metrics.json` il risultato; i nomi e le
dimensioni dei file vengono da `artifacts/` e `scripts/`. Piano: docs/PIANO_CLI.md, sezione 3.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

STAGES = ("plan", "prepare", "model", "evaluate", "report")
RECENT_TOOLS = 5
FILE_DIRS = ("artifacts", "scripts")


@dataclass
class StageView:
    name: str
    status: str = "waiting"  # waiting | running | done | failed | skipped
    agent: str | None = None
    started: datetime | None = None
    ended: datetime | None = None
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    attempts: int = 0
    checks_ok: int = 0
    checks_total: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class ToolView:
    tool: str
    target: str  # percorso o inizio della query
    ok: bool
    duration_s: float
    preview: str
    seq: int = 0  # numero d'ordine dell'evento: la pagina anima ogni tool una volta sola


@dataclass
class ScriptView:
    script: str
    started: datetime
    timeout_s: int | None = None
    exit_code: int | None = None
    duration_s: float | None = None
    peak_memory_mb: float | None = None
    finished: bool = False


@dataclass
class RunState:
    root: Path
    data: str | None = None
    goal: str | None = None
    started: datetime | None = None
    last_event: datetime | None = None
    stages: dict[str, StageView] = field(default_factory=dict)
    stage: str | None = None  # la fase in corso
    agent: str | None = None
    step: int = 0
    max_steps: int | None = None
    tools: list[ToolView] = field(default_factory=list)  # le ultime, dalla più vecchia
    script: ScriptView | None = None
    status: str = "running"  # running | approved | not_converged | failed | rejected | awaiting
    stopped_at: str | None = None
    files: list[tuple[str, int]] = field(default_factory=list)  # (percorso, byte)
    result: dict[str, Any] | None = None  # da metrics.json: modello, metrica, IC
    events: int = 0

    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.stages.values())

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.stages.values())

    @property
    def cost_usd(self) -> float | None:
        costs = [s.cost_usd for s in self.stages.values() if s.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def finished(self) -> bool:
        return self.status != "running"


def _ts(event: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(event["ts"])
    except (KeyError, TypeError, ValueError):
        return None


def _target(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    for key in ("path", "sql"):
        if key in args:
            return " ".join(str(args[key]).split())[:80]
    return ""


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class RunReader:
    """Legge un run in corso o finito, un giro alla volta."""

    def __init__(self, root: Path) -> None:
        self.state = RunState(root=root)
        self.last_events: list[dict[str, Any]] = []  # gli eventi letti nell'ultima update()
        self._offset = 0
        self._partial = b""

    def update(self) -> RunState:
        log = self.state.root / "events.jsonl"
        try:
            with log.open("rb") as f:
                f.seek(self._offset)
                chunk = f.read()
        except OSError:
            chunk = b""
        self._offset += len(chunk)
        lines = (self._partial + chunk).split(b"\n")
        self._partial = lines.pop()  # vuoto se il blocco finiva con un a capo
        self.last_events = []
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue  # riga rovinata: la si salta, il run non dipende dalla vista
            if isinstance(event, dict):
                self._apply(event)
                self.last_events.append(event)
        self._refresh_files()
        self._refresh_state()
        return self.state

    def _stage(self, name: str) -> StageView:
        return self.state.stages.setdefault(name, StageView(name=name))

    def _apply(self, e: dict[str, Any]) -> None:
        s, kind, ts = self.state, e.get("kind"), _ts(e)
        s.events += 1
        s.last_event = ts or s.last_event
        if s.started is None:
            s.started = ts
        if kind == "run_start":
            s.data = e.get("input_file") or e.get("data")
        elif kind == "pipeline_start":
            s.goal, s.status = e.get("goal"), "running"
        elif kind == "stage_start":
            st = self._stage(e["stage"])
            st.status, st.agent, st.started, st.ended = "running", e.get("agent"), ts, None
            st.attempts += 1
            s.stage, s.agent, s.step, s.script, s.tools = st.name, st.agent, 0, None, []
        elif kind == "stage_skipped":
            self._stage(e["stage"]).status = "skipped"
        elif kind == "agent_start":
            s.agent, s.step, s.max_steps = e.get("agent"), 0, e.get("max_steps")
        elif kind == "model_call" and s.stage:
            st = self._stage(s.stage)
            st.steps += 1
            st.input_tokens += int(e.get("input_tokens") or 0)
            st.output_tokens += int(e.get("output_tokens") or 0)
            if e.get("cost_usd") is not None:
                st.cost_usd = (st.cost_usd or 0.0) + float(e["cost_usd"])
            s.step = int(e.get("step") or s.step)
        elif kind == "tool_call":
            tool = ToolView(tool=str(e.get("tool")), target=_target(e.get("args")),
                            ok=bool(e.get("ok")), duration_s=float(e.get("duration_s") or 0),
                            preview=str(e.get("result_preview") or ""), seq=s.events)  # fmt: skip
            s.tools.append(tool)
            del s.tools[:-RECENT_TOOLS]
        elif kind == "script_start":
            s.script = ScriptView(script=str(e.get("script")), started=ts or datetime.now(),
                                  timeout_s=e.get("timeout_s"))  # fmt: skip
        elif kind == "script_run":
            if s.script is None or s.script.script != e.get("script"):  # log di prima di C.1
                s.script = ScriptView(script=str(e.get("script")), started=ts or datetime.now())
            s.script.exit_code, s.script.finished = e.get("exit_code"), True
            s.script.duration_s, s.script.peak_memory_mb = e.get("duration_s"), e.get(
                "peak_memory_mb")  # fmt: skip
            s.script.timeout_s = s.script.timeout_s or e.get("timeout_s")
        elif kind == "importance" and s.script is not None and not s.script.finished:
            # lo script dell'harness (AF.3) finisce con il suo evento, non con `script_run`
            s.script.exit_code, s.script.finished = e.get("exit_code"), True
            s.script.duration_s, s.script.peak_memory_mb = e.get("seconds"), e.get("peak_memory_mb")
        elif kind == "stage_end":
            st = self._stage(e["stage"])
            st.status = "done" if e.get("status") == "done" else "failed"
            st.ended = ts
        elif kind == "awaiting_confirmation":
            s.status = "awaiting"
        elif kind == "pipeline_end":
            s.status, s.stopped_at = str(e.get("status")), e.get("stopped_at")
            s.stage = s.agent = None

    def _refresh_files(self) -> None:
        files = []
        for folder in FILE_DIRS:
            base = self.state.root / folder
            try:
                entries = sorted(base.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for p in entries:
                if p.name.startswith(".") or not p.is_file() or p.is_symlink():
                    continue
                files.append((f"{folder}/{p.name}", p.stat().st_size))
        self.state.files = files

    def _refresh_state(self) -> None:
        """Verifiche ed esito da `state.json`, risultato da `metrics.json`: file piccoli."""
        state = _read_json(self.state.root / "state.json")
        if state:
            names = state.get("stage_names") or [n for n in STAGES if n in state.get("stages", {})]
            for name in names:
                st = self._stage(name)
                record = state.get("stages", {}).get(name) or {}
                checks = record.get("checks") or []
                st.checks_ok = sum(1 for c in checks if c.get("ok"))
                st.checks_total = len(checks)
            # L'ordine delle fasi è quello del run, non quello di arrivo degli eventi.
            self.state.stages = {n: self.state.stages[n] for n in names} | {
                n: v for n, v in self.state.stages.items() if n not in names
            }
            if state.get("status") in ("approved", "not_converged", "failed", "rejected"):
                self.state.status = state["status"]
        metrics = _read_json(self.state.root / "artifacts" / "metrics.json")
        test = (metrics or {}).get("test")
        if isinstance(test, dict):
            self.state.result = {
                "model": metrics.get("best_model"), "metric": metrics.get("metric"),
                "value": test.get("value"), "ci": (test.get("ci_low"), test.get("ci_high")),
            }  # fmt: skip
