"""Il run nello storico dell'app: una riga per fase, tool e script, la riga viva, la scheda finale.

Logica pura: da un evento di `events.jsonl` (e dallo stato letto da `RunReader`) alle righe da
mostrare, come (testo, stile). L'app le scrive soltanto. Il testo passa da `printable`.
Piano: docs/PIANO_APP.md, sezione 5 "Come gira il run".
"""

from datetime import datetime
from pathlib import Path
from typing import Any

from harness.checks import load_artifact
from harness.office import NAMES
from harness.report import threshold_verdict
from harness.run import Run
from harness.run_state import RunState
from harness.schemas import Brief, Metrics
from harness.text import LABEL, OUTCOME, clock, it_number, printable

METRIC = {"roc_auc": "ROC-AUC", "f1_macro": "F1 macro", "r2": "R²"}
TARGET_MAX = 70

Line = tuple[str, str]


def _it(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _seconds(start: datetime | None, end: datetime | None) -> int:
    return max(int((end - start).total_seconds()), 0) if start and end else 0


def _target(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    for key in ("path", "sql", "script"):
        if key in args:
            text = " ".join(str(args[key]).split())
            return text if len(text) <= TARGET_MAX else text[: TARGET_MAX - 1] + "…"
    return ""


def lines(event: dict[str, Any], state: RunState) -> list[Line]:
    """Le righe dello storico per un evento; nessuna per gli eventi che non dicono niente a chi
    guarda (chiamate al modello, inizio degli script: li racconta la riga viva)."""
    kind = event.get("kind")
    if kind == "stage_start":
        st = state.stages.get(str(event.get("stage")))
        label = LABEL.get(str(event.get("stage")), str(event.get("stage")).upper())
        who = NAMES.get(str(event.get("agent")), str(event.get("agent") or ""))
        again = st is not None and st.attempts > 1
        mark = f"↺ {label} · di nuovo" if again else f"▶ {label}"
        return [(printable(f"{mark} · {who}"), "bold yellow" if again else "bold")]
    if kind == "stage_end":
        name = str(event.get("stage"))
        st = state.stages.get(name)
        ok = event.get("status") == "done"
        info = f" · {st.steps} step · {_seconds(st.started, st.ended)} s" if st else ""
        mark = "✓" if ok else "✗"
        return [(printable(f"{mark} {LABEL.get(name, name.upper())}{info}"),
                 "green" if ok else "bold red")]  # fmt: skip
    if kind == "tool_call":
        ok = bool(event.get("ok"))
        took = _it(float(event.get("duration_s") or 0), 1)
        text = (
            f"  ⏺ {event.get('tool')}({_target(event.get('args'))})  ⎿ {'ok' if ok else 'errore'}"
        )
        return [(printable(f"{text} · {took} s"), "" if ok else "red")]
    if kind == "importance":  # lo script fisso dell'harness (AF.3)
        event = {**event, "script": "scripts/importanza.py", "duration_s": event.get("seconds")}
        kind = "script_run"
    if kind == "script_run":
        ok = event.get("exit_code") == 0
        took = _it(float(event.get("duration_s") or 0), 1)
        memory = event.get("peak_memory_mb")
        extra = f" · {memory:.0f} MB" if isinstance(memory, int | float) else ""
        result = "ok" if ok else f"errore (uscita {event.get('exit_code')})"
        text = f"  ⏺ sandbox · {event.get('script')}  ⎿ {result} · {took} s{extra}"
        return [(printable(text), "dim" if ok else "red")]
    return []


def live_line(state: RunState, now: datetime) -> str:
    """Cosa succede adesso: chi pensa e da quanto, oppure quale script gira."""
    tokens = f"{it_number(state.input_tokens + state.output_tokens)} token"
    script = state.script
    if script and not script.finished:
        cap = f" di max {script.timeout_s}" if script.timeout_s else ""
        took = _seconds(script.started, now)
        return printable(f"▶ sandbox · {script.script} {took} s{cap} · {tokens}")
    who = NAMES.get(state.agent or "", state.agent or "il run")
    cap = f" di {state.max_steps}" if state.max_steps else ""
    since = _seconds(state.last_event, now)
    return printable(f"✻ {who} pensa… {since} s · step {max(state.step, 1)}{cap} · {tokens}")


def result_card(root: Path, state: RunState, interrupted: bool = False) -> list[Line]:
    """La scheda finale: esito, domanda, metrica e intervallo, baseline e soglia, modello."""
    label, color = OUTCOME.get(state.status, (state.status, ""))
    if interrupted:  # il processo è uscito senza un esito: niente "in corso"
        label, color = "interrotto", "red"
    end = state.last_event
    took = clock(_seconds(state.started, end))
    tokens = it_number(state.input_tokens + state.output_tokens)
    mark = "✓" if state.status == "approved" else "✗"
    out: list[Line] = [(f"{mark} {label.capitalize()} · {took} · {tokens} token", f"bold {color}")]
    run = Run(root)
    try:
        brief = load_artifact(run, "brief.json", Brief)
        metrics = load_artifact(run, "metrics.json", Metrics)
    except (OSError, ValueError):
        brief = metrics = None
    if brief:
        out.append((printable(brief.question), "bold"))
    if metrics:
        t = metrics.test
        name = METRIC.get(metrics.metric, metrics.metric)
        ci = f"  [{_it(t.ci_low)} – {_it(t.ci_high)}]" if t.ci_low is not None else ""
        out.append((f"{name} sul test   {_it(t.value)}{ci}", "bold"))
        line = f"baseline         {_it(metrics.baseline.test)}"
        if brief and brief.threshold is not None:
            line += f" · {threshold_verdict(t, brief.threshold)}"
        out.append((printable(line), ""))
        out.append((printable(f"modello          {metrics.best_model}"), ""))
    elif state.stopped_at:
        where = LABEL.get(state.stopped_at, state.stopped_at.upper())
        out.append((f"Fermato in {where}: i file dell'analisi dicono perché", "red"))
    phases = " · ".join(
        f"{LABEL.get(s.name, s.name.upper())} {_seconds(s.started, s.ended)} s"
        for s in state.stages.values() if s.status in ("done", "failed")
    )  # fmt: skip
    if phases:
        out.append((phases, "dim"))
    return out
