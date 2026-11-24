"""L'ufficio (C.4): cosa fa ogni omino, dallo stato del run. Qui si decide, la pagina anima.

`scene(state, now) -> dict` traduce un `RunState` (letto da `run_state.RunReader`) in posti,
azioni e fumetti, in JSON per la pagina. Un omino lavora solo se il suo agente è la fase in corso:
niente animazioni "occupate per finta". Il testo che viene da agenti e dati passa da `printable`,
e la pagina lo inserisce solo come testo. Piano: docs/PIANO_UFFICIO.md, sezione 4.
"""

from datetime import datetime
from typing import Any

from harness.run_state import RunState
from harness.text import LABEL, OUTCOME, printable

AGENTS = [("planner", "plan"), ("data_engineer", "prepare"), ("modeler", "model"),
          ("evaluator", "evaluate"), ("reporter", "report")]  # fmt: skip
NAMES = {"planner": "Planner", "data_engineer": "Data Engineer", "modeler": "Modeler",
         "evaluator": "Evaluator", "reporter": "Reporter"}  # fmt: skip
WORKING = ("think", "script")  # le azioni di chi sta lavorando adesso
TEXT_MAX = 80


def _text(value: Any) -> str:
    return printable(str(value))[:TEXT_MAX]


def _seconds(start: datetime | None, end: datetime) -> int:
    return max(int((end - start).total_seconds()), 0) if start else 0


def _agent(state: RunState, agent: str, stage: str, now: datetime) -> dict[str, Any]:
    view = {"id": agent, "name": NAMES[agent], "place": "coffee", "action": "idle", "bubble": "",
            "step": 0, "max_steps": None}  # fmt: skip
    st = state.stages.get(stage)
    if st is None:
        if stage == "evaluate" and state.stages:  # il run è partito senza l'Evaluator
            view["place"] = "off"
        return view
    if st.status == "waiting":
        return view
    view["place"] = "desk"
    if state.finished:
        cheer = state.status == "approved" and st.status in ("done", "skipped")
        view["action"] = "cheer" if cheer else ("failed" if st.status == "failed" else "done")
        return view
    if st.status != "running":
        view["action"] = "failed" if st.status == "failed" else "done"
        return view
    if agent != state.agent:  # una fase segnata in corso ma senza il suo agente: aspetta
        view["action"] = "wait"
        return view
    view["step"], view["max_steps"] = max(state.step, 1), state.max_steps
    script = state.script
    if script and not script.finished:
        cap = f"/{script.timeout_s}" if script.timeout_s else ""
        view.update(
            place="sandbox",
            action="script",
            bubble=_text(f"{script.script} {_seconds(script.started, now)}{cap} s"),
        )
    else:
        view.update(action="think", bubble=f"… {_seconds(state.last_event, now)} s")
    return view


def _sandbox(state: RunState, now: datetime) -> dict[str, Any]:
    script = state.script
    if script is None:
        return {"script": None, "seconds": 0, "max": None, "light": None}
    if not script.finished:
        return {
            "script": _text(script.script),
            "seconds": _seconds(script.started, now),
            "max": script.timeout_s,
            "light": "running",
        }
    return {
        "script": _text(script.script),
        "seconds": int(script.duration_s or 0),
        "max": script.timeout_s,
        "light": "ok" if script.exit_code == 0 else "failed",
    }


def _manager(state: RunState) -> dict[str, Any]:
    """Il responsabile (l'orchestratore): il timbro dell'ultima fase verificata, i rimandi."""
    checked = [s for s in state.stages.values() if s.status in ("done", "failed")
               and s.checks_total]  # fmt: skip
    last = checked[-1] if checked else None
    current = state.stages.get(state.stage or "")
    return {
        "stamp": ("ok" if last.checks_ok == last.checks_total else "ko") if last else None,
        "checks": f"{last.checks_ok} su {last.checks_total}" if last else "",
        "total": last.checks_total if last else 0,
        "stage": LABEL.get(last.name, last.name.upper()) if last else "",
        "sent_back_to": state.agent if current and current.attempts > 1 else None,
    }


def scene(state: RunState, now: datetime) -> dict[str, Any]:
    """La scena per la pagina: ufficio, lavagna, sandbox, responsabile, schedario."""
    end = (state.last_event or now) if state.finished else now
    phases = []
    for st in state.stages.values():
        stop = st.ended if st.status != "running" else end
        phases.append(
            {
                "name": st.name,
                "label": LABEL.get(st.name, st.name.upper()),
                "status": st.status,
                "seconds": _seconds(st.started, stop or end),
            }
        )
    last = state.tools[-1] if state.tools else None
    return {
        "seq": state.events,
        "title": _text(state.data or state.root.name),
        "seconds": _seconds(state.started, end),
        "tokens": state.input_tokens + state.output_tokens,
        "cost_usd": state.cost_usd,
        "status": state.status,
        "outcome": OUTCOME.get(state.status, (state.status, ""))[0],
        "agents": [_agent(state, agent, stage, now) for agent, stage in AGENTS],
        "board": {
            "stage": state.stage,
            "phases": phases,
            "result": state.result,
            "stopped_at": state.stopped_at,
        },  # fmt: skip
        "sandbox": _sandbox(state, now),
        "manager": _manager(state),
        "last_tool": {
            "tool": _text(last.tool),
            "target": _text(last.target),
            "ok": last.ok,
            "seq": last.seq,
            "agent": state.agent,
        }
        if last
        else None,  # fmt: skip
        "tools": [
            {
                "tool": _text(t.tool),
                "target": _text(t.target),
                "ok": t.ok,
                "seconds": round(t.duration_s, 1),
            }
            for t in state.tools
        ],  # fmt: skip
        "files": [{"path": _text(rel), "size": size} for rel, size in state.files],
        "report": (state.root / "artifacts" / "report.html").is_file(),
    }
