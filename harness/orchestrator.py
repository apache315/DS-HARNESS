"""Macchina a stati deterministica della pipeline: PLAN -> PREPARE -> MODEL -> REPORT.

L'orchestratore è codice, non un modello: decide solo in base agli esiti degli agenti e alle
verifiche di `checks.py`. Dopo ogni fase scrive `state.json` (nella radice del run, dove gli agenti
non possono scrivere); `resume` salta le fasi già complete e le cui uscite sono ancora valide.
Il ciclo di ritorno verso un Evaluator arriva in M4: qui una fase fallita ferma la pipeline.

Interfaccia: `run_pipeline(run, goal, client, specs, registry) -> PipelineResult`.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness.checks import CheckResult, blockers, run_checks, write_checks
from harness.events import ModelPrice
from harness.loop import AgentResult, run_agent
from harness.models import ModelClient
from harness.run import Run
from harness.schemas import AgentSpec
from harness.tools import ToolRegistry

SEED = 42
TEST_FRACTION = 0.3
STATE_FILE = "state.json"


@dataclass(frozen=True)
class Stage:
    name: str
    agent: str
    outputs: list[str]
    task: Callable[[str], str]  # goal -> testo del task


def _intro(goal: str) -> str:
    return f"Obiettivo dell'utente: {goal}\n\n"


def _plan_task(goal: str) -> str:
    return _intro(goal) + "Scrivi il brief (artifacts/brief.json)."


def _prepare_task(goal: str) -> str:
    return (
        _intro(goal) + "Il brief è in artifacts/brief.json (target e classe positiva). "
        "Produci artifacts/quality_report.json e artifacts/clean.parquet con uno script. "
        f"Lo split train/test va fissato qui: seed {SEED}, test {TEST_FRACTION:.0%}, "
        "stratificato sul target, colonna `split` con valori `train` e `test`, "
        "e descritto nel campo `split` del rapporto."
    )


def _model_task(goal: str) -> str:
    return (
        _intro(goal)
        + "Leggi artifacts/brief.json, artifacts/quality_report.json e artifacts/clean.parquet. "
        "Con uno script addestra una baseline e almeno due modelli (CV sul solo train, "
        f"seed {SEED}), scegli il migliore, valutalo UNA volta sul test e scrivi "
        "artifacts/metrics.json dallo script."
    )


def _report_task(goal: str) -> str:
    return (
        _intro(goal)
        + "Leggi artifacts/brief.json, artifacts/quality_report.json, artifacts/metrics.json "
        "e artifacts/checks.json. Scrivi artifacts/report.html: risposta alla domanda, metriche "
        "con baseline e intervallo, e i limiti (incluse le verifiche non superate)."
    )


PIPELINE = [
    Stage("plan", "planner", ["brief.json"], _plan_task),
    Stage("prepare", "data_engineer", ["quality_report.json", "clean.parquet"], _prepare_task),
    Stage("model", "modeler", ["metrics.json"], _model_task),
    Stage("report", "reporter", ["report.html"], _report_task),
]


@dataclass
class StageRecord:
    status: str  # done | failed
    agent_status: str
    reason: str | None
    duration_s: float
    steps: int
    input_tokens: int
    output_tokens: int
    checks: list[dict[str, Any]]


@dataclass
class PipelineResult:
    status: str  # completed | failed
    stopped_at: str | None
    stages: dict[str, StageRecord]


def load_state(run: Run) -> dict[str, Any] | None:
    path = run.root / STATE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save_state(run: Run, state: dict[str, Any]) -> None:
    path = run.root / STATE_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)  # atomico: un crash non lascia uno stato a metà


def _checks_from_state(state: dict[str, Any]) -> dict[str, list[CheckResult]]:
    return {
        name: [CheckResult(**c) for c in rec["checks"]] for name, rec in state["stages"].items()
    }


def _still_valid(run: Run, stage: Stage) -> bool:
    """Una fase completata si salta solo se le uscite esistono ancora e superano le verifiche."""
    return not run.validate(stage.outputs) and not blockers(run_checks(run, stage.name))


def run_pipeline(
    run: Run,
    goal: str,
    client: ModelClient,
    specs: dict[str, AgentSpec],
    registry: ToolRegistry,
    prices: dict[str, ModelPrice] | None = None,
    stages: list[Stage] | None = None,
    agent_runner: Callable[..., AgentResult] = run_agent,
) -> PipelineResult:
    stages = stages if stages is not None else PIPELINE
    state = load_state(run) or {
        "schema_version": 1,
        "goal": goal,
        "status": "running",
        "stages": {},
    }
    state["status"], state["stopped_at"] = "running", None
    run.log("pipeline_start", goal=goal, resumed=bool(state["stages"]))

    stopped_at = None
    # Dalla prima fase che gira in poi si rifà tutto: le uscite a valle dipendono da quelle a monte.
    rerun_rest = False
    for stage in stages:
        record = state["stages"].get(stage.name)
        if not rerun_rest and record and record["status"] == "done" and _still_valid(run, stage):
            run.log("stage_skipped", stage=stage.name)
            continue
        rerun_rest = True

        run.log("stage_start", stage=stage.name, agent=stage.agent)
        started = time.monotonic()
        result = agent_runner(
            specs[stage.agent],
            stage.task(goal),
            run,
            client,
            registry,
            prices,
            outputs=stage.outputs,
        )
        checks = run_checks(run, stage.name) if result.status == "completed" else []
        failing = blockers(checks)
        if result.status != "completed":
            status, reason = "failed", f"agente: {result.status}"
        elif failing:
            status, reason = (
                "failed",
                "verifiche non superate: " + "; ".join(c.name for c in failing),
            )
        else:
            status, reason = "done", None
        state["stages"][stage.name] = asdict(
            StageRecord(
                status=status,
                agent_status=result.status,
                reason=reason,
                duration_s=round(time.monotonic() - started, 1),
                steps=result.steps,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                checks=[asdict(c) for c in checks],
            )
        )
        _save_state(run, state)
        write_checks(run, _checks_from_state(state))
        run.log("stage_end", stage=stage.name, status=status, reason=reason)
        if status == "failed":
            stopped_at = stage.name
            break

    state["status"] = "failed" if stopped_at else "completed"
    state["stopped_at"] = stopped_at
    _save_state(run, state)
    run.log("pipeline_end", status=state["status"], stopped_at=stopped_at)
    return PipelineResult(
        status=state["status"],
        stopped_at=stopped_at,
        stages={n: StageRecord(**r) for n, r in state["stages"].items()},
    )


def resume_goal(run_dir: Path) -> str:
    state = load_state(Run.open(run_dir))
    if state is None:
        raise FileNotFoundError(f"{run_dir} non ha {STATE_FILE}: niente da riprendere")
    return state["goal"]
