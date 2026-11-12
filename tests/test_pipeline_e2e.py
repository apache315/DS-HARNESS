"""Pipeline intera attraverso loop, orchestratore, tool, sandbox e verifiche reali.

Il modello è programmato (`PolicyClient`): per ogni agente fa ciò che farebbe un buon agente,
cioè scrive ed esegue gli script di riferimento dei prompt e compone il rapporto dai loro output.
Così si prova tutto il cablaggio, ripresa dopo un crash compresa, senza un modello vero.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.compare_m0 import compare
from harness.models import Message, ModelError, ModelResponse, ToolCall, Usage
from harness.orchestrator import PIPELINE, load_state, run_pipeline
from harness.run import Run
from harness.sandbox import sandbox_available
from harness.schemas import load_spec
from harness.tools import default_registry
from tests.test_reference_scripts import CSV_NAME, python_blocks

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
AGENTS = Path(__file__).parent.parent / "agents"
BRIEF = {
    "schema_version": 1,
    "question": "Chi è un cattivo pagatore?",
    "task_type": "classification",
    "target": "class",
    "positive_class": "bad",
    "success_metric": "roc_auc",
    "threshold": 0.7,
}
ID = {
    "Planner": "planner",
    "Data Engineer": "data_engineer",
    "Modeler": "modeler",
    "Reporter": "reporter",
}


def agent_of(system: str) -> str:
    return next(v for k, v in ID.items() if f"Sei il {k}" in system)


def call(name: str, i: int, **args) -> ModelResponse:
    msg = Message(role="assistant", tool_calls=[ToolCall(id=f"{name}{i}", name=name, args=args)])
    return ModelResponse(
        message=msg,
        usage=Usage(input_tokens=500, output_tokens=50),
        stop_reason="tool_use",
        model="prog",
    )


def done(text="fatto") -> ModelResponse:
    usage = Usage(input_tokens=500, output_tokens=5)
    message = Message(role="assistant", text=text)
    return ModelResponse(message=message, usage=usage, stop_reason="end_turn", model="prog")


def last_json(messages: list[Message], nth: int) -> dict:
    """JSON stampato dall'n-esimo run_python eseguito (ultima riga che inizia con '{')."""
    outs = [r.content for m in messages for r in m.tool_results if "--- stdout ---" in r.content]
    return json.loads([ln for ln in outs[nth].splitlines() if ln.startswith("{")][-1])


class PolicyClient:
    def __init__(self, crash_agent=None):
        self.calls: list[str] = []
        self.crash_agent = crash_agent

    def complete(self, model, system, messages, tools, max_tokens):
        agent = agent_of(system)
        self.calls.append(agent)
        if agent == self.crash_agent:
            raise ModelError("HTTP 400: No model loaded")
        step = sum(1 for m in messages if m.role == "assistant")
        blocks = python_blocks(agent)
        csv = lambda code: code.replace("input/NOME.csv", f"input/{CSV_NAME}")  # noqa: E731
        if agent == "planner":
            return [
                call("write_file", 0, path="artifacts/brief.json", content=json.dumps(BRIEF)),
                done(),
            ][step]
        if agent == "data_engineer":
            if step == 4:
                profile, prep = last_json(messages, 0), last_json(messages, 1)
                transformation = {
                    "description": "Split stratificato",
                    "reason": "test indipendente",
                    "script": "scripts/prepara.py",
                }
                report = {
                    "schema_version": 1,
                    "rows_in": profile["rows_in"],
                    "rows_out": prep["rows_out"],
                    "missing_by_column": profile["missing_by_column"],
                    "duplicates_found": profile["duplicates_found"],
                    "duplicates_removed": 0,
                    "transformations": [transformation],
                    "leakage_checks": profile["leakage_checks"],
                    "split": prep["split"],
                }
                return call(
                    "write_file",
                    4,
                    path="artifacts/quality_report.json",
                    content=json.dumps(report),
                )
            actions = [
                call("write_file", 0, path="scripts/profilo.py", content=csv(blocks[0])),
                call("run_python", 1, path="scripts/profilo.py"),
                call("write_file", 2, path="scripts/prepara.py", content=csv(blocks[1])),
                call("run_python", 3, path="scripts/prepara.py"),
            ]
            return actions[step] if step < 4 else done()
        if agent == "modeler":
            actions = [
                call("write_file", 0, path="scripts/modello.py", content=blocks[0]),
                call("run_python", 1, path="scripts/modello.py", timeout_s=240),
            ]
            return actions[step] if step < 2 else done()
        code = blocks[0].replace('risposta = "..."', 'risposta = "Sì, con riserve."')
        code = code.replace('note = ["..."]', 'note = ["Test piccolo: intervallo largo."]')
        actions = [
            call("write_file", 0, path="scripts/report.py", content=code),
            call("run_python", 1, path="scripts/report.py"),
        ]
        return actions[step] if step < 2 else done()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 500
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, n),
            "amount": rng.lognormal(7, 0.6, n).round(0),
            "signal": x.round(3),
            "housing": rng.choice(["own", "rent", "free"], n),
            "class": np.where(x + rng.normal(scale=0.8, size=n) > 0.6, "bad", "good"),
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "amount"] = np.nan
    path = tmp_path_factory.mktemp("e2e") / CSV_NAME
    df.to_csv(path, index=False)
    return path


def specs():
    registry = default_registry()
    return {s.agent: load_spec(AGENTS / f"{s.agent}.md", registry.names()) for s in PIPELINE}


def test_whole_pipeline_with_real_loop_tools_sandbox_and_checks(dataset, tmp_path):
    run = Run.create(dataset, base=tmp_path / "runs", run_id="e2e")
    client = PolicyClient()
    result = run_pipeline(run, "Prevedi i cattivi pagatori", client, specs(), default_registry())
    assert result.status == "completed", {n: (r.status, r.reason) for n, r in result.stages.items()}
    assert [r.status for r in result.stages.values()] == ["done"] * 4

    state = load_state(run)
    assert all(
        not c["detail"].startswith("assente")
        for st in state["stages"].values()
        for c in st["checks"]
    )
    assert all(c["ok"] for st in state["stages"].values() for c in st["checks"]), [
        c for st in state["stages"].values() for c in st["checks"] if not c["ok"]
    ]
    for name in (
        "brief.json",
        "quality_report.json",
        "clean.parquet",
        "metrics.json",
        "report.html",
        "checks.json",
    ):
        assert (run.artifacts_dir / name).is_file(), name
    report = (run.artifacts_dir / "report.html").read_text()
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert f"{metrics['test']['value']:.3f}" in report and "Sì, con riserve." in report
    assert metrics["test_evaluations"] == 1 and metrics["baseline"]["test"] == pytest.approx(0.5)

    # Gli agenti non scrivono i numeri: metrics.json esiste solo perché l'ha prodotto uno script.
    events = [json.loads(ln) for ln in (run.root / "events.jsonl").read_text().splitlines()]
    scripts = [e["script"] for e in events if e["kind"] == "script_run" and e["exit_code"] == 0]
    assert scripts == [
        "scripts/profilo.py",
        "scripts/prepara.py",
        "scripts/modello.py",
        "scripts/report.py",
    ]
    manifest = json.loads((run.root / "run.json").read_text())
    assert set(manifest["agents"]) == {"planner", "data_engineer", "modeler", "reporter"}
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["agents"]["modeler"]["spec_sha256"])
    # il confronto con M0 è definito per credit-g: qui si verifica solo che giri sui file del run
    assert compare(run.root).lines


def test_crash_in_the_model_stage_then_resume_does_not_redo_finished_stages(dataset, tmp_path):
    run = Run.create(dataset, base=tmp_path / "runs", run_id="crash")
    first = PolicyClient(crash_agent="modeler")
    result = run_pipeline(run, "obiettivo", first, specs(), default_registry())
    assert result.status == "failed" and result.stopped_at == "model"
    assert "agente: error" in result.stages["model"].reason
    assert {"planner", "data_engineer"} <= set(first.calls) and "reporter" not in first.calls
    brief_before = (run.artifacts_dir / "brief.json").read_bytes()
    parquet_before = (run.artifacts_dir / "clean.parquet").read_bytes()

    second = PolicyClient()
    resumed = run_pipeline(run, "obiettivo", second, specs(), default_registry())
    assert resumed.status == "completed"
    assert set(second.calls) == {"modeler", "reporter"}  # Planner e Data Engineer non ripartono
    assert (run.artifacts_dir / "brief.json").read_bytes() == brief_before
    assert (run.artifacts_dir / "clean.parquet").read_bytes() == parquet_before
    assert load_state(run)["status"] == "completed"
