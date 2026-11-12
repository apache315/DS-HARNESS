import json
from pathlib import Path

import pytest

from harness.loop import AgentResult
from harness.models import Usage
from harness.orchestrator import PIPELINE, load_state, resume_goal, run_pipeline
from harness.run import Run
from harness.tools import default_registry
from tests.replay import ReplayClient, reply, tool_call
from tests.test_checks import BRIEF, frame, metrics, put, put_parquet, quality
from tests.test_loop import make_spec

FIXTURES = Path(__file__).parent / "fixtures"
AGENTS = ["planner", "data_engineer", "modeler", "reporter"]
SPECS = {name: make_spec(name=name) for name in AGENTS}


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def write_plan(run):
    put(run, "brief.json", BRIEF)


def write_prepare(run, leak=False):
    (run.scripts_dir / "p.py").write_text("print(1)")
    run.log("script_run", script="scripts/p.py", exit_code=0, timed_out=False)
    put(run, "quality_report.json", quality())
    df = frame()
    if leak:
        import pandas as pd

        df = pd.concat(
            [df, df[df["split"] == "train"].iloc[:3].assign(split="test")], ignore_index=True
        )
    put_parquet(run, df)


def write_model(run):
    put(run, "metrics.json", metrics())


def write_report(run):
    html = "<html><body><p>La baseline fa 0.500; logistic ottiene 0.812 sul test.</p></body></html>"
    (run.artifacts_dir / "report.html").write_text(html)


WRITERS = {
    "planner": write_plan,
    "data_engineer": write_prepare,
    "modeler": write_model,
    "reporter": write_report,
}


class Stub:
    """Sostituisce run_agent: scrive le uscite della fase senza chiamare un modello."""

    def __init__(self, fail_at=None, leak=False):
        self.calls, self.tasks, self.outputs = [], {}, {}
        self.fail_at, self.leak = fail_at, leak

    def __call__(self, spec, task, run, client, registry, prices=None, outputs=None):
        self.calls.append(spec.name)
        self.tasks[spec.name], self.outputs[spec.name] = task, outputs
        status = "error" if spec.name == self.fail_at else "completed"
        if status == "completed":
            if spec.name == "data_engineer":
                write_prepare(run, leak=self.leak)
            else:
                WRITERS[spec.name](run)
        return AgentResult(
            status=status, steps=2, usage=Usage(input_tokens=100, output_tokens=10),
            cost_usd=None, duration_s=0.1, final_text="", errors=[],
        )  # fmt: skip


def go(run, stub, goal="Prevedi i cattivi pagatori", **kw):
    return run_pipeline(
        run, goal, ReplayClient([]), SPECS, default_registry(), agent_runner=stub, **kw
    )


def kinds(run):
    return [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]


def test_full_pipeline_runs_stages_in_order_and_records_state(run):
    stub = Stub()
    result = go(run, stub)
    assert result.status == "completed" and result.stopped_at is None
    assert stub.calls == AGENTS
    state = load_state(run)
    assert state["status"] == "completed" and state["goal"] == "Prevedi i cattivi pagatori"
    assert [s["status"] for s in state["stages"].values()] == ["done"] * 4
    assert state["stages"]["prepare"]["checks"] and state["stages"]["prepare"]["steps"] == 2
    copy = json.loads((run.artifacts_dir / "checks.json").read_text())
    assert set(copy["stages"]) == {"plan", "prepare", "model", "report"}
    events = [e["kind"] for e in kinds(run)]
    assert events.count("stage_start") == 4 and events[-1] == "pipeline_end"


def test_each_stage_gets_the_goal_its_outputs_and_the_fixed_split_parameters(run):
    stub = Stub()
    go(run, stub)
    assert all("Prevedi i cattivi pagatori" in t for t in stub.tasks.values())
    assert stub.outputs["data_engineer"] == ["quality_report.json", "clean.parquet"]
    assert "seed 42" in stub.tasks["data_engineer"] and "30%" in stub.tasks["data_engineer"]
    assert stub.outputs["modeler"] == ["metrics.json"] and stub.outputs["reporter"] == [
        "report.html"
    ]


def test_agent_failure_stops_the_pipeline(run):
    stub = Stub(fail_at="modeler")
    result = go(run, stub)
    assert result.status == "failed" and result.stopped_at == "model"
    assert stub.calls == ["planner", "data_engineer", "modeler"]  # il Reporter non parte
    rec = result.stages["model"]
    assert rec.status == "failed" and rec.reason == "agente: error" and rec.checks == []
    assert load_state(run)["status"] == "failed" and load_state(run)["stopped_at"] == "model"


def test_a_blocking_check_stops_the_pipeline_even_if_the_agent_completed(run):
    stub = Stub(leak=True)
    result = go(run, stub)
    assert result.status == "failed" and result.stopped_at == "prepare"
    rec = result.stages["prepare"]
    assert rec.agent_status == "completed" and rec.status == "failed"
    assert "nessuna riga identica tra train e test" in rec.reason
    assert stub.calls == ["planner", "data_engineer"]


def test_resume_skips_completed_stages_and_continues_from_the_failure(run):
    go(run, Stub(fail_at="modeler"))
    stub = Stub()
    result = go(run, stub)  # stessa run, stesso stato su disco
    assert result.status == "completed" and stub.calls == ["modeler", "reporter"]
    events = kinds(run)
    assert [e["stage"] for e in events if e["kind"] == "stage_skipped"] == ["plan", "prepare"]
    assert [e["resumed"] for e in events if e["kind"] == "pipeline_start"] == [False, True]


def test_resume_reruns_a_done_stage_whose_output_disappeared_and_everything_after(run):
    go(run, Stub())
    (run.artifacts_dir / "brief.json").unlink()
    stub = Stub()
    go(run, stub)
    assert stub.calls == AGENTS  # a valle dipende da ciò che è stato rifatto


def test_resume_reruns_a_stage_whose_output_no_longer_passes_the_checks(run):
    go(run, Stub())
    put(run, "metrics.json", metrics(evals=3))  # manomesso: il test set risulta usato 3 volte
    stub = Stub()
    go(run, stub)
    assert stub.calls == ["modeler", "reporter"]


def test_resume_goal_and_open_validation(run, tmp_path):
    go(run, Stub())
    assert resume_goal(run.root) == "Prevedi i cattivi pagatori"
    with pytest.raises(FileNotFoundError, match="non è un run valido"):
        Run.open(tmp_path / "inesistente")
    empty = Run.open(Run.create(FIXTURES / "sample.csv", base=tmp_path / "r2", run_id="x").root)
    with pytest.raises(FileNotFoundError, match="niente da riprendere"):
        resume_goal(empty.root)
    assert load_state(empty) is None


def test_state_is_not_writable_by_agents_but_is_the_authority_for_checks(run):
    go(run, Stub())
    assert (run.root / "state.json").is_file()
    from harness.tools import default_registry as reg

    out = reg().execute("write_file", {"path": "state.json", "content": "{}"}, run)
    assert out.is_error  # fuori da artifacts/ e scripts/
    forged = reg().execute("write_file", {"path": "artifacts/checks.json", "content": "{}"}, run)
    assert forged.is_error and "harness" in forged.content


def test_real_loop_wiring_for_the_plan_stage(run):
    write = tool_call("write_file", path="artifacts/brief.json", content=json.dumps(BRIEF))
    client = ReplayClient([reply(calls=(write,)), reply("brief scritto")])
    result = run_pipeline(run, "obiettivo", client, SPECS, default_registry(), stages=[PIPELINE[0]])
    assert result.status == "completed" and result.stages["plan"].status == "done"
    assert (
        "brief.json" in client.calls[0].messages[0].text
        and "obiettivo" in client.calls[0].messages[0].text
    )
