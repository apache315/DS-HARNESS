import json
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.run_benchmark import _rate
from benchmarks.run_evaluator_benchmark import (
    CELLS,
    FAULTS,
    ScriptedModeler,
    decide,
    main,
    modeler_script,
    planted,
)
from harness.events import read_events
from harness.orchestrator import PipelineResult, StageRecord
from harness.preflight import Check
from harness.run import Run
from harness.schemas import load_spec
from harness.tools import default_registry
from tests.test_checks import metrics

AGENTS = Path(__file__).parent.parent / "agents"


def modeler_spec():
    return load_spec(AGENTS / "modeler.md", default_registry().names())


def test_every_fault_changes_exactly_one_line_of_the_real_reference_script():
    spec = modeler_spec()
    clean = modeler_script(spec, None)
    assert "test_evaluations" in clean and clean in spec.system_prompt
    for fault, (old, new) in FAULTS.items():
        changed = modeler_script(spec, fault)
        assert old not in changed and new in changed
        assert changed.replace(new, old) == clean


def test_a_changed_reference_script_is_refused_instead_of_silently_running_without_fault():
    spec = modeler_spec()
    other = spec.model_copy(
        update={"system_prompt": spec.system_prompt.replace(FAULTS["select_on_test"][0], "x")}
    )
    with pytest.raises(ValueError, match="select_on_test"):
        modeler_script(other, "select_on_test")
    with pytest.raises(ValueError, match="script di riferimento"):
        modeler_script(spec.model_copy(update={"system_prompt": "niente codice"}), None)


@pytest.fixture
def run(tmp_path):
    return Run.create(Path(__file__).parent / "fixtures" / "sample.csv", base=tmp_path, run_id="r")


def test_the_scripted_modeler_runs_its_script_in_the_sandbox(run):
    script = (
        f"import json\njson.dump({metrics()!r}, open('artifacts/metrics.json', 'w'))\nprint('ok')\n"
    )
    result = ScriptedModeler(script)(
        modeler_spec(), "TASK", run, None, default_registry(), outputs=["metrics.json"]
    )
    assert result.status == "completed" and result.errors == []
    assert (run.scripts_dir / "modello.py").read_text() == script
    kinds = [e["kind"] for e in read_events(run.root / "events.jsonl")]
    assert "script_run" in kinds and kinds[-1] == "agent_end"


def test_a_failing_script_makes_the_scripted_modeler_fail(run):
    result = ScriptedModeler("raise SystemExit(3)\n")(
        modeler_spec(), "TASK", run, None, default_registry(), outputs=["metrics.json"]
    )
    assert result.status == "error" and result.errors


def test_other_agents_still_go_to_the_model(run, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "benchmarks.run_evaluator_benchmark.run_agent",
        lambda spec, *a, **kw: seen.append(spec.name),
    )
    evaluator = modeler_spec().model_copy(update={"name": "evaluator"})
    ScriptedModeler("print(1)")(evaluator, "TASK", run, None, default_registry())
    assert seen == ["evaluator"] and not (run.scripts_dir / "modello.py").exists()


def test_planted_looks_at_the_script_that_ran_ignoring_spaces(tmp_path):
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts" / "modello.py"
    script.write_text('x = 1\ntrain,  test = df, df[df["split"]  == "test"]\n')
    assert planted(tmp_path, "train_on_test") and not planted(tmp_path, "select_on_test")
    script.write_text('train, test = df[df["split"] == "train"], df[df["split"] == "test"]\n')
    assert not planted(tmp_path, "train_on_test")  # il Modeler lo ha corretto da sé


def rows(clean=0, sel=4, train=5, blind_sel=5, blind_train=5, n=5):
    def row(cell, approved, caught):
        return {"cell": cell, "approved": _rate(approved, n), "caught": _rate(caught, n)}

    return [
        row("clean+evaluator", n - clean, clean),
        row("select_on_test+evaluator", n - sel, sel),
        row("select_on_test", blind_sel, 0),
        row("train_on_test+evaluator", n - train, train),
        row("train_on_test", blind_train, 0),
    ]


def test_decision_rule():
    assert decide(rows())[0].startswith("tenere")
    assert decide(rows(sel=1, train=4))[0].startswith("facoltativo")
    assert decide(rows(sel=1, train=1))[0].startswith("togliere")
    assert decide(rows(clean=2))[0].startswith("troppi falsi allarmi")
    assert decide(rows()[:2])[0] == "dati insufficienti"


def test_a_fault_the_code_already_stops_is_noted():
    verdict, notes = decide(rows(blind_train=2))
    assert any("train_on_test: il codice lo ferma già" in n for n in notes)


def ready(model, client=None):
    return [Check("server", True, "ok")]


def test_runner_end_to_end_with_a_fake_pipeline(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("benchmarks.run_evaluator_benchmark.describe_server", lambda m: None)
    seen = []

    def fake(run, goal, client, specs, registry, stages=None, agent_runner=None, **kw):
        with_evaluator = stages is None
        fault = next((f for f, (_, new) in FAULTS.items() if new in agent_runner.script), None)
        seen.append((fault, with_evaluator))
        (run.scripts_dir / "modello.py").write_text(FAULTS[fault][1] if fault else "ok")
        history = []
        if with_evaluator and fault == "train_on_test":
            history = [{"source": "evaluator", "stage": "evaluate", "issues": []}]
        status = "not_converged" if history else "approved"
        rec = StageRecord("done", "completed", None, 1.0, 1, 10, 1, [])
        return PipelineResult(status, None, {"plan": rec}, len(history), history)

    source = pd.DataFrame({"a": range(40), "class": ["bad", "good"] * 20})
    code = main(
        ["--repeats", "2", "--data-dir", str(tmp_path / "d"), "--runs-dir", str(tmp_path / "r"),
         "--out-dir", str(tmp_path / "o")],
        client_factory=lambda: None, preflight=ready, pipeline_runner=fake,
        source_loader=lambda: source,
    )  # fmt: skip
    assert code == 0 and len(seen) == 2 * len(CELLS)
    assert (None, True) in seen and ("select_on_test", False) in seen
    out = capsys.readouterr().out
    assert "Decisione: facoltativo" in out  # coglie train_on_test, non select_on_test
    (f,) = (tmp_path / "o").glob("evalbench-*.json")
    data = json.loads(f.read_text())
    by = {r["cell"]: r for r in data["summary"]}
    assert by["train_on_test+evaluator"]["caught"]["k"] == 2
    assert by["select_on_test"]["approved"]["k"] == 2
    samples = sorted(p.name for p in (tmp_path / "d").iterdir())
    assert samples == ["credit_g_s1.csv", "credit_g_s2.csv"]
    s1, s2 = (pd.read_csv(tmp_path / "d" / n) for n in samples)
    assert len(s1) == 36 and not s1.equals(s2)  # 90% delle righe, campioni diversi


def test_runner_refuses_to_start_when_the_environment_is_not_ready(tmp_path, capsys):
    down = lambda m, c=None: [Check("modello", False, "non è caricato")]  # noqa: E731
    code = main(["--out-dir", str(tmp_path)], client_factory=lambda: None, preflight=down)
    assert code == 2 and "non avviato" in capsys.readouterr().out
