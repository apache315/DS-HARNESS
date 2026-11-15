import json
from pathlib import Path

import pytest

from cli import main
from harness.events import read_events
from harness.preflight import Check
from tests.replay import ReplayClient

FIXTURES = Path(__file__).parent / "fixtures"
ENV_KEYS = ("KDD_MODEL", "KDD_BASE_URL", "KDD_API_KEY", "KDD_EXTRA_BODY", "KDD_SEED")
OK = [Check("server", True, "ok")]


def run_cli(tmp_path, monkeypatch, env=None, client=None, command="run-agent"):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    if command == "doctor":
        return main(["doctor"], client=client)
    args = ["run-agent", "--data", str(FIXTURES / "sample.csv"), "--runs-dir", str(tmp_path)]
    return main(args, client=client)


def fake_local_client(monkeypatch, checks=None):
    built = {}
    replay = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")

    def factory(base_url, api_key=None, seed=None, extra_body=None):
        built.update(base_url=base_url, api_key=api_key, seed=seed, extra_body=extra_body)
        return replay

    monkeypatch.setattr("cli.OpenAICompatClient", factory)
    monkeypatch.setattr("cli.run_preflight", lambda model, client=None: checks or OK)
    monkeypatch.setattr("cli.describe_server", lambda model: {"id": model, "context_length": 8192})
    return built, replay


def test_run_agent_end_to_end_with_recorded_model(tmp_path, capsys):
    client = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")
    code = main(
        ["run-agent", "--data", str(FIXTURES / "sample.csv"), "--runs-dir", str(tmp_path)],
        client=client,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "stato: completed" in out and "step: 4" in out and "n/d" in out
    (run_dir,) = tmp_path.iterdir()
    assert (run_dir / "artifacts" / "quality_report.json").is_file()
    assert read_events(run_dir / "events.jsonl")[-1]["kind"] == "agent_end"


def test_missing_data_file_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["run-agent", "--data", str(tmp_path / "nope.csv")], client=ReplayClient([]))
    assert e.value.code == 2


def test_default_is_local_gemma_with_thinking_off_and_fixed_seed(tmp_path, monkeypatch):
    built, replay = fake_local_client(monkeypatch)
    assert run_cli(tmp_path, monkeypatch) == 0
    assert built == {
        "base_url": "http://127.0.0.1:8888/v1",
        "api_key": None,
        "seed": 42,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "gemma" in replay.calls[0].model


def test_server_model_and_seed_can_be_swapped_by_environment(tmp_path, monkeypatch):
    built, replay = fake_local_client(monkeypatch)
    env = {
        "KDD_MODEL": "altro-modello",
        "KDD_BASE_URL": "http://h:1/v1",
        "KDD_API_KEY": "k",
        "KDD_EXTRA_BODY": "{}",
        "KDD_SEED": "7",
    }
    assert run_cli(tmp_path, monkeypatch, env) == 0
    assert built == {"base_url": "http://h:1/v1", "api_key": "k", "seed": 7, "extra_body": {}}
    assert replay.calls[0].model == "altro-modello"


def test_invalid_extra_body_is_a_usage_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as e:
        run_cli(tmp_path, monkeypatch, {"KDD_EXTRA_BODY": "{non json"})
    assert e.value.code == 2


def test_failed_preflight_stops_before_creating_a_run(tmp_path, monkeypatch, capsys):
    fake_local_client(monkeypatch, checks=[Check("modello", False, "non è caricato")])
    assert run_cli(tmp_path, monkeypatch) == 2
    err = capsys.readouterr().err
    assert "[KO] modello" in err and "nessun run creato" in err
    assert list(tmp_path.iterdir()) == []


def test_run_manifest_records_code_input_agent_server_and_sampling(tmp_path, monkeypatch):
    fake_local_client(monkeypatch)
    assert run_cli(tmp_path, monkeypatch) == 0
    (run_dir,) = tmp_path.iterdir()
    m = json.loads((run_dir / "run.json").read_text())
    assert m["input"]["file"] == "sample.csv" and len(m["input"]["sha256"]) == 64
    assert m["server"]["context_length"] == 8192
    assert len(m["agents"]["data_engineer"]["spec_sha256"]) == 64
    assert "gemma" in m["agents"]["data_engineer"]["model"]
    assert m["code"] is None or {"commit", "dirty"} <= set(m["code"])
    assert m["python"].startswith("3.12")


def test_doctor_reports_checks_and_exit_code(monkeypatch, capsys):
    monkeypatch.setattr("cli.run_preflight", lambda model, client=None: OK)
    assert run_cli(None, monkeypatch, command="doctor") == 0
    assert "[ok] server" in capsys.readouterr().out
    monkeypatch.setattr(
        "cli.run_preflight", lambda model, client=None: [Check("server", False, "giù")]
    )
    assert run_cli(None, monkeypatch, command="doctor") == 1
    assert "[KO] server: giù" in capsys.readouterr().out


# --- pipeline: run e resume -----------------------------------------------------------------


def fake_pipeline(monkeypatch, status="approved", stopped_at=None, history=None, report=True):
    from harness.orchestrator import PipelineResult, StageRecord

    seen = {}

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        seen.update(run=run, goal=goal, specs=specs, lessons=kw.get("lessons"))
        seen["stages"] = [s.name for s in kw.get("stages") or []]
        if report:
            (run.artifacts_dir / "report.html").write_text("<p>x</p>")
        rec = StageRecord("done", "completed", None, 1.5, 3, 100, 20, [])
        failed = StageRecord("failed", "error", "agente: error", 0.5, 1, 10, 0, [], attempts=2)
        stages = {"plan": rec, **({stopped_at: failed} if stopped_at else {})}
        return PipelineResult(status, stopped_at, stages, len(history or []), history or [])

    monkeypatch.setattr("cli.run_pipeline", fake)
    return seen


def test_run_command_creates_the_run_and_passes_goal_and_all_specs(tmp_path, monkeypatch, capsys):
    seen = fake_pipeline(monkeypatch)
    code = main(
        [
            "run",
            "--data",
            str(FIXTURES / "sample.csv"),
            "--goal",
            "Prevedi X",
            "--runs-dir",
            str(tmp_path),
        ],
        client=ReplayClient([]),
    )
    assert code == 0 and seen["goal"] == "Prevedi X"
    assert set(seen["specs"]) == {"planner", "data_engineer", "modeler", "evaluator", "reporter"}
    out = capsys.readouterr().out
    assert "esito: approved" in out and "report:" in out and "plan" in out
    assert (seen["run"].root / "run.json").is_file()


def test_lessons_are_on_by_default_and_off_with_no_lessons(tmp_path, monkeypatch):
    from cli import ROOT

    args = ["--data", str(FIXTURES / "sample.csv"), "--goal", "g", "--runs-dir", str(tmp_path)]
    seen = fake_pipeline(monkeypatch)
    assert main(["run", *args], client=ReplayClient([])) == 0
    assert seen["lessons"].path == ROOT / "memory" / "lessons.md"
    assert main(["run", *args, "--no-lessons"], client=ReplayClient([])) == 0
    assert seen["lessons"] is None


def test_resume_can_also_turn_lessons_off(tmp_path, monkeypatch):
    from harness.run import Run

    run = Run.create(FIXTURES / "sample.csv", base=tmp_path, run_id="vecchio")
    (run.root / "state.json").write_text(json.dumps({"goal": "g", "stages": {}}))
    seen = fake_pipeline(monkeypatch)
    assert main(["resume", "--run", str(run.root), "--no-lessons"], client=ReplayClient([])) == 0
    assert seen["lessons"] is None
    assert main(["resume", "--run", str(run.root)], client=ReplayClient([])) == 0
    assert seen["lessons"] is not None


def test_failed_pipeline_exits_1_and_tells_how_to_resume(tmp_path, monkeypatch, capsys):
    fake_pipeline(monkeypatch, status="failed", stopped_at="model", report=False)
    code = main(
        ["run", "--data", str(FIXTURES / "sample.csv"), "--goal", "g", "--runs-dir", str(tmp_path)],
        client=ReplayClient([]),
    )
    out = capsys.readouterr().out
    assert code == 1 and "fermo alla fase model" in out and "cli.py resume --run" in out


def test_resume_reopens_the_run_with_its_original_goal(tmp_path, monkeypatch):
    from harness.orchestrator import PIPELINE
    from harness.run import Run

    run = Run.create(FIXTURES / "sample.csv", base=tmp_path, run_id="vecchio")
    (run.root / "state.json").write_text(json.dumps({"goal": "obiettivo originale", "stages": {}}))
    seen = fake_pipeline(monkeypatch)
    assert main(["resume", "--run", str(run.root)], client=ReplayClient([])) == 0
    assert seen["goal"] == "obiettivo originale" and seen["run"].root == run.root
    assert len(PIPELINE) == 5


def test_resume_of_something_that_is_not_a_run_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["resume", "--run", str(tmp_path / "niente")], client=ReplayClient([]))
    assert e.value.code == 2


def test_not_converged_run_prints_the_iterations_and_exits_1_without_a_resume_hint(
    tmp_path, monkeypatch, capsys
):
    issue = {
        "severity": "blocker",
        "category": "leakage",
        "evidence": "colonna repaid con AUC 0.96",
    }
    history = [
        {
            "iteration": 1,
            "source": "checks",
            "stage": "prepare",
            "sent_back_to": "data_engineer",
            "issues": [issue],
        }
    ]
    fake_pipeline(monkeypatch, status="not_converged", history=history)
    code = main(
        ["run", "--data", str(FIXTURES / "sample.csv"), "--goal", "g", "--runs-dir", str(tmp_path)],
        client=ReplayClient([]),
    )
    out = capsys.readouterr().out
    assert code == 1 and "esito: not_converged" in out and "report:" in out
    assert (
        "iterazione 1 (checks, fase prepare)" in out and "[blocker/leakage] colonna repaid" in out
    )
    assert "per riprendere" not in out


def test_the_evaluator_is_off_by_default_and_on_with_with_evaluator(tmp_path, monkeypatch):
    args = ["--data", str(FIXTURES / "sample.csv"), "--goal", "g", "--runs-dir", str(tmp_path)]
    seen = fake_pipeline(monkeypatch)
    main(["run", *args], client=ReplayClient([]))
    assert seen["stages"] == ["plan", "prepare", "model", "report"]
    main(["run", *args, "--with-evaluator"], client=ReplayClient([]))
    assert seen["stages"] == ["plan", "prepare", "model", "evaluate", "report"]


def test_resume_keeps_the_stages_chosen_when_the_run_started(tmp_path, monkeypatch):
    from harness.run import Run

    run = Run.create(FIXTURES / "sample.csv", base=tmp_path, run_id="con-evaluator")
    names = ["plan", "prepare", "model", "evaluate", "report"]
    (run.root / "state.json").write_text(json.dumps({"goal": "g", "stage_names": names}))
    seen = fake_pipeline(monkeypatch)
    main(["resume", "--run", str(run.root)], client=ReplayClient([]))
    assert seen["stages"] == names
