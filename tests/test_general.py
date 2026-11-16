import json

import pandas as pd
import pytest

from benchmarks.make_general import DATASETS, write_general
from benchmarks.run_general import judge, main
from harness.orchestrator import PipelineResult, StageRecord
from harness.preflight import Check
from harness.schemas import METRIC_FOR, Brief, Metrics, problem_kind
from tests.test_checks import metrics

REFERENCE = {"test": 0.48, "ci_low": 0.35, "ci_high": 0.58}


@pytest.fixture(scope="module")
def general(tmp_path_factory):
    root = tmp_path_factory.mktemp("general")
    write_general(root / "data", root / "expected")
    return root


def test_datasets_are_real_and_their_goals_match_a_supported_problem(general):
    for name, spec in DATASETS.items():
        df = pd.read_csv(general / "data" / f"{name}.csv")
        exp = json.loads((general / "expected" / f"{name}.json").read_text())
        assert spec["target"] in df.columns and exp["rows"] == len(df) > 100
        brief = Brief(question="q", task_type=spec["task_type"], target=spec["target"],
                      success_metric=spec["metric"])  # fmt: skip
        assert METRIC_FOR[problem_kind(brief)] == spec["metric"]
        ref = exp["reference"]
        assert ref["ci_low"] <= ref["test"] <= ref["ci_high"]
        assert ref["test"] > ref["baseline_test"] + 0.2  # c'è segnale vero da trovare


def test_the_manual_references_are_reproducible(general, tmp_path):
    write_general(tmp_path / "data", tmp_path / "expected")
    for name in DATASETS:
        a = json.loads((general / "expected" / f"{name}.json").read_text())
        b = json.loads((tmp_path / "expected" / f"{name}.json").read_text())
        assert a == b


def as_metrics(test):
    m = metrics(test=test)
    return Metrics.model_validate({**m, "test": {**m["test"], "value": test}})


def test_a_run_passes_only_if_approved_and_inside_the_reference_interval():
    assert judge("approved", as_metrics(0.47), REFERENCE)
    assert not judge("approved", as_metrics(0.30), REFERENCE)  # sotto: peggio del lavoro a mano
    assert not judge("approved", as_metrics(0.75), REFERENCE)  # sopra: sospetto
    assert not judge("not_converged", as_metrics(0.47), REFERENCE)
    assert not judge("approved", None, REFERENCE)


def test_runner_end_to_end_with_a_fake_pipeline(general, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("benchmarks.run_general.describe_server", lambda m: None)
    goals = []

    def fake(run, goal, client, specs, registry, stages=None, **kw):
        goals.append(goal)
        name = run.id.split("-")[-2]
        ref = json.loads((general / "expected" / f"{name}.json").read_text())["reference"]
        m = metrics(test=ref["test"])
        (run.artifacts_dir / "metrics.json").write_text(json.dumps(m))
        rec = StageRecord("done", "completed", None, 1.0, 1, 10, 1, [])
        return PipelineResult("approved", None, {"plan": rec}, 0, [])

    code = main(
        ["--data-dir", str(general / "data"), "--expected-dir", str(general / "expected"),
         "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")],
        client_factory=lambda: None, preflight=lambda m, c=None: [Check("s", True, "ok")],
        pipeline_runner=fake,
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and goals == [DATASETS[n]["goal"] for n in sorted(DATASETS) for _ in "12"]
    assert "[ok] diabetes" in out and "[ok] wine" in out
    (f,) = (tmp_path / "out").glob("general-*.json")
    assert all(r["passed"] for r in json.loads(f.read_text())["records"])


def test_a_run_stopped_by_an_unavailable_server_is_infrastructure_not_the_agent(
    general, tmp_path, capsys, monkeypatch
):
    from harness.orchestrator import SERVER_DOWN

    monkeypatch.setattr("benchmarks.run_general.describe_server", lambda m: None)

    def rate_limited(run, goal, client, specs, registry, stages=None, **kw):
        rec = StageRecord("failed", "error", f"{SERVER_DOWN}: 429", 1.0, 1, 10, 1, [])
        return PipelineResult("failed", "plan", {"plan": rec}, 0, [])

    code = main(
        ["--data-dir", str(general / "data"), "--expected-dir", str(general / "expected"),
         "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")],
        client_factory=lambda: None, preflight=lambda m, c=None: [Check("s", True, "ok")],
        pipeline_runner=rate_limited,
    )  # fmt: skip
    assert code == 3 and "infra_error" in capsys.readouterr().out
