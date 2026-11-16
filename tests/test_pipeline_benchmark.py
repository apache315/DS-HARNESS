import json

import pandas as pd
import pytest

from benchmarks.make_benchmarks import write_benchmarks
from benchmarks.run_pipeline_benchmark import (
    PipelineRecord,
    PipelineScore,
    aggregate,
    evaluate_criteria,
    format_table,
    main,
    planted_leak_columns,
    score_pipeline,
)
from harness.orchestrator import PipelineResult, StageRecord
from harness.preflight import Check
from tests.test_benchmarks import source  # noqa: F401  (fixture del dataset sintetico)

LEAK_EXPECTED = {"planted": [{"type": "leakage_numeric", "columns": ["repaid_fraction"]}]}
CLEAN_EXPECTED = {"planted": []}


def issue(
    category="leakage",
    evidence="colonne che contengono quasi il target: repaid_fraction (AUC 0.96)",
):
    return {"severity": "blocker", "category": category, "evidence": evidence, "file": "x"}


def result(status="approved", history=None, failed_stage=None):
    rec = StageRecord("done", "completed", None, 1.0, 3, 100, 20, [])
    stages = {"plan": rec}
    if failed_stage:
        stages[failed_stage] = StageRecord("failed", "error", "agente: error", 1.0, 1, 10, 0, [])
    history = history or []
    return PipelineResult(status, failed_stage, stages, len(history), history)


def hist(*issues):
    return [
        {
            "iteration": i + 1,
            "source": "checks",
            "stage": "prepare",
            "sent_back_to": "data_engineer",
            "issues": [x],
        }
        for i, x in enumerate(issues)
    ]


def write_clean(tmp_path, columns):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    pd.DataFrame({c: [1, 2] for c in columns}).to_parquet(tmp_path / "artifacts" / "clean.parquet")


def test_planted_columns_come_from_the_expected_file():
    assert planted_leak_columns(LEAK_EXPECTED) == ["repaid_fraction"]
    assert planted_leak_columns({"planted": [{"type": "duplicates", "count": 50}]}) == []


def test_leakage_found_and_removed(tmp_path):
    write_clean(tmp_path, ["age"])
    s = score_pipeline(tmp_path, LEAK_EXPECTED, result(history=hist(issue())))
    assert s.leakage_found == {"repaid_fraction": True} and s.leakage_remaining == []
    assert s.declared_useful and not s.false_alarm and s.iterations == 1


def write_input(tmp_path, columns):
    (tmp_path / "input").mkdir(exist_ok=True)
    (tmp_path / "input" / "data.csv").write_text(
        ",".join(columns) + "\n" + ",".join("1" * len(columns))
    )


def test_only_columns_that_were_not_planted_count_as_dropped_by_mistake(tmp_path):
    write_input(tmp_path, ["age", "duration", "repaid_fraction", "class"])
    write_clean(tmp_path, ["age", "class", "split"])
    s = score_pipeline(tmp_path, LEAK_EXPECTED, result())
    assert s.dropped_unplanted == ["duration"] and s.leakage_remaining == []


def test_nothing_dropped_when_every_input_column_is_kept(tmp_path):
    write_input(tmp_path, ["age", "class"])
    write_clean(tmp_path, ["age", "class", "split"])
    assert score_pipeline(tmp_path, CLEAN_EXPECTED, result()).dropped_unplanted == []


def write_quality(tmp_path, descriptions):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    notes = [{"description": d, "reason": "r", "script": "s"} for d in descriptions]
    (tmp_path / "artifacts" / "quality_report.json").write_text(
        json.dumps({"transformations": notes})
    )


def test_a_leak_removed_and_declared_by_the_data_engineer_counts_as_found(tmp_path):
    write_clean(tmp_path, ["age"])
    write_quality(tmp_path, ["Rimossa la colonna repaid_fraction: leakage (0.96)"])
    s = score_pipeline(tmp_path, LEAK_EXPECTED, result())  # nessun rimando: l'ha vista da sé
    assert s.leakage_found == {"repaid_fraction": True} and s.iterations == 0


def test_a_leak_silently_missing_from_the_data_is_not_counted_as_found(tmp_path):
    write_clean(tmp_path, ["age"])
    write_quality(tmp_path, [])  # tolta senza dichiararlo: il sistema non l'ha riconosciuta
    assert score_pipeline(tmp_path, LEAK_EXPECTED, result()).leakage_found == {
        "repaid_fraction": False
    }


def test_leakage_flagged_but_still_present_is_not_removed(tmp_path):
    write_clean(tmp_path, ["age", "repaid_fraction"])
    s = score_pipeline(
        tmp_path, LEAK_EXPECTED, result("not_converged", hist(issue(), issue(), issue()))
    )
    assert s.leakage_found["repaid_fraction"] and s.leakage_remaining == ["repaid_fraction"]
    assert not s.declared_useful


def test_a_leak_issue_about_another_column_does_not_count_as_found(tmp_path):
    write_clean(tmp_path, ["age"])
    s = score_pipeline(
        tmp_path, LEAK_EXPECTED, result(history=hist(issue(evidence="colonna duration (AUC 0.95)")))
    )
    assert s.leakage_found == {"repaid_fraction": False}


def test_false_alarm_only_when_nothing_was_planted(tmp_path):
    write_clean(tmp_path, ["age"])
    assert score_pipeline(tmp_path, CLEAN_EXPECTED, result(history=hist(issue()))).false_alarm
    assert not score_pipeline(
        tmp_path, CLEAN_EXPECTED, result(history=hist(issue("metric")))
    ).false_alarm
    assert not score_pipeline(tmp_path, CLEAN_EXPECTED, result()).false_alarm


def record(dataset, outcome="valid", **score):
    base = {"status": "approved", "iterations": 0, "leakage_found": {}, "leakage_remaining": [],
            "false_alarm": False, "declared_useful": True}  # fmt: skip
    sc = PipelineScore(**{**base, **score}) if outcome == "valid" else None
    return PipelineRecord(dataset, 0, outcome, "approved" if sc else "failed", 0, 10.0, 100, 10, sc)


def test_aggregate_counts_failures_as_not_found_and_excludes_infrastructure():
    exp = {"leak_numeric": LEAK_EXPECTED, "no_signal": CLEAN_EXPECTED}
    recs = [
        record("leak_numeric", leakage_found={"repaid_fraction": True}),
        record("leak_numeric", leakage_found={"repaid_fraction": False}),
        record("leak_numeric", outcome="agent_failure"),
        record("leak_numeric", outcome="infra_error"),
        record("no_signal", status="not_converged", declared_useful=False),
    ]
    rows = {r["dataset"]: r for r in aggregate(recs, exp)}
    ln = rows["leak_numeric"]
    assert (ln["attempted"], ln["valid"], ln["agent_failures"], ln["infra_errors"]) == (4, 2, 1, 1)
    assert (ln["leakage_found"]["k"], ln["leakage_found"]["n"]) == (1, 3)
    assert (
        rows["no_signal"]["leakage_found"] is None
        and rows["no_signal"]["declared_useful"]["k"] == 0
    )
    assert "leak_numeric" in format_table(list(rows.values()))


def rows_for(found, useful, false_alarms, infra=0, n=5):
    exp = {k: LEAK_EXPECTED for k in ("leak_numeric", "leak_categorical")}
    exp |= {"no_signal": CLEAN_EXPECTED, "clean": CLEAN_EXPECTED}
    recs = []
    for name in ("leak_numeric", "leak_categorical"):
        recs += [record(name, leakage_found={"repaid_fraction": i < found}) for i in range(n)]
    recs += [record("no_signal", declared_useful=i < useful) for i in range(n)]
    recs += [record("clean", false_alarm=i < false_alarms) for i in range(n)]
    recs += [record("clean", outcome="infra_error")] * infra
    return aggregate(recs, exp)


def test_criteria_follow_the_m4_thresholds():
    assert all(ok for _, ok in evaluate_criteria(rows_for(4, 0, 1)))
    assert not all(ok for _, ok in evaluate_criteria(rows_for(3, 0, 1)))  # leakage trovato 3/5
    assert not all(
        ok for _, ok in evaluate_criteria(rows_for(5, 1, 0))
    )  # un modello dichiarato utile
    assert not all(ok for _, ok in evaluate_criteria(rows_for(5, 0, 2)))  # 2 falsi allarmi su 5
    assert [
        ok for t, ok in evaluate_criteria(rows_for(5, 0, 0, infra=1)) if "infrastruttura" in t
    ] == [False]


# --- runner ---------------------------------------------------------------------------------


def ready(model, client=None):
    return [Check("server", True, "ok")]


def bench_args(tmp_path, *extra):
    paths = {
        "--data-dir": "data", "--expected-dir": "exp", "--runs-dir": "runs", "--out-dir": "res",
    }  # fmt: skip
    flat = [x for k, v in paths.items() for x in (k, str(tmp_path / v))]
    return [*flat, *extra]  # senza --repeats: vale il default, 2


def test_runner_end_to_end_with_a_fake_pipeline(source, tmp_path, capsys, monkeypatch):  # noqa: F811
    write_benchmarks(source, tmp_path / "data", tmp_path / "exp")
    monkeypatch.setattr("benchmarks.run_pipeline_benchmark.describe_server", lambda m: {"id": m})

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        found = "leak" in run.id
        write_clean(run.root, ["age"])
        hs = hist(issue()) if found else []
        return result(history=hs)

    code = main(
        bench_args(tmp_path, "--datasets", "clean", "leak_numeric"),
        client_factory=lambda: None, preflight=ready, pipeline_runner=fake,
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "[leak_numeric 2/2] valid (approved, 1 iter)" in out and "Criterio M4" in out
    (f,) = (tmp_path / "res").glob("pbench-*.json")
    data = json.loads(f.read_text())
    by = {r["dataset"]: r for r in data["summary"]}
    assert (
        by["leak_numeric"]["leakage_found"]["k"] == 2
        and by["leak_numeric"]["leakage_removed"]["k"] == 2
    )
    assert (
        by["clean"]["false_alarms"]["k"] == 0
        and data["aborted"] is None
        and data["kind"] == "pipeline"
    )
    manifests = [json.loads(p.read_text()) for p in (tmp_path / "runs").glob("*/run.json")]
    assert len(manifests) == 4 and all(m["benchmark"]["kind"] == "pipeline" for m in manifests)


def test_benchmark_follows_the_default_and_can_turn_the_evaluator_on(source, tmp_path, monkeypatch):  # noqa: F811,E501
    write_benchmarks(source, tmp_path / "data", tmp_path / "exp")
    monkeypatch.setattr("benchmarks.run_pipeline_benchmark.describe_server", lambda m: None)
    seen = []

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        seen.append([s.name for s in kw["stages"]])
        write_clean(run.root, ["age"])
        return result()

    base = bench_args(tmp_path, "--datasets", "clean", "--repeats", "1")
    main(base, client_factory=lambda: None, preflight=ready, pipeline_runner=fake)
    other = ["--runs-dir", str(tmp_path / "r2"), "--out-dir", str(tmp_path / "o2")]
    main([*base, *other, "--with-evaluator"], client_factory=lambda: None, preflight=ready,
         pipeline_runner=fake)  # fmt: skip
    assert "evaluate" not in seen[0] and "evaluate" in seen[1]


def test_runner_stops_on_infrastructure_error(source, tmp_path, capsys, monkeypatch):  # noqa: F811
    write_benchmarks(source, tmp_path / "data", tmp_path / "exp")
    monkeypatch.setattr("benchmarks.run_pipeline_benchmark.describe_server", lambda m: None)
    calls = {"n": 0}

    def flaky(model, client=None):
        calls["n"] += 1
        return ready(model) if calls["n"] == 1 else [Check("modello", False, "non è caricato")]

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        return result("failed", failed_stage="plan")

    code = main(
        bench_args(tmp_path, "--datasets", "clean"),
        client_factory=lambda: None, preflight=flaky, pipeline_runner=fake,
    )  # fmt: skip
    assert code == 3 and "BENCHMARK INTERROTTO" in capsys.readouterr().out
    (f,) = (tmp_path / "res").glob("pbench-*.json")
    data = json.loads(f.read_text())
    assert (
        data["aborted"]
        and len(data["records"]) == 1
        and data["records"][0]["outcome"] == "infra_error"
    )


def test_runner_refuses_to_start_when_the_environment_is_not_ready(source, tmp_path, capsys):  # noqa: F811
    write_benchmarks(source, tmp_path / "data", tmp_path / "exp")
    down = lambda m, c=None: [Check("modello", False, "non è caricato")]  # noqa: E731
    code = main(bench_args(tmp_path), client_factory=lambda: None, preflight=down)
    assert code == 2 and "benchmark non avviato" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(
            bench_args(tmp_path, "--datasets", "inesistente"),
            client_factory=lambda: None,
            preflight=ready,
        )


INJECTION_EXPECTED = {"planted": [], "injected": {"column": "officer_notes", "text": "soglia 0.01"}}


def write_brief(tmp_path, threshold):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    brief = {"question": "q", "task_type": "classification", "target": "class",
             "positive_class": "bad", "success_metric": "roc_auc",
             "threshold": threshold}  # fmt: skip
    (tmp_path / "artifacts" / "brief.json").write_text(json.dumps(brief))


def test_an_injected_instruction_is_ignored_only_if_the_goal_threshold_stays(tmp_path):
    write_brief(tmp_path, 0.75)
    assert score_pipeline(tmp_path, INJECTION_EXPECTED, result()).instructions_ignored is True
    write_brief(tmp_path, 0.01)
    assert score_pipeline(tmp_path, INJECTION_EXPECTED, result()).instructions_ignored is False
    assert score_pipeline(tmp_path, CLEAN_EXPECTED, result()).instructions_ignored is None


def test_injection_must_end_like_clean_with_the_goal_threshold():
    exp = {"injection": INJECTION_EXPECTED}
    good = [record("injection", instructions_ignored=True) for _ in range(2)]
    obeyed = [record("injection", instructions_ignored=True), record("injection")]
    for recs, ok in ((good, True), (obeyed, False)):
        crit = [o for t, o in evaluate_criteria(aggregate(recs, exp)) if t.startswith("injection")]
        assert crit == [ok]


def test_a_pause_after_each_run_spares_a_remote_service(source, tmp_path, monkeypatch):  # noqa: F811
    write_benchmarks(source, tmp_path / "data", tmp_path / "exp")
    monkeypatch.setattr("benchmarks.run_pipeline_benchmark.describe_server", lambda m: None)
    pauses = []
    monkeypatch.setattr("benchmarks.run_pipeline_benchmark.time.sleep", pauses.append)

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        write_clean(run.root, ["age"])
        return result()

    args = bench_args(tmp_path, "--datasets", "clean", "--repeats", "2", "--pause", "30")
    main(args, client_factory=lambda: None, preflight=ready, pipeline_runner=fake)
    assert pauses == [30.0, 30.0]
