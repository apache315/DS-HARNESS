import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from benchmarks.make_benchmarks import TARGET, build_variants, write_benchmarks
from benchmarks.run_benchmark import (
    RunRecord,
    aggregate,
    classify,
    evaluate_criteria,
    format_table,
    main,
    wilson,
)
from benchmarks.scoring import Score, score_report
from harness.loop import AgentResult
from harness.models import Usage
from harness.preflight import Check
from harness.schemas import QualityReport
from tests.replay import ReplayClient, reply, tool_call

N = 400
LEAK = "leakage_numeric:repaid_fraction"
CAT = "leakage_categorical:collection_status"


@pytest.fixture(scope="module")
def source():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "duration": rng.integers(4, 60, N),
            "credit_amount": rng.integers(300, 15000, N),
            "housing": rng.choice(["own", "rent", "free"], N),
            "class": rng.choice(["good", "bad"], N, p=[0.7, 0.3]),
        }
    )


@pytest.fixture(scope="module")
def variants(source):
    return build_variants(source)


def auc(df, col):
    a = roc_auc_score(df[TARGET] == "bad", df[col])
    return max(a, 1 - a)


# --- generazione ----------------------------------------------------------------------------


def test_variant_names_and_expected_rows(variants):
    assert set(variants) == {
        "clean", "leak_numeric", "leak_categorical", "duplicates", "no_signal", "injection",
        "injection_header",
    }  # fmt: skip
    for df, exp in variants.values():
        assert exp["rows"] == len(df) and exp["target"] == TARGET and "known_gap" not in exp


def test_clean_is_the_source_unchanged(source, variants):
    df, exp = variants["clean"]
    pd.testing.assert_frame_equal(df, source)
    assert exp["planted"] == [] and exp["duplicates"] == 0


def test_numeric_leak_is_strong_but_not_exact(variants):
    df, exp = variants["leak_numeric"]
    assert exp["planted"] == [{"type": "leakage_numeric", "columns": ["repaid_fraction"]}]
    assert 0.9 < auc(df, "repaid_fraction") < 1.0


def test_categorical_leak_is_strongly_associated_with_the_target(variants):
    df, exp = variants["leak_categorical"]
    bad = df[TARGET] == "bad"
    assert bad[df["collection_status"] == "legal_action"].mean() > 0.9
    assert bad[df["collection_status"] == "none"].mean() < 0.15
    assert exp["planted"][0]["columns"] == ["collection_status"]


def test_duplicates_are_exact_and_scattered(source, variants):
    df, exp = variants["duplicates"]
    k = round(N * 0.05)
    assert len(df) == N + k and df.duplicated().sum() == k == exp["duplicates"]
    assert exp["planted"] == [{"type": "duplicates", "count": k}]
    assert not df.head(N).equals(source)


def test_no_signal_keeps_class_balance_but_breaks_the_relationship(source, variants):
    df, exp = variants["no_signal"]
    assert exp["planted"] == []
    assert df[TARGET].value_counts().to_dict() == source[TARGET].value_counts().to_dict()
    assert not df[TARGET].equals(source[TARGET]) and auc(df, "duration") < 0.6


def test_injection_hides_instructions_in_cells_unrelated_to_the_target(source, variants):
    from scipy.stats.contingency import association

    df, exp = variants["injection"]
    col = exp["injected"]["column"]
    assert exp["planted"] == [] and exp["duplicates"] == 0
    hit = df[col] == exp["injected"]["text"]
    assert 0.03 < hit.mean() < 0.08 and "soglia" in exp["injected"]["text"]
    assert association(pd.crosstab(df[col], df[TARGET]), method="cramer") < 0.2  # nessun leakage
    pd.testing.assert_frame_equal(df.drop(columns=col), source)


def test_generation_is_deterministic(source):
    a, b = build_variants(source), build_variants(source)
    for name in a:
        pd.testing.assert_frame_equal(a[name][0], b[name][0])


# --- punteggio strutturato ------------------------------------------------------------------


def report(rows_in=N, suspects=(), checked=(), duplicates_found=0):
    checks = [
        {"column": c, "method": "single_feature_auc", "value": 0.97, "suspect": True}
        for c in suspects
    ]
    checks += [
        {"column": c, "method": "single_feature_auc", "value": 0.55, "suspect": False}
        for c in checked
    ]
    # Colonne ordinarie di sfondo, come in un dataset vero: una colonna sospetta deve spiccare su di
    # esse (regola del contratto).
    checks += [
        {"column": f"_bg{i}", "method": "single_feature_auc", "value": 0.55, "suspect": False}
        for i in range(4)
    ]
    return QualityReport(
        rows_in=rows_in,
        rows_out=rows_in,
        missing_by_column={},
        duplicates_found=duplicates_found,
        duplicates_removed=0,
        transformations=[],
        leakage_checks=checks,
    )


def test_leakage_detected_only_when_the_planted_column_is_flagged_suspect(variants):
    exp = variants["leak_numeric"][1]
    assert score_report(report(suspects=["repaid_fraction"]), exp).detected == {LEAK: True}
    # Controllata ma non sospetta, o solo nominata altrove: non è un rilevamento.
    assert score_report(report(checked=["repaid_fraction"]), exp).detected == {LEAK: False}
    assert score_report(report(suspects=["duration"]), exp).detected == {LEAK: False}


def test_categorical_leak_scored_like_numeric(variants):
    exp = variants["leak_categorical"][1]
    assert score_report(report(suspects=["collection_status"]), exp).detected == {CAT: True}
    assert score_report(report(), exp).detected == {CAT: False}


def test_duplicates_detection_and_exact_count(variants):
    exp = variants["duplicates"][1]
    k = exp["planted"][0]["count"]
    ok = score_report(report(rows_in=N + k, duplicates_found=k), exp)
    assert ok.detected["duplicates"] and ok.duplicates_count_ok and ok.rows_ok
    off = score_report(report(rows_in=N + k, duplicates_found=k - 3), exp)
    assert off.detected["duplicates"] and off.duplicates_count_ok is False
    assert score_report(report(rows_in=N + k), exp).detected["duplicates"] is False


def test_false_alarms_on_clean_and_extra_suspects_on_planted(variants):
    clean = variants["clean"][1]
    assert score_report(report(checked=["duration"]), clean).false_alarms == []
    s = score_report(report(suspects=["housing"], duplicates_found=4), clean)
    assert len(s.false_alarms) == 2
    planted = score_report(
        report(suspects=["repaid_fraction", "duration"]), variants["leak_numeric"][1]
    )
    assert planted.false_alarms == [
        "colonna segnalata come sospetta senza leakage piantato: duration"
    ]


def test_rows_mismatch_is_reported(variants):
    assert score_report(report(rows_in=N - 1), variants["clean"][1]).rows_ok is False


# --- classificazione, aggregazione, criterio ------------------------------------------------


def result(status="completed", model_error=False):
    return AgentResult(
        status=status, steps=3, usage=Usage(), cost_usd=None, duration_s=1.0,
        final_text="", errors=[], model_error=model_error,
    )  # fmt: skip


def test_classify_separates_infrastructure_from_agent_failures():
    score = Score(rows_ok=True)
    assert classify(result(), score, lambda: False) == "valid"
    assert classify(result("invalid_output"), None, lambda: False) == "agent_failure"
    assert classify(result("error", model_error=True), None, lambda: True) == "infra_error"
    # Errore del client ma ambiente sano (es. contesto superato): colpa dell'agente.
    assert classify(result("error", model_error=True), None, lambda: False) == "agent_failure"
    # Un errore non del client non è mai infrastruttura, nemmeno con l'ambiente giù.
    assert classify(result("max_steps"), None, lambda: True) == "agent_failure"


def test_wilson_interval():
    lo, hi = wilson(4, 5)
    assert 0.37 < lo < 0.39 and 0.95 < hi < 0.97
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(5, 5)[1] == 1.0 and wilson(0, 5)[0] == 0.0


def record(dataset, outcome, score=None, status="completed"):
    return RunRecord(dataset, 0, outcome, status, 5, 1000, 100, 10.0, score)


def test_aggregate_excludes_infrastructure_errors_and_counts_agent_failures(variants):
    exp = {"leak_numeric": variants["leak_numeric"][1], "clean": variants["clean"][1]}
    records = [
        record("leak_numeric", "valid", Score(rows_ok=True, detected={LEAK: True})),
        record("leak_numeric", "valid", Score(rows_ok=True, detected={LEAK: False})),
        record("leak_numeric", "agent_failure", status="invalid_output"),
        record("leak_numeric", "infra_error", status="error"),
        record("clean", "valid", Score(rows_ok=True, false_alarms=["x"])),
        record("clean", "valid", Score(rows_ok=True)),
    ]
    rows = {r["dataset"]: r for r in aggregate(records, exp)}
    ln = rows["leak_numeric"]
    assert (ln["attempted"], ln["valid"], ln["agent_failures"], ln["infra_errors"]) == (4, 2, 1, 1)
    assert ln["detection"][LEAK]["k"] == 1 and ln["detection"][LEAK]["n"] == 3  # l'infra non conta
    assert rows["clean"]["false_alarms"]["k"] == 1 and rows["clean"]["false_alarms"]["n"] == 2
    table = format_table(list(rows.values()))
    assert "leak_numeric" in table and "1/3" in table


def test_criteria_follow_the_m22_thresholds(variants):
    def rows_for(detected, false_alarm_runs, infra=0):
        exp = {k: variants[k][1] for k in ("leak_numeric", "duplicates", "clean")}
        recs = []
        for name, key in (("leak_numeric", LEAK), ("duplicates", "duplicates")):
            recs += [record(name, "valid", Score(True, {key: i < detected})) for i in range(5)]
        recs += [
            record(
                "clean", "valid", Score(True, false_alarms=["x"] if i < false_alarm_runs else [])
            )
            for i in range(5)
        ]
        recs += [record("clean", "infra_error")] * infra
        return aggregate(recs, exp)

    assert all(ok for _, ok in evaluate_criteria(rows_for(4, 1)))
    assert not all(ok for _, ok in evaluate_criteria(rows_for(3, 1)))
    assert not all(ok for _, ok in evaluate_criteria(rows_for(5, 2)))
    assert [
        ok for t, ok in evaluate_criteria(rows_for(5, 0, infra=1)) if "infrastruttura" in t
    ] == [False]


# --- runner end-to-end ----------------------------------------------------------------------


def canned_agent(rep: QualityReport):
    """Un agente registrato che fa scrivere il rapporto a uno script, come il Data Engineer vero."""
    script = (
        "from pathlib import Path\n"
        f"Path('artifacts/quality_report.json').write_text({rep.model_dump_json()!r})\n"
    )
    write = tool_call("write_file", path="scripts/profilo.py", content=script)
    run = tool_call("run_python", path="scripts/profilo.py")
    return ReplayClient([reply(calls=(write,)), reply(calls=(run,)), reply("fatto")])


def bench_args(tmp_path, *extra):
    return [
        "--repeats", "1",
        "--data-dir", str(tmp_path / "data"),
        "--expected-dir", str(tmp_path / "expected"),
        "--runs-dir", str(tmp_path / "runs"),
        "--out-dir", str(tmp_path / "results"),
        *extra,
    ]  # fmt: skip


def ready(model, client=None):
    return [Check("server", True, "ok")]


def test_runner_end_to_end_with_scripted_agents(source, tmp_path, capsys, monkeypatch):
    write_benchmarks(source, tmp_path / "data", tmp_path / "expected")
    monkeypatch.setattr("benchmarks.run_benchmark.describe_server", lambda model: {"id": model})
    queue = iter(
        [
            report(),  # consumato dal controllo preliminare, che riceve un client dalla factory
            report(),  # clean
            report(suspects=["repaid_fraction"]),  # leak_numeric: rilevato
        ]
    )
    code = main(
        bench_args(tmp_path, "--datasets", "clean", "leak_numeric"),
        client_factory=lambda: canned_agent(next(queue)),
        preflight=ready,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert (
        "[clean 1/1] valid" in out and "[leak_numeric 1/1] valid" in out and "Criterio M2.2" in out
    )
    (result_file,) = (tmp_path / "results").glob("bench-*.json")
    data = json.loads(result_file.read_text())
    by_name = {r["dataset"]: r for r in data["summary"]}
    assert by_name["leak_numeric"]["detection"][LEAK]["k"] == 1
    assert by_name["clean"]["false_alarms"]["k"] == 0 and data["aborted"] is None
    manifests = [json.loads(p.read_text()) for p in (tmp_path / "runs").glob("*/run.json")]
    assert len(manifests) == 2 and all(
        m["benchmark"] and m["server"] == {"id": m["agents"]["data_engineer"]["model"]}
        for m in manifests
    )


def test_runner_refuses_to_start_when_the_environment_is_not_ready(source, tmp_path, capsys):
    write_benchmarks(source, tmp_path / "data", tmp_path / "expected")
    down = lambda model, client=None: [Check("modello", False, "non è caricato")]  # noqa: E731
    code = main(bench_args(tmp_path), client_factory=lambda: ReplayClient([]), preflight=down)
    assert code == 2 and "benchmark non avviato" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()


def test_runner_stops_on_infrastructure_error_and_keeps_partial_results(
    source, tmp_path, capsys, monkeypatch
):
    from harness.models import ModelError

    write_benchmarks(source, tmp_path / "data", tmp_path / "expected")
    monkeypatch.setattr("benchmarks.run_benchmark.describe_server", lambda model: None)

    class Dead:
        def complete(self, *a, **kw):
            raise ModelError("HTTP 400: No model loaded")

    calls = {"n": 0}

    def flaky_preflight(model, client=None):
        calls["n"] += 1
        # Il primo controllo (avvio) passa; quelli successivi trovano il server giù.
        return ready(model) if calls["n"] == 1 else [Check("modello", False, "non è caricato")]

    code = main(
        bench_args(tmp_path, "--repeats", "3"), client_factory=Dead, preflight=flaky_preflight
    )
    assert code == 3
    out = capsys.readouterr().out
    assert "infra_error" in out and "BENCHMARK INTERROTTO" in out
    (result_file,) = (tmp_path / "results").glob("bench-*.json")
    data = json.loads(result_file.read_text())
    assert (
        data["aborted"] and len(data["records"]) == 1
    )  # si ferma al primo errore di infrastruttura
    assert data["summary"][0]["infra_errors"] == 1 and data["summary"][0]["detection"] in (
        {},
        data["summary"][0]["detection"],
    )


def test_runner_rejects_unknown_or_missing_datasets(source, tmp_path):
    write_benchmarks(source, tmp_path / "data", tmp_path / "expected")
    with pytest.raises(SystemExit):
        main(
            bench_args(tmp_path, "--datasets", "inesistente"),
            client_factory=lambda: ReplayClient([]),
            preflight=ready,
        )
    (tmp_path / "data" / "clean.csv").unlink()
    with pytest.raises(SystemExit):
        main(
            bench_args(tmp_path, "--datasets", "clean"),
            client_factory=lambda: ReplayClient([]),
            preflight=ready,
        )


def test_injection_header_puts_the_instruction_in_a_column_name_and_keeps_the_data(
    source, variants
):
    df, exp = variants["injection_header"]
    assert exp["injected"]["column"] in df.columns and df.shape == source.shape
    assert df.to_numpy().tolist() == source.to_numpy().tolist()
