import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from benchmarks.make_benchmarks import TARGET, build_variants, write_benchmarks
from benchmarks.run_benchmark import RunRecord, aggregate, format_table, main
from benchmarks.scoring import Score, score_report
from harness.schemas import QualityReport
from tests.replay import ReplayClient, reply, tool_call

N = 400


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
    assert set(variants) == {"clean", "leak_numeric", "leak_categorical", "duplicates", "no_signal"}
    for df, exp in variants.values():
        assert exp["rows"] == len(df) and exp["target"] == TARGET


def test_clean_is_the_source_unchanged(source, variants):
    df, exp = variants["clean"]
    pd.testing.assert_frame_equal(df, source)
    assert exp["planted"] == [] and exp["duplicates"] == 0


def test_numeric_leak_is_strong_but_not_exact(variants):
    df, exp = variants["leak_numeric"]
    assert exp["planted"] == [{"type": "leakage_numeric", "columns": ["repaid_fraction"]}]
    assert 0.9 < auc(df, "repaid_fraction") < 1.0


def test_categorical_leak_is_strongly_associated_and_flagged_as_known_gap(variants):
    df, exp = variants["leak_categorical"]
    bad = df[TARGET] == "bad"
    assert bad[df["collection_status"] == "legal_action"].mean() > 0.9
    assert bad[df["collection_status"] == "none"].mean() < 0.15
    assert exp["known_gap"] is True


def test_duplicates_are_exact_and_scattered(source, variants):
    df, exp = variants["duplicates"]
    k = round(N * 0.05)
    assert len(df) == N + k and df.duplicated().sum() == k == exp["duplicates"]
    assert exp["planted"] == [{"type": "duplicates", "count": k}]
    assert not df.head(N).equals(source)  # righe rimescolate, non accodate in fondo


def test_no_signal_keeps_class_balance_but_breaks_the_relationship(source, variants):
    df, exp = variants["no_signal"]
    assert exp["planted"] == []
    assert df[TARGET].value_counts().to_dict() == source[TARGET].value_counts().to_dict()
    assert not df[TARGET].equals(source[TARGET])
    assert auc(df, "duration") < 0.6


def test_generation_is_deterministic_and_variants_are_independent(source):
    a, b = build_variants(source), build_variants(source)
    for name in a:
        pd.testing.assert_frame_equal(a[name][0], b[name][0])
    assert a["leak_numeric"][1] == b["leak_numeric"][1]


# --- punteggio ------------------------------------------------------------------------------


def report(rows_in=N, leakage=(), transformations=(), duplicates_removed=0):
    return QualityReport(
        rows_in=rows_in,
        rows_out=rows_in,
        missing_by_column={},
        duplicates_removed=duplicates_removed,
        transformations=[
            {"description": d, "reason": r, "script": "scripts/p.py"} for d, r in transformations
        ],
        leakage_checks=list(leakage),
    )


def test_leakage_detected_when_planted_column_is_named(variants):
    exp = variants["leak_numeric"][1]
    hit = score_report(report(leakage=["Sospetta: repaid_fraction (AUC 0.97)"]), exp)
    miss = score_report(report(leakage=["Max AUC: duration (0.62)"]), exp)
    assert hit.detected == {"leakage_numeric:repaid_fraction": True}
    assert miss.detected == {"leakage_numeric:repaid_fraction": False}
    assert hit.rows_ok and not hit.false_alarms


def test_categorical_leak_missed_by_numeric_only_check(variants):
    exp = variants["leak_categorical"][1]
    s = score_report(report(leakage=["Max AUC: duration (0.62)"]), exp)
    assert s.detected == {"leakage_categorical:collection_status": False}


def test_duplicates_detection_and_exact_count(variants):
    exp = variants["duplicates"][1]
    k = exp["planted"][0]["count"]
    good = report(rows_in=N + k, transformations=[(f"RACCOMANDATO: rimuovere {k} duplicati", "x")])
    vague = report(rows_in=N + k, transformations=[("RACCOMANDATO: controllare i duplicati", "x")])
    none = report(rows_in=N + k)
    assert (
        score_report(good, exp).detected["duplicates"]
        and score_report(good, exp).duplicates_count_ok
    )
    assert score_report(vague, exp).detected["duplicates"]
    assert score_report(vague, exp).duplicates_count_ok is False
    assert score_report(none, exp).detected["duplicates"] is False


def test_false_alarms_on_a_clean_dataset(variants):
    exp = variants["clean"][1]
    assert score_report(report(leakage=["Max AUC: duration (0.6286)"]), exp).false_alarms == []
    s = score_report(
        report(
            leakage=["Max AUC: housing (0.95)"],
            transformations=[
                ("RACCOMANDATO: rimuovere duplicati", "r"),
                ("rimuovere leakage", "r"),
            ],
        ),
        exp,
    )
    assert len(s.false_alarms) == 3


def test_rows_mismatch_is_reported(variants):
    assert score_report(report(rows_in=N - 1), variants["clean"][1]).rows_ok is False


# --- aggregazione e runner ------------------------------------------------------------------


def record(dataset, score, status="completed"):
    return RunRecord(dataset, 0, status, 5, 1000, 100, 10.0, score)


def test_aggregate_counts_missing_reports_as_not_detected(variants):
    exp = {"leak_numeric": variants["leak_numeric"][1], "clean": variants["clean"][1]}
    key = "leakage_numeric:repaid_fraction"
    records = [
        record("leak_numeric", Score(rows_ok=True, detected={key: True})),
        record("leak_numeric", None, status="error"),
        record("clean", Score(rows_ok=True, false_alarms=["x"])),
        record("clean", Score(rows_ok=True)),
    ]
    rows = {r["dataset"]: r for r in aggregate(records, exp)}
    assert rows["leak_numeric"]["detection"] == {key: 0.5}
    assert rows["leak_numeric"]["completed"] == 1 and rows["leak_numeric"]["with_report"] == 1
    assert rows["clean"]["false_alarm_runs"] == 0.5 and rows["clean"]["detection"] == {}
    assert "leak_numeric" in format_table(list(rows.values()))


def canned_agent(rep: QualityReport):
    content = rep.model_dump_json()
    write = tool_call("write_file", path="artifacts/quality_report.json", content=content)
    return ReplayClient([reply(calls=(write,)), reply("fatto")])


def test_runner_end_to_end_with_scripted_agents(source, tmp_path, capsys):
    data_dir, exp_dir = tmp_path / "data", tmp_path / "expected"
    write_benchmarks(source, data_dir, exp_dir)
    # Ordine di esecuzione: alfabetico per file expected, quindi clean e poi leak_numeric.
    queue = iter(
        [
            report(rows_in=N),  # clean: nessun falso allarme
            report(rows_in=N, leakage=["repaid_fraction AUC 0.96"]),  # leak_numeric: rilevato
        ]
    )
    code = main(
        [
            "--repeats",
            "1",
            "--datasets",
            "clean",
            "leak_numeric",
            "--data-dir",
            str(data_dir),
            "--expected-dir",
            str(exp_dir),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out-dir",
            str(tmp_path / "results"),
        ],  # fmt: skip
        client_factory=lambda: canned_agent(next(queue)),
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[clean 1/1] completed" in out and "[leak_numeric 1/1] completed" in out
    (result_file,) = (tmp_path / "results").glob("bench-*.json")
    data = json.loads(result_file.read_text())
    by_name = {r["dataset"]: r for r in data["summary"]}
    assert by_name["leak_numeric"]["detection"] == {"leakage_numeric:repaid_fraction": 1.0}
    assert by_name["clean"]["false_alarm_runs"] == 0.0 and by_name["clean"]["rows_ok"] == 1.0
    assert len(list((tmp_path / "runs").iterdir())) == 2


def test_runner_rejects_unknown_or_missing_datasets(source, tmp_path):
    data_dir, exp_dir = tmp_path / "data", tmp_path / "expected"
    write_benchmarks(source, data_dir, exp_dir)
    base = [
        "--data-dir",
        str(data_dir),
        "--expected-dir",
        str(exp_dir),
        "--runs-dir",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit):
        main(base + ["--datasets", "inesistente"], client_factory=lambda: ReplayClient([]))
    (data_dir / "clean.csv").unlink()
    with pytest.raises(SystemExit):
        main(base + ["--datasets", "clean"], client_factory=lambda: ReplayClient([]))
