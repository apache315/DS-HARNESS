import json

from benchmarks.compare_m0 import compare, main
from tests.test_checks import metrics


def make_run(tmp_path, test=0.81, base_test=0.5, evals=1, report=True):
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "metrics.json").write_text(
        json.dumps(metrics(test=test, base_test=base_test, evals=evals))
    )
    if report:
        (art / "report.html").write_text("<p>ok</p>")
    return tmp_path


def test_inside_the_m0_interval_with_baseline_and_report_is_ok(tmp_path):
    c = compare(make_run(tmp_path))
    assert c.ok and "dentro" in c.lines[0]


def test_outside_the_interval_fails_and_too_high_hints_at_leakage(tmp_path):
    c = compare(make_run(tmp_path, test=0.95))
    assert not c.ok and "FUORI" in c.lines[0] and any("leakage" in x for x in c.lines)
    low = compare(make_run(tmp_path / "b", test=0.6)) if (tmp_path / "b").mkdir() is None else None
    assert not low.ok and not any("leakage" in x for x in low.lines)


def test_missing_report_or_multiple_test_evaluations_fail(tmp_path):
    assert not compare(make_run(tmp_path, report=False)).ok
    (tmp_path / "x").mkdir()
    assert not compare(make_run(tmp_path / "x", evals=2)).ok


def test_missing_metrics_is_reported(tmp_path):
    c = compare(tmp_path)
    assert not c.ok and "metrics.json assente" in c.lines[0]


def test_cli_exit_code(tmp_path):
    assert main([str(make_run(tmp_path))]) == 0
