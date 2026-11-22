import json

import numpy as np
import pandas as pd
import pytest

from harness.checks import check_narrative, check_predictions
from harness.decision import (
    PREDICTIONS,
    best_f1_threshold,
    expected_cost,
    min_cost_threshold,
    operating_points,
    write_decision,
)
from harness.run import Run
from tests.test_checks import BRIEF, by_name, frame, metrics, put, put_parquet
from tests.test_orchestrator import FIXTURES


@pytest.fixture
def scores():
    rng = np.random.default_rng(3)
    y = (rng.random(600) < 0.2).astype(int)
    p = np.clip(0.2 + 0.35 * y + rng.normal(0, 0.18, 600), 0, 1).round(3)  # pareggi voluti
    return y, p


def f1_at(y, p, t):
    flagged = p >= t
    tp = (flagged & (y == 1)).sum()
    return 2 * tp / (flagged.sum() + y.sum())


def test_best_f1_threshold_is_the_maximum_over_every_possible_threshold(scores):
    y, p = scores
    best = max(f1_at(y, p, t) for t in np.unique(p))
    assert f1_at(y, p, best_f1_threshold(y, p)) == pytest.approx(best)


def test_min_cost_threshold_minimises_the_expected_cost(scores):
    y, p = scores
    for fp, fn in [(1, 1), (1, 10), (5, 1)]:
        t = min_cost_threshold(y, p, fp, fn)
        cheapest = min(expected_cost(y, p, c, fp, fn) for c in [*np.unique(p), 1.1])
        assert expected_cost(y, p, t, fp, fn) == pytest.approx(cheapest)


def test_when_alarms_cost_too_much_nobody_is_flagged():
    y, p = np.array([0, 1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    assert min_cost_threshold(y, p, fp=10, fn=1) > 1  # ogni soglia porta un falso allarme
    assert min_cost_threshold(y, p, fp=1, fn=10) == 0.6


def test_operating_points_flag_the_asked_share(scores):
    y, p = scores
    points = operating_points(y, p)
    assert [pt.share for pt in points] == [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    assert all(pt.recall <= nxt.recall for pt, nxt in zip(points, points[1:], strict=False))
    assert points[0].precision > points[-1].precision


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def with_predictions(run, brief=None, shift=0.0):
    """Run con clean.parquet, brief, metrics e previsioni coerenti; `shift` altera metrics.json."""
    df = frame()
    put_parquet(run, df)
    put(run, "brief.json", brief or BRIEF)
    rng = np.random.default_rng(0)
    y = (df["y"] == "bad").astype(int).to_numpy()
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, len(y)), 0, 1)
    pred = pd.DataFrame({"split": df["split"], "y": y, "p": p})
    train, test = pred[pred["split"] == "train"], pred[pred["split"] == "test"]
    pd.concat([train, test]).to_parquet(run.artifacts_dir / PREDICTIONS)
    from sklearn.metrics import roc_auc_score

    put(run, "metrics.json", metrics(test=float(roc_auc_score(test["y"], test["p"])) + shift))
    return pred


def test_predictions_confirm_the_test_number(run):
    with_predictions(run)
    r = by_name(check_predictions(run))
    assert r["previsioni del test allineate a clean.parquet"].ok
    assert r["il numero del test viene dalle previsioni"].ok


def test_a_test_number_not_from_the_predictions_is_sent_back(run):
    with_predictions(run, shift=0.01)
    r = by_name(check_predictions(run))["il numero del test viene dalle previsioni"]
    assert not r.ok and r.severity == "blocker" and "metrics.json" in r.detail


def test_predictions_in_another_order_are_refused(run):
    with_predictions(run)
    path = run.artifacts_dir / PREDICTIONS
    df = pd.read_parquet(path)
    test = df[df["split"] == "test"].iloc[::-1]
    pd.concat([df[df["split"] == "train"], test]).to_parquet(path)
    r = by_name(check_predictions(run))["previsioni del test allineate a clean.parquet"]
    assert not r.ok and r.severity == "blocker"


def test_without_predictions_the_decision_point_is_missing_but_nothing_blocks(run):
    with_predictions(run)
    (run.artifacts_dir / PREDICTIONS).unlink()
    [r] = check_predictions(run)
    assert not r.ok and r.severity == "major"
    assert write_decision(run) is None


def test_a_threshold_chosen_by_the_script_on_the_test_is_flagged_and_not_shown(run):
    with_predictions(run)
    m = json.loads((run.artifacts_dir / "metrics.json").read_text())
    m["secondary"] = {"average_precision": 0.5, "best_threshold": 0.2, "f1_max": 0.51}
    put(run, "metrics.json", m)
    r = by_name(check_predictions(run))["nessuna soglia scelta dallo script"]
    assert not r.ok and r.severity == "minor" and "best_threshold, f1_max" in r.detail


def test_no_decision_rule_gives_the_table_only(run):
    with_predictions(run)
    d = write_decision(run)
    assert d.chosen is None and d.rows_oof == 140 and len(d.points) == 6
    assert json.loads((run.artifacts_dir / "decision.json").read_text())["chosen"] is None


def test_the_chosen_threshold_comes_from_the_train_and_is_applied_once_to_the_test(run):
    pred = with_predictions(run, brief={**BRIEF, "decision": "f1"})
    d = write_decision(run)
    train = pred[pred["split"] == "train"]
    assert d.chosen.threshold == pytest.approx(
        best_f1_threshold(train["y"].to_numpy(), train["p"].to_numpy()), abs=1e-4
    )
    lo, hi = d.chosen.test_recall_ci
    assert lo <= d.chosen.test_recall <= hi


def test_costs_choose_the_cheapest_threshold(run):
    costs = {"false_positive": 1, "false_negative": 20}
    pred = with_predictions(run, brief={**BRIEF, "decision": "costs", "costs": costs})
    d = write_decision(run)
    train = pred[pred["split"] == "train"]
    y, p = train["y"].to_numpy(), train["p"].to_numpy()
    assert d.chosen.rule == "costs"
    assert d.chosen.oof_cost == pytest.approx(
        expected_cost(y, p, min_cost_threshold(y, p, 1, 20), 1, 20), abs=1e-4
    )


def test_a_stale_decision_is_removed_when_the_predictions_go(run):
    with_predictions(run)
    write_decision(run)
    (run.artifacts_dir / PREDICTIONS).unlink()
    write_decision(run)
    assert not (run.artifacts_dir / "decision.json").exists()


def test_the_reporter_may_cite_the_decision_numbers(run):
    with_predictions(run, brief={**BRIEF, "decision": "f1"})
    d = write_decision(run)
    text = f"Segnalando i casi sopra {d.chosen.threshold:.2f} si trovano i più a rischio."
    put(run, "narrative.json", {"risposta": text, "note": []})
    assert check_narrative(run)[0].ok
