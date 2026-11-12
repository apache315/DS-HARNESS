import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness.checks import (
    blockers,
    check_brief,
    check_metrics,
    check_report,
    check_scripts,
    check_split,
    run_checks,
    write_checks,
)
from harness.run import Run

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def put(run, name, obj):
    (run.artifacts_dir / name).write_text(json.dumps(obj))


def by_name(results):
    return {r.name: r for r in results}


BRIEF = {
    "question": "Chi non paga?",
    "task_type": "classification",
    "target": "y",
    "positive_class": "bad",
    "success_metric": "roc_auc",
    "threshold": 0.75,
}


def quality(rows_out=200, n_train=140, n_test=60, scripts=("scripts/p.py",), seed=42):
    return {
        "rows_in": rows_out,
        "rows_out": rows_out,
        "missing_by_column": {},
        "duplicates_found": 0,
        "duplicates_removed": 0,
        "transformations": [{"description": "d", "reason": "r", "script": s} for s in scripts],
        "leakage_checks": [],
        "split": {
            "seed": seed,
            "test_fraction": 0.3,
            "stratified_by": "y",
            "n_train": n_train,
            "n_test": n_test,
        },
    }


def metrics(
    best_cv=0.78, baseline_cv=0.5, evals=1, metric="roc_auc", seed=42, test=0.8123, base_test=0.5
):
    return {
        "metric": metric,
        "seed": seed,
        "baseline": {"name": "dummy", "cv_mean": baseline_cv, "test": base_test},
        "models": [
            {"name": "logistic", "hyperparameters": {"C": 1}, "cv_mean": best_cv, "cv_std": 0.02}
        ],
        "best_model": "logistic",
        "test": {"model": "logistic", "value": test, "ci_low": 0.75, "ci_high": 0.86},
        "test_evaluations": evals,
    }


def frame(n=200, pos=0.3, test_share=0.3):
    rng = np.random.default_rng(1)
    y = np.array(["bad"] * int(n * pos) + ["good"] * (n - int(n * pos)))
    split = np.empty(n, dtype=object)
    for cls in ("bad", "good"):
        idx = np.flatnonzero(y == cls)
        cut = int(len(idx) * test_share)
        split[idx[:cut]] = "test"
        split[idx[cut:]] = "train"
    return pd.DataFrame({"x": rng.normal(size=n), "y": y, "split": split})


def put_parquet(run, df):
    df.to_parquet(run.artifacts_dir / "clean.parquet")


# --- brief ----------------------------------------------------------------------------------


def test_brief_checks(run):
    assert not check_brief(run)[0].ok  # assente
    put(run, "brief.json", BRIEF)
    r = by_name(check_brief(run))
    assert all(c.ok for c in r.values())
    put(run, "brief.json", {**BRIEF, "target": None, "threshold": None})
    r = by_name(check_brief(run))
    assert (
        not r["brief: target dichiarato"].ok and r["brief: target dichiarato"].severity == "blocker"
    )
    assert not r["brief: soglia di successo fissata"].ok
    assert r["brief: soglia di successo fissata"].severity == "major"


# --- split ----------------------------------------------------------------------------------


def good_split_run(run):
    put(run, "brief.json", BRIEF)
    put(run, "quality_report.json", quality())
    put_parquet(run, frame())


def test_good_split_passes_everything(run):
    good_split_run(run)
    results = check_split(run)
    assert results and all(r.ok for r in results), [r for r in results if not r.ok]


def test_missing_or_broken_split_files(run):
    assert check_split(run)[0].severity == "blocker" and not check_split(run)[0].ok
    put_parquet(run, frame().drop(columns="split"))
    assert "colonna split presente" in by_name(check_split(run))
    put_parquet(run, frame().assign(split="train"))
    r = by_name(check_split(run))["split con valori train e test"]
    assert not r.ok and r.severity == "blocker"


def test_identical_rows_in_train_and_test_are_a_blocker(run):
    good_split_run(run)
    df = frame()
    leaked = df[df["split"] == "train"].iloc[[0, 1]].assign(split="test")
    put_parquet(run, pd.concat([df, leaked], ignore_index=True))
    r = by_name(check_split(run))["nessuna riga identica tra train e test"]
    assert not r.ok and r.severity == "blocker" and "2 righe" in r.detail


def test_split_fraction_stratification_and_report_consistency(run):
    good_split_run(run)
    put_parquet(run, frame(test_share=0.02))
    r = by_name(check_split(run))
    assert not r["quota del test ragionevole"].ok
    # Test composto quasi solo da classe 'bad': stratificazione violata.
    df = frame()
    df.loc[df["y"] == "bad", "split"] = "test"
    df.loc[df["y"] == "good", "split"] = "train"
    df.loc[df.index[df["y"] == "good"][:20], "split"] = "test"
    put_parquet(run, df)
    assert not by_name(check_split(run))["split stratificato sul target"].ok
    put(run, "quality_report.json", quality(rows_out=199))
    put_parquet(run, frame())
    r = by_name(check_split(run))
    assert not r["rows_out coerente con clean.parquet"].ok
    put(run, "quality_report.json", quality(n_train=100, n_test=100))
    assert not by_name(check_split(run))["split documentato nel rapporto"].ok


def test_target_missing_in_parquet_is_a_blocker(run):
    good_split_run(run)
    put_parquet(run, frame().rename(columns={"y": "altro"}))
    r = by_name(check_split(run))["target presente in clean.parquet"]
    assert not r.ok and r.severity == "blocker"


# --- script citati --------------------------------------------------------------------------


def test_cited_scripts_must_exist_and_have_run_successfully(run):
    put(
        run,
        "quality_report.json",
        quality(scripts=("scripts/ok.py", "scripts/falliti.py", "scripts/manca.py")),
    )
    for name in ("ok.py", "falliti.py"):
        (run.scripts_dir / name).write_text("print(1)")
    run.log("script_run", script="scripts/ok.py", exit_code=0, timed_out=False)
    run.log("script_run", script="scripts/falliti.py", exit_code=1, timed_out=False)
    r = by_name(check_scripts(run))
    assert r["script citato eseguito: scripts/ok.py"].ok
    assert r["script citato eseguito: scripts/falliti.py"].detail == "mai eseguito con esito 0"
    assert r["script citato eseguito: scripts/manca.py"].detail == "script mancante"


# --- metriche -------------------------------------------------------------------------------


def test_metrics_checks_pass_for_a_sound_result(run):
    put(run, "brief.json", BRIEF)
    put(run, "quality_report.json", quality())
    put(run, "metrics.json", metrics())
    results = check_metrics(run)
    assert all(r.ok for r in results) and len(results) == 5


@pytest.mark.parametrize(
    ("override", "failing", "severity"),
    [
        ({"evals": 2}, "test set usato una sola volta", "blocker"),
        ({"best_cv": 0.45}, "il modello scelto batte la baseline in CV", "major"),
        ({"metric": "accuracy"}, "metrica uguale a quella del brief", "major"),
        ({"seed": 7}, "seed coerente con lo split", "major"),
    ],
)
def test_metrics_problems_are_detected_with_their_severity(run, override, failing, severity):
    put(run, "brief.json", BRIEF)
    put(run, "quality_report.json", quality())
    put(run, "metrics.json", metrics(**override))
    bad = [r for r in check_metrics(run) if not r.ok]
    assert [r.name for r in bad] == [failing] and bad[0].severity == severity


def test_missing_or_invalid_metrics_is_a_blocker(run):
    assert blockers(check_metrics(run))
    put(run, "metrics.json", {"metric": "roc_auc"})
    assert blockers(check_metrics(run))


# --- report ---------------------------------------------------------------------------------


def test_report_must_exist_and_quote_the_metrics(run):
    assert blockers(check_report(run))
    put(run, "metrics.json", metrics())
    (run.artifacts_dir / "report.html").write_text("<html><body><p>Risultati</p></body></html>")
    r = by_name(check_report(run))
    assert r["report.html presente"].ok and not r["il report cita la baseline"].ok
    assert not r["il report riporta il valore: test del modello scelto"].ok
    html = "<h1>Esito</h1><p>La <b>baseline</b> fa 0.500; logistic ottiene 0.812 sul test.</p>"
    (run.artifacts_dir / "report.html").write_text(f"<html><body>{html}</body></html>")
    assert all(r.ok for r in check_report(run))


# --- registro ---------------------------------------------------------------------------------


def test_write_checks_writes_a_full_copy_and_run_checks_dispatches(run):
    put(run, "brief.json", BRIEF)
    plan = run_checks(run, "plan")
    write_checks(run, {"plan": plan, "model": check_metrics(run)})
    data = json.loads((run.artifacts_dir / "checks.json").read_text())
    assert set(data["stages"]) == {"plan", "model"}
    assert (
        data["stages"]["plan"][0]["name"] == "brief valido"
        and data["stages"]["plan"][0]["ok"] is True
    )
    assert data["stages"]["model"][0]["ok"] is False
    write_checks(run, {"plan": []})  # la copia viene riscritta per intero, non unita
    assert json.loads((run.artifacts_dir / "checks.json").read_text()) == {"stages": {"plan": []}}
