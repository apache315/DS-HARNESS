"""Cassetta degli attrezzi (P.1): le regole scattano quando devono e lo script le rispetta."""

import json

import numpy as np
import pandas as pd
import pytest

from harness.checks import blockers, check_procedure, run_checks
from harness.orchestrator import _profile_reference, _reference
from harness.run import Run
from harness.sandbox import sandbox_available
from harness.schemas import Brief, Metrics
from harness.toolbox import (
    PARAMS,
    compile_model_script,
    decide,
    extreme_columns,
    load_toolbox,
    write_toolbox,
)
from tests.test_pipeline_e2e import dataset  # noqa: F401  fixture del CSV
from tests.test_reference_scripts import CSV_NAME, REFERENCE, execute, prepare_script

BINARY = Brief(question="?", task_type="classification", target="y", positive_class="1",
               success_metric="roc_auc")  # fmt: skip


def table(n: int, positives: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "amount": rng.lognormal(7, 0.6, n).round(2),
            "age": rng.integers(18, 80, n),
            "kind": rng.choice(["a", "b", "c"], n),
            "y": np.where(rng.random(n) < positives, "1", "0"),
        }
    )


def test_rare_positives_keep_natural_probabilities_and_say_why():
    t = decide(table(5_000, 0.03), BINARY, "binary", "random", None)
    assert t.imbalanced and t.prevalence < 0.1 and t.cv_repeats == 1
    text = " ".join(t.sentences)
    assert "probabilità restano quelle naturali" in text and "precisione media" in text
    balanced = decide(table(5_000, 0.3), BINARY, "binary", "random", None)
    assert not balanced.imbalanced and "nessuna correzione" in " ".join(balanced.sentences)


def test_few_rows_repeat_the_cross_validation_only_with_a_random_split():
    assert decide(table(700, 0.3), BINARY, "binary", "random", None).cv_repeats == 5
    assert decide(table(700, 0.3), BINARY, "binary", "time", "age").cv_repeats == 1
    assert decide(table(700, 0.3), BINARY, "binary", "group", "kind").cv_repeats == 1
    assert decide(table(2_500, 0.3), BINARY, "binary", "random", None).cv_repeats == 1


def test_far_values_are_found_and_heavy_tails_are_not():
    df = table(1_000, 0.3)
    assert extreme_columns(df.drop(columns="y")) == []  # lognormale: code lunghe, ma vere
    rng = np.random.default_rng(1)
    rows = rng.choice(len(df), 20, replace=False)
    df.loc[rows, "amount"] = df["amount"].iloc[rows] * rng.uniform(20, 100, 20)
    found = extreme_columns(df.drop(columns="y"))
    assert [e.column for e in found] == ["amount"] and found[0].share >= 0.005
    t = decide(df, BINARY, "binary", "random", None)
    assert t.robust_scaling and "amount" in t.sentences[-1] and "Nessuna riga" in t.sentences[-1]


def test_the_time_column_and_the_target_are_never_checked_for_far_values():
    df = table(1_000, 0.3)
    df["when"] = np.r_[np.arange(999), 10**9]  # un salto nel tempo non è un valore anomalo
    assert not decide(df, BINARY, "binary", "time", "when").robust_scaling


def test_no_random_forest_on_big_tables():
    regression = Brief(question="?", task_type="regression", target="y", success_metric="r2")
    df = table(50_001, 0.3).assign(y=lambda d: d["amount"] * 2)
    t = decide(df, regression, "regression", "random", None)
    assert t.candidates == ["ridge", "hist_gradient_boosting"] and t.prevalence is None


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_every_model_script_has_the_line_the_harness_compiles(kind):
    source = (REFERENCE / f"modello_{kind}.py").read_text(encoding="utf-8")
    assert sum(line.startswith(PARAMS) for line in source.splitlines()) == 1
    t = decide(table(700, 0.3), BINARY, "binary", "random", None)
    t = t.model_copy(update={"robust_scaling": True})
    compiled = compile_model_script(source, t)
    assert "REPEATS, ROBUST = 5, True  # scelti dall'harness" in compiled
    assert PARAMS not in compiled
    assert '"procedure": {"cv_folds": 5, "cv_repeats": REPEATS' in compiled


def _run_with(tmp_path, df: pd.DataFrame) -> Run:
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    run = Run.create(csv, base=tmp_path / "runs", run_id="t")
    (run.artifacts_dir / "brief.json").write_text(BINARY.model_dump_json())
    df = df.assign(split=["train"] * (len(df) - 300) + ["test"] * 300)
    df.to_parquet(run.artifacts_dir / "clean.parquet")
    report = {"schema_version": 1, "rows_in": len(df), "rows_out": len(df),
              "duplicates_found": 0, "duplicates_removed": 0, "missing_by_column": {},
              "transformations": [], "leakage_checks": [],
              "split": {"kind": "random", "column": None, "stratified_by": "y", "seed": 42,
                        "test_fraction": 0.3,
              "n_train": len(df) - 300, "n_test": 300}}  # fmt: skip
    (run.artifacts_dir / "quality_report.json").write_text(json.dumps(report))
    return run


def _metrics(repeats: int, robust: bool) -> dict:
    return {
        "schema_version": 1, "metric": "roc_auc", "seed": 42,
        "baseline": {"name": "majority_class", "cv_mean": 0.5, "test": 0.5},
        "models": [{"name": "logistic", "hyperparameters": {}, "cv_mean": 0.7, "cv_std": 0.01}],
        "best_model": "logistic", "test": {"model": "logistic", "value": 0.7},
        "test_evaluations": 1,
        "procedure": {"cv_folds": 5, "cv_repeats": repeats, "robust_scaling": robust},
    }  # fmt: skip


def test_the_harness_writes_the_choices_and_checks_the_script_followed_them(tmp_path):
    run = _run_with(tmp_path, table(1_000, 0.3))
    written = write_toolbox(run)
    assert written == load_toolbox(run) and written.cv_repeats == 5
    Metrics.model_validate(_metrics(5, False))
    (run.artifacts_dir / "metrics.json").write_text(json.dumps(_metrics(5, False)))
    (run.scripts_dir / "modello.py").write_text("cands = {'rf': RandomForestClassifier()}\n")
    results = check_procedure(run)
    assert len(results) == 2 and all(r.ok for r in results)

    (run.artifacts_dir / "metrics.json").write_text(json.dumps(_metrics(1, False)))
    (run.scripts_dir / "modello.py").write_text("LogisticRegression(class_weight='balanced')\n")
    procedure, natural = check_procedure(run)
    assert not procedure.ok and "`REPEATS, ROBUST = 5, False`" in procedure.detail
    assert not natural.ok and "class_weight" in natural.detail
    assert {procedure.severity, natural.severity} == {"major"}


def test_class_weight_none_is_not_a_rebalancing(tmp_path):
    run = _run_with(tmp_path, table(1_000, 0.3))
    assert write_toolbox(run) is not None
    (run.artifacts_dir / "metrics.json").write_text(json.dumps(_metrics(5, False)))
    (run.scripts_dir / "modello.py").write_text("LogisticRegression(class_weight=None)\n")
    results = check_procedure(run)
    assert len(results) == 2 and all(r.ok for r in results)


def test_without_choices_nothing_is_checked(tmp_path):
    run = _run_with(tmp_path, table(1_000, 0.3))
    (run.artifacts_dir / "metrics.json").write_text(json.dumps(_metrics(1, False)))
    assert check_procedure(run) == []


@pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
def test_the_compiled_model_script_follows_the_choices_in_the_sandbox(dataset, tmp_path):  # noqa: F811
    """Dati piccoli con valori lontanissimi: CV ripetuta e quantili, poi le verifiche passano."""
    df = pd.read_csv(dataset)
    rng = np.random.default_rng(2)
    rows = rng.choice(len(df), 15, replace=False)
    df.loc[rows, "amount"] = df["amount"].iloc[rows] * 80
    data = tmp_path / CSV_NAME
    df.to_csv(data, index=False)
    run = Run.create(data, base=tmp_path / "runs", run_id="p1")
    brief = {"question": "?", "task_type": "classification", "target": "class",
             "positive_class": "bad", "success_metric": "roc_auc", "threshold": 0.7}  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    execute(run, "profilo.py", _profile_reference(run))
    execute(run, "prepara.py", prepare_script())
    toolbox = write_toolbox(run)
    assert toolbox.cv_repeats == 5 and [e.column for e in toolbox.extreme] == ["amount"]
    assert toolbox.candidates == ["logistic", "hist_gradient_boosting", "random_forest"]
    kind, script = _reference(run)
    execute(run, "modello.py", script, timeout=240)
    metrics = Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    assert metrics.procedure.cv_repeats == 5 and metrics.procedure.robust_scaling
    assert {m.name for m in metrics.models} == set(toolbox.candidates)
    assert all(r.ok for r in check_procedure(run))
    model = run_checks(run, "model")
    assert not blockers(model), [r for r in model if not r.ok]
