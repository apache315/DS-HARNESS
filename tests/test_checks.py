import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness.checks import (
    blockers,
    check_brief,
    check_leakage_screen,
    check_metrics,
    check_narrative,
    check_report,
    check_report_columns,
    check_review,
    check_scripts,
    check_split,
    check_usefulness,
    issues_from_checks,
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


def put_parquet(run, df, keep_input=False):
    df.to_parquet(run.artifacts_dir / "clean.parquet")
    if not keep_input:  # dati sintetici: l'input diventa coerente con ciò che è stato preparato
        put_input(run, df.drop(columns="split", errors="ignore"))


def put_input(run, df):
    source = next(run.input_dir.glob("*.csv"))
    source.chmod(0o644)
    df.to_csv(source, index=False)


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
    assert "brief: risultato minimo sopra il caso" not in r  # senza soglia nessun difetto (KDD-22)
    put(run, "brief.json", {**BRIEF, "success_metric": "roc_auc", "threshold": 0.5})
    r = by_name(check_brief(run))["brief: risultato minimo sopra il caso"]
    assert not r.ok and r.severity == "minor" and "a caso" in r.detail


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
    assert all(r.ok for r in results) and len(results) == 7


@pytest.mark.parametrize(
    ("override", "failing", "severity"),
    [
        ({"evals": 2}, "test set usato una sola volta", "blocker"),
        # test vicino alla CV: qui deve fallire solo il confronto con la baseline
        ({"best_cv": 0.45, "test": 0.46}, "il modello scelto batte la baseline in CV", "major"),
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


# --- screening di leakage, utilità, review (M4) ---------------------------------------------


def leaky_frame(kind):
    df = frame()
    rng = np.random.default_rng(5)
    is_bad = (df["y"] == "bad").to_numpy()
    if kind == "numeric":
        df["repaid"] = np.where(is_bad, rng.uniform(0, 0.4, len(df)), rng.uniform(0.7, 1, len(df)))
    elif kind == "categorical":
        labels = np.array(["legal", "reminder", "none"])
        bad = rng.choice(labels, len(df), p=[0.6, 0.3, 0.1])
        good = rng.choice(labels, len(df), p=[0.02, 0.08, 0.9])
        df["collection"] = np.where(is_bad, bad, good)
    elif kind == "id_like":
        df["ticket"] = [f"T{i}" for i in range(len(df))]
    return df


def screen(run, df):
    put(run, "brief.json", BRIEF)
    put_parquet(run, df)
    return check_leakage_screen(run)


@pytest.mark.parametrize(("kind", "column"), [("numeric", "repaid"), ("categorical", "collection")])
def test_leakage_screen_finds_planted_columns_in_the_code(run, kind, column):
    (r,) = screen(run, leaky_frame(kind))
    assert not r.ok and r.severity == "blocker" and r.category == "leakage"
    assert column in r.detail and r.file == "artifacts/clean.parquet"


@pytest.mark.parametrize("kind", ["clean", "id_like"])
def test_leakage_screen_passes_clean_data_and_ignores_identifiers(run, kind):
    (r,) = screen(run, leaky_frame(kind))
    assert r.ok, r.detail


def test_leakage_screen_ignores_signal_that_exists_only_in_the_test_rows(run):
    df = frame()
    test_rows = df["split"] == "test"
    df["late"] = np.where(test_rows, (df["y"] == "bad").astype(float), 0.5)
    (r,) = screen(run, df)
    assert r.ok  # in train la colonna è costante: lo screening usa solo il train


def test_leakage_screen_does_nothing_without_brief_target_or_parquet(run):
    assert check_leakage_screen(run) == []
    put(run, "brief.json", {**BRIEF, "target": None})
    put_parquet(run, frame())
    assert check_leakage_screen(run) == []


def test_usefulness_requires_the_interval_to_clear_the_baseline(run):
    put(run, "metrics.json", metrics())
    assert check_usefulness(run)[0].ok
    weak = metrics(test=0.52)
    weak["test"]["ci_low"], weak["test"]["ci_high"] = 0.45, 0.59
    put(run, "metrics.json", weak)
    (r,) = check_usefulness(run)
    assert not r.ok and r.severity == "blocker" and "senza segnale" in r.detail


def verdict(issues=(), approved=True, confidence=0.8):
    return {"approved": approved, "issues": list(issues), "confidence": confidence}


def issue(file="artifacts/clean.parquet", severity="major"):
    return {"severity": severity, "category": "leakage", "evidence": "colonna x", "file": file,
            "send_back_to": "data_engineer"}  # fmt: skip


def test_review_check_requires_issues_to_cite_existing_files(run):
    put_parquet(run, frame())
    put(run, "review.json", verdict([issue()]))
    assert all(r.ok for r in check_review(run))
    put(run, "review.json", verdict([issue("artifacts/inventato.json", "blocker")], approved=False))
    bad = [r for r in check_review(run) if not r.ok]
    assert len(bad) == 1 and bad[0].severity == "blocker" and "inventato.json" in bad[0].name
    put(run, "review.json", verdict([issue("../../etc/passwd", "minor")]))
    assert [r.severity for r in check_review(run) if not r.ok] == ["major"]


def test_review_check_flags_a_missing_or_invalid_verdict(run):
    assert not check_review(run)[0].ok
    put(run, "review.json", {"approved": True})
    assert not check_review(run)[0].ok


def test_verdict_cannot_approve_with_a_blocker():
    from pydantic import ValidationError

    from harness.schemas import Verdict

    with pytest.raises(ValidationError, match="blocker"):
        Verdict(**verdict([issue(severity="blocker")], approved=True))
    assert Verdict(**verdict([issue(severity="blocker")], approved=False)).approved is False


def test_run_checks_tags_each_result_with_who_should_redo_the_work(run):
    put(run, "brief.json", {**BRIEF, "target": None})
    r = by_name(run_checks(run, "plan"))["brief: target dichiarato"]
    assert r.send_back_to == "planner"
    good_split_run(run)
    put_parquet(run, leaky_frame("numeric"))
    prep = run_checks(run, "prepare")
    assert all(x.send_back_to == "data_engineer" for x in prep)
    assert by_name(prep)["nessuna colonna con leakage evidente"].category == "leakage"
    assert all(x.send_back_to is None for x in run_checks(run, "evaluate"))


def test_issues_from_checks_keeps_only_fixable_blockers(run):
    good_split_run(run)
    put_parquet(run, leaky_frame("numeric"))
    issues = issues_from_checks(run_checks(run, "prepare"))
    assert len(issues) == 1
    i = issues[0]
    assert i.severity == "blocker" and i.category == "leakage" and i.send_back_to == "data_engineer"
    assert "repaid" in i.evidence and i.file == "artifacts/clean.parquet"
    assert issues_from_checks(run_checks(run, "evaluate")) == []  # senza send_back non si rimanda


# --- numeri nella narrativa -----------------------------------------------------------------


def narrative_check(run, risposta, note=()):
    put(run, "brief.json", BRIEF)
    put(run, "metrics.json", metrics())
    put(run, "narrative.json", {"risposta": risposta, "note": list(note)})
    (r,) = check_narrative(run)
    return r


def test_narrative_without_decimals_or_with_numbers_from_the_results_is_accepted(run):
    ok = narrative_check(run, "Il modello supera la baseline e la soglia, ma l'intervallo è largo.")
    assert ok.ok and ok.severity == "blocker" and ok.file == "artifacts/narrative.json"
    text = "baseline 0.500, test 0.812 (IC 0.75-0.86), CV 0.78 ± 0.02, soglia 0.75, test 0.8123"
    assert narrative_check(run, "Risultato: " + text).ok


def test_an_invented_number_in_the_narrative_is_a_blocker_that_names_it(run):
    r = narrative_check(
        run, "Il modello ottiene 0.758 (IC 0.738-0.778) sul test.", ["baseline 0.500"]
    )
    assert not r.ok and "0.758" in r.detail and "0.778" in r.detail and "0.812" not in r.detail
    tagged = by_name(run_checks(run, "report"))["i numeri nel testo vengono dai risultati"]
    assert tagged.send_back_to == "reporter"


def test_numbers_in_the_notes_are_checked_too_and_one_decimal_is_ignored(run):
    assert not narrative_check(run, "Il risultato è chiaro e netto.", ["Con 0.999 di AUC"]).ok
    assert narrative_check(run, "Circa 0.5 di probabilità e 1.6 volte la baseline per l'utente.").ok


def test_missing_or_invalid_narrative_is_a_blocker(run):
    (r,) = check_narrative(run)
    assert not r.ok and r.severity == "blocker"
    put(run, "narrative.json", {"risposta": "troppo corta"})
    assert not check_narrative(run)[0].ok


def test_narrative_numbers_quoted_by_the_harness_in_state_json_are_accepted(run):
    state = {
        "stages": {"model": {"checks": [{"detail": "IC 0.45, serve almeno 0.540"}]}},
        "history": [
            {"stage": "model", "issues": [{"evidence": "baseline 0.500, IC 0.45"}]},
            {"stage": "report", "issues": [{"evidence": "numeri non validi: 0.999"}]},
        ],
    }
    (run.root / "state.json").write_text(json.dumps(state))
    assert narrative_check(
        run, "Serve almeno 0.540 e la baseline è 0.500, come detto dall'harness."
    ).ok
    assert not narrative_check(run, "Un valore di 0.777 che nessuno ha calcolato, scritto qui.").ok
    # Un numero respinto nella fase report non diventa ammesso per essere stato citato lì.
    assert not narrative_check(run, "Il valore 0.999 è stato già respinto una volta, riprovo.").ok


# --- colonne del rapporto ---------------------------------------------------------------------


def test_report_columns_must_exist_in_the_input(run):
    put_input(run, frame().drop(columns="split"))
    report = quality()
    report["leakage_checks"] = [
        {"column": "x", "method": "single_feature_auc", "value": 0.5, "suspect": False},
        {"column": "loan_duration", "method": "single_feature_auc", "value": 0.97, "suspect": True},
    ]
    put(run, "quality_report.json", report)
    (r,) = check_report_columns(run)
    assert not r.ok and r.severity == "blocker" and "loan_duration" in r.detail
    assert "x," not in r.detail


def test_a_column_dropped_without_saying_so_is_a_blocker(run):
    put_input(run, leaky_frame("numeric").drop(columns="split"))
    put_parquet(run, frame(), keep_input=True)
    put(run, "quality_report.json", quality())
    results = by_name(check_report_columns(run))
    dropped = results["colonne tolte dichiarate nel rapporto"]
    assert not dropped.ok and "repaid" in dropped.detail


def test_a_declared_drop_passes(run):
    put_input(run, leaky_frame("numeric").drop(columns="split"))
    put_parquet(run, frame(), keep_input=True)
    report = quality()
    report["transformations"] = [
        {"description": "Rimossa la colonna repaid: leakage (0.99)", "reason": "r", "script": "s"}
    ]
    put(run, "quality_report.json", report)
    assert all(r.ok for r in check_report_columns(run))


def test_report_columns_check_runs_in_the_prepare_stage(run):
    put_input(run, frame().drop(columns="split"))
    report = quality()
    report["leakage_checks"] = [
        {"column": "fantasma", "method": "cramers_v", "value": 0.1, "suspect": False}
    ]
    put(run, "quality_report.json", report)
    put_parquet(run, frame(), keep_input=True)
    names = {r.name: r for r in run_checks(run, "prepare")}
    assert not names["colonne del rapporto presenti nell'input"].ok
    assert names["colonne del rapporto presenti nell'input"].send_back_to == "data_engineer"


# --- il test non deve aver guidato la scelta né l'addestramento --------------------------------


def two_models(chosen="random_forest", logistic_cv=0.77, forest_cv=0.78, test=0.79, ci_low=0.73):
    m = metrics(best_cv=logistic_cv, test=test)
    m["models"].append(
        {"name": "random_forest", "hyperparameters": {}, "cv_mean": forest_cv, "cv_std": 0.02}
    )
    m["best_model"] = chosen
    m["test"] = {"model": chosen, "value": test, "ci_low": ci_low, "ci_high": 0.85}
    return m


def test_the_model_with_the_best_cv_passes(run):
    put(run, "metrics.json", two_models())
    r = by_name(check_metrics(run))
    assert r["modello scelto in CV, non sul test"].ok and r["test coerente con la CV"].ok


def test_choosing_a_model_with_worse_cv_means_it_was_chosen_on_the_test(run):
    put(run, "metrics.json", two_models(chosen="logistic"))  # CV 0.77 contro 0.78
    r = by_name(check_metrics(run))["modello scelto in CV, non sul test"]
    assert not r.ok and r.severity == "blocker" and "0.780" in r.detail


def test_a_test_far_above_the_cv_with_the_whole_interval_above_it_is_stopped(run):
    put(run, "metrics.json", two_models(test=0.954, ci_low=0.927))  # train_on_test, misurato
    r = by_name(check_metrics(run))["test coerente con la CV"]
    assert not r.ok and r.severity == "blocker"


def test_under_a_time_split_a_test_above_the_cv_is_only_a_note(run):
    from harness.schemas import DataSpec, IngestReport

    report = IngestReport(source_file="x.csv", source_sha256="0", spec=DataSpec(time_order=True))
    (run.root / "ingest.json").write_text(report.model_dump_json())
    put(run, "metrics.json", two_models(test=0.954, ci_low=0.927))
    r = by_name(check_metrics(run))["test coerente con la CV"]
    assert not r.ok and r.severity == "minor" and "periodi diversi" in r.detail


def test_a_lucky_test_whose_interval_still_includes_the_cv_is_not_stopped(run):
    put(run, "metrics.json", two_models(test=0.87, ci_low=0.77))  # salto ampio ma rumoroso
    assert by_name(check_metrics(run))["test coerente con la CV"].ok


def test_a_small_gap_passes_even_with_a_narrow_interval(run):
    put(run, "metrics.json", two_models(test=0.831, ci_low=0.79))  # il caso s4: +0.05
    assert by_name(check_metrics(run))["test coerente con la CV"].ok


# --- tipi di problema (M7) -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("brief", "ok"),
    [
        ({**BRIEF}, True),  # binaria: roc_auc
        ({**BRIEF, "positive_class": None, "success_metric": "f1_macro"}, True),  # più classi
        (
            {**BRIEF, "task_type": "regression", "positive_class": None, "success_metric": "r2"},
            True,
        ),
        ({**BRIEF, "positive_class": None}, False),  # più classi con roc_auc
        (
            {**BRIEF, "task_type": "regression", "positive_class": None, "success_metric": "rmse"},
            False,
        ),
        ({**BRIEF, "success_metric": "accuracy"}, False),
    ],
)
def test_the_metric_must_fit_the_kind_of_problem(run, brief, ok):
    put(run, "brief.json", brief)
    metric = by_name(check_brief(run))["brief: metrica adatta al problema"]
    assert metric.ok is ok and metric.severity == "blocker"


def test_an_unsupported_kind_of_problem_is_a_blocker_for_the_planner(run):
    put(run, "brief.json", {**BRIEF, "task_type": "clustering", "positive_class": None})
    results = by_name(check_brief(run))
    assert not results["brief: tipo di problema supportato"].ok
    assert "brief: metrica adatta al problema" not in results  # non ha senso controllarla
    tagged = {r.name: r for r in run_checks(run, "plan")}
    assert tagged["brief: tipo di problema supportato"].send_back_to == "planner"


def test_a_regression_also_needs_a_target(run):
    regression = {**BRIEF, "task_type": "regression", "positive_class": None, "target": None}
    put(run, "brief.json", {**regression, "success_metric": "r2"})
    assert not by_name(check_brief(run))["brief: target dichiarato"].ok


def regression_frame(seed=7, n=200):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": x + rng.normal(size=n)})  # rho ~0.7
    df["split"] = np.where(np.arange(n) < 140, "train", "test")
    return df, rng


REGRESSION_BRIEF = {
    **BRIEF, "task_type": "regression", "target": "y", "positive_class": None,
    "success_metric": "r2",
}  # fmt: skip


def test_the_regression_leakage_screen_passes_a_strong_real_column(run):
    df, _ = regression_frame()
    put(run, "brief.json", REGRESSION_BRIEF)
    put_parquet(run, df)
    (r,) = check_leakage_screen(run)
    assert r.ok


def test_the_regression_leakage_screen_stops_a_near_copy_of_the_target(run):
    df, rng = regression_frame()
    df["leak"] = df["y"] + rng.normal(scale=0.01, size=len(df))
    put(run, "brief.json", REGRESSION_BRIEF)
    put_parquet(run, df)
    (r,) = check_leakage_screen(run)
    assert not r.ok and "leak (|Spearman| 1.000)" in r.detail and "x (" not in r.detail


def test_a_single_dominant_column_among_noise_is_flagged_even_if_real(run):
    # Limite dichiarato: una colonna vera che da sola spiega quasi tutto il target, tra colonne di
    # rumore, ha il profilo di un leakage. La regola la segnala: la verifica spetta al dominio.
    df, rng = regression_frame()
    df["y"] = 3 * df["x"] + rng.normal(size=len(df))
    put(run, "brief.json", REGRESSION_BRIEF)
    put_parquet(run, df)
    (r,) = check_leakage_screen(run)
    assert not r.ok and "x (|Spearman|" in r.detail


def test_a_check_that_cannot_run_is_a_blocker_for_the_stage_not_a_crash(run):
    put(run, "brief.json", BRIEF)
    put(run, "quality_report.json", quality())
    (run.artifacts_dir / "clean.parquet").write_text("a,b\n1,2\n")  # non è un parquet
    results = run_checks(run, "prepare")
    broken = [r for r in results if r.name.startswith("verifica non eseguibile")]
    assert broken and all(r.severity == "blocker" and not r.ok for r in broken)
    assert broken[0].send_back_to == "data_engineer"


def test_a_dropped_column_counts_as_declared_only_by_its_whole_name(run):
    df = frame()
    put_input(run, df.assign(age=1.0, mileage=2.0).drop(columns="split"))
    put_parquet(run, df, keep_input=True)  # tolte age e mileage
    report = quality()
    report["transformations"] = [
        {"description": "Rimossa la colonna mileage: leakage", "reason": "r", "script": "s"}
    ]
    put(run, "quality_report.json", report)
    dropped = by_name(check_report_columns(run))["colonne tolte dichiarate nel rapporto"]
    assert not dropped.ok and dropped.detail.endswith("age")  # "mileage" non dichiara "age"


def test_cramers_v_does_not_grow_with_the_number_of_categories():
    from harness.checks import cramers_v

    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 2000)).astype(str)
    many = pd.Series(rng.integers(0, 600, 2000)).astype(str)
    assert cramers_v(many, y) < 0.15  # senza correzione 0.53
    copy = y.map({"0": "a", "1": "b"})
    assert cramers_v(copy, y) == pytest.approx(1.0, abs=0.01)
    assert cramers_v(pd.Series(["x"] * 10), y[:10]) == 0.0
