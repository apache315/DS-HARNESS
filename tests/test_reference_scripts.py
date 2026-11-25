"""Gli script di riferimento nei prompt degli agenti devono funzionare davvero, nella sandbox.

Un modello piccolo li copia quasi alla lettera: se uno snippet è sbagliato, l'agente fallisce
senza colpa. Il test li estrae dai prompt, li esegue a catena su un dataset sintetico e controlla
che le verifiche deterministiche della pipeline passino.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness.checks import blockers, run_checks
from harness.decision import write_decision
from harness.importance import write_importance
from harness.orchestrator import (
    PROFILE_PARAMS,
    _prepare_reference,
    _prepare_task,
    _profile_reference,
)
from harness.run import Run
from harness.sandbox import run_python, sandbox_available
from harness.schemas import Brief, Metrics, QualityReport, load_spec
from harness.tools import default_registry

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
AGENTS = Path(__file__).parent.parent / "agents"
REFERENCE = AGENTS / "reference"  # script del Modeler per tipo di problema, messi nel task
CSV_NAME = "dati.csv"


def reference(kind: str) -> str:
    return (REFERENCE / f"modello_{kind}.py").read_text(encoding="utf-8")


def prepare_script(kind: str = "random", column: str | None = None) -> str:
    """Lo script di preparazione come lo compila l'orchestratore."""
    code = (REFERENCE / f"prepara_{kind}.py").read_text(encoding="utf-8")
    code = code.replace("input/NOME.csv", f"input/{CSV_NAME}")
    return code.replace('"COLONNA"', repr(column) if column else "None")


def python_blocks(agent: str) -> list[str]:
    spec = load_spec(AGENTS / f"{agent}.md", default_registry().names())
    return re.findall(r"```python\n(.*?)```", spec.system_prompt, flags=re.S)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    age = rng.integers(20, 70, n)
    housing = rng.choice(["own", "rent", "free"], n)
    # Più colonne utili, come nei dati veri: una o due sole farebbero scattare l'avvertenza di AF.3.
    risk = x + (45 - age) / 14 + 0.9 * (housing == "rent")
    y = np.where(risk + rng.normal(scale=0.8, size=n) > 0.6, "bad", "good")
    df = pd.DataFrame(
        {
            "age": age,
            "amount": rng.lognormal(7, 0.6, n).round(0),
            "signal": x.round(3),
            "housing": housing,
            "job": rng.choice(["skilled", "unskilled", "mgmt"], n),
            "class": y,
        }
    )
    df.loc[rng.choice(n, 15, replace=False), "amount"] = np.nan
    path = tmp_path_factory.mktemp("ds") / CSV_NAME
    df.to_csv(path, index=False)
    return path


COMBINED = "nessuna colonna che regge da sola il risultato"


def prepare_checks(run):
    """Come nella pipeline: l'importanza (AF.3) gira dopo il Data Engineer, poi le verifiche.

    I dati sintetici di questi test hanno spesso una sola colonna utile: l'avvertenza del leakage
    combinato (minor) scatterebbe, ed è il limite dichiarato. La provano `test_importance.py`.
    """
    assert write_importance(run) is not None
    return [r for r in run_checks(run, "prepare") if r.name != COMBINED]


def execute(run, name, code, timeout=120):
    script = run.scripts_dir / name
    script.write_text(code)
    res = run_python(script, run.root, timeout)
    assert res.exit_code == 0, f"{name} fallito:\n{res.stderr}"
    run.log("script_run", script=f"scripts/{name}", exit_code=0, timed_out=False)
    return res.stdout


def test_prompt_scripts_run_end_to_end_and_pass_the_pipeline_checks(dataset, tmp_path):
    run = Run.create(dataset, base=tmp_path / "runs", run_id="r")
    brief = {
        "question": "Chi è un cattivo pagatore?",
        "task_type": "classification",
        "target": "class",
        "positive_class": "bad",
        "success_metric": "roc_auc",
        "threshold": 0.7,
        "decision": "f1",
    }
    Brief.model_validate(brief)
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    assert not blockers(run_checks(run, "plan"))

    # Data Engineer: profilo, poi preparazione dei dati e split
    profile = json.loads(execute(run, "profilo.py", _profile_reference(run)).splitlines()[-1])
    written = json.loads((run.artifacts_dir / "quality_report.json").read_text())
    assert profile["columns_checked"] == len(written["leakage_checks"]) > 0
    assert profile["suspect"] == []  # nessun leakage nel dataset sintetico
    assert len(json.dumps(profile)) < 500  # il rapporto completo sta nel file, non nel contesto
    prep_code = prepare_script()
    prep = json.loads(execute(run, "prepara.py", prep_code).splitlines()[-1])
    report = {
        "schema_version": 1,
        "rows_in": profile["rows_in"],
        "rows_out": prep["rows_out"],
        "missing_by_column": profile["missing_by_column"],
        "duplicates_found": profile["duplicates_found"],
        "duplicates_removed": 0,
        "transformations": [
            {
                "description": "Split stratificato",
                "reason": "valutare su dati mai visti",
                "script": "scripts/prepara.py",
            }
        ],
        "leakage_checks": written["leakage_checks"],
        "split": prep["split"],
    }
    QualityReport.model_validate(report)
    (run.artifacts_dir / "quality_report.json").write_text(json.dumps(report))
    assert (run.artifacts_dir / "clean.parquet").is_file()
    prepare_results = prepare_checks(run)
    assert (run.artifacts_dir / "importance.json").is_file()
    assert all(r.ok for r in prepare_results), [r for r in prepare_results if not r.ok]
    assert profile["missing_by_column"] == {"amount": 15}

    # Modeler
    execute(run, "modello.py", reference("binary"), timeout=240)
    Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    model_results = run_checks(run, "model")
    assert all(r.ok for r in model_results), [r for r in model_results if not r.ok]
    assert "il numero del test viene dalle previsioni" in {r.name for r in model_results}
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert metrics["baseline"]["test"] == pytest.approx(0.5) and metrics["test"]["value"] > 0.7
    decision = write_decision(run)  # punto di decisione dalle previsioni fuori dal fold (AF.2)
    assert decision.rows_oof == 280 and decision.chosen.rule == "f1"
    assert 0 < decision.chosen.test_flagged < 1 and len(decision.points) == 6

    # Evaluator: lo script di verifica rifà un modello di riferimento e confronta i numeri
    ev = json.loads(
        execute(run, "verifica.py", python_blocks("evaluator")[0], timeout=120).splitlines()[-1]
    )
    assert ev["dichiarato_test"] == pytest.approx(metrics["test"]["value"])
    assert abs(ev["dichiarato_test"] - ev["riferimento_test"]) < 0.1  # il numero è riproducibile
    assert ev["n_test"] == 120 and ev["soglia_brief"] == 0.7 and abs(ev["gap_test_meno_cv"]) < 0.08
    (run.artifacts_dir / "review.json").write_text(
        json.dumps({"approved": True, "issues": [], "confidence": 0.8})
    )
    assert all(r.ok for r in run_checks(run, "evaluate"))

    # Reporter: scrive solo la narrativa; il report lo rende il codice
    from harness.checks import write_checks
    from harness.report import render_report

    write_checks(run, {"prepare": prepare_results, "model": model_results})
    (run.root / "state.json").write_text(json.dumps({"outcome": "approved", "history": []}))
    narrative = {
        "risposta": "Sì, con riserve: il modello supera la baseline.",
        "note": ["Test piccolo."],
    }
    (run.artifacts_dir / "narrative.json").write_text(json.dumps(narrative))
    render_report(run)
    report_results = run_checks(run, "report")
    assert all(r.ok for r in report_results), [r for r in report_results if not r.ok]
    page = (run.artifacts_dir / "report.html").read_text()
    assert f"{metrics['test']['value']:.3f}" in page and "Test piccolo." in page
    assert "Come usarlo" in page and "per il massimo F1" in page


def test_each_prompt_has_the_reference_blocks_it_promises():
    assert python_blocks("data_engineer") == []  # profilo e preparazione arrivano nel task
    assert PROFILE_PARAMS in (REFERENCE / "profilo.py").read_text(encoding="utf-8")
    assert (
        python_blocks("modeler") == [] and python_blocks("reporter") == []
    )  # il Modeler: nel task
    assert {p.name for p in REFERENCE.glob("modello_*.py")} == {
        "modello_binary.py",
        "modello_multiclass.py",
        "modello_regression.py",
    }
    assert {p.name for p in REFERENCE.glob("prepara_*.py")} == {
        "prepara_random.py", "prepara_time.py", "prepara_group.py",
    }  # fmt: skip
    assert len(python_blocks("evaluator")) == 1
    assert python_blocks("planner") == []


def test_all_pipeline_agent_specs_load_and_declare_known_outputs():
    from harness.orchestrator import PIPELINE

    for stage in PIPELINE:
        spec = load_spec(AGENTS / f"{stage.agent}.md", default_registry().names())
        assert spec.name == stage.agent
        assert set(stage.outputs) >= set(spec.outputs)  # la fase può chiederne di più della spec


def other_problem(kind: str, path: Path) -> dict:
    """Dataset sintetico di regressione o a tre classi, con mancanti e una categorica."""
    rng = np.random.default_rng(5)
    n = 300
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x1": x1.round(3), "x2": x2.round(3), "noise": rng.normal(size=n).round(3),
            "group": rng.choice(["a", "b", "c"], n),
        }
    )  # fmt: skip
    df.loc[rng.choice(n, 10, replace=False), "noise"] = np.nan
    if kind == "regression":
        df["y"] = (3 * x1 - 2 * x2 + rng.normal(scale=1.0, size=n)).round(3)
        brief = {"task_type": "regression", "positive_class": None, "success_metric": "r2"}
    else:
        score = x1 + 0.5 * x2 + rng.normal(scale=0.6, size=n)
        df["y"] = np.select([score < -0.5, score < 0.5], ["low", "mid"], "high")
        brief = {
            "task_type": "classification",
            "positive_class": None,
            "success_metric": "f1_macro",
        }
    df.to_csv(path, index=False)
    return {"question": "Prevedi y", "target": "y", "threshold": 0.5, **brief}


@pytest.mark.parametrize("kind", ["regression", "multiclass"])
def test_reference_scripts_for_other_problems_pass_the_pipeline_checks(kind, tmp_path):
    data = tmp_path / CSV_NAME
    brief = other_problem(kind, data)
    run = Run.create(data, base=tmp_path / "runs", run_id=kind)
    (run.artifacts_dir / "brief.json").write_text(
        json.dumps(Brief.model_validate(brief).model_dump())
    )
    assert all(r.ok for r in run_checks(run, "plan")), run_checks(run, "plan")

    profile_code = _profile_reference(run)
    profile = json.loads(execute(run, "profilo.py", profile_code).splitlines()[-1])
    checks = json.loads((run.artifacts_dir / "quality_report.json").read_text())["leakage_checks"]
    methods = {c["method"] for c in checks}
    expected = (
        {"abs_spearman", "correlation_ratio"}
        if kind == "regression"
        else {"single_feature_auc", "cramers_v"}
    )
    assert methods == expected and profile["suspect"] == []
    prep_code = prepare_script()
    execute(run, "prepara.py", prep_code)
    quality = QualityReport.model_validate_json(
        (run.artifacts_dir / "quality_report.json").read_text()
    )
    assert quality.split.stratified_by == (None if kind == "regression" else "y")
    prepare = prepare_checks(run)
    assert all(r.ok for r in prepare), [r for r in prepare if not r.ok]

    execute(run, "modello.py", reference(kind), timeout=240)
    metrics = Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    assert metrics.metric == brief["success_metric"] and metrics.test.value > metrics.baseline.test
    model = run_checks(run, "model")
    assert all(r.ok for r in model), [r for r in model if not r.ok]


def test_reference_scripts_handle_numeric_target_constant_and_many_categories(tmp_path):
    """Tre difetti misurati in R5: target 0/1, categorica costante, categorica con molti valori."""
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "signal": x.round(3),
            "amount": rng.lognormal(7, 0.6, n).round(0),
            "country": "IT",  # costante: la V di una tabella a una riga è NaN
            "shop": rng.choice([f"s{i}" for i in range(150)], n),  # molti valori, nessun segnale
            "default": (x + rng.normal(scale=0.8, size=n) > 0.6).astype(int),  # target 0/1
        }
    )
    data = tmp_path / CSV_NAME
    df.to_csv(data, index=False)
    run = Run.create(data, base=tmp_path / "runs", run_id="hard")
    brief = {
        "question": "Chi va in default?", "task_type": "classification", "target": "default",
        "positive_class": "1", "success_metric": "roc_auc", "threshold": 0.7,
    }  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))

    profile_code = _profile_reference(run)
    profile = json.loads(execute(run, "profilo.py", profile_code).splitlines()[-1])
    QualityReport.model_validate_json((run.artifacts_dir / "quality_report.json").read_text())
    assert profile["suspect"] == []
    execute(run, "prepara.py", prepare_script())
    prepare = prepare_checks(run)
    assert all(r.ok for r in prepare), [r for r in prepare if not r.ok]

    execute(run, "modello.py", reference("binary"), timeout=240)
    metrics = Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    assert metrics.test.value > 0.7
    model = run_checks(run, "model")
    assert all(r.ok for r in model), [r for r in model if not r.ok]


def test_binary_reference_switches_to_histogram_model_on_large_data(dataset, tmp_path):
    """Sopra 50.000 righe di train la foresta non sta nei tempi: il ramo va eseguito davvero."""
    run = Run.create(dataset, base=tmp_path / "runs", run_id="big")
    brief = {
        "question": "Chi è un cattivo pagatore?", "task_type": "classification", "target": "class",
        "positive_class": "bad", "success_metric": "roc_auc", "threshold": 0.7,
    }  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    execute(run, "profilo.py", _profile_reference(run))
    execute(run, "prepara.py", prepare_script())
    code = reference("binary")
    assert "len(X_tr) > 50_000" in code
    execute(run, "modello.py", code.replace("len(X_tr) > 50_000", "len(X_tr) > 100"), timeout=240)
    metrics = Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    assert [m.name for m in metrics.models] == ["logistic", "hist_gradient_boosting"]
    model = run_checks(run, "model")
    assert all(r.ok for r in model), [r for r in model if not r.ok]


def test_reference_scripts_handle_missing_target_and_many_categories(tmp_path):
    """R5.2: righe senza target (prima "Input contains NaN") e una categorica da 300 valori."""
    rng = np.random.default_rng(11)
    n = 600
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "signal": x.round(3),
            "shop": rng.choice([f"s{i}" for i in range(300)], n),
            "class": np.where(x + rng.normal(scale=0.8, size=n) > 0.6, "bad", "good"),
        }
    )
    df.loc[rng.choice(n, 18, replace=False), "class"] = np.nan
    data = tmp_path / CSV_NAME
    df.to_csv(data, index=False)
    run = Run.create(data, base=tmp_path / "runs", run_id="nt")
    brief = {
        "question": "Chi non paga?", "task_type": "classification", "target": "class",
        "positive_class": "bad", "success_metric": "roc_auc", "threshold": 0.7,
    }  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    profile = json.loads(execute(run, "profilo.py", _profile_reference(run)).splitlines()[-1])
    assert profile["rows_in"] == n and profile["suspect"] == []
    execute(run, "prepara.py", prepare_script())
    quality = QualityReport.model_validate_json(
        (run.artifacts_dir / "quality_report.json").read_text()
    )
    assert quality.rows_out == n - 18 and quality.duplicates_removed == 0
    assert any("18 righe senza target" in t.description for t in quality.transformations)
    prepare = prepare_checks(run)
    assert all(r.ok for r in prepare), [r for r in prepare if not r.ok]
    execute(run, "modello.py", reference("binary"), timeout=240)
    model = run_checks(run, "model")
    assert all(r.ok for r in model), [r for r in model if not r.ok]


def test_prepare_drops_the_suspect_columns_by_itself_and_passes_the_checks(tmp_path):
    """Il leakage segnalato dal profilo lo toglie lo script, senza un giro di correzione (R5.2)."""
    rng = np.random.default_rng(13)
    n = 500
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(scale=0.8, size=n) > 0.6, "bad", "good")
    df = pd.DataFrame(
        {
            "signal": x.round(3),
            "housing": rng.choice(["own", "rent", "free"], n),
            "repaid": np.where(y == "bad", rng.uniform(0, 0.4, n), rng.uniform(0.7, 1, n)).round(3),
            "class": y,
        }
    )
    data = tmp_path / CSV_NAME
    df.to_csv(data, index=False)
    run = Run.create(data, base=tmp_path / "runs", run_id="leak")
    brief = {
        "question": "Chi non paga?", "task_type": "classification", "target": "class",
        "positive_class": "bad", "success_metric": "roc_auc", "threshold": 0.7,
    }  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    profile = json.loads(execute(run, "profilo.py", _profile_reference(run)).splitlines()[-1])
    assert profile["suspect"] == ["repaid"]
    execute(run, "prepara.py", prepare_script())
    assert "repaid" not in pd.read_parquet(run.artifacts_dir / "clean.parquet").columns
    prepare = prepare_checks(run)
    assert all(r.ok for r in prepare), [r for r in prepare if not r.ok]


@pytest.mark.parametrize(
    ("spec", "kind", "column"),
    [
        ({"time_column": "quando"}, "time", "quando"),
        ({"time_order": True}, "time", None),
        ({"group_column": "cliente"}, "group", "cliente"),
    ],
)
def test_declared_splits_are_made_by_the_scripts_and_verified_by_the_code(
    dataset, tmp_path, spec, kind, column
):
    from harness.ingest import ingest_run
    from harness.schemas import DataSpec

    df = pd.read_csv(dataset)
    rng = np.random.default_rng(1)
    df["quando"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.permutation(len(df)), "D")
    df["quando"] = df["quando"].dt.strftime("%d/%m/%Y")
    df["cliente"] = [f"c{i % 60}" for i in range(len(df))]
    data = tmp_path / CSV_NAME
    df.to_csv(data, index=False)
    run = Run.create(data, base=tmp_path / "runs", run_id=kind)
    assert ingest_run(run, DataSpec(**spec, date_format="%d/%m/%Y")).rejected is None
    brief = {"question": "?", "task_type": "classification", "target": "class",
             "positive_class": "bad", "success_metric": "roc_auc", "threshold": 0.7}  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    profile = _profile_reference(run)
    execute(run, "profilo.py", profile)
    compiled = _prepare_reference(run)
    assert compiled == (kind, compiled[1]) and "None se" not in compiled[1]
    assert f"COLUMN = {column!r}  # dichiarato dall'utente" in compiled[1]
    task = _prepare_task("g", {"prepare": compiled})
    assert ("non riordinarlo" in task) == (kind == "time" and column is None)
    execute(run, "prepara.py", compiled[1])
    clean = pd.read_parquet(run.artifacts_dir / "clean.parquet")
    test = clean["split"] == "test"
    if kind == "time" and column:
        assert clean.loc[~test, column].max() <= clean.loc[test, column].min()
    if kind == "group":
        assert not set(clean.loc[test, column]) & set(clean.loc[~test, column])
    prepare = prepare_checks(run)
    assert all(r.ok for r in prepare), [r for r in prepare if not r.ok]
    execute(run, "modello.py", reference("binary"), timeout=240)
    model = run_checks(run, "model")
    assert all(r.ok for r in model), [r for r in model if not r.ok]
    metrics = Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    assert set(metrics.secondary) == {"average_precision", "prevalence"}

    # Uno split casuale quando è dichiarato un altro: il codice lo ferma.
    execute(run, "prepara.py", prepare_script())
    wrong = [r for r in prepare_checks(run) if not r.ok]
    assert any(r.name == "split come dichiarato" and r.severity == "blocker" for r in wrong)

    # KDD-54: dichiarato l'ordine del file, Gemma ordinava su una colonna e al rimando rifaceva
    # lo stesso script; il messaggio ora dà la riga esatta.
    other = "age" if column is None else None
    execute(run, "prepara.py", prepare_script("time", other))
    [split] = [r for r in prepare_checks(run) if r.name == "split come dichiarato"]
    assert not split.ok and f"scrivi `COLUMN = {column!r}`" in split.detail


def test_the_profile_script_is_compiled_from_the_brief_with_nothing_left_to_adapt(tmp_path):
    """R4.3: in R5.7 Gemma adattò lo schema con `sep=';'`; compilato, non c'è da adattare."""
    from harness.orchestrator import _prepare_task

    source = tmp_path / "dati_semicolon.csv"
    source.write_text("x,y\n1,a\n2,b\n")
    run = Run.create(source, base=tmp_path / "runs", run_id="p")
    assert _profile_reference(run) is None  # senza brief non si compila nulla
    brief = {"question": "q", "task_type": "classification", "target": "y",
             "positive_class": "a", "success_metric": "roc_auc", "threshold": 0.7}  # fmt: skip
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    code = _profile_reference(run)
    assert 'pd.read_csv("input/dati_semicolon.csv")' in code
    assert "target, positive, task = 'y', 'a', 'classification'" in code
    assert "NOME" not in code and "sep=" not in code and PROFILE_PARAMS not in code
    task = _prepare_task("g", {"profile_script": code, "prepare": ("random", "x = 1\n")})
    assert task.index("scripts/profilo.py per questo run") < task.index("scripts/prepara.py")
