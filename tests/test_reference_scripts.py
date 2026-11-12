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
from harness.run import Run
from harness.sandbox import run_python, sandbox_available
from harness.schemas import Brief, Metrics, QualityReport, load_spec
from harness.tools import default_registry

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
AGENTS = Path(__file__).parent.parent / "agents"
CSV_NAME = "dati.csv"


def python_blocks(agent: str) -> list[str]:
    spec = load_spec(AGENTS / f"{agent}.md", default_registry().names())
    return re.findall(r"```python\n(.*?)```", spec.system_prompt, flags=re.S)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(scale=0.8, size=n) > 0.6, "bad", "good")
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, n),
            "amount": rng.lognormal(7, 0.6, n).round(0),
            "signal": x.round(3),
            "housing": rng.choice(["own", "rent", "free"], n),
            "job": rng.choice(["skilled", "unskilled", "mgmt"], n),
            "class": y,
        }
    )
    df.loc[rng.choice(n, 15, replace=False), "amount"] = np.nan
    path = tmp_path_factory.mktemp("ds") / CSV_NAME
    df.to_csv(path, index=False)
    return path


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
    }
    Brief.model_validate(brief)
    (run.artifacts_dir / "brief.json").write_text(json.dumps(brief))
    assert not blockers(run_checks(run, "plan"))

    # Data Engineer: profilo, poi preparazione dei dati e split
    de = python_blocks("data_engineer")
    assert len(de) >= 2
    profile = json.loads(
        execute(
            run, "profilo.py", de[0].replace("input/NOME.csv", f"input/{CSV_NAME}")
        ).splitlines()[-1]
    )
    prep_code = de[1].replace("input/NOME.csv", f"input/{CSV_NAME}")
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
        "leakage_checks": profile["leakage_checks"],
        "split": prep["split"],
    }
    QualityReport.model_validate(report)
    (run.artifacts_dir / "quality_report.json").write_text(json.dumps(report))
    assert (run.artifacts_dir / "clean.parquet").is_file()
    prepare_results = run_checks(run, "prepare")
    assert all(r.ok for r in prepare_results), [r for r in prepare_results if not r.ok]
    assert profile["missing_by_column"] == {"amount": 15}
    assert all(
        not c["suspect"] for c in profile["leakage_checks"]
    )  # nessun leakage nel dataset sintetico

    # Modeler
    execute(run, "modello.py", python_blocks("modeler")[0], timeout=240)
    Metrics.model_validate_json((run.artifacts_dir / "metrics.json").read_text())
    model_results = run_checks(run, "model")
    assert all(r.ok for r in model_results), [r for r in model_results if not r.ok]
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert metrics["baseline"]["test"] == pytest.approx(0.5) and metrics["test"]["value"] > 0.7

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


def test_each_prompt_has_the_reference_blocks_it_promises():
    assert len(python_blocks("data_engineer")) == 2
    assert len(python_blocks("modeler")) == 1 and python_blocks("reporter") == []
    assert len(python_blocks("evaluator")) == 1
    assert python_blocks("planner") == []


def test_all_pipeline_agent_specs_load_and_declare_known_outputs():
    from harness.orchestrator import PIPELINE

    for stage in PIPELINE:
        spec = load_spec(AGENTS / f"{stage.agent}.md", default_registry().names())
        assert spec.name == stage.agent
        assert set(stage.outputs) >= set(spec.outputs)  # la fase può chiederne di più della spec
