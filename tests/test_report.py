import json
from pathlib import Path

import pytest

from harness.report import render_report
from harness.run import Run
from tests.test_checks import BRIEF, metrics, put, quality

FIXTURES = Path(__file__).parent / "fixtures"
NARRATIVE = {"risposta": "Il modello supera la baseline ma con riserve.", "note": ["Test piccolo."]}


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def full(run, **state):
    put(run, "brief.json", BRIEF)
    put(run, "quality_report.json", quality())
    put(run, "metrics.json", metrics())
    put(run, "review.json", {"approved": True, "issues": [], "confidence": 0.84})
    put(run, "narrative.json", NARRATIVE)
    base = {"outcome": "approved", "history": [], "stages": {}}
    (run.root / "state.json").write_text(json.dumps({**base, **state}))


def test_numbers_come_from_the_files_not_from_the_narrative(run):
    full(run)
    page = render_report(run).read_text()
    assert "test 0.812" in page and "IC95% 0.750-0.860" in page and "baseline" in page.lower()
    assert "soglia 0.75: non conclusivo" in page and "0.780 ± 0.020" in page  # IC 0.750-0.860
    assert "Il modello supera la baseline ma con riserve." in page and "Test piccolo." in page
    assert "righe: 200 in ingresso" in page and "140 train e 60 test" in page
    assert (
        "fiducia 84%" in page
    )  # niente decimali: il controllo sui numeri riguarda solo la narrativa


def test_threshold_not_reached_is_stated_by_the_code(run):
    full(run)
    m = metrics(test=0.6)
    m["test"]["ci_low"], m["test"]["ci_high"] = 0.55, 0.65
    put(run, "metrics.json", m)
    assert "soglia 0.75: non raggiunta" in render_report(run).read_text()
    m["test"]["value"], m["test"]["ci_low"], m["test"]["ci_high"] = 0.85, 0.8, 0.9
    put(run, "metrics.json", m)
    assert "soglia 0.75: raggiunta" in render_report(run).read_text()


def test_not_converged_run_has_a_banner_the_issue_history_and_no_metrics(run):
    (run.artifacts_dir / "metrics.json").unlink(missing_ok=True)
    put(run, "brief.json", BRIEF)
    put(run, "narrative.json", NARRATIVE)
    leak = {"severity": "blocker", "category": "leakage", "file": "x"}
    leak["evidence"] = "colonna repaid (AUC 0.96)"
    wrong_numbers = {"severity": "blocker", "category": "other", "file": "y"}
    wrong_numbers["evidence"] = "numeri non validi"
    history = [
        {"iteration": 1, "stage": "prepare", "issues": [leak]},
        {"iteration": 1, "stage": "report", "issues": [wrong_numbers]},
    ]
    stages = {"model": {"checks": [{"name": "baseline", "detail": "non battuta", "ok": False}]}}
    (run.root / "state.json").write_text(
        json.dumps({"outcome": "not_converged", "history": history, "stages": stages})
    )
    page = render_report(run).read_text()
    assert "Esito: non convergente" in page and "non va usato come modello utile" in page
    assert "dopo le iterazioni consentite" in page  # senza stop_reason: il tetto di iterazioni
    assert (
        "colonna repaid (AUC 0.96)" in page and "numeri non validi" not in page
    )  # le issue del report no
    assert "baseline: non battuta" in page and "Risultati" not in page


def test_everything_is_html_escaped(run):
    full(run)
    put(
        run,
        "narrative.json",
        {"risposta": "<script>alert(1)</script> Risposta lunga abbastanza.", "note": ["<b>x</b>"]},
    )
    page = render_report(run).read_text()
    assert (
        "<script>alert" not in page and "&lt;script&gt;" in page and "&lt;b&gt;x&lt;/b&gt;" in page
    )


def test_rendering_without_a_valid_narrative_is_an_error(run):
    full(run)
    put(run, "narrative.json", {"risposta": "corta"})
    with pytest.raises(ValueError, match="narrative.json"):
        render_report(run)


def test_report_says_when_the_same_problem_came_back(run):
    put(run, "brief.json", BRIEF)
    put(run, "narrative.json", NARRATIVE)
    (run.root / "state.json").write_text(
        json.dumps(
            {"outcome": "not_converged", "stop_reason": "same_blocker_repeated", "history": []}
        )
    )
    page = render_report(run).read_text()
    assert "si è ripetuto dopo un tentativo di correzione" in page


def test_without_the_evaluator_the_report_says_who_checked_the_result(run):
    put(run, "brief.json", BRIEF)
    put(run, "narrative.json", NARRATIVE)
    (run.root / "state.json").write_text(
        json.dumps({"stage_names": ["plan", "prepare", "model", "report"], "history": []})
    )
    page = render_report(run).read_text()
    assert "Solo le verifiche automatiche del codice" in page and "Evaluator non era" in page


def test_with_a_verdict_of_the_evaluator_the_checks_only_note_is_absent(run):
    put(run, "brief.json", BRIEF)
    put(run, "narrative.json", NARRATIVE)
    put(run, "review.json", {"approved": True, "issues": [], "confidence": 0.8})
    (run.root / "state.json").write_text(json.dumps({"history": []}))
    page = render_report(run).read_text()
    assert "Solo le verifiche automatiche" not in page and "Evaluator: approvato" in page


def test_warnings_ask_what_the_code_cannot_decide():
    from harness.report import _secondary, _warnings
    from harness.schemas import Action, Association, DataProfile, QualityReport, TargetProfile

    date = Action(column="giorno", outcome="excluded", label="data", description="date")
    near = Action(column=None, outcome="declared", label="quasi duplicati", description="12 righe")
    target = TargetProfile(
        name="y", task_type="classification",
        association=[Association(column=c, method="cramers_v", value=0.5) for c in "abcdef"],
    )  # fmt: skip
    profile = DataProfile(file="d.csv", rows=10, columns=3, duplicates=0, column_profiles=[],
                          ingest=[date, near], target=target)  # fmt: skip
    split = {"seed": 42, "test_fraction": 0.3, "stratified_by": "y", "n_train": 7, "n_test": 3}
    quality = QualityReport(rows_in=10, rows_out=10, missing_by_column={}, duplicates_found=0,
                            duplicates_removed=0, transformations=[], leakage_checks=[],
                            split=split)  # fmt: skip
    text = _warnings(profile, quality)
    assert "Split casuale su dati con una data (giorno)" in text and "group_column" in text
    assert "a, b, c, d, e." in text and "f" not in text.split("target:")[1].split(".")[0]
    timed = quality.model_copy(update={"split": quality.split.model_copy(update={"kind": "time"})})
    assert "data (giorno)" not in _warnings(profile, timed)
    assert _warnings(profile.model_copy(update={"ingest": []}), quality) == ""
    from harness.schemas import Metrics

    m = Metrics.model_validate(
        {**metrics(), "secondary": {"average_precision": 0.646, "prevalence": 0.01}}
    )
    assert "average precision 0.646" in _secondary(m) and "prevalenza nel test 0.010" in _secondary(
        m
    )


def test_warnings_tell_where_the_table_comes_from_and_when_rows_repeat_an_entity():
    from harness.join import ChildReport, JoinReport
    from harness.report import _warnings
    from harness.schemas import DataProfile, TargetProfile

    target = TargetProfile(name="y", task_type="classification", repeated_entity=["id_cliente"])
    profile = DataProfile(file="d.csv", rows=10, columns=3, duplicates=0, column_profiles=[],
                          target=target)  # fmt: skip
    text = _warnings(profile, None)
    assert "Righe ripetute per la stessa entità (id_cliente)" in text and "cli.py join" in text
    regression = target.model_copy(update={"task_type": "regression"})
    text = _warnings(profile.model_copy(update={"target": regression}), None)
    assert "target che dipende molto dal valore" in text and "sempre con lo stesso" not in text
    child = ChildReport(file="ordini.csv", rows=9, orphans=0, used=9, columns=[],
                        time_filtered=False)  # fmt: skip
    joined = JoinReport(entities="clienti.csv", rows=3, key="id", children=[child],
                        notes=["ordini.csv: aggregati senza filtro nel tempo"])  # fmt: skip
    text = _warnings(profile.model_copy(update={"target": None}), None, joined)
    assert (
        "unione dichiarata di clienti.csv" in text and "Ordini.csv: aggregati senza filtro" in text
    )
