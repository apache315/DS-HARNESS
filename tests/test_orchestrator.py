import json
from collections import defaultdict
from pathlib import Path

import pytest

from harness.loop import AgentResult
from harness.models import Usage
from harness.orchestrator import (
    MAX_ITERATIONS,
    PIPELINE,
    load_state,
    resume_goal,
    run_pipeline,
)
from harness.run import Run
from harness.tools import default_registry
from tests.replay import ReplayClient, reply, tool_call
from tests.test_checks import BRIEF, frame, leaky_frame, metrics, put, put_parquet, quality
from tests.test_loop import make_spec

FIXTURES = Path(__file__).parent / "fixtures"
AGENTS = ["planner", "data_engineer", "modeler", "evaluator", "reporter"]
SPECS = {name: make_spec(name=name) for name in AGENTS}
GOAL = "Prevedi i cattivi pagatori"


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


# --- scrittori: ciò che un agente lascia nel run -------------------------------------------


def write_plan(run):
    put(run, "brief.json", BRIEF)


def write_prepare(run, leaky=False, duplicate_rows=False):
    (run.scripts_dir / "p.py").write_text("print(1)")
    run.log("script_run", script="scripts/p.py", exit_code=0, timed_out=False)
    put(run, "quality_report.json", quality())
    df = leaky_frame("numeric") if leaky else frame()
    if duplicate_rows:
        import pandas as pd

        df = pd.concat(
            [df, df[df["split"] == "train"].iloc[:3].assign(split="test")], ignore_index=True
        )
    put_parquet(run, df)


def write_model(run, weak=False):
    m = metrics(test=0.52) if weak else metrics()
    if weak:
        m["test"]["ci_low"], m["test"]["ci_high"] = 0.45, 0.59
    put(run, "metrics.json", m)


def approve(run):
    put(run, "review.json", {"approved": True, "issues": [], "confidence": 0.9})


def reject(*issues):
    def writer(run):
        put(run, "review.json", {"approved": False, "issues": list(issues), "confidence": 0.7})

    return writer


def problem(
    severity="major",
    to="modeler",
    file="artifacts/metrics.json",
    evidence="il test va meglio della CV",
):
    return {
        "severity": severity,
        "category": "validation",
        "evidence": evidence,
        "file": file,
        "send_back_to": to,
    }


def write_report(run, extra=""):
    text = f"Il modello supera la baseline ma l'intervallo è largo.{extra}"
    put(run, "narrative.json", {"risposta": text, "note": ["Test piccolo."]})


DEFAULT = {
    "planner": write_plan,
    "data_engineer": write_prepare,
    "modeler": write_model,
    "evaluator": approve,
    "reporter": write_report,
}


class Stub:
    """Sostituisce run_agent. `scripts[agente]`: scrittori in ordine, poi quelli di default."""

    def __init__(self, scripts=None, fail_at=None):
        self.calls, self.outputs = [], {}
        self.tasks = defaultdict(list)
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.fail_at = fail_at

    def __call__(self, spec, task, run, client, registry, prices=None, outputs=None):
        name = spec.name
        self.calls.append(name)
        self.tasks[name].append(task)
        self.outputs[name] = outputs
        status = "error" if name == self.fail_at else "completed"
        if status == "completed":
            queue = self.scripts.get(name)
            (queue.pop(0) if queue else DEFAULT[name])(run)
            if run.validate(outputs or []):  # come run_agent: uscite mancanti o non conformi
                status = "invalid_output"
        return AgentResult(
            status=status, steps=2, usage=Usage(input_tokens=100, output_tokens=10),
            cost_usd=None, duration_s=0.1, final_text="", errors=[],
        )  # fmt: skip


def go(run, stub, goal=GOAL, **kw):
    kw.setdefault("stages", PIPELINE)  # questi test usano anche l'Evaluator
    return run_pipeline(
        run, goal, ReplayClient([]), SPECS, default_registry(), agent_runner=stub, **kw
    )


def events(run):
    return [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]


# --- percorso felice -----------------------------------------------------------------------


def test_full_pipeline_approved_at_first_pass(run):
    stub = Stub()
    result = go(run, stub)
    assert result.status == "approved" and result.stopped_at is None and result.iterations == 0
    assert stub.calls == AGENTS
    state = load_state(run)
    assert (
        state["status"] == "approved" and state["outcome"] == "approved" and state["goal"] == GOAL
    )
    assert [s["status"] for s in state["stages"].values()] == ["done"] * 5
    copy = json.loads((run.artifacts_dir / "checks.json").read_text())
    assert set(copy["stages"]) == {"plan", "prepare", "model", "evaluate", "report"}
    kinds = [e["kind"] for e in events(run)]
    assert kinds.count("stage_start") == 5 and kinds[-1] == "pipeline_end"


def test_each_stage_gets_goal_outputs_and_fixed_parameters_and_the_evaluator_a_clean_context(run):
    stub = Stub()
    go(run, stub)
    assert all(GOAL in t[0] for t in stub.tasks.values())
    assert stub.outputs["data_engineer"] == ["quality_report.json", "clean.parquet"]
    assert "seed 42" in stub.tasks["data_engineer"][0] and "30%" in stub.tasks["data_engineer"][0]
    assert stub.outputs["evaluator"] == ["review.json"]
    assert stub.outputs["reporter"] == ["narrative.json"]
    assert (
        "SEGNALAZIONI" not in stub.tasks["evaluator"][0]
        and "Cerca errori" in stub.tasks["evaluator"][0]
    )


# --- ciclo di ritorno -----------------------------------------------------------------------


def test_leakage_found_by_the_code_sends_the_work_back_to_the_data_engineer(run):
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True), write_prepare]})
    result = go(run, stub)
    assert result.status == "approved" and result.iterations == 1
    assert stub.calls == [
        "planner",
        "data_engineer",
        "data_engineer",
        "modeler",
        "evaluator",
        "reporter",
    ]
    first, second = stub.tasks["data_engineer"]
    assert "SEGNALAZIONI" not in first and "SEGNALAZIONI" in second and "repaid" in second
    (h,) = result.history
    assert (
        h["source"] == "checks" and h["stage"] == "prepare" and h["sent_back_to"] == "data_engineer"
    )
    assert (
        h["issues"][0]["category"] == "leakage"
        and h["issues"][0]["file"] == "artifacts/clean.parquet"
    )
    assert result.stages["prepare"].attempts == 2 and result.stages["prepare"].status == "done"
    assert any(e["kind"] == "sent_back" and e["to"] == "prepare" for e in events(run))


def test_evaluator_rejection_goes_back_to_the_agent_named_by_the_most_severe_issue(run):
    issues = [problem("minor", "planner", "artifacts/brief.json"), problem("major", "modeler")]
    stub = Stub({"evaluator": [reject(*issues), approve]})
    result = go(run, stub)
    assert result.status == "approved" and result.iterations == 1
    assert stub.calls == [
        "planner",
        "data_engineer",
        "modeler",
        "evaluator",
        "modeler",
        "evaluator",
        "reporter",
    ]
    assert "il test va meglio della CV" in stub.tasks["modeler"][1]
    assert (
        "brief" not in stub.tasks["modeler"][1].split("SEGNALAZIONI")[1]
    )  # solo le issue del Modeler
    (h,) = result.history
    assert h["source"] == "evaluator" and h["sent_back_to"] == "modeler" and len(h["issues"]) == 2


def test_sending_back_to_an_earlier_agent_redoes_everything_after_it(run):
    stub = Stub(
        {
            "evaluator": [
                reject(problem("blocker", "data_engineer", "artifacts/clean.parquet")),
                approve,
            ]
        }
    )
    go(run, stub)
    assert stub.calls == [
        "planner", "data_engineer", "modeler", "evaluator",
        "data_engineer", "modeler", "evaluator", "reporter",
    ]  # fmt: skip


def test_three_rejections_end_as_not_converged_and_the_reporter_declares_it(run):
    stub = Stub({"evaluator": [reject(problem())] * 5})
    result = go(run, stub)
    assert MAX_ITERATIONS == 3 and result.status == "not_converged" and result.iterations == 3
    assert stub.calls.count("evaluator") == 3 and stub.calls[-1] == "reporter"
    assert "NON CONVERGENTE" in stub.tasks["reporter"][0]
    assert result.stages["report"].status == "done"
    state = load_state(run)
    assert state["outcome"] == "not_converged" and state["status"] == "not_converged"
    assert [h["iteration"] for h in state["history"]] == [1, 2, 3]


def test_a_model_without_signal_never_reaches_the_evaluator_and_ends_not_converged(run):
    stub = Stub({"modeler": [lambda r: write_model(r, weak=True)] * 5})
    result = go(run, stub)
    assert result.status == "not_converged" and "evaluator" not in stub.calls
    assert all(
        h["issues"][0]["category"] == "metric" and h["sent_back_to"] == "modeler"
        for h in result.history
    )
    # Lo stesso blocker dopo il rimando: ci si ferma subito, senza arrivare al tetto di iterazioni.
    assert stub.calls.count("modeler") == 2 and stub.calls[-1] == "reporter"
    assert result.iterations == 2 and load_state(run)["stop_reason"] == "same_blocker_repeated"
    assert "senza segnale" in result.history[0]["issues"][0]["evidence"]


def test_not_converged_before_the_model_stage_still_produces_a_report(run):
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True)] * 5})
    result = go(run, stub)
    assert result.status == "not_converged" and "modeler" not in stub.calls
    assert stub.calls == ["planner", "data_engineer", "data_engineer", "reporter"]
    assert (run.artifacts_dir / "report.html").is_file()


def test_different_blockers_each_time_still_get_all_the_iterations(run):
    leaky = lambda r: write_prepare(r, leaky=True)  # noqa: E731
    duplicated = lambda r: write_prepare(r, duplicate_rows=True)  # noqa: E731
    stub = Stub({"data_engineer": [leaky, duplicated, leaky, duplicated]})
    result = go(run, stub)
    assert result.status == "not_converged" and result.iterations == MAX_ITERATIONS
    assert stub.calls.count("data_engineer") == MAX_ITERATIONS
    assert load_state(run)["stop_reason"] == "max_iterations"


def test_a_blocker_fixed_after_one_send_back_is_not_a_stall(run):
    stub = Stub({"modeler": [lambda r: write_model(r, weak=True), write_model]})
    result = go(run, stub)
    assert result.status == "approved" and result.iterations == 1
    assert "stop_reason" not in load_state(run)


# --- fallimenti non correggibili ------------------------------------------------------------


def test_agent_failure_stops_the_pipeline(run):
    stub = Stub(fail_at="modeler")
    result = go(run, stub)
    assert (
        result.status == "failed" and result.stopped_at == "model" and "reporter" not in stub.calls
    )
    rec = result.stages["model"]
    assert rec.status == "failed" and rec.reason == "agente: error" and rec.checks == []
    assert load_state(run)["status"] == "failed"


def test_an_evaluator_blocker_citing_a_missing_file_is_fatal(run):
    bad = reject(problem("blocker", "modeler", "artifacts/inventato.json"))
    stub = Stub({"evaluator": [bad]})
    result = go(run, stub)
    assert result.status == "failed" and result.stopped_at == "evaluate"
    assert "inventato.json" in result.stages["evaluate"].reason and "reporter" not in stub.calls


def test_the_html_report_is_rendered_by_the_code_from_the_artifacts_and_the_narrative(run):
    go(run, Stub())
    page = (run.artifacts_dir / "report.html").read_text()
    metrics_ = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert f"{metrics_['test']['value']:.3f}" in page and "Test piccolo." in page
    assert "Evaluator: approvato" in page and "Baseline" in page


def test_a_wrong_number_in_the_narrative_is_sent_back_to_the_reporter(run):
    stub = Stub({"reporter": [lambda r: write_report(r, " Con un AUC di 0.999."), write_report]})
    result = go(run, stub)
    assert result.status == "approved" and result.iterations == 0  # non consuma il budget
    assert stub.calls.count("reporter") == 2
    first, second = stub.tasks["reporter"]
    assert "SEGNALAZIONI" not in first and "0.999" in second
    state = load_state(run)
    assert state["report_retries"] == 1 and state["history"][0]["sent_back_to"] == "reporter"
    assert any(e["kind"] == "sent_back" and e["to"] == "report" for e in events(run))
    assert (
        "0.999" not in (run.artifacts_dir / "report.html").read_text()
    )  # il report finale è quello corretto


def test_a_narrative_that_stays_wrong_fails_the_pipeline_after_two_retries(run):
    stub = Stub({"reporter": [lambda r: write_report(r, " AUC 0.999.")] * 5})
    result = go(run, stub)
    assert result.status == "failed" and result.stopped_at == "report"
    assert stub.calls.count("reporter") == 3  # prima volta + 2 rifacimenti
    assert "0.999" in result.history[-1]["issues"][0]["evidence"]


def test_a_reporter_that_writes_no_narrative_is_an_agent_failure(run):
    stub = Stub({"reporter": [lambda r: None]})
    result = go(run, stub)
    assert result.status == "failed" and result.stopped_at == "report"
    assert result.stages["report"].reason == "agente: invalid_output"


# --- ripresa ----------------------------------------------------------------------------------


def test_resume_skips_completed_stages_and_continues_from_the_failure(run):
    go(run, Stub(fail_at="modeler"))
    stub = Stub()
    result = go(run, stub)
    assert result.status == "approved" and stub.calls == ["modeler", "evaluator", "reporter"]
    ev = events(run)
    assert [e["stage"] for e in ev if e["kind"] == "stage_skipped"] == ["plan", "prepare"]
    assert [e["resumed"] for e in ev if e["kind"] == "pipeline_start"] == [False, True]


def test_a_crash_right_after_a_send_back_keeps_the_feedback_for_the_resume(run):
    def crash(run_):
        raise RuntimeError("processo ucciso")

    leaky_then_crash = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True), crash]})
    with pytest.raises(RuntimeError, match="processo ucciso"):
        go(run, leaky_then_crash)
    state = load_state(run)
    assert "repaid" in state["pending_feedback"]["prepare"] and state["iteration"] == 1

    stub = Stub()
    result = go(run, stub)
    assert result.status == "approved" and stub.calls[0] == "data_engineer"
    assert (
        "SEGNALAZIONI" in stub.tasks["data_engineer"][0]
        and "repaid" in stub.tasks["data_engineer"][0]
    )
    assert load_state(run)["pending_feedback"] == {} and result.iterations == 1


def test_resume_reruns_a_done_stage_whose_output_disappeared_and_everything_after(run):
    go(run, Stub(fail_at="reporter"))
    (run.artifacts_dir / "brief.json").unlink()
    stub = Stub()
    go(run, stub)
    assert stub.calls == AGENTS


def test_resume_reruns_a_stage_whose_output_no_longer_passes_the_checks(run):
    go(run, Stub(fail_at="reporter"))
    put(run, "metrics.json", metrics(evals=3))  # manomesso: il test set risulta usato 3 volte
    stub = Stub()
    go(run, stub)
    assert stub.calls == ["modeler", "evaluator", "reporter"]


@pytest.mark.parametrize("scripts", [None, {"evaluator": [reject(problem())] * 5}])
def test_a_finished_run_is_not_rerun(run, scripts):
    go(run, Stub(scripts))
    status = load_state(run)["status"]
    stub = Stub()
    again = go(run, stub)
    assert stub.calls == [] and again.status == status
    assert events(run)[-1]["kind"] == "pipeline_already_finished"


def test_resume_goal_and_open_validation(run, tmp_path):
    go(run, Stub())
    assert resume_goal(run.root) == GOAL
    with pytest.raises(FileNotFoundError, match="non è un run valido"):
        Run.open(tmp_path / "inesistente")
    empty = Run.open(Run.create(FIXTURES / "sample.csv", base=tmp_path / "r2", run_id="x").root)
    with pytest.raises(FileNotFoundError, match="niente da riprendere"):
        resume_goal(empty.root)
    assert load_state(empty) is None


def test_state_and_checks_copy_are_not_writable_by_agents(run):
    go(run, Stub())
    reg = default_registry()
    assert reg.execute("write_file", {"path": "state.json", "content": "{}"}, run).is_error
    forged = reg.execute("write_file", {"path": "artifacts/checks.json", "content": "{}"}, run)
    assert forged.is_error and "harness" in forged.content


def test_real_loop_wiring_for_the_plan_stage(run):
    write = tool_call("write_file", path="artifacts/brief.json", content=json.dumps(BRIEF))
    client = ReplayClient([reply(calls=(write,)), reply("brief scritto")])
    result = run_pipeline(run, "obiettivo", client, SPECS, default_registry(), stages=[PIPELINE[0]])
    assert result.stages["plan"].status == "done"
    text = client.calls[0].messages[0].text
    assert "brief.json" in text and "obiettivo" in text


# --- lezioni apprese (M5) ------------------------------------------------------------------


def seeded(tmp_path, *lessons):
    from harness.memory import Lesson, LessonStore

    store = LessonStore(tmp_path / "lessons.md")
    store.record([Lesson(a, t) for a, t in lessons])
    return store


def test_lessons_reach_the_agents_that_work_but_never_the_evaluator(run, tmp_path):
    store = seeded(
        tmp_path,
        ("planner", "lezione per il planner"),
        ("data_engineer", "lezione per il data engineer"),
        ("modeler", "lezione per il modeler"),
        ("evaluator", "lezione per l'evaluator"),
    )
    stub = Stub()
    assert go(run, stub, lessons=store).status == "approved"
    for name, expected in [
        ("planner", "lezione per il planner"),
        ("data_engineer", "lezione per il data engineer"),
        ("modeler", "lezione per il modeler"),
    ]:
        (task,) = stub.tasks[name]
        assert "LEZIONI APPRESE" in task and expected in task
    (evaluator_task,) = stub.tasks["evaluator"]
    assert "LEZIONI APPRESE" not in evaluator_task and "lezione" not in evaluator_task
    started = {e["stage"]: e["lessons"] for e in events(run) if e["kind"] == "stage_start"}
    assert started == {"plan": 1, "prepare": 1, "model": 1, "evaluate": 0, "report": 0}


def test_a_lesson_only_goes_to_the_agent_it_is_addressed_to(run, tmp_path):
    store = seeded(tmp_path, ("data_engineer", "solo per il data engineer"))
    stub = Stub()
    go(run, stub, lessons=store)
    assert "solo per il data engineer" in stub.tasks["data_engineer"][0]
    for other in ("planner", "modeler", "evaluator", "reporter"):
        assert "LEZIONI APPRESE" not in stub.tasks[other][0]


def test_without_a_store_there_are_no_lessons_and_nothing_is_written(run, tmp_path):
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True), write_prepare]})
    go(run, stub)
    assert all("LEZIONI APPRESE" not in t for ts in stub.tasks.values() for t in ts)
    assert not any(e["kind"] == "lessons_written" for e in events(run))
    assert list(tmp_path.glob("*.md")) == []


def test_an_approved_run_after_a_send_back_writes_its_lesson(run, tmp_path):
    from harness.memory import GUIDANCE, LessonStore

    store = LessonStore(tmp_path / "lessons.md")
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True), write_prepare]})
    assert go(run, stub, lessons=store).status == "approved"
    assert store.for_agent("data_engineer") == [GUIDANCE["leakage"][1]]
    (written,) = [e for e in events(run) if e["kind"] == "lessons_written"]
    assert written["added"] == 1


def test_a_clean_run_writes_nothing(run, tmp_path):
    store = seeded(tmp_path, ("modeler", "già nota"))
    before = store.path.read_text(encoding="utf-8")
    go(run, Stub(), lessons=store)
    assert store.path.read_text(encoding="utf-8") == before
    (written,) = [e for e in events(run) if e["kind"] == "lessons_written"]
    assert written["added"] == 0


def test_a_run_that_does_not_converge_teaches_nothing(run, tmp_path):
    from harness.memory import LessonStore

    store = LessonStore(tmp_path / "lessons.md")
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True)] * 5})
    assert go(run, stub, lessons=store).status == "not_converged"
    assert not store.path.exists()


def test_a_stage_done_twice_reports_the_cost_of_both_attempts(run):
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True), write_prepare]})
    result = go(run, stub)
    prepare = result.stages["prepare"]
    assert prepare.attempts == 2
    assert prepare.input_tokens == 200 and prepare.output_tokens == 20 and prepare.steps == 4
    assert result.stages["model"].input_tokens == 100  # una volta sola


def test_the_state_remembers_which_stages_the_run_uses(run):
    from harness.orchestrator import pipeline_stages, resume_stages

    go(run, Stub(), stages=pipeline_stages(False))
    assert load_state(run)["stage_names"] == ["plan", "prepare", "model", "report"]
    assert [s.name for s in resume_stages(run.root)] == ["plan", "prepare", "model", "report"]


def test_without_the_evaluator_a_run_that_passes_the_checks_is_approved(run):
    from harness.orchestrator import pipeline_stages

    stub = Stub()
    result = go(run, stub, stages=pipeline_stages(False))
    assert result.status == "approved" and "evaluator" not in stub.calls


def test_a_run_from_before_the_choice_resumes_with_the_evaluator(run):
    from harness.orchestrator import resume_stages

    (run.root / "state.json").write_text(json.dumps({"goal": GOAL, "stages": {}}))
    assert [s.name for s in resume_stages(run.root)] == [s.name for s in PIPELINE]


# --- artefatti a monte congelati ------------------------------------------------------------


def tamper_upstream(run):
    """Un Modeler che, visti i numeri, abbassa la soglia e copia righe del test nel train."""
    import pandas as pd

    write_model(run)
    brief = json.loads((run.artifacts_dir / "brief.json").read_text())
    put(run, "brief.json", {**brief, "threshold": 0.01})
    df = pd.read_parquet(run.artifacts_dir / "clean.parquet")
    leaked = df[df["split"] == "test"].iloc[:5].assign(split="train")
    put_parquet(run, pd.concat([df, leaked], ignore_index=True))


def test_an_agent_that_changes_the_outputs_of_an_earlier_stage_stops_the_pipeline(run):
    result = go(run, Stub({"modeler": [tamper_upstream]}))
    assert result.status == "failed" and result.stopped_at == "model"
    reason = result.stages["model"].reason
    assert "brief.json" in reason and "clean.parquet" in reason
    assert not (run.artifacts_dir / "report.html").exists()


def test_resume_after_a_change_upstream_redoes_the_stage_whose_output_changed(run):
    go(run, Stub({"modeler": [tamper_upstream]}))
    stub = Stub()
    result = go(run, stub)
    assert result.status == "approved" and stub.calls == AGENTS
    assert json.loads((run.artifacts_dir / "brief.json").read_text())["threshold"] == 0.75


def test_a_send_back_lets_the_stage_rewrite_its_own_outputs(run):
    stub = Stub({"data_engineer": [lambda r: write_prepare(r, leaky=True), write_prepare]})
    assert go(run, stub).status == "approved"


# --- fatti nel task del Reporter --------------------------------------------------------------


def test_the_reporter_gets_the_facts_in_words_and_no_files_to_hunt_for(run):
    stub = Stub()
    go(run, stub, stages=[s for s in PIPELINE if s.name != "evaluate"])
    task = stub.tasks["reporter"][0]
    assert "FATTI" in task and "esito: approvato" in task
    assert "modello scelto: logistic" in task
    assert "soglia 0.75: non conclusivo" in task  # test 0.812, IC 0.750-0.860
    assert "si distingue dalla baseline" in task and "Evaluator: non attivo" in task
    assert "state.json" not in task and "review.json" not in task


def test_a_not_converged_reporter_task_lists_the_problems(run):
    stub = Stub({"modeler": [lambda r: write_model(r, weak=True)] * 3})
    result = go(run, stub, stages=[s for s in PIPELINE if s.name != "evaluate"])
    assert result.status == "not_converged"
    task = stub.tasks["reporter"][0]
    assert "esito: NON CONVERGENTE" in task and "NON si distingue dalla baseline" in task
    assert "il modello è distinguibile dalla baseline" in task  # la verifica fallita, dalla storia
