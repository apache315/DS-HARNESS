"""Pipeline intera attraverso loop, orchestratore, tool, sandbox e verifiche reali.

Il modello è programmato (`PolicyClient`): per ogni agente fa ciò che farebbe un buon agente, cioè
scrive ed esegue gli script di riferimento dei prompt, compone il rapporto dai loro output e tiene
conto delle segnalazioni. Così si prova tutto il cablaggio, ciclo di ritorno e ripresa compresi,
senza un modello vero.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.compare_m0 import compare
from harness.models import Message, ModelError, ModelResponse, ToolCall, Usage
from harness.orchestrator import PIPELINE, load_state, run_pipeline
from harness.run import Run
from harness.sandbox import sandbox_available
from harness.schemas import load_spec
from harness.tools import default_registry
from tests.test_reference_scripts import CSV_NAME, python_blocks

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
AGENTS = Path(__file__).parent.parent / "agents"
BRIEF = {
    "schema_version": 1,
    "question": "Chi è un cattivo pagatore?",
    "task_type": "classification",
    "target": "class",
    "positive_class": "bad",
    "success_metric": "roc_auc",
    "threshold": 0.7,
}
ID = {
    "Planner": "planner",
    "Data Engineer": "data_engineer",
    "Modeler": "modeler",
    "Evaluator": "evaluator",
    "Reporter": "reporter",
}


def agent_of(system: str) -> str:
    return next(v for k, v in ID.items() if f"Sei l'{k}" in system or f"Sei il {k}" in system)


def call(name: str, i: int, **args) -> ModelResponse:
    msg = Message(role="assistant", tool_calls=[ToolCall(id=f"{name}{i}", name=name, args=args)])
    usage = Usage(input_tokens=500, output_tokens=50)
    return ModelResponse(message=msg, usage=usage, stop_reason="tool_use", model="prog")


def done(text="fatto") -> ModelResponse:
    usage = Usage(input_tokens=500, output_tokens=5)
    message = Message(role="assistant", text=text)
    return ModelResponse(message=message, usage=usage, stop_reason="end_turn", model="prog")


def last_json(messages: list[Message], nth: int) -> dict:
    """JSON stampato dall'n-esimo run_python eseguito (ultima riga che inizia con '{')."""
    outs = [r.content for m in messages for r in m.tool_results if "--- stdout ---" in r.content]
    return json.loads([ln for ln in outs[nth].splitlines() if ln.startswith("{")][-1])


def dropped_columns(messages: list[Message]) -> list[str]:
    """Colonne con leakage indicate nelle SEGNALAZIONI del task, se ce ne sono."""
    text = messages[0].text
    found = re.search(r"colonne che contengono quasi il target: (.*?)(?:\n|$)", text)
    return re.findall(r"([A-Za-z_]+) \((?:AUC|Cram)", found.group(1)) if found else []


class PolicyClient:
    def __init__(self, crash_agent=None):
        self.calls: list[str] = []
        self.crash_agent = crash_agent

    def complete(self, model, system, messages, tools, max_tokens):
        agent = agent_of(system)
        self.calls.append(agent)
        if agent == self.crash_agent:
            raise ModelError("HTTP 400: No model loaded")
        step = sum(1 for m in messages if m.role == "assistant")
        blocks = python_blocks(agent)
        csv = lambda code: code.replace("input/NOME.csv", f"input/{CSV_NAME}")  # noqa: E731
        return getattr(self, agent)(step, messages, blocks, csv)

    def planner(self, step, messages, blocks, csv):
        write = call("write_file", 0, path="artifacts/brief.json", content=json.dumps(BRIEF))
        return [write, done()][step]

    def columns_to_drop(self, messages):
        return dropped_columns(messages)

    def data_engineer(self, step, messages, blocks, csv):
        drop = self.columns_to_drop(messages)
        prepara = csv(blocks[1])
        if drop:  # il lavoro rifatto dopo una segnalazione: le colonne indicate vanno in `drop`
            prepara = prepara.replace("drop = []", f"drop = {drop!r}")
        actions = [
            call("write_file", 0, path="scripts/profilo.py", content=csv(blocks[0])),
            call("run_python", 1, path="scripts/profilo.py"),
            call("write_file", 2, path="scripts/prepara.py", content=prepara),
            call("run_python", 3, path="scripts/prepara.py"),
        ]
        return actions[step] if step < 4 else done()

    def modeler(self, step, messages, blocks, csv):
        # Lo script di riferimento arriva nel task, scelto dall'orchestratore per tipo di problema.
        script = re.search(r"```python\n(.*?)```", messages[0].text, flags=re.S).group(1)
        actions = [
            call("write_file", 0, path="scripts/modello.py", content=script),
            call("run_python", 1, path="scripts/modello.py", timeout_s=240),
        ]
        return actions[step] if step < 2 else done()

    def evaluator(self, step, messages, blocks, csv):
        if step == 2:
            ev = last_json(messages, 0)
            ok = abs(ev["dichiarato_test"] - ev["riferimento_test"]) < 0.1
            issues = [] if ok else [
                {"severity": "major", "category": "validation", "file": "artifacts/metrics.json",
                 "evidence": "numero non riproducibile", "send_back_to": "modeler"}
            ]  # fmt: skip
            review = {"approved": ok, "issues": issues, "confidence": 0.8}
            return call("write_file", 2, path="artifacts/review.json", content=json.dumps(review))
        actions = [
            call("write_file", 0, path="scripts/verifica.py", content=blocks[0]),
            call("run_python", 1, path="scripts/verifica.py"),
        ]
        return actions[step] if step < 2 else done()

    def reporter(self, step, messages, blocks, csv):
        narrative = {
            "risposta": "Sì, con riserve: il modello supera la baseline ma l'intervallo è largo.",
            "note": ["Test piccolo: intervallo largo."],
        }
        write = call(
            "write_file", 0, path="artifacts/narrative.json", content=json.dumps(narrative)
        )
        return [write, done()][step]


def make_dataset(tmp_path_factory, kind="plain"):
    rng = np.random.default_rng(3)
    n = 500
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(scale=0.8, size=n) > 0.6, "bad", "good")
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, n),
            "amount": rng.lognormal(7, 0.6, n).round(0),
            "signal": x.round(3),
            "housing": rng.choice(["own", "rent", "free"], n),
            "class": y,
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "amount"] = np.nan
    if kind == "leak":
        frac = np.where(y == "bad", rng.uniform(0, 0.4, n), rng.uniform(0.7, 1, n))
        df["repaid_fraction"] = frac.round(3)
    if kind == "no_signal":
        df["class"] = rng.permutation(y)
    path = tmp_path_factory.mktemp(f"e2e_{kind}") / CSV_NAME
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory)


def specs():
    registry = default_registry()
    return {s.agent: load_spec(AGENTS / f"{s.agent}.md", registry.names()) for s in PIPELINE}


def script_runs(run):
    events = [json.loads(ln) for ln in (run.root / "events.jsonl").read_text().splitlines()]
    return [e["script"] for e in events if e["kind"] == "script_run" and e["exit_code"] == 0]


def test_whole_pipeline_with_real_loop_tools_sandbox_and_checks(dataset, tmp_path):
    run = Run.create(dataset, base=tmp_path / "runs", run_id="e2e")
    client = PolicyClient()
    result = run_pipeline(
        run, "Prevedi i cattivi pagatori", client, specs(), default_registry(), stages=PIPELINE
    )
    assert result.status == "approved", {n: (r.status, r.reason) for n, r in result.stages.items()}
    assert result.iterations == 0 and [r.status for r in result.stages.values()] == ["done"] * 5

    state = load_state(run)
    all_checks = [c for st in state["stages"].values() for c in st["checks"]]
    assert all_checks and all(c["ok"] for c in all_checks), [c for c in all_checks if not c["ok"]]
    for name in ("brief", "quality_report", "metrics", "review", "checks"):
        assert (run.artifacts_dir / f"{name}.json").is_file(), name
    assert (run.artifacts_dir / "clean.parquet").is_file() and (
        run.artifacts_dir / "report.html"
    ).is_file()
    report = (run.artifacts_dir / "report.html").read_text()
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert f"{metrics['test']['value']:.3f}" in report and "Sì, con riserve" in report
    assert metrics["test_evaluations"] == 1 and metrics["baseline"]["test"] == pytest.approx(0.5)

    # Gli agenti non scrivono i numeri: metrics.json esiste solo perché l'ha prodotto uno script.
    assert script_runs(run) == [
        "scripts/profilo.py", "scripts/prepara.py", "scripts/modello.py",
        "scripts/verifica.py",
    ]  # fmt: skip
    manifest = json.loads((run.root / "run.json").read_text())
    assert set(manifest["agents"]) == set(client.calls)
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["agents"]["evaluator"]["spec_sha256"])
    assert compare(run.root).lines  # il confronto con M0 è definito per credit-g: qui gira sui file


def test_planted_leakage_is_found_by_the_code_and_fixed_by_the_data_engineer(
    tmp_path_factory, tmp_path
):
    data = make_dataset(tmp_path_factory, "leak")
    run = Run.create(data, base=tmp_path / "runs", run_id="leak")
    result = run_pipeline(
        run, "obiettivo", PolicyClient(), specs(), default_registry(), stages=PIPELINE
    )
    assert result.status == "approved" and result.iterations == 1
    (h,) = result.history
    assert h["source"] == "checks" and h["sent_back_to"] == "data_engineer"
    issue = h["issues"][0]
    assert issue["category"] == "leakage" and "repaid_fraction" in issue["evidence"]
    assert result.stages["prepare"].attempts == 2
    clean = pd.read_parquet(run.artifacts_dir / "clean.parquet")
    assert "repaid_fraction" not in clean.columns  # il rimedio: colonna tolta prima dello split
    quality = json.loads((run.artifacts_dir / "quality_report.json").read_text())
    assert any("repaid_fraction" in t["description"] for t in quality["transformations"])
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert metrics["test"]["value"] < 0.95  # senza la colonna che regala il target
    report = (run.artifacts_dir / "report.html").read_text()
    assert "repaid_fraction" in report  # il problema trovato è dichiarato nel report


def test_a_dataset_without_signal_ends_not_converged_and_the_report_says_so(
    tmp_path_factory, tmp_path
):
    data = make_dataset(tmp_path_factory, "no_signal")
    run = Run.create(data, base=tmp_path / "runs", run_id="nosignal")
    client = PolicyClient()
    result = run_pipeline(run, "obiettivo", client, specs(), default_registry(), stages=PIPELINE)
    # Il Modeler riprova una volta, il controllo fallisce di nuovo: ci si ferma senza la terza.
    assert result.status == "not_converged" and result.iterations == 2
    assert client.calls.count("modeler") >= 2 and "evaluator" not in client.calls
    assert all(h["issues"][0]["category"] == "metric" for h in result.history)
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert metrics["test"]["ci_low"] < 0.6  # nessun segnale: l'intervallo include la baseline
    report = (run.artifacts_dir / "report.html").read_text().lower()
    assert "non convergente" in report and "senza segnale" in report


def test_crash_in_the_model_stage_then_resume_does_not_redo_finished_stages(dataset, tmp_path):
    run = Run.create(dataset, base=tmp_path / "runs", run_id="crash")
    first = PolicyClient(crash_agent="modeler")
    result = run_pipeline(run, "obiettivo", first, specs(), default_registry(), stages=PIPELINE)
    assert result.status == "failed" and result.stopped_at == "model"
    assert "agente: error" in result.stages["model"].reason
    assert {"planner", "data_engineer"} <= set(first.calls) and "reporter" not in first.calls
    brief_before = (run.artifacts_dir / "brief.json").read_bytes()
    parquet_before = (run.artifacts_dir / "clean.parquet").read_bytes()

    second = PolicyClient()
    resumed = run_pipeline(run, "obiettivo", second, specs(), default_registry(), stages=PIPELINE)
    assert resumed.status == "approved"
    assert set(second.calls) == {"modeler", "evaluator", "reporter"}  # Planner e DE non ripartono
    assert (run.artifacts_dir / "brief.json").read_bytes() == brief_before
    assert (run.artifacts_dir / "clean.parquet").read_bytes() == parquet_before
    assert load_state(run)["status"] == "approved"


class LearningClient(PolicyClient):
    """Come un modello che applica le LEZIONI APPRESE: toglie subito le colonne `suspect`."""

    def columns_to_drop(self, messages):
        if "LEZIONI APPRESE" in messages[0].text and any(
            "--- stdout ---" in r.content for m in messages for r in m.tool_results
        ):
            return [c["column"] for c in last_json(messages, 0)["leakage_checks"] if c["suspect"]]
        return super().columns_to_drop(messages)


def test_a_lesson_written_in_one_run_is_applied_in_the_next(tmp_path_factory, tmp_path):
    from harness.memory import GUIDANCE, LessonStore

    data = make_dataset(tmp_path_factory, "leak")
    store = LessonStore(tmp_path / "memory" / "lessons.md")
    run_args = (specs(), default_registry())

    first = Run.create(data, base=tmp_path / "runs", run_id="uno")
    r1 = run_pipeline(
        first, "obiettivo", LearningClient(), *run_args, stages=PIPELINE, lessons=store
    )
    assert r1.status == "approved" and r1.iterations == 1  # il controllo del codice lo rimanda
    assert store.for_agent("data_engineer") == [GUIDANCE["leakage"][1]]

    second = Run.create(data, base=tmp_path / "runs", run_id="due")
    r2 = run_pipeline(
        second, "obiettivo", LearningClient(), *run_args, stages=PIPELINE, lessons=store
    )
    assert r2.status == "approved" and r2.iterations == 0 and r2.history == []
    assert r2.stages["prepare"].attempts == 1  # corretto al primo colpo, senza rimando
    clean = pd.read_parquet(second.artifacts_dir / "clean.parquet")
    assert "repaid_fraction" not in clean.columns
    assert len(store.load()) == 1  # la stessa lezione non si accumula

    third = Run.create(data, base=tmp_path / "runs", run_id="tre")
    r3 = run_pipeline(
        third, "obiettivo", PolicyClient(), *run_args, stages=PIPELINE
    )  # senza memoria: serve il rimando
    assert r3.iterations == 1


def test_a_lesson_does_not_remove_columns_from_a_dataset_without_suspects(
    tmp_path_factory, tmp_path
):
    from harness.memory import GUIDANCE, Lesson, LessonStore

    store = LessonStore(tmp_path / "lessons.md")
    store.record([Lesson(*GUIDANCE["leakage"])])
    data = make_dataset(tmp_path_factory, "plain")
    run = Run.create(data, base=tmp_path / "runs", run_id="pulito")
    result = run_pipeline(
        run,
        "obiettivo",
        LearningClient(),
        specs(),
        default_registry(),
        stages=PIPELINE,
        lessons=store,
    )
    assert result.status == "approved" and result.iterations == 0
    plain = pd.read_csv(data)
    clean = pd.read_parquet(run.artifacts_dir / "clean.parquet")
    assert set(clean.columns) == set(plain.columns) | {"split"}  # nessuna colonna tolta


class OtherProblemClient(PolicyClient):
    """Come PolicyClient, ma per regressione o più classi: brief e profilo adattati al problema."""

    def __init__(self, brief, task):
        super().__init__()
        self.brief, self.task = brief, task
        self.model_tasks: list[str] = []

    def planner(self, step, messages, blocks, csv):
        write = call("write_file", 0, path="artifacts/brief.json", content=json.dumps(self.brief))
        return [write, done()][step]

    def data_engineer(self, step, messages, blocks, csv):
        from tests.test_reference_scripts import PROFILE_LINE

        line = f'target, positive, task = "y", None, "{self.task}"'
        return super().data_engineer(
            step, messages, [blocks[0].replace(PROFILE_LINE, line), blocks[1]], csv
        )

    def modeler(self, step, messages, blocks, csv):
        self.model_tasks.append(messages[0].text)
        return super().modeler(step, messages, blocks, csv)


@pytest.mark.parametrize("kind", ["regression", "multiclass"])
def test_regression_and_multiclass_run_end_to_end_without_the_binary_only_evaluator(kind, tmp_path):
    from tests.test_reference_scripts import other_problem

    data = tmp_path / CSV_NAME
    brief = {"schema_version": 1, **other_problem(kind, data)}
    client = OtherProblemClient(brief, "regression" if kind == "regression" else "classification")
    run = Run.create(data, base=tmp_path / "runs", run_id=kind)
    result = run_pipeline(
        run, "obiettivo", client, specs(), default_registry(), stages=PIPELINE
    )  # Evaluator incluso
    assert result.status == "approved", result.stages
    assert "evaluator" not in client.calls  # saltato: verifica.py è solo binario
    (task,) = set(client.model_tasks)
    assert f"Script di riferimento per questo problema ({kind})" in task
    metrics = json.loads((run.artifacts_dir / "metrics.json").read_text())
    assert metrics["metric"] == brief["success_metric"]
    assert metrics["test"]["value"] > metrics["baseline"]["test"] + 0.2
    quality = json.loads((run.artifacts_dir / "quality_report.json").read_text())
    assert quality["split"]["stratified_by"] == (None if kind == "regression" else "y")
    page = (run.artifacts_dir / "report.html").read_text()
    assert f"{metrics['test']['value']:.3f}" in page
    skipped = [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "stage_skipped" and e.get("stage") == "evaluate" for e in skipped)
