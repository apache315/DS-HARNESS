"""Il gemello senza modello (`run_nollm`): brief dalla dichiarazione, script del compito."""

import json
from pathlib import Path

import pytest

from benchmarks.run_nollm import NoLLMAgent, NullClient, brief_from_goal, code_blocks
from harness.run import Run
from harness.schemas import AgentSpec


@pytest.mark.parametrize(
    ("goal", "task", "target", "positive", "metric", "threshold"),
    [
        ("Prevedi se un richiedente sarà un cattivo pagatore (class = bad). Metrica ROC-AUC, "
         "soglia 0.75.", "classification", "class", "bad", "roc_auc", 0.75),
        ("Prevedi se una persona ha un reddito oltre 50.000 dollari (income = >50K). Metrica "
         "ROC-AUC, soglia 0.75.", "classification", "income", ">50K", "roc_auc", 0.75),
        ("Prevedi la progressione della malattia a un anno (colonna progression). Metrica R2, "
         "soglia 0.4.", "regression", "progression", None, "r2", 0.4),
        ("Prevedi la varietà del vino (colonna cultivar, tre classi). Metrica F1 macro, soglia "
         "0.9.", "classification", "cultivar", None, "f1_macro", 0.9),
        ("Prevedi frode = si. Metrica ROC-AUC, soglia 0,7. Un falso allarme costa 1, un caso "
         "mancato 5.", "classification", "frode", "si", "roc_auc", 0.7),
    ],
)  # fmt: skip
def test_the_brief_comes_from_the_declaration(goal, task, target, positive, metric, threshold):
    brief = brief_from_goal(goal)
    assert (brief.task_type, brief.target, brief.positive_class) == (task, target, positive)
    assert (brief.success_metric, brief.threshold) == (metric, threshold)
    assert brief.decision is None and brief.costs is None  # niente che l'utente non abbia scritto


def test_a_goal_without_metric_or_column_is_refused():
    with pytest.raises(ValueError, match="Metrica"):
        brief_from_goal("Prevedi class = bad.")
    with pytest.raises(ValueError, match="colonna"):
        brief_from_goal("Prevedi il rischio. Metrica ROC-AUC, soglia 0.7.")


def test_the_twin_never_calls_a_model():
    with pytest.raises(RuntimeError, match="senza modello"):
        NullClient().complete("m", "s", [], [], 10)


class Output:
    def __init__(self, error: bool = False) -> None:
        self.is_error, self.content = error, "Traceback: boom" if error else "ok"


class Registry:
    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[str] = []
        self.fail = fail

    def execute(self, name: str, args: dict, run: Run) -> Output:
        assert name == "run_python" and args["timeout_s"] <= 300
        self.calls.append(args["path"])
        return Output(error=args["path"] == self.fail)


def spec(name: str) -> AgentSpec:
    return AgentSpec(name=name, model="nessuno", tools=[], inputs=[], outputs=["x"], max_steps=1,
                     max_tokens=1, system_prompt="-")  # fmt: skip


TASK = "Compito.\n```python\nprint('profilo')\n```\ntesto\n```python\nprint('prepara')\n```"


def _run(tmp_path: Path) -> Run:
    csv = tmp_path / "x.csv"
    csv.write_text("a,b\n1,2\n")
    return Run.create(csv, base=tmp_path / "runs", run_id="r")


def test_each_agent_does_exactly_its_task(tmp_path):
    run, registry = _run(tmp_path), Registry()
    agent = NoLLMAgent("Prevedi b = 2. Metrica ROC-AUC, soglia 0.7.")
    assert agent(spec("planner"), "-", run, None, registry).status == "completed"
    assert json.loads((run.artifacts_dir / "brief.json").read_text())["target"] == "b"
    result = agent(spec("data_engineer"), TASK, run, None, registry)
    assert result.status == "completed" and result.usage.input_tokens == 0
    assert registry.calls == ["scripts/profilo.py", "scripts/prepara.py"]  # nell'ordine del compito
    assert (run.scripts_dir / "prepara.py").read_text() == "print('prepara')\n"
    assert code_blocks(TASK) == ["print('profilo')\n", "print('prepara')\n"]
    assert agent(spec("reporter"), "-", run, None, registry).status == "completed"
    assert json.loads((run.artifacts_dir / "narrative.json").read_text())["risposta"]


def test_a_failing_script_or_a_missing_one_stops_the_agent(tmp_path):
    run = _run(tmp_path)
    agent = NoLLMAgent("Prevedi b = 2. Metrica ROC-AUC, soglia 0.7.")
    failing = agent(spec("data_engineer"), TASK, run, None, Registry(fail="scripts/profilo.py"))
    assert failing.status == "error" and "boom" in failing.errors[0]
    missing = agent(spec("modeler"), "nessuno script", run, None, Registry())
    assert missing.status == "error" and "attesi 1 script" in missing.errors[0]
