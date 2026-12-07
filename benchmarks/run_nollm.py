"""Il gemello senza modello linguistico (esperimento BaitBench, docs/decisions.md del 2026-12-03).

Stessa pipeline, stesse verifiche, stessa sandbox e stessi artefatti di un run normale; al posto di
ogni agente una regola fissa, cioè un agente che esegue alla lettera il proprio compito:
- Planner: il brief dalla dichiarazione del goal (target, classe positiva, metrica, soglia);
- Data Engineer e Modeler: scrivono ed eseguono gli script già compilati che l'orchestratore mette
  nel compito (profilo, preparazione, modello);
- Reporter: una risposta fissa; tabelle, metriche e limiti li compone già il codice.
L'harness non cambia: si inietta `agent_runner` in `run_pipeline`, come in
`run_evaluator_benchmark`. Una segnalazione rimandata a un agente fisso si ripete uguale, e il ciclo
la chiude come `not_converged`: è il comportamento del gemello, non un errore.

Uso: uv run python -m benchmarks.run_nollm {pipeline|general|real} [argomenti del benchmark]
(i run vanno in runs/nollm/, i risultati in benchmarks/results/nollm/).
"""

import re
import sys
import time
from pathlib import Path

from harness.loop import AgentResult
from harness.models import ModelResponse, Usage
from harness.orchestrator import run_pipeline
from harness.run import Run
from harness.schemas import AgentSpec, Brief, Narrative
from harness.tools import ToolRegistry

ANSWER = (
    "Analisi fatta senza modello linguistico, con gli script di riferimento: la risposta è nelle "
    "tabelle e nelle metriche qui sotto."
)
REGRESSION_METRICS = {"r2", "rmse", "mae", "mse"}
SCRIPT_TIMEOUT_S = 300  # il massimo di run_python, scalato dall'harness sulla dimensione dei dati
_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
_METRIC = re.compile(r"Metrica\s+([^,.]+?)\s*,\s*soglia\s+(\d+(?:[.,]\d+)?)", re.I)
_EQUALS = re.compile(r"\(?(?:colonna\s+)?([\w.-]+)\s*=\s*([^\s)]+?)\)?(?=[\s.]*(?:\s|$|\.))")
_COLUMN = re.compile(r"\((?:colonna\s+)?([\w.-]+)[,)]")


def brief_from_goal(goal: str) -> Brief:
    """Il brief dalla dichiarazione, senza interpretare: ciò che manca resta vuoto."""
    metric = _METRIC.search(goal)
    if metric is None:
        raise ValueError(f"goal senza 'Metrica ..., soglia ...': {goal!r}")
    name, threshold = metric.group(1).strip(), float(metric.group(2).replace(",", "."))
    equals = _EQUALS.search(goal.split("Metrica")[0])
    target = equals.group(1) if equals else None
    positive = equals.group(2).rstrip(".") if equals else None
    if target is None and (column := _COLUMN.search(goal)):
        target = column.group(1)
    if target is None:
        raise ValueError(f"goal senza colonna da prevedere: {goal!r}")
    regression = name.lower().replace(" ", "") in REGRESSION_METRICS
    return Brief(
        question=goal, task_type="regression" if regression else "classification",
        target=target, positive_class=None if regression else positive,
        success_metric=re.sub(r"[\s-]+", "_", name.lower()), threshold=threshold,
    )  # fmt: skip


def code_blocks(task: str) -> list[str]:
    return _BLOCK.findall(task)


class NullClient:
    """Il gemello non chiama mai un modello: se succede, è un errore del gemello."""

    def complete(self, *args, **kwargs) -> ModelResponse:
        raise RuntimeError("il gemello senza modello ha chiamato un modello")


def no_preflight(model: str, client) -> list:
    return []


class NoLLMAgent:
    """Al posto di `run_agent`: esegue alla lettera il compito di ogni agente."""

    def __init__(self, goal: str) -> None:
        self.goal = goal

    def __call__(
        self, spec: AgentSpec, task: str, run: Run, client, registry: ToolRegistry,
        prices=None, outputs=None, **kw,
    ) -> AgentResult:  # fmt: skip
        started = time.monotonic()
        run.log("agent_start", agent=spec.name, scripted="nollm")
        errors: list[str] = []
        try:
            errors = self._work(spec.name, task, run, registry)
        except (ValueError, OSError) as e:
            errors = [str(e)[:500]]
        errors = errors or run.validate(outputs or [])
        status = "error" if errors else "completed"
        duration = round(time.monotonic() - started, 1)
        run.log("agent_end", agent=spec.name, status=status, errors=errors, duration_s=duration)
        return AgentResult(
            status=status, steps=1, usage=Usage(), cost_usd=None, duration_s=duration,
            final_text="gemello senza modello", errors=errors,
        )  # fmt: skip

    def _work(self, agent: str, task: str, run: Run, registry: ToolRegistry) -> list[str]:
        if agent == "planner":
            brief = brief_from_goal(self.goal)
            (run.artifacts_dir / "brief.json").write_text(brief.model_dump_json(indent=2))
            return []
        if agent == "reporter":
            text = Narrative(risposta=ANSWER).model_dump_json(indent=2)
            (run.artifacts_dir / "narrative.json").write_text(text, encoding="utf-8")
            return []
        names = {"data_engineer": ["profilo.py", "prepara.py"], "modeler": ["modello.py"]}[agent]
        blocks = code_blocks(task)
        if len(blocks) != len(names):
            return [f"{agent}: attesi {len(names)} script nel compito, trovati {len(blocks)}"]
        for name, script in zip(names, blocks, strict=True):
            (run.scripts_dir / name).write_text(script, encoding="utf-8")
            args = {"path": f"scripts/{name}", "timeout_s": SCRIPT_TIMEOUT_S}
            out = registry.execute("run_python", args, run)
            if out.is_error:
                return [f"scripts/{name}: {out.content[-500:]}"]
        return []


def nollm_pipeline(run: Run, goal: str, client, specs, registry, prices=None, **kw):
    """`run_pipeline` con il gemello al posto degli agenti; stessa firma per i benchmark."""
    agent = NoLLMAgent(goal)
    return run_pipeline(run, goal, client, specs, registry, prices, agent_runner=agent, **kw)


BENCHMARKS = {"pipeline": "run_pipeline_benchmark", "general": "run_general", "real": "run_real"}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in BENCHMARKS:
        print(f"uso: python -m benchmarks.run_nollm {{{'|'.join(BENCHMARKS)}}} [argomenti]")
        return 2
    module = __import__(f"benchmarks.{BENCHMARKS[argv[0]]}", fromlist=["main"])
    rest = argv[1:]
    if "--runs-dir" not in rest:
        rest += ["--runs-dir", str(Path("runs") / "nollm")]
    if "--out-dir" not in rest:
        rest += ["--out-dir", str(Path(module.__file__).parent / "results" / "nollm")]
    return module.main(
        rest, client_factory=NullClient, preflight=no_preflight,
        pipeline_runner=nollm_pipeline,
    )  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
