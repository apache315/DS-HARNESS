"""Macchina a stati deterministica: PLAN, PREPARE, MODEL, [EVALUATE], REPORT, con ciclo di ritorno.

L'orchestratore è codice, non un modello. Dopo ogni fase girano le verifiche di `checks.py`: un
blocker correggibile, oppure un verdetto non approvato dell'Evaluator, rimanda il lavoro all'agente
indicato dall'issue più grave, con le segnalazioni nel task. Dopo MAX_ITERATIONS rimandi senza
approvazione, o appena la stessa verifica del codice fallisce di nuovo dopo un rimando, il run
termina come "non convergente" e il Reporter lo dichiara. Dopo ogni fase si
scrive `state.json` (nella radice del run, dove gli agenti non possono scrivere): `resume` salta le
fasi già valide e rifà tutto dalla prima non valida in poi. Un run concluso non si rilancia.
Le uscite di una fase superata sono congelate: `state.json` ne tiene lo sha256 e, se un agente
successivo le cambia, la pipeline si ferma (la ripresa rifà la fase le cui uscite sono cambiate).

Esiti: `approved` (verifiche superate e, se l'Evaluator è acceso, suo verdetto positivo),
`not_converged`, `failed` (un agente è fallito o una verifica non correggibile non è passata),
`rejected` (l'ingresso dei dati si è fermato su un'ambiguità: nessun agente parte, serve una
dichiarazione dell'utente e un run nuovo).
Interfaccia: `run_pipeline(run, goal, client, specs, registry) -> PipelineResult`.
"""

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from harness.checks import (
    MIN_GAIN_OVER_BASELINE,
    CheckResult,
    blockers,
    declared_column_line,
    issues_from_checks,
    load_artifact,
    run_checks,
    write_checks,
)
from harness.decision import load_decision, write_decision
from harness.events import ModelPrice
from harness.importance import load_importance, suspects, write_importance
from harness.ingest import ingest_run, load_ingest
from harness.loop import AgentResult, run_agent
from harness.models import ModelClient
from harness.profile import (
    MIN_CLASS_CASES,
    ensure_profile,
    input_csv,
    load_profile,
    scarce_classes,
    summary,
    update_target,
)
from harness.report import render_report, threshold_verdict
from harness.run import Run
from harness.schemas import (
    AgentSpec,
    Brief,
    DataSpec,
    Issue,
    Metrics,
    QualityReport,
    Rejection,
    Verdict,
    keep_user_numbers,
    problem_kind,
)
from harness.toolbox import compile_model_script, load_toolbox, write_toolbox
from harness.tools import ToolRegistry, agent_seconds

SEED = 42
TEST_FRACTION = 0.3
MAX_ITERATIONS = 3
REFERENCE_DIR = Path(__file__).parent.parent / "agents" / "reference"  # script del Modeler per tipo
STATE_FILE = "state.json"
SERVER_DOWN = "server del modello non disponibile"
FINISHED = ("approved", "not_converged", "rejected")  # un run concluso non si rilancia
AWAITING = "awaiting_confirmation"  # ingresso fatto, si aspetta il sì prima del modello remoto
SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2}
REPORT_RETRIES = 2  # rifacimenti del solo report, a parte il budget del ciclo di valutazione
AGENT_STAGE = {
    "planner": "plan",
    "data_engineer": "prepare",
    "modeler": "model",
    "reporter": "report",
}


@dataclass(frozen=True)
class Stage:
    name: str
    agent: str
    outputs: list[str]
    task: Callable[[str, dict[str, Any]], str]  # (goal, contesto) -> testo del task
    # Codice eseguito dopo che l'agente ha finito e prima delle verifiche (es. rendere l'HTML).
    post: Callable[[Run], Any] | None = None


def _intro(goal: str) -> str:
    return f"Obiettivo dell'utente: {goal}\n\n"


def _feedback(ctx: dict[str, Any]) -> str:
    text = ctx.get("feedback") or ""
    return f"\n\nSEGNALAZIONI da correggere (dal controllo precedente):\n{text}" if text else ""


def _profile(ctx: dict[str, Any]) -> str:
    text = ctx.get("profile") or ""
    return f"\n\n{text}" if text else ""


def _plan_task(goal: str, ctx: dict[str, Any]) -> str:
    hint = (
        " Il PROFILO qui sotto elenca già colonne, tipi e mancanti: con una query verifica solo "
        "i valori del target."
        if ctx.get("profile")
        else ""
    )
    return (
        _intro(goal) + "Scrivi il brief (artifacts/brief.json)." + hint + _profile(ctx)
        + _feedback(ctx)
    )  # fmt: skip


SPLIT_TEXT = {
    "random": "casuale, stratificato sul target se è una classificazione",
    "time": "nel tempo, dichiarato dall'utente: train sulle righe più vecchie, test sulle recenti",
    # KDD-54: con "righe più vecchie" Gemma cercava una colonna del tempo e riordinava il file.
    "time_order": "nell'ordine delle righe del file, dichiarato dall'utente: il file è già in "
    "ordine di tempo, non riordinarlo su nessuna colonna; train sulle prime righe, test sulle "
    "ultime",
    "group": "per gruppo, dichiarato dall'utente: ogni gruppo sta tutto nel train o tutto nel test",
}


def _split_text_key(kind: str, script: str | None) -> str:
    return "time_order" if kind == "time" and script and "\nCOLUMN = None" in script else kind


def _prepare_task(goal: str, ctx: dict[str, Any]) -> str:
    kind, script = ctx.get("prepare") or ("random", None)
    profile = profile_block(ctx["profile_script"]) if ctx.get("profile_script") else ""
    reference = (
        f"\n\nScript di riferimento scripts/prepara.py per questo run ({kind}), già compilato:"
        f"\n```python\n{script}```"
        if script
        else ""
    )
    return (
        _intro(goal) + "Il brief è in artifacts/brief.json (target e classe positiva). "
        "Produci artifacts/quality_report.json e artifacts/clean.parquet con uno script. "
        f"Lo split train/test va fissato qui: seed {SEED}, test {TEST_FRACTION:.0%}, "
        f"{SPLIT_TEXT[_split_text_key(kind, script)]}; colonna `split` con valori `train` e "
        "`test`, descritto nel campo "
        "`split` del rapporto." + _profile(ctx) + profile + reference + _feedback(ctx)
    )


def _model_task(goal: str, ctx: dict[str, Any]) -> str:
    kind, script = ctx.get("reference") or (None, None)
    reference = (
        f"\n\nScript di riferimento per questo problema ({kind}):\n```python\n{script}```"
        if script
        else ""
    )
    return (
        _intro(goal) + "Leggi artifacts/brief.json; artifacts/clean.parquet lo legge lo script. "
        "Con uno script addestra una baseline e almeno due modelli (CV sul solo train, "
        f"seed {SEED}), scegli il migliore, valutalo UNA volta sul test e scrivi "
        "artifacts/metrics.json dallo script." + _profile(ctx) + reference + _feedback(ctx)
    )


PROFILED_STAGES = ("plan", "prepare", "model")  # il Reporter riceve i FATTI, non il profilo


def _profile_summary(run: Run) -> str | None:
    profile = load_profile(run)
    return summary(profile) if profile else None


def _profile_target(run: Run) -> None:
    brief = load_artifact(run, "brief.json", Brief)
    if brief is None:
        return
    try:
        update_target(run, brief)
    except (ValueError, TypeError) as e:  # il profilo è un aiuto: senza target il run prosegue
        run.log("profile_target_failed", error=str(e)[:300])


def _class_shortage(run: Run) -> Rejection | None:
    """Dopo il brief: troppo pochi casi in una classe per stimare qualcosa. Ci si ferma."""
    brief, csv = load_artifact(run, "brief.json", Brief), input_csv(run)
    scarce = scarce_classes(csv, brief) if brief and csv else {}
    if not scarce:
        return None
    return Rejection(
        reason=f"troppo pochi casi per classe nel target {brief.target}: ne servono almeno "
        f"{MIN_CLASS_CASES} per classe, perché il test ne abbia almeno 10",
        remedy="raccogli altri casi della classe rara, oppure unisci le classi rare in una sola "
        "e riformula l'obiettivo",
        details=[f"classe {k}: {n} casi" for k, n in scarce.items()],
    )


def _prepare_reference(run: Run) -> tuple[str, str] | None:
    """Lo script di preparazione per lo split dichiarato, con file e colonna già scritti."""
    ingest, csv = load_ingest(run), input_csv(run)
    spec = ingest.spec if ingest else DataSpec()
    kind = spec.split_kind()
    path = REFERENCE_DIR / f"prepara_{kind}.py"
    if csv is None or not path.is_file():
        return None
    column = spec.time_column or spec.group_column
    script = path.read_text(encoding="utf-8").replace("input/NOME.csv", f"input/{csv.name}")
    # Il commento dello schema ("None se...") invitava Gemma a sceglierne una (KDD-54).
    return kind, re.sub(r'^COLUMN = "COLONNA".*$', declared_column_line(column), script,
                        count=1, flags=re.M)  # fmt: skip


PROFILE_PARAMS = 'target, positive, task = "TARGET", "POSITIVE", "TASK"'


def profile_script(csv_name: str, target: str, positive: str | None, task: str) -> str:
    """`scripts/profilo.py` compilato: file, target, classe e tipo scritti dal codice (R4.3).

    In R5.7 Gemma, adattando lo schema, aggiunse `sep=';'` per il nome del file: compilato, non
    c'è più niente da adattare.
    """
    script = (REFERENCE_DIR / "profilo.py").read_text(encoding="utf-8")
    params = f"target, positive, task = {target!r}, {positive!r}, {task!r}"
    return script.replace("input/NOME.csv", f"input/{csv_name}").replace(PROFILE_PARAMS, params)


def profile_block(script: str) -> str:
    return ("\n\nScript scripts/profilo.py per questo run, già compilato: scrivilo così com'è ed "
            f"eseguilo per primo.\n```python\n{script}```")  # fmt: skip


def _keep_user_numbers(run: Run, goal: str) -> None:
    """Soglia, costi e decisione restano nel brief solo se scritti dall'utente (KDD-22)."""
    path = run.artifacts_dir / "brief.json"
    brief = load_artifact(run, "brief.json", Brief)
    if brief is None:
        return  # le verifiche del brief fermano il passo
    brief, notes = keep_user_numbers(brief, goal)
    if notes:
        path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        run.log("brief_corrected", notes=notes)


def _profile_reference(run: Run) -> str | None:
    brief, csv = load_artifact(run, "brief.json", Brief), input_csv(run)
    kind = problem_kind(brief) if brief else None
    if csv is None or kind is None or not brief.target:
        return None
    task = "regression" if kind == "regression" else "classification"
    positive = brief.positive_class if kind == "binary" else None
    return profile_script(csv.name, brief.target, positive, task)


def _problem(run: Run) -> str | None:
    path = run.artifacts_dir / "brief.json"
    if not path.is_file():
        return None
    return problem_kind(Brief.model_validate_json(path.read_text(encoding="utf-8")))


def _reference(run: Run) -> tuple[str, str] | None:
    kind = _problem(run)
    path = REFERENCE_DIR / f"modello_{kind}.py"
    if not kind or not path.is_file():
        return None
    return kind, compile_model_script(path.read_text(encoding="utf-8"), load_toolbox(run))


def _after_prepare(run: Run) -> None:
    """Dati finali pronti: leakage combinato (AF.3) e tecniche di metodo (P.1), dal codice."""
    write_importance(run)
    write_toolbox(run)


def _evaluate_task(goal: str, ctx: dict[str, Any]) -> str:
    # Contesto pulito: niente storia delle iterazioni né ragionamento degli altri agenti.
    return (
        _intro(goal) + "Valuta in modo indipendente il lavoro svolto. Leggi artifacts/brief.json, "
        "artifacts/quality_report.json, artifacts/metrics.json, artifacts/checks.json e gli script "
        "scripts/prepara.py e scripts/modello.py. Cerca errori. Scrivi artifacts/review.json."
    )


def _report_facts(run: Run, state: dict[str, Any]) -> str:
    """I fatti del run in parole, dai file: il Reporter non deve cercarli (misurato in R1)."""
    brief = load_artifact(run, "brief.json", Brief)
    metrics = load_artifact(run, "metrics.json", Metrics)
    quality = load_artifact(run, "quality_report.json", QualityReport)
    review = load_artifact(run, "review.json", Verdict)
    if state.get("outcome") == "not_converged":
        lines = ["esito: NON CONVERGENTE, nessun modello utile da usare"]
    else:
        lines = ["esito: approvato dalle verifiche automatiche"]
    if brief:
        lines.append(f"domanda: {brief.question}")
    if metrics:
        low = metrics.test.ci_low if metrics.test.ci_low is not None else metrics.test.value
        useful = low > metrics.baseline.test + MIN_GAIN_OVER_BASELINE
        lines += [
            f"modello scelto: {metrics.best_model}",
            threshold_verdict(metrics.test, brief.threshold if brief else None),
            "il modello si distingue dalla baseline" if useful
            else "il modello NON si distingue dalla baseline: nessun segnale utile",
        ]  # fmt: skip
    decision = load_decision(run)
    if decision is not None:
        rule = decision.chosen.rule if decision.chosen else None
        how = {"f1": ", soglia per il massimo F1", "costs": ", soglia per il costo minimo"}
        lines.append(
            "punto di decisione: calcolato dal codice sulle previsioni fuori dal fold "
            f"(sezione 'Come usarlo' del report{how.get(rule, '')})"
        )
    toolbox = load_toolbox(run)
    if toolbox is not None:
        lines.append(
            "metodo: scelto dal codice e spiegato nella sezione 'Come ho lavorato' del report"
            + (" (classi sbilanciate: probabilità naturali)" if toolbox.imbalanced else "")
        )
    importance = load_importance(run)
    if importance is not None and (found := suspects(importance)):
        lines.append(
            f"avvertenza: {', '.join(found)} reggono da sole gran parte del risultato, forse un "
            "leakage; chi conosce i dati deve dire se erano note prima dell'esito (sezione "
            "Avvertenze del report)"
        )
    if quality and quality.split:
        lines.append(
            f"test: {quality.split.n_test} righe, un solo split train/test; modello scelto con la "
            "validazione incrociata sul solo train"
        )
    lines.append(
        f"Evaluator: {'approvato' if review.approved else 'non approvato'}"
        if review else "Evaluator: non attivo, solo le verifiche automatiche"
    )  # fmt: skip
    for h in state.get("history", []):
        if h["stage"] != "report":
            lines += [
                f"problema trovato ({h['stage']}): {i['evidence'][:160]}" for i in h["issues"]
            ]
    return "\n".join(f"- {line}" for line in lines)


def _report_task(goal: str, ctx: dict[str, Any]) -> str:
    return (
        _intro(goal)
        + "FATTI del run, calcolati dal codice (bastano, non serve leggere file):\n"
        + (ctx.get("facts") or "- nessuno")
        + "\n\nScrivi subito artifacts/narrative.json con write_file: la risposta alla domanda e "
        "le note, SENZA numeri con decimali. Tabelle, metriche e limiti li compone il codice."
        + _feedback(ctx)
    )


PIPELINE = [
    Stage("plan", "planner", ["brief.json"], _plan_task),
    Stage(
        "prepare",
        "data_engineer",
        ["quality_report.json", "clean.parquet"],
        _prepare_task,
        post=_after_prepare,
    ),
    Stage("model", "modeler", ["metrics.json"], _model_task, post=write_decision),
    Stage("evaluate", "evaluator", ["review.json"], _evaluate_task),
    Stage("report", "reporter", ["narrative.json"], _report_task, post=render_report),
]


def pipeline_stages(with_evaluator: bool) -> list[Stage]:
    """Le fasi del run. L'Evaluator è facoltativo (esperimento di M6, docs/decisions.md)."""
    return PIPELINE if with_evaluator else [s for s in PIPELINE if s.name != "evaluate"]


@dataclass
class StageRecord:
    status: str  # done | failed
    agent_status: str
    reason: str | None
    duration_s: float
    steps: int
    input_tokens: int
    output_tokens: int
    checks: list[dict[str, Any]]
    attempts: int = 1


@dataclass
class PipelineResult:
    status: str  # approved | not_converged | failed | rejected
    stopped_at: str | None
    stages: dict[str, StageRecord]
    iterations: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


def load_state(run: Run) -> dict[str, Any] | None:
    path = run.root / STATE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save_state(run: Run, state: dict[str, Any]) -> None:
    path = run.root / STATE_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)  # atomico: un crash non lascia uno stato a metà


def _digests(run: Run, names: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        path = run.artifacts_dir / name
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return out


def _changed_outputs(run: Run, state: dict[str, Any], stage_names: list[str]) -> list[str]:
    """Uscite di fasi già superate che non sono più quelle registrate alla loro chiusura."""
    frozen = state.get("outputs", {})
    return [
        f"{name} (fase {stage})"
        for stage in stage_names
        for name, digest in _digests(run, list(frozen.get(stage, {}))).items()
        if digest != frozen[stage][name]
    ]


def _upstream_check(run: Run, state: dict[str, Any], stage_names: list[str]) -> list[CheckResult]:
    # Senza rimando: chi ha cambiato il lavoro altrui non è l'agente che lo può rifare.
    changed = _changed_outputs(run, state, stage_names)
    if not changed:
        return []
    detail = "modificate da una fase successiva: " + ", ".join(changed)
    return [CheckResult("uscite delle fasi precedenti invariate", "blocker", False, detail)]


def _checks_from_state(state: dict[str, Any]) -> dict[str, list[CheckResult]]:
    return {
        name: [CheckResult(**c) for c in rec["checks"]] for name, rec in state["stages"].items()
    }


def _still_valid(run: Run, stage: Stage, state: dict[str, Any]) -> bool:
    """Si salta una fase superata solo se le uscite sono quelle registrate e passano i controlli."""
    return (
        not run.validate(stage.outputs)
        and not _changed_outputs(run, state, [stage.name])
        and not blockers(run_checks(run, stage.name))
    )


def _most_severe(issues: list[Issue]) -> Issue:
    return sorted(issues, key=lambda i: SEVERITY_ORDER[i.severity])[0]


def _feedback_text(issues: list[Issue], target_agent: str) -> str:
    mine = [i for i in issues if i.send_back_to == target_agent] or issues
    return "\n".join(f"- [{i.severity}/{i.category}] {i.evidence} (file: {i.file})" for i in mine)


def _signature(issues: list[dict[str, Any]]) -> frozenset[tuple[str, str, str]]:
    """Quale verifica è fallita, senza i numeri: `evidence` delle verifiche è "nome: dettaglio"."""
    return frozenset(
        (i["category"], i.get("send_back_to") or "", i["evidence"].split(":")[0]) for i in issues
    )


def _same_blocker_again(history: list[dict[str, Any]]) -> bool:
    """Stessa verifica fallita di nuovo dopo il rimando, l'agente non la sa correggere."""
    mine = [h for h in history if h["source"] == "checks" and h["stage"] == history[-1]["stage"]]
    return len(mine) >= 2 and _signature(mine[-1]["issues"]) == _signature(mine[-2]["issues"])


def _result(state: dict[str, Any]) -> PipelineResult:
    return PipelineResult(
        status=state["status"],
        stopped_at=state.get("stopped_at"),
        stages={n: StageRecord(**r) for n, r in state["stages"].items()},
        iterations=state.get("iteration", 0),
        history=state.get("history", []),
    )


def run_pipeline(
    run: Run,
    goal: str,
    client: ModelClient,
    specs: dict[str, AgentSpec],
    registry: ToolRegistry,
    prices: dict[str, ModelPrice] | None = None,
    stages: list[Stage] | None = None,
    agent_runner: Callable[..., AgentResult] = run_agent,
    data_spec: DataSpec | None = None,
    pause_after_ingest: bool = False,
) -> PipelineResult:
    stages = stages if stages is not None else pipeline_stages(with_evaluator=False)
    state = load_state(run) or {
        "schema_version": 2, "goal": goal, "status": "running", "stages": {},
        "iteration": 0, "history": [], "pending_feedback": {}, "outcome": None,
        "stage_names": [s.name for s in stages],  # la ripresa usa le stesse fasi
    }  # fmt: skip
    if state["status"] in FINISHED:
        run.log("pipeline_already_finished", status=state["status"])
        return _result(state)  # un run concluso non si rilancia

    ingest = ingest_run(run, data_spec)
    if ingest.rejected:
        state.update(status="rejected", stopped_at="ingest", rejected=ingest.rejected.model_dump())
        _save_state(run, state)
        run.log("pipeline_end", status="rejected", stopped_at="ingest", iterations=0)
        return _result(state)
    state["status"], state["stopped_at"] = "running", None
    ensure_profile(run)  # data understanding: numeri del codice, prima di ogni agente
    if pause_after_ingest:  # modello remoto: nessuna chiamata prima della conferma (R4, KDD-10)
        state["status"] = AWAITING
        _save_state(run, state)
        run.log("awaiting_confirmation")
        return _result(state)
    run.log("pipeline_start", goal=goal, resumed=bool(state["stages"]))
    names = [s.name for s in stages]
    stopped_at = None
    # Dalla prima fase che gira in poi si rifà tutto: le uscite a valle dipendono da quelle a monte.
    rerun_rest = False
    idx = 0
    while idx < len(stages):
        stage = stages[idx]
        record = state["stages"].get(stage.name)
        done = record and record["status"] == "done"
        if not rerun_rest and done and _still_valid(run, stage, state):
            run.log("stage_skipped", stage=stage.name)
            idx += 1
            continue
        rerun_rest = True
        if stage.name == "evaluate" and _problem(run) != "binary":
            # verifica.py dell'Evaluator rifà un modello binario: per gli altri problemi si salta.
            run.log("stage_skipped", stage=stage.name, reason="Evaluator solo per il binario")
            idx += 1
            continue

        ctx = {
            "feedback": state["pending_feedback"].pop(stage.name, ""),
            "outcome": state["outcome"],
            "reference": _reference(run) if stage.name == "model" else None,
            "prepare": _prepare_reference(run) if stage.name == "prepare" else None,
            "profile_script": _profile_reference(run) if stage.name == "prepare" else None,
            "facts": _report_facts(run, state) if stage.name == "report" else None,
            "profile": _profile_summary(run) if stage.name in PROFILED_STAGES else None,
        }
        run.log("stage_start", stage=stage.name, agent=stage.agent, feedback=bool(ctx["feedback"]))
        started = time.monotonic()
        spec = specs[stage.agent]
        spec = spec.model_copy(update={"max_seconds": agent_seconds(run, spec.max_seconds)})
        result = agent_runner(
            spec, stage.task(goal, ctx), run, client, registry, prices, outputs=stage.outputs,
        )  # fmt: skip
        if result.status == "completed" and stage.name == "plan":
            _keep_user_numbers(run, goal)
        if result.status == "completed" and stage.post:
            stage.post(run)
        checks = []
        if result.status == "completed":
            checks = _upstream_check(run, state, names[:idx]) + run_checks(run, stage.name)
        issues = issues_from_checks(checks)
        fatal = [c for c in blockers(checks) if not c.send_back_to]
        verdict_issues: list[Issue] = []
        if result.status == "completed" and stage.name == "evaluate" and not fatal:
            verdict = Verdict.model_validate_json(
                (run.artifacts_dir / "review.json").read_text(encoding="utf-8")
            )
            if not verdict.approved:
                verdict_issues = verdict.issues or [
                    Issue(
                        severity="major", category="other",
                        evidence="non approvato senza motivazioni",
                        file="artifacts/review.json", send_back_to="modeler",
                    )
                ]  # fmt: skip
        problems = issues or verdict_issues

        if result.status != "completed" and result.server_unavailable:
            status, reason = "failed", f"{SERVER_DOWN}: {(result.errors or [''])[-1][:120]}"
        elif result.status != "completed":
            status, reason = "failed", f"agente: {result.status}"
        elif fatal:
            failures = "; ".join(f"{c.name} ({c.detail})" for c in fatal)
            status, reason = "failed", "verifiche non superate: " + failures
        elif problems:
            status, reason = (
                "failed",
                "da correggere: " + "; ".join(i.evidence[:80] for i in problems),
            )
        else:
            status, reason = "done", None
        # Durata, step e token sono totali su tutti i tentativi: un rimando costa e deve risultare.
        prev = record or {}
        state["stages"][stage.name] = asdict(
            StageRecord(
                status=status, agent_status=result.status, reason=reason,
                duration_s=round(prev.get("duration_s", 0.0) + time.monotonic() - started, 1),
                steps=prev.get("steps", 0) + result.steps,
                input_tokens=prev.get("input_tokens", 0) + result.usage.input_tokens,
                output_tokens=prev.get("output_tokens", 0) + result.usage.output_tokens,
                checks=[asdict(c) for c in checks], attempts=prev.get("attempts", 0) + 1,
            )
        )  # fmt: skip
        frozen = state.setdefault("outputs", {})
        if status == "done":
            frozen[stage.name] = _digests(run, stage.outputs)
            if stage.name == "plan":
                _profile_target(run)
                shortage = _class_shortage(run)
                if shortage:
                    stop = shortage.model_dump()
                    state.update(status="rejected", stopped_at="plan", rejected=stop)
                    _save_state(run, state)
                    write_checks(run, _checks_from_state(state))
                    run.log("pipeline_end", status="rejected", stopped_at="plan", iterations=0)
                    return _result(state)
        else:
            frozen.pop(stage.name, None)
        run.log("stage_end", stage=stage.name, status=status, reason=reason)

        if result.status != "completed" or fatal:
            stopped_at = stage.name
            _save_state(run, state)
            write_checks(run, _checks_from_state(state))
            break

        if problems and stage.name == "report":
            # Un report sbagliato si rifà, ma senza consumare il budget del ciclo di valutazione.
            state["report_retries"] = state.get("report_retries", 0) + 1
            state["history"].append(
                {
                    "iteration": state["iteration"],
                    "stage": stage.name,
                    "source": "checks",
                    "issues": [i.model_dump() for i in problems],
                    "sent_back_to": "reporter",
                }
            )
            if state["report_retries"] > REPORT_RETRIES:
                stopped_at = stage.name
                _save_state(run, state)
                write_checks(run, _checks_from_state(state))
                break
            state["pending_feedback"]["report"] = _feedback_text(problems, "reporter")
            run.log("sent_back", to="report", iteration=state["iteration"], issues=len(problems))
            _save_state(run, state)
            write_checks(run, _checks_from_state(state))
            continue

        if problems:
            state["iteration"] += 1
            target = _most_severe(problems)
            state["history"].append(
                {
                    "iteration": state["iteration"], "stage": stage.name,
                    "source": "evaluator" if verdict_issues else "checks",
                    "issues": [i.model_dump() for i in problems],
                    "sent_back_to": target.send_back_to,
                }
            )  # fmt: skip
            stalled = not verdict_issues and _same_blocker_again(state["history"])
            if stalled or state["iteration"] >= MAX_ITERATIONS:
                state["outcome"] = "not_converged"
                state["stop_reason"] = "same_blocker_repeated" if stalled else "max_iterations"
                run.log("not_converged", iteration=state["iteration"], reason=state["stop_reason"])
                idx = names.index("report") if "report" in names else len(stages)
            else:
                dest = AGENT_STAGE[target.send_back_to]
                state["pending_feedback"][dest] = _feedback_text(problems, target.send_back_to)
                run.log("sent_back", to=dest, iteration=state["iteration"], issues=len(problems))
                idx = names.index(dest)
            _save_state(run, state)
            write_checks(run, _checks_from_state(state))
            continue

        if stage.name == "evaluate":
            state["outcome"] = "approved"
        _save_state(run, state)
        write_checks(run, _checks_from_state(state))
        idx += 1

    if stopped_at:
        state["status"], state["stopped_at"] = "failed", stopped_at
    else:
        state["status"] = state["outcome"] or "failed"
        if state["outcome"] is None:  # nessun Evaluator nella lista di fasi: tutte superate
            state["status"] = "approved"
    _save_state(run, state)
    run.log(
        "pipeline_end", status=state["status"], stopped_at=stopped_at, iterations=state["iteration"]
    )
    return _result(state)


def stopped_by_server(result: PipelineResult) -> bool:
    """Il run si è fermato perché il servizio del modello non rispondeva: infrastruttura."""
    rec = result.stages.get(result.stopped_at or "")
    return bool(rec and rec.reason and rec.reason.startswith(SERVER_DOWN))


def resume_stages(run_dir: Path) -> list[Stage]:
    """Le fasi scelte alla partenza del run (i run di prima di M6 avevano sempre l'Evaluator)."""
    state = load_state(Run.open(run_dir)) or {}
    names = state.get("stage_names")
    return [s for s in PIPELINE if s.name in names] if names else PIPELINE


def resume_goal(run_dir: Path) -> str:
    state = load_state(Run.open(run_dir))
    if state is None:
        raise FileNotFoundError(f"{run_dir} non ha {STATE_FILE}: niente da riprendere")
    return state["goal"]
