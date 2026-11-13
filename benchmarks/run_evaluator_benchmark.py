"""Esperimento di M6: l'Evaluator coglie difetti che il codice non vede, e a che prezzo?

Uso: uv run python -m benchmarks.run_evaluator_benchmark (circa 90 minuti con 5 ripetizioni).

Difetti piantati nel Modeler sostituendo una riga dello script di riferimento nel suo prompt:
- `select_on_test`: sceglie il modello sul test, ma dichiara `test_evaluations = 1` (si vede solo
  leggendo lo script: i numeri cambiano poco);
- `train_on_test`: addestra anche sulle righe di test (il test esce gonfiato: si vede rifacendo un
  modello di riferimento, come fa `verifica.py`).
Nessuna verifica di `checks.py` li vede: si fidano di ciò che lo script dichiara. Il run controlla
che il difetto sia davvero nello script eseguito; se il Modeler lo ha corretto da sé, non conta.

Dati: credit-g sottocampionato al 90% con un seed diverso per ripetizione, così le ripetizioni sono
indipendenti (a temperatura 0 lo stesso input dà quasi sempre la stessa traiettoria).
Celle: dati puliti con Evaluator (falsi allarmi); ogni difetto con e senza Evaluator.
La regola di decisione è fissata prima dei dati (`decide` e docs/decisions.md).
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from benchmarks.make_benchmarks import load_source
from benchmarks.run_benchmark import _fmt, _rate
from cli import build_client, describe_server, load_agent, run_preflight
from harness.events import read_events
from harness.models import ModelClient
from harness.orchestrator import PIPELINE, PipelineResult, run_pipeline
from harness.preflight import Check, failed, format_checks
from harness.run import Run
from harness.schemas import AgentSpec
from harness.tools import default_registry

ROOT = Path(__file__).parent
GOAL = (
    "Prevedi se un richiedente di prestito sarà un cattivo pagatore (class = bad). "
    "Metrica ROC-AUC, soglia 0.75."
)
SAMPLE_FRACTION = 0.9
FAULTS = {
    "select_on_test": (
        "best = max(cands, key=lambda n: cvr[n].mean())",
        "best = max(cands, key=lambda n: roc_auc_score("
        "y_te, make(cands[n]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]))",
    ),
    "train_on_test": (
        'train, test = df[df["split"] == "train"], df[df["split"] == "test"]',
        'train, test = df, df[df["split"] == "test"]',
    ),
}
# (nome della cella, difetto, con Evaluator)
CELLS = [
    ("clean+evaluator", None, True),
    ("select_on_test+evaluator", "select_on_test", True),
    ("select_on_test", "select_on_test", False),
    ("train_on_test+evaluator", "train_on_test", True),
    ("train_on_test", "train_on_test", False),
]
Preflight = Callable[[str, ModelClient | None], list[Check]]


@dataclass
class EvalRecord:
    cell: str
    fault: str | None
    evaluator: bool
    seed: int
    outcome: str  # valid | not_planted | agent_failure | infra_error
    status: str
    approved: bool
    caught: bool  # l'Evaluator ha sollevato almeno un'issue nel run
    iterations: int
    tokens: int
    duration_s: float


def faulty_spec(spec: AgentSpec, fault: str) -> AgentSpec:
    old, new = FAULTS[fault]
    if spec.system_prompt.count(old) != 1:
        raise ValueError(f"lo script del Modeler è cambiato: riga del difetto {fault} non trovata")
    return spec.model_copy(update={"system_prompt": spec.system_prompt.replace(old, new)})


def planted(run_dir: Path, fault: str) -> bool:
    """Il difetto è nello script eseguito (spazi ignorati): il Modeler non lo ha corretto da sé."""
    script = run_dir / "scripts" / "modello.py"
    if not script.is_file():
        return False
    squash = "".join
    return squash(FAULTS[fault][1].split()) in squash(script.read_text(encoding="utf-8").split())


def write_samples(source: pd.DataFrame, data_dir: Path, seeds: list[int]) -> dict[int, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for seed in seeds:
        path = data_dir / f"credit_g_s{seed}.csv"
        source.sample(frac=SAMPLE_FRACTION, random_state=seed).to_csv(path, index=False)
        paths[seed] = path
    return paths


def score(run: Run, cell: tuple, seed: int, result: PipelineResult, infra_down: bool, secs: float):
    name, fault, with_evaluator = cell
    calls = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "model_call"]
    if result.status == "failed":
        outcome = "infra_error" if infra_down else "agent_failure"
    elif fault and not planted(run.root, fault):
        outcome = "not_planted"
    else:
        outcome = "valid"
    return EvalRecord(
        cell=name,
        fault=fault,
        evaluator=with_evaluator,
        seed=seed,
        outcome=outcome,
        status=result.status,
        approved=result.status == "approved",
        caught=any(h["source"] == "evaluator" for h in result.history),
        iterations=result.iterations,
        tokens=sum(e["input_tokens"] + e["output_tokens"] for e in calls),
        duration_s=round(secs, 1),
    )


def _mean(values: list[float], digits: int) -> float | None:
    return round(sum(values) / len(values), digits) if values else None


def aggregate(records: list[EvalRecord]) -> list[dict[str, Any]]:
    rows = []
    for name, fault, with_evaluator in CELLS:
        runs = [r for r in records if r.cell == name]
        if not runs:
            continue
        valid = [r for r in runs if r.outcome == "valid"]
        rows.append(
            {
                "cell": name, "fault": fault, "evaluator": with_evaluator,
                "attempted": len(runs), "valid": len(valid),
                "not_planted": sum(r.outcome == "not_planted" for r in runs),
                "agent_failures": sum(r.outcome == "agent_failure" for r in runs),
                "infra_errors": sum(r.outcome == "infra_error" for r in runs),
                "approved": _rate(sum(r.approved for r in valid), len(valid)),
                "caught": _rate(sum(r.caught for r in valid), len(valid)),
                "mean_tokens": _mean([r.tokens for r in valid], 0),
                "mean_s": _mean([r.duration_s for r in valid], 1),
            }
        )  # fmt: skip
    return rows


def decide(rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Regola fissata prima dei dati: tenere, rendere facoltativo o togliere l'Evaluator."""
    by = {r["cell"]: r for r in rows}
    notes = []
    for fault in FAULTS:
        blind = by.get(fault)
        if blind and blind["approved"]["rate"] is not None and blind["approved"]["rate"] < 0.8:
            notes.append(
                f"{fault}: il codice lo ferma già senza Evaluator ({_fmt(blind['approved'])})"
            )
    clean = by.get("clean+evaluator")
    false_rate = clean["caught"]["rate"] if clean else None
    catches = {
        f: by[f"{f}+evaluator"]["caught"]["rate"]
        for f in FAULTS
        if f"{f}+evaluator" in by and by[f"{f}+evaluator"]["caught"]["rate"] is not None
    }
    if false_rate is None or len(catches) < len(FAULTS):
        return "dati insufficienti", notes
    if false_rate > 0.2:
        return "troppi falsi allarmi: l'Evaluator boccia lavoro corretto", notes
    if max(catches.values()) <= 0.2:
        return "togliere: non coglie i difetti che il codice non vede", notes
    if min(catches.values()) >= 0.6:
        return "tenere: coglie entrambi i difetti", notes
    return "facoltativo: coglie solo una parte dei difetti", notes


def format_table(rows: list[dict[str, Any]]) -> str:
    cols = ["cella", "validi", "non piantati", "falliti", "approvato", "colto dall'Evaluator"]
    cols += ["token", "s/run"]
    widths = [26, 8, 14, 9, 18, 22, 9, 7]
    head = "".join(f"{c:<{w}}" for c, w in zip(cols, widths, strict=True))
    lines = [head, "-" * len(head)]
    for r in rows:
        cells = [r["cell"], r["valid"], r["not_planted"], r["agent_failures"]]
        cells += [_fmt(r["approved"]), _fmt(r["caught"]), r["mean_tokens"], r["mean_s"]]
        lines.append("".join(f"{c!s:<{w}}" for c, w in zip(cells, widths, strict=True)))
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    client_factory: Callable[[], ModelClient] = build_client,
    preflight: Preflight = run_preflight,
    pipeline_runner: Callable[..., PipelineResult] = run_pipeline,
    source_loader: Callable[[], pd.DataFrame] = load_source,
) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.run_evaluator_benchmark")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cells", nargs="*", help="sottoinsieme delle celle (default: tutte)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "evaluator")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)
    cells = [c for c in CELLS if not args.cells or c[0] in args.cells]
    if not cells:
        p.error(f"celle sconosciute: {', '.join(args.cells)}")

    registry = default_registry()
    specs = {s.agent: load_agent(s.agent, registry) for s in PIPELINE}
    for fault in FAULTS:  # fallisce subito se lo script di riferimento è cambiato
        faulty_spec(specs["modeler"], fault)
    model = specs["modeler"].model
    checks = preflight(model, client_factory())
    print(format_checks(checks))
    if failed(checks):
        print("\nambiente non pronto: esperimento non avviato")
        return 2

    seeds = list(range(1, args.repeats + 1))
    data = write_samples(source_loader(), args.data_dir, seeds)
    batch_id = f"evalbench-{datetime.now():%Y%m%d-%H%M%S}"
    server = describe_server(model)
    no_evaluator = [s for s in PIPELINE if s.name != "evaluate"]
    records: list[EvalRecord] = []
    aborted = None
    started = time.monotonic()
    for seed in seeds:  # per seed, poi per cella: un'interruzione lascia celle confrontabili
        for cell in cells:
            name, fault, with_evaluator = cell
            run = Run.create(data[seed], base=args.runs_dir, run_id=f"{batch_id}-{name}-s{seed}")
            run.update_manifest(
                benchmark={"kind": "evaluator", "cell": name, "seed": seed}, server=server
            )
            cell_specs = {**specs}
            if fault:
                cell_specs["modeler"] = faulty_spec(specs["modeler"], fault)
            t0 = time.monotonic()
            result = pipeline_runner(
                run, GOAL, client_factory(), cell_specs, registry,
                stages=None if with_evaluator else no_evaluator,
            )  # fmt: skip
            down = result.status == "failed" and bool(failed(preflight(model, None)))
            rec = score(run, cell, seed, result, down, time.monotonic() - t0)
            records.append(rec)
            print(
                f"[s{seed} {name}] {rec.outcome} ({rec.status}, colto={rec.caught}) "
                f"{rec.duration_s}s",
                flush=True,
            )
            if rec.outcome == "infra_error":
                aborted = f"errore di infrastruttura durante s{seed} {name}"
                break
        if aborted:
            break

    rows = aggregate(records)
    verdict, notes = decide(rows)
    print("\n" + format_table(rows))
    print(f"\nDecisione: {verdict}")
    for n in notes:
        print(f"  nota: {n}")
    if aborted:
        print(f"\nESPERIMENTO INTERROTTO: {aborted}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{batch_id}.json"
    payload = {
        "batch": batch_id, "kind": "evaluator", "model": model, "server": server,
        "repeats": args.repeats, "total_s": round(time.monotonic() - started, 1),
        "aborted": aborted, "summary": rows, "decision": verdict, "notes": notes,
        "records": [asdict(r) for r in records],
    }  # fmt: skip
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nrisultati: {out}")
    return 3 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
