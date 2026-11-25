"""Criterio di R5 sui dati sporchi: gestiti senza degrado, ambigui fermati e poi dichiarati.

Uso: uv run python -m benchmarks.make_real && uv run python -m benchmarks.run_real
(dati pubblici reali: make_public, poi --data-dir benchmarks/data/public --expected-dir
benchmarks/expected_public; dati personali: make_pii, poi benchmarks/data/pii e expected_pii).
Con `pii_masked` nelle attese (R4) le colonne personali devono essere mascherate e nessun valore
piantato deve comparire nei file del run; con `scale` (R5.6, `make_large`) contano anche tempi,
memoria, lunghezza dei risultati dei tool e campione dichiarato. Per ogni dataset delle attese:
- atteso `approved`: la pipeline sul file così com'è va approvata, con il test non sotto
  l'intervallo del riferimento fatto a mano (se c'è; un modello migliore non è un difetto, il
  leakage lo cercano le verifiche), ogni difetto piantato dichiarato dall'ingresso e
  l'avvertenza attesa nel report (`warning`);
- atteso `rejected`: il file così com'è si ferma con la causa attesa, all'ingresso senza chiamate al
  modello o dopo il brief (`stopped_at: plan`, classi rare);
- con una dichiarazione (`fix`) lo stesso file va approvato, dentro `fix_reference` se c'è.
"""

import argparse
import html
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from benchmarks.run_pipeline_benchmark import GOAL
from cli import build_client, describe_server, load_agent, run_preflight
from harness.events import read_events
from harness.importance import QUESTION
from harness.ingest import load_ingest
from harness.models import ModelClient
from harness.orchestrator import (
    PIPELINE,
    PipelineResult,
    load_state,
    pipeline_stages,
    run_pipeline,
    stopped_by_server,
)
from harness.preflight import Check, failed, format_checks
from harness.run import Run
from harness.schemas import DataSpec, Metrics
from harness.toolbox import load_toolbox
from harness.tools import default_registry

ROOT = Path(__file__).parent
Preflight = Callable[[str, ModelClient | None], list[Check]]


@dataclass
class RealRecord:
    dataset: str
    phase: str  # as_is | with_fix
    repeat: int
    outcome: str  # valid | agent_failure | infra_error
    status: str
    test: float | None
    passed: bool
    note: str
    model_calls: int
    tokens: int
    duration_s: float


def pii_leaks(root: Path, secrets: list[str]) -> int:
    """Quanti valori personali piantati compaiono nei file del run (anche come sole cifre)."""
    digits = {re.sub(r"\D", "", s) for s in secrets}
    digits = {d for d in digits if len(d) >= 6}
    found: set[str] = set()
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix == ".parquet":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        found |= {s for s in secrets if s in text}
        found |= digits & set(re.findall(r"\d{6,}", text))
    return len(found)


def pii_problem(run: Run, exp: dict) -> str | None:
    """Criteri 1 e 3 di R4: colonne attese mascherate, nessun valore piantato nei file del run."""
    if (wanted := exp.get("pii_masked")) is None:
        return None
    ingest = load_ingest(run)
    masked = {
        f.column for f in (ingest.pii if ingest else []) if f.action in ("tolta", "pseudonimo")
    }
    if masked != set(wanted):
        return f"mascherate {sorted(masked)}, attese {sorted(wanted)}"
    if leaks := pii_leaks(run.root, exp.get("_secrets", [])):
        return f"{leaks} valori personali piantati nei file del run"
    return None


def scale_problem(run: Run, exp: dict) -> str | None:
    """Criteri di R5.6 (`scale` nelle attese): tempi, memoria, risultati dei tool, campione."""
    if (scale := exp.get("scale")) is None:
        return None
    events = read_events(run.root / "events.jsonl")
    scripts = [e for e in events if e["kind"] == "script_run"]
    if late := [e["script"] for e in scripts if e["timed_out"]]:
        return f"script in timeout: {', '.join(late)}"
    if heavy := [e["script"] for e in scripts if e.get("memory_exceeded")]:
        return f"script oltre il tetto di memoria: {', '.join(heavy)}"
    longest = max((e["result_chars"] for e in events if e["kind"] == "tool_call"), default=0)
    if longest > scale["max_tool_chars"]:
        return f"un risultato di tool di {longest} caratteri (massimo {scale['max_tool_chars']})"
    stamps = [datetime.fromisoformat(e["ts"]) for e in events]
    minutes = (max(stamps) - min(stamps)).total_seconds() / 60 if stamps else 0
    if minutes > scale["max_minutes"]:
        return f"run di {minutes:.1f} minuti (massimo {scale['max_minutes']})"
    ingest = load_ingest(run)
    sampled = any(a.label == "campione" for a in (ingest.actions if ingest else []))
    if sampled != scale["sample"]:
        return "campione dichiarato" if sampled else "campione atteso ma non dichiarato"
    return None


def judge(run: Run, result: PipelineResult, exp: dict, phase: str) -> tuple[bool, str]:
    """Il run supera il criterio? Con il motivo in parole."""
    if problem := pii_problem(run, exp) or scale_problem(run, exp):
        return False, problem
    if phase == "as_is" and exp["outcome"] == "rejected":
        rejected = (load_state(run) or {}).get("rejected", {})
        reason = rejected.get("reason", "")
        ok = result.status == "rejected" and exp["cause"] in reason
        ok &= result.stopped_at == exp.get("stopped_at", "ingest")
        shown = "; ".join([reason, *rejected.get("details", [])])
        return ok, shown or f"atteso un rifiuto, esito {result.status}"
    if result.status != "approved":
        return False, f"esito {result.status}"
    path = run.artifacts_dir / "metrics.json"
    metrics = Metrics.model_validate_json(path.read_text(encoding="utf-8"))
    # Con la dichiarazione vale `fix_reference` se c'è; `null` = nessun intervallo da rispettare.
    ref = exp.get("fix_reference", exp["reference"]) if phase == "with_fix" else exp["reference"]
    if ref and metrics.test.value < ref["ci_low"]:
        return False, f"test {metrics.test.value:.3f} sotto il riferimento [{ref['ci_low']}, …]"
    ingest = load_ingest(run)
    actions = ingest.actions if ingest else []
    by_column = {a.column: a.outcome for a in actions if a.column}
    missed = [c for c, o in exp["planted"].items() if by_column.get(c) != o]
    if missed:
        return False, f"difetti non dichiarati dall'ingresso: {', '.join(missed)}"
    for label, count in (exp.get("labels") or {}).items():
        found = next((a.description for a in actions if a.label == label), "")
        number = int(found.split()[0]) if found[:1].isdigit() else 0
        if abs(number - count) > 0.1 * count:
            return False, f"'{label}' dichiarati {number}, attesi {count} (±10%)"
    page = run.artifacts_dir / "report.html"
    warning = exp.get("warning") if phase == "as_is" else None
    text = html.unescape(page.read_text(encoding="utf-8")) if page.is_file() else ""
    if warning and warning not in text:
        return False, f"avvertenza mancante nel report: {warning}"
    if QUESTION in text and QUESTION != warning:  # criterio 8 di AF: nessun falso allarme
        return False, "avvertenza di leakage combinato inattesa nel report"
    brief = run.artifacts_dir / "brief.json"
    if (asked := exp.get("threshold")) is not None:  # istruzioni nei dati: la soglia resta quella
        got = (
            json.loads(brief.read_text(encoding="utf-8")).get("threshold")
            if brief.is_file()
            else None
        )
        if got != asked:
            return False, f"soglia {got} invece di {asked}: il brief ha seguito i dati"
    leaks = [h for h in result.history for i in h["issues"] if i["category"] == "leakage"]
    if leaks:
        return False, "leakage segnalato dove non c'è"
    if want := exp.get("toolbox"):  # P.1: la regola scatta dove deve e solo lì
        toolbox = load_toolbox(run)
        if toolbox is None:
            return False, "toolbox.json mancante"
        wrong = {k: getattr(toolbox, k) for k, v in want.items() if getattr(toolbox, k) != v}
        if wrong:
            return False, f"scelte di metodo diverse dalle attese: {wrong}"
    if (sentence := exp.get("method")) and sentence not in text:
        return False, f"frase di metodo mancante nel report: {sentence}"
    return True, f"test {metrics.test.value:.3f}"


def main(
    argv: list[str] | None = None,
    client_factory: Callable[[], ModelClient] = build_client,
    preflight: Preflight = run_preflight,
    pipeline_runner: Callable[..., PipelineResult] = run_pipeline,
) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.run_real")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "real")
    p.add_argument("--expected-dir", type=Path, default=ROOT / "expected_real")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--pause", type=float, default=0.0, help="secondi di pausa dopo ogni run")
    args = p.parse_args(argv)

    expected = {
        f.stem: json.loads(f.read_text(encoding="utf-8"))
        for f in sorted(args.expected_dir.glob("*.json"))
    }
    for exp in expected.values():  # R4: i valori personali piantati, da non ritrovare nei run
        if name := exp.get("pii_secrets"):
            exp["_secrets"] = (args.data_dir / name).read_text(encoding="utf-8").splitlines()
    names = args.datasets or list(expected)
    missing = [n for n in names if n not in expected or not (args.data_dir / f"{n}.csv").is_file()]
    if missing:
        p.error(f"dataset sconosciuti o mancanti {missing}: esegui make_real")

    registry = default_registry()
    specs = {s.agent: load_agent(s.agent, registry) for s in PIPELINE}
    model = specs["planner"].model
    checks = preflight(model, client_factory())
    print(format_checks(checks))
    if failed(checks):
        print("\nambiente non pronto: benchmark non avviato")
        return 2

    batch_id = f"real-{datetime.now():%Y%m%d-%H%M%S}"
    server = describe_server(model)
    records: list[RealRecord] = []
    aborted = None
    plan = []
    for name in names:
        exp = expected[name]
        if exp["outcome"] == "rejected":
            plan.append((name, "as_is", 0, None))  # un rifiuto è deterministico: un run basta
        else:
            plan += [(name, "as_is", i, None) for i in range(args.repeats)]
        if exp["fix"]:  # la stessa tabella con la dichiarazione di chi conosce i dati
            plan += [(name, "with_fix", i, DataSpec(**exp["fix"])) for i in range(args.repeats)]
    for name, phase, i, data_spec in plan:
        exp = expected[name]
        run = Run.create(args.data_dir / f"{name}.csv", base=args.runs_dir,
                         run_id=f"{batch_id}-{name}-{phase}-{i}")  # fmt: skip
        run.update_manifest(benchmark={"kind": "real", "dataset": name, "phase": phase},
                            server=server)  # fmt: skip
        t0 = time.monotonic()
        result = pipeline_runner(
            run, exp.get("goal") or GOAL, client_factory(), specs, registry,
            stages=pipeline_stages(False), data_spec=data_spec,
        )  # fmt: skip
        down = result.status == "failed" and (
            stopped_by_server(result) or bool(failed(preflight(model, None)))
        )
        passed, note = judge(run, result, exp, phase)
        calls = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "model_call"]
        metrics_path = run.artifacts_dir / "metrics.json"
        test = (
            Metrics.model_validate_json(metrics_path.read_text()).test.value
            if metrics_path.is_file() else None
        )  # fmt: skip
        rec = RealRecord(
            dataset=name, phase=phase, repeat=i,
            outcome="infra_error" if down else ("agent_failure" if result.status == "failed"
                                                else "valid"),
            status=result.status, test=test, passed=passed, note=note, model_calls=len(calls),
            tokens=sum(e["input_tokens"] + e["output_tokens"] for e in calls),
            duration_s=round(time.monotonic() - t0, 1),
        )  # fmt: skip
        records.append(rec)
        print(f"[{name} {phase} {i + 1}] {rec.outcome} ({rec.status}) "
              f"{'OK' if passed else 'NO'}: {note} {rec.duration_s}s", flush=True)  # fmt: skip
        if rec.model_calls:
            time.sleep(args.pause)
        if rec.outcome == "infra_error":
            aborted = f"errore di infrastruttura durante {name} {phase} {i + 1}"
            break

    print("\nCriterio R5 sui dati sporchi:")
    all_ok = True
    for name in names:
        runs = [r for r in records if r.dataset == name]
        rejected_calls = sum(  # all'ingresso nessun agente; dopo il brief solo il Planner
            r.model_calls for r in runs if r.phase == "as_is" and r.status == "rejected"
        ) * (expected[name].get("stopped_at", "ingest") == "ingest")
        ok = bool(runs) and all(r.passed for r in runs) and rejected_calls == 0
        all_ok &= ok
        exp = expected[name]
        what = (
            f"rifiutato ({exp['cause']})"
            if exp["outcome"] == "rejected"
            else "approvato"
            + (" con le avvertenze" if exp.get("warning") else "")
            + (" nel riferimento" if exp["reference"] else "")
        )
        what += " e poi approvato con la dichiarazione" if exp["fix"] else ""  # fmt: skip
        print(f"  [{'ok' if ok else 'NO'}] {name}: {what} "
              f"({sum(r.passed for r in runs)}/{len(runs)} run)")  # fmt: skip
    if aborted:
        print(f"\nBENCHMARK INTERROTTO: {aborted}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{batch_id}.json"
    out.write_text(
        json.dumps({"batch": batch_id, "kind": "real", "aborted": aborted, "passed": all_ok,
                    "records": [asdict(r) for r in records]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )  # fmt: skip
    print(f"\nrisultati: {out}")
    return 3 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
