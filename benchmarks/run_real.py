"""Criterio di R5 sui dati sporchi: gestiti senza degrado, ambigui fermati e poi dichiarati.

Uso: uv run python -m benchmarks.make_real && uv run python -m benchmarks.run_real
(dati pubblici reali: make_public, poi --data-dir benchmarks/data/public --expected-dir
benchmarks/expected_public). Per ogni dataset delle attese:
- atteso `approved`: la pipeline sul file così com'è va approvata, con il test dentro l'intervallo
  del riferimento fatto a mano e ogni difetto piantato dichiarato dall'ingresso;
- atteso `rejected`: il file così com'è si ferma all'ingresso con la causa attesa e nessuna chiamata
  al modello; con la dichiarazione dell'atteso (`fix`) va approvato come sopra.
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from benchmarks.run_pipeline_benchmark import GOAL
from cli import build_client, describe_server, load_agent, run_preflight
from harness.events import read_events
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


def judge(run: Run, result: PipelineResult, exp: dict, phase: str) -> tuple[bool, str]:
    """Il run supera il criterio? Con il motivo in parole."""
    if phase == "as_is" and exp["outcome"] == "rejected":
        reason = (load_state(run) or {}).get("rejected", {}).get("reason", "")
        ok = result.status == "rejected" and exp["cause"] in reason
        return ok, reason or f"atteso un rifiuto, esito {result.status}"
    if result.status != "approved":
        return False, f"esito {result.status}"
    path = run.artifacts_dir / "metrics.json"
    metrics = Metrics.model_validate_json(path.read_text(encoding="utf-8"))
    ref = exp["reference"]
    if not ref["ci_low"] <= metrics.test.value <= ref["ci_high"]:
        return False, f"test {metrics.test.value:.3f} fuori da [{ref['ci_low']}, {ref['ci_high']}]"
    ingest = load_ingest(run)
    actions = {a.column: a.outcome for a in (ingest.actions if ingest else []) if a.column}
    missed = [c for c, o in exp["planted"].items() if actions.get(c) != o]
    if missed:
        return False, f"difetti non dichiarati dall'ingresso: {', '.join(missed)}"
    leaks = [h for h in result.history for i in h["issues"] if i["category"] == "leakage"]
    if leaks:
        return False, "leakage segnalato dove non c'è"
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
            plan.append((name, "as_is", 0, None))  # deterministico: un run basta
            if exp["fix"]:
                plan += [(name, "with_fix", i, DataSpec(**exp["fix"])) for i in range(args.repeats)]
        else:
            plan += [(name, "as_is", i, None) for i in range(args.repeats)]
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
        rejected_calls = sum(
            r.model_calls for r in runs if r.phase == "as_is" and r.status == "rejected"
        )
        ok = bool(runs) and all(r.passed for r in runs) and rejected_calls == 0
        all_ok &= ok
        exp = expected[name]
        what = (f"rifiutato ({exp['cause']})" + (" e poi approvato con la dichiarazione"
                                                 if exp["fix"] else "")
                if exp["outcome"] == "rejected" else "approvato nel riferimento")  # fmt: skip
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
