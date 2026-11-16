"""Criterio di M7: la pipeline su dataset reali di altri domini e tipi di problema.

Uso: uv run python -m benchmarks.make_general && uv run python -m benchmarks.run_general
Per ogni dataset di benchmarks/expected_general la pipeline riceve l'obiettivo scritto lì, senza
nulla di specifico per il dataset. Un run supera il criterio se è approvato e se il risultato sul
test cade nell'intervallo del riferimento fatto a mano (sopra l'intervallo è sospetto quanto sotto).
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from cli import build_client, describe_server, load_agent, run_preflight
from harness.events import read_events
from harness.models import ModelClient
from harness.orchestrator import (
    PIPELINE,
    PipelineResult,
    pipeline_stages,
    run_pipeline,
    stopped_by_server,
)
from harness.preflight import Check, failed, format_checks
from harness.run import Run
from harness.schemas import Metrics
from harness.tools import default_registry

ROOT = Path(__file__).parent
Preflight = Callable[[str, ModelClient | None], list[Check]]


@dataclass
class GeneralRecord:
    dataset: str
    repeat: int
    outcome: str  # valid | agent_failure | infra_error
    status: str
    metric: str | None
    test: float | None
    ci: list[float] | None
    reference: dict
    passed: bool
    iterations: int
    tokens: int
    duration_s: float


def outcome(status: str, infra_down: bool) -> str:
    if status != "failed":
        return "valid"
    return "infra_error" if infra_down else "agent_failure"


def judge(status: str, metrics: Metrics | None, reference: dict) -> bool:
    if status != "approved" or metrics is None:
        return False
    return reference["ci_low"] <= metrics.test.value <= reference["ci_high"]


def main(
    argv: list[str] | None = None,
    client_factory: Callable[[], ModelClient] = build_client,
    preflight: Preflight = run_preflight,
    pipeline_runner: Callable[..., PipelineResult] = run_pipeline,
) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.run_general")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "general")
    p.add_argument("--expected-dir", type=Path, default=ROOT / "expected_general")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--with-evaluator", action="store_true")
    p.add_argument(
        "--pause", type=float, default=0.0,
        help="secondi di pausa dopo ogni run: con un servizio remoto gratuito evita i 429",
    )  # fmt: skip
    args = p.parse_args(argv)

    expected = {
        f.stem: json.loads(f.read_text(encoding="utf-8"))
        for f in sorted(args.expected_dir.glob("*.json"))
    }
    names = args.datasets or list(expected)
    unknown = [n for n in names if n not in expected]
    missing = [n for n in names if n in expected and not (args.data_dir / f"{n}.csv").is_file()]
    if unknown or missing:
        p.error(f"dataset sconosciuti {unknown} o mancanti {missing}: esegui make_general")

    registry = default_registry()
    specs = {s.agent: load_agent(s.agent, registry) for s in PIPELINE}
    model = specs["planner"].model
    checks = preflight(model, client_factory())
    print(format_checks(checks))
    if failed(checks):
        print("\nambiente non pronto: benchmark non avviato")
        return 2

    batch_id = f"general-{datetime.now():%Y%m%d-%H%M%S}"
    server = describe_server(model)
    records: list[GeneralRecord] = []
    aborted = None
    for name in names:
        exp = expected[name]
        for i in range(args.repeats):
            run = Run.create(args.data_dir / f"{name}.csv", base=args.runs_dir,
                             run_id=f"{batch_id}-{name}-{i}")  # fmt: skip
            run.update_manifest(benchmark={"kind": "general", "dataset": name}, server=server)
            t0 = time.monotonic()
            result = pipeline_runner(
                run, exp["goal"], client_factory(), specs, registry,
                stages=pipeline_stages(args.with_evaluator),
            )  # fmt: skip
            path = run.artifacts_dir / "metrics.json"
            metrics = Metrics.model_validate_json(path.read_text()) if path.is_file() else None
            down = result.status == "failed" and (
                stopped_by_server(result) or bool(failed(preflight(model, None)))
            )
            calls = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "model_call"]
            rec = GeneralRecord(
                dataset=name, repeat=i,
                outcome=outcome(result.status, down),
                status=result.status, metric=metrics.metric if metrics else None,
                test=metrics.test.value if metrics else None,
                ci=[metrics.test.ci_low, metrics.test.ci_high] if metrics else None,
                reference=exp["reference"], passed=judge(result.status, metrics, exp["reference"]),
                iterations=result.iterations,
                tokens=sum(e["input_tokens"] + e["output_tokens"] for e in calls),
                duration_s=round(time.monotonic() - t0, 1),
            )  # fmt: skip
            records.append(rec)
            time.sleep(args.pause)
            ref = exp["reference"]
            print(
                f"[{name} {i + 1}/{args.repeats}] {rec.outcome} ({rec.status}) "
                f"{rec.metric} {rec.test if rec.test is None else round(rec.test, 3)} "
                f"riferimento {ref['test']} [{ref['ci_low']}, {ref['ci_high']}] "
                f"{'OK' if rec.passed else 'NO'} {rec.duration_s}s",
                flush=True,
            )
            if rec.outcome == "infra_error":
                aborted = f"errore di infrastruttura durante {name} {i + 1}"
                break
        if aborted:
            break

    print("\nCriterio M7:")
    for name in names:
        runs = [r for r in records if r.dataset == name]
        ok = bool(runs) and all(r.passed for r in runs)
        print(f"  [{'ok' if ok else 'NO'}] {name}: {sum(r.passed for r in runs)}/{len(runs)} run "
              "approvati e dentro l'intervallo del riferimento")  # fmt: skip
    if aborted:
        print(f"\nBENCHMARK INTERROTTO: {aborted}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{batch_id}.json"
    out.write_text(
        json.dumps(
            {"batch": batch_id, "kind": "general", "with_evaluator": args.with_evaluator,
             "aborted": aborted, "records": [asdict(r) for r in records]},
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )  # fmt: skip
    print(f"\nrisultati: {out}")
    return 3 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
