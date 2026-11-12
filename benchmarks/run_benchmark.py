"""Esegue il Data Engineer sui dataset del benchmark e riassume rilevamenti e falsi allarmi.

Uso: uv run python -m benchmarks.make_benchmarks && uv run python -m benchmarks.run_benchmark
Opzioni: --repeats N (default 5, come chiede il piano), --datasets nome ...
Il modello è quello configurato per il CLI (variabili KDD_*, vedi .env.example).
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from benchmarks.scoring import Score, score_report
from cli import build_client
from harness.events import load_prices
from harness.loop import run_agent
from harness.models import ModelClient
from harness.run import Run
from harness.schemas import AgentSpec, QualityReport, load_spec
from harness.tools import ToolRegistry, default_registry

ROOT = Path(__file__).parent
TASK = (
    "Analizza il dataset in input (credit-g: richiedenti di un prestito). Il target è la colonna "
    "'class' (bad = cattivo pagatore). Scrivi il rapporto di qualità richiesto."
)


@dataclass
class RunRecord:
    dataset: str
    repeat: int
    status: str
    steps: int
    input_tokens: int
    output_tokens: int
    duration_s: float
    score: Score | None
    error: str | None = None


def run_one(
    dataset: str,
    repeat: int,
    csv: Path,
    expected: dict,
    *,
    client: ModelClient,
    spec: AgentSpec,
    registry: ToolRegistry,
    runs_dir: Path,
    batch_id: str,
) -> RunRecord:
    run = Run.create(csv, base=runs_dir, run_id=f"{batch_id}-{dataset}-{repeat}")
    result = run_agent(spec, TASK, run, client, registry, load_prices(Path("prices.toml")))
    score, error = None, "; ".join(result.errors) or None
    report_path = run.artifacts_dir / "quality_report.json"
    if report_path.is_file():
        try:
            score = score_report(
                QualityReport.model_validate_json(report_path.read_text(encoding="utf-8")), expected
            )
        except ValidationError as e:
            error = error or f"rapporto non valido: {e.error_count()} errori"
    return RunRecord(
        dataset=dataset,
        repeat=repeat,
        status=result.status,
        steps=result.steps,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        duration_s=round(result.duration_s, 1),
        score=score,
        error=error,
    )


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate(
    records: list[RunRecord], expected_by_dataset: dict[str, dict]
) -> list[dict[str, Any]]:
    rows = []
    for name, expected in expected_by_dataset.items():
        runs = [r for r in records if r.dataset == name]
        if not runs:
            continue
        scored = [r.score for r in runs if r.score is not None]
        detection: dict[str, float | None] = {}
        for p in expected["planted"]:
            keys = [f"{p['type']}:{c}" for c in p.get("columns", [])] or ["duplicates"]
            for key in keys:
                # Un run senza rapporto valido conta come difetto non rilevato.
                detection[key] = _rate(
                    [bool(s and s.detected.get(key)) for s in (r.score for r in runs)]
                )
        rows.append(
            {
                "dataset": name,
                "runs": len(runs),
                "completed": sum(r.status == "completed" for r in runs),
                "with_report": len(scored),
                "rows_ok": _rate([s.rows_ok for s in scored]),
                "detection": detection,
                "false_alarm_runs": _rate([bool(s.false_alarms) for s in scored]),
                "known_gap": bool(expected.get("known_gap")),
                "mean_duration_s": round(sum(r.duration_s for r in runs) / len(runs), 1),
                "mean_tokens": round(
                    sum(r.input_tokens + r.output_tokens for r in runs) / len(runs)
                ),
            }
        )
    return rows


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def format_table(rows: list[dict[str, Any]]) -> str:
    cols = ["dataset", "runs", "ok", "righe", "rilevato", "falsi all.", "s/run", "token"]
    head = f"{cols[0]:<18}" + "".join(
        f"{c:>{w}}" for c, w in zip(cols[1:], (5, 5, 7, 10, 12, 8, 8), strict=True)
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        det = [v for v in r["detection"].values() if v is not None]
        detected = _pct(sum(det) / len(det)) if det else "-"
        if r["known_gap"]:
            detected += "*"
        lines.append(
            f"{r['dataset']:<18}{r['runs']:>5}{r['completed']:>5}{_pct(r['rows_ok']):>7}"
            f"{detected:>10}{_pct(r['false_alarm_runs']):>12}{r['mean_duration_s']:>8}{r['mean_tokens']:>8}"
        )
    lines.append("* limite noto: il Data Engineer controlla solo le colonne numeriche")
    return "\n".join(lines)


def main(
    argv: list[str] | None = None, client_factory: Callable[[], ModelClient] = build_client
) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.run_benchmark")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--expected-dir", type=Path, default=ROOT / "expected")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

    expected_by_dataset = {
        f.stem: json.loads(f.read_text(encoding="utf-8"))
        for f in sorted(args.expected_dir.glob("*.json"))
    }
    names = args.datasets or list(expected_by_dataset)
    unknown = [n for n in names if n not in expected_by_dataset]
    if unknown:
        p.error(f"dataset sconosciuti: {', '.join(unknown)}")
    missing = [n for n in names if not (args.data_dir / f"{n}.csv").is_file()]
    if missing:
        p.error(f"dati mancanti ({', '.join(missing)}): esegui prima make_benchmarks")

    registry = default_registry()
    spec = load_spec(ROOT.parent / "agents" / "data_engineer.md", registry.names())
    batch_id = f"bench-{datetime.now():%Y%m%d-%H%M%S}"
    records: list[RunRecord] = []
    started = time.monotonic()
    for name in names:
        for i in range(args.repeats):
            rec = run_one(
                name,
                i,
                args.data_dir / f"{name}.csv",
                expected_by_dataset[name],
                client=client_factory(),
                spec=spec,
                registry=registry,
                runs_dir=args.runs_dir,
                batch_id=batch_id,
            )
            records.append(rec)
            flags = rec.score.false_alarms if rec.score else ["nessun rapporto valido"]
            print(
                f"[{name} {i + 1}/{args.repeats}] {rec.status} {rec.duration_s}s {flags or ''}",
                flush=True,
            )

    rows = aggregate(records, {n: expected_by_dataset[n] for n in names})
    print("\n" + format_table(rows))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{batch_id}.json"
    out.write_text(
        json.dumps(
            {
                "batch": batch_id,
                "model": spec.model,
                "repeats": args.repeats,
                "total_s": round(time.monotonic() - started, 1),
                "summary": rows,
                "records": [asdict(r) for r in records],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nrisultati: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
