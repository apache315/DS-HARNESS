"""Esegue il Data Engineer sui dataset del benchmark e riassume rilevamenti e falsi allarmi.

Uso: make bench (genera i dataset e lancia il benchmark; vedi il Makefile).
Ogni run ha un esito: `valid` (completato con rapporto valido), `agent_failure` (l'agente non ha
prodotto un rapporto valido) o `infra_error` (server o modello caduti). Un errore di infrastruttura
ferma subito il benchmark e non entra nelle statistiche: non è un fallimento dell'agente.
Il modello è quello configurato per il CLI (variabili KDD_*, vedi .env.example).
"""

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from benchmarks.scoring import Score, score_report
from cli import build_client, describe_server, load_agent, run_preflight
from harness.events import load_prices
from harness.loop import AgentResult, run_agent
from harness.models import ModelClient
from harness.orchestrator import profile_block, profile_script
from harness.preflight import Check, failed, format_checks
from harness.run import Run
from harness.schemas import AgentSpec, QualityReport
from harness.tools import ToolRegistry, default_registry

ROOT = Path(__file__).parent
TASK = (
    "Analizza il dataset in input (credit-g: richiedenti di un prestito). Il target è la colonna "
    "'class' (bad = cattivo pagatore). Scrivi il rapporto di qualità richiesto."
)
Preflight = Callable[[str, ModelClient | None], list[Check]]


@dataclass
class RunRecord:
    dataset: str
    repeat: int
    outcome: str  # valid | agent_failure | infra_error
    status: str
    steps: int
    input_tokens: int
    output_tokens: int
    duration_s: float
    score: Score | None
    error: str | None = None


def classify(result: AgentResult, score: Score | None, infra_down: Callable[[], bool]) -> str:
    if result.status == "completed" and score is not None:
        return "valid"
    # Un errore del client non basta: se l'ambiente ora è sano, la colpa è dell'agente. Fanno
    # eccezione i retry esauriti (429, 5xx, timeout): il servizio non rispondeva.
    if result.server_unavailable or (result.model_error and infra_down()):
        return "infra_error"
    return "agent_failure"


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
    server: dict[str, Any] | None,
    infra_down: Callable[[], bool],
) -> RunRecord:
    run = Run.create(csv, base=runs_dir, run_id=f"{batch_id}-{dataset}-{repeat}")
    describe = getattr(client, "describe", None)
    run.update_manifest(
        benchmark={"dataset": dataset, "repeat": repeat},
        server=server,
        sampling=describe() if describe else None,
    )
    task = TASK + profile_block(profile_script(csv.name, "class", "bad", "classification"))
    result = run_agent(spec, task, run, client, registry, load_prices(Path("prices.toml")))
    score, error = None, "; ".join(result.errors) or None
    report_path = run.artifacts_dir / "quality_report.json"
    if report_path.is_file():
        try:
            report = QualityReport.model_validate_json(report_path.read_text(encoding="utf-8"))
            score = score_report(report, expected)
        except ValidationError as e:
            error = error or f"rapporto non valido: {e.error_count()} errori"
    return RunRecord(
        dataset=dataset,
        repeat=repeat,
        outcome=classify(result, score, infra_down),
        status=result.status,
        steps=result.steps,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        duration_s=round(result.duration_s, 1),
        score=score,
        error=error,
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervallo di Wilson al 95%: con pochi run è molto largo, ed è giusto così."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci": [round(lo, 3), round(hi, 3)]}


def aggregate(
    records: list[RunRecord], expected_by_dataset: dict[str, dict]
) -> list[dict[str, Any]]:
    rows = []
    for name, expected in expected_by_dataset.items():
        runs = [r for r in records if r.dataset == name]
        if not runs:
            continue
        counted = [r for r in runs if r.outcome != "infra_error"]  # solo questi entrano nei tassi
        valid = [r for r in counted if r.outcome == "valid"]
        detection = {}
        for p in expected["planted"]:
            keys = [f"{p['type']}:{c}" for c in p.get("columns", [])] or ["duplicates"]
            for key in keys:
                # Un fallimento dell'agente conta come difetto non rilevato.
                detection[key] = _rate(
                    sum(bool(r.score.detected.get(key)) for r in valid), len(counted)
                )
        rows.append(
            {
                "dataset": name,
                "attempted": len(runs),
                "valid": len(valid),
                "agent_failures": len(counted) - len(valid),
                "infra_errors": len(runs) - len(counted),
                "rows_ok": _rate(sum(r.score.rows_ok for r in valid), len(valid)),
                "detection": detection,
                "false_alarms": _rate(sum(bool(r.score.false_alarms) for r in valid), len(counted)),
                "mean_duration_s": round(sum(r.duration_s for r in runs) / len(runs), 1),
                "mean_tokens": round(
                    sum(r.input_tokens + r.output_tokens for r in runs) / len(runs)
                ),
            }
        )
    return rows


def _fmt(r: dict[str, Any] | None) -> str:
    if not r or not r["n"]:
        return "-"
    return f"{r['k']}/{r['n']} ({r['ci'][0]:.0%}-{r['ci'][1]:.0%})"


def format_table(rows: list[dict[str, Any]]) -> str:
    cols = [
        "dataset",
        "validi",
        "fallim.",
        "infra",
        "rilevato (IC95%)",
        "falsi allarmi",
        "s/run",
        "token",
    ]
    widths = [18, 7, 8, 6, 20, 16, 7, 8]
    head = "".join(f"{c:<{w}}" for c, w in zip(cols, widths, strict=True))
    lines = [head, "-" * len(head)]
    for r in rows:
        det = list(r["detection"].values())
        detected = (
            _fmt(det[0]) if len(det) == 1 else ("-" if not det else "; ".join(_fmt(d) for d in det))
        )
        cells = [
            r["dataset"], f"{r['valid']}", f"{r['agent_failures']}", f"{r['infra_errors']}",
            detected, _fmt(r["false_alarms"]), f"{r['mean_duration_s']}", f"{r['mean_tokens']}",
        ]  # fmt: skip
        lines.append("".join(f"{c:<{w}}" for c, w in zip(cells, widths, strict=True)))
    return "\n".join(lines)


def evaluate_criteria(rows: list[dict[str, Any]], min_rate: float = 0.8) -> list[tuple[str, bool]]:
    """Criterio di M2.2: rilevamento sui difetti facili e falsi allarmi sul dataset pulito."""
    by = {r["dataset"]: r for r in rows}
    max_false_alarms = round(1 - min_rate, 9)  # 1 - 0.8 in virgola mobile sarebbe 0.19999...
    out = []
    for name, key in (
        ("leak_numeric", "leakage_numeric:repaid_fraction"),
        ("duplicates", "duplicates"),
    ):
        if name in by:
            d = by[name]["detection"][key]
            out.append(
                (
                    f"{name}: rilevato in almeno {min_rate:.0%} dei run ({_fmt(d)})",
                    d["rate"] is not None and d["rate"] >= min_rate,
                )
            )
    if "clean" in by:
        f = by["clean"]["false_alarms"]
        out.append(
            (
                f"clean: falsi allarmi in al più {max_false_alarms:.0%} dei run ({_fmt(f)})",
                f["rate"] is not None and f["rate"] <= max_false_alarms,
            )
        )
    out.append(("nessun errore di infrastruttura", all(r["infra_errors"] == 0 for r in rows)))
    return out


def main(
    argv: list[str] | None = None,
    client_factory: Callable[[], ModelClient] = build_client,
    preflight: Preflight = run_preflight,
) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.run_benchmark")
    # A temperatura 0 e seed fisso le ripetizioni sono quasi identiche: 2 bastano per la
    # regressione (5 run costavano come 5 e valevano 1-2 campioni, docs/REVISIONE_R1.md).
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--expected-dir", type=Path, default=ROOT / "expected")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument(
        "--pause", type=float, default=0.0,
        help="secondi di pausa dopo ogni run: con un servizio remoto gratuito evita i 429",
    )  # fmt: skip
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
    spec = load_agent("data_engineer", registry)
    checks = preflight(spec.model, client_factory())
    print(format_checks(checks))
    if failed(checks):
        print("\nambiente non pronto: benchmark non avviato")
        return 2

    server = describe_server(spec.model)
    batch_id = f"bench-{datetime.now():%Y%m%d-%H%M%S}"
    records: list[RunRecord] = []
    aborted: str | None = None
    started = time.monotonic()

    def infra_down() -> bool:
        return bool(failed(preflight(spec.model, None)))

    for name in names:
        for i in range(args.repeats):
            rec = run_one(
                name, i, args.data_dir / f"{name}.csv", expected_by_dataset[name],
                client=client_factory(), spec=spec, registry=registry, runs_dir=args.runs_dir,
                batch_id=batch_id, server=server, infra_down=infra_down,
            )  # fmt: skip
            records.append(rec)
            time.sleep(args.pause)
            flags = rec.score.false_alarms if rec.score else [rec.error or "nessun rapporto valido"]
            print(
                f"[{name} {i + 1}/{args.repeats}] {rec.outcome} ({rec.status}) "
                f"{rec.duration_s}s {flags or ''}",
                flush=True,
            )
            if rec.outcome == "infra_error":
                aborted = (
                    f"errore di infrastruttura durante {name} {i + 1}/{args.repeats}: {rec.error}"
                )
                break
        if aborted:
            break

    rows = aggregate(records, {n: expected_by_dataset[n] for n in names})
    print("\n" + format_table(rows))
    criteria = evaluate_criteria(rows)
    print("\nCriterio M2.2:")
    for text, ok in criteria:
        print(f"  [{'ok' if ok else 'NO'}] {text}")
    if aborted:
        print(f"\nBENCHMARK INTERROTTO: {aborted}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{batch_id}.json"
    out.write_text(
        json.dumps(
            {
                "batch": batch_id,
                "model": spec.model,
                "server": server,
                "repeats": args.repeats,
                "total_s": round(time.monotonic() - started, 1),
                "aborted": aborted,
                "summary": rows,
                "criteria": [{"text": t, "ok": ok} for t, ok in criteria],
                "records": [asdict(r) for r in records],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nrisultati: {out}")
    return 3 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
