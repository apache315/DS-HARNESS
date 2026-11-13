"""Confronta due risultati di `run_pipeline_benchmark` (prima e dopo una modifica).

Uso: `python -m benchmarks.compare_batches prima.json dopo.json`. Criterio di M5 (rivisto il
2026-11-13): token e iterazioni medi per run non salgono e almeno uno dei due scende, senza
peggiorare i tassi. Il tempo si riporta ma non decide: su questa macchina varia del 14% tra due
batch nelle stesse condizioni. Con temperatura 0 e seed fisso le ripetizioni non sono indipendenti.
"""

import argparse
import json
from pathlib import Path
from typing import Any

# Qualità sul leakage = "colonna tolta dai dati", non "trovata dal controllo": con una lezione il
# Data Engineer la toglie prima che il controllo la veda, e il risultato è comunque corretto.
RATES = ("leakage_removed", "declared_useful", "false_alarms", "false_drops")


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "pipeline":
        raise ValueError(f"{path}: non è un risultato di run_pipeline_benchmark")
    return data


def per_dataset(batch: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    summary = {row["dataset"]: row for row in batch["summary"]}
    for name, row in summary.items():
        runs = [r for r in batch["records"] if r["dataset"] == name and r["outcome"] == "valid"]
        out[name] = {
            "valid": len(runs),
            "agent_failures": row["agent_failures"],
            "tokens": _mean([r["input_tokens"] + r["output_tokens"] for r in runs]),
            "seconds": _mean([r["duration_s"] for r in runs]),
            "iterations": _mean([r["iterations"] for r in runs]),
            **{k: row.get(k) for k in RATES},  # i batch più vecchi non hanno false_drops
        }
    return out


def _worse(key: str, before: dict[str, Any], after: dict[str, Any]) -> bool:
    b, a = before[key], after[key]
    if b is None or a is None or b["rate"] is None or a["rate"] is None:
        return False
    if key == "leakage_removed":
        return a["rate"] < b["rate"]
    return (
        a["rate"] > b["rate"]
    )  # più modelli dichiarati utili, falsi allarmi o colonne tolte a torto


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    a, b = per_dataset(before), per_dataset(after)
    shared = [n for n in a if n in b]
    rows, worsened = [], []
    for name in shared:
        rows.append({"dataset": name, "before": a[name], "after": b[name]})
        for key in RATES:
            if _worse(key, a[name], b[name]):
                worsened.append(f"{name}: {key}")
        if b[name]["agent_failures"] > a[name]["agent_failures"]:
            worsened.append(f"{name}: fallimenti dell'agente")

    def total(side: str, key: str) -> float | None:
        values = [r[side][key] for r in rows if r[side][key] is not None]
        return _mean(values)

    tokens = (total("before", "tokens"), total("after", "tokens"))
    iterations = (total("before", "iterations"), total("after", "iterations"))
    seconds = (total("before", "seconds"), total("after", "seconds"))
    lower = all(x is not None for x in (*tokens, *iterations))
    lower = lower and tokens[1] <= tokens[0] and iterations[1] <= iterations[0]
    lower = lower and (tokens[1] < tokens[0] or iterations[1] < iterations[0])
    return {
        "rows": rows,
        "tokens": tokens,
        "iterations": iterations,
        "seconds": seconds,
        "worsened": worsened,
        "criterion": bool(rows) and lower and not worsened,
    }


def _rate(r: dict[str, Any] | None) -> str:
    return "-" if not r or r["rate"] is None else f"{r['k']}/{r['n']}"


def format_comparison(result: dict[str, Any]) -> str:
    names = ["dataset", "token", "s/run", "iter", "leak tolto", "utile", "falsi", "tolte a torto"]
    widths = [18, 22, 16, 12, 14, 14, 14, 14]
    head = "".join(f"{n:<{w}}" for n, w in zip(names, widths, strict=True))
    lines = [head, "-" * len(head)]
    for row in result["rows"]:
        b, a = row["before"], row["after"]
        cells = [
            row["dataset"],
            f"{b['tokens']} -> {a['tokens']}",
            f"{b['seconds']} -> {a['seconds']}",
            f"{b['iterations']} -> {a['iterations']}",
            f"{_rate(b['leakage_removed'])} -> {_rate(a['leakage_removed'])}",
            f"{_rate(b['declared_useful'])} -> {_rate(a['declared_useful'])}",
            f"{_rate(b['false_alarms'])} -> {_rate(a['false_alarms'])}",
            f"{_rate(b['false_drops'])} -> {_rate(a['false_drops'])}",
        ]
        lines.append("".join(f"{c!s:<{w}}" for c, w in zip(cells, widths, strict=True)))
    t, i, s = result["tokens"], result["iterations"], result["seconds"]
    lines.append(f"\nmedia per run: token {t[0]} -> {t[1]} | iterazioni {i[0]} -> {i[1]}")
    lines.append(f"secondi per run (indicativi, non decidono): {s[0]} -> {s[1]}")
    verdict = "soddisfatto" if result["criterion"] else "NON soddisfatto"
    lines.append(f"Criterio M5 (token e iterazioni giù, tassi non peggiori): {verdict}")
    for w in result["worsened"]:
        lines.append(f"  peggiorato: {w}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.compare_batches")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args(argv)
    try:
        result = compare(load(args.before), load(args.after))
    except (OSError, ValueError, KeyError) as e:
        p.error(str(e))
    print(format_comparison(result))
    return 0 if result["criterion"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
