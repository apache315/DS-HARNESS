"""L'elenco dei run per "Analisi passate": prima i propri, dal più recente, letti dai file piccoli.

Non apre mai `events.jsonl`: in `runs/` ci sono migliaia di run, quasi tutti di benchmark. L'ordine
viene da data e ora nel nome (`20261124-101451-…`, anche dopo un prefisso come `bench-`), non dal
nome intero: i prefissi dei benchmark finirebbero davanti ai run dell'utente. Da `run.json` il nome
del file, da `state.json` obiettivo ed esito, da `metrics.json` il risultato. Un JSON illeggibile
vale come mancante. Piano: docs/PIANO_APP.md, sezione 5 e ridisegno della home.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.text import OUTCOME, printable

STAMP = re.compile(r"\d{8}-\d{6}")
OWN_PREFIXES = ("", "ui-")  # lanciati dall'utente: da riga di comando, dall'app o dalla pagina
STATUS = {"awaiting_confirmation": "awaiting"}  # state.json usa il nome lungo, OUTCOME il corto


@dataclass
class RunSummary:
    run_id: str
    root: Path
    data: str
    goal: str
    status: str  # da state.json; "running" se manca o è illeggibile
    result: str  # es. "random_forest · roc_auc 0,790"; vuoto senza metrics.json


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _result(metrics: dict[str, Any]) -> str:
    test = metrics.get("test")
    if not isinstance(test, dict) or not isinstance(test.get("value"), int | float):
        return ""
    value = f"{test['value']:.3f}".replace(".", ",")
    return printable(f"{metrics.get('best_model', '')} · {metrics.get('metric', '')} {value}")


def is_own(name: str) -> bool:
    found = STAMP.search(name)
    return bool(found) and name[: found.start()] in OWN_PREFIXES


def _is_bench(path: Path) -> bool:
    return not is_own(path.name) and not path.name.startswith("join-")  # join-: unioni, non run


def _when(path: Path) -> str:
    found = STAMP.search(path.name)
    return found.group(0) if found else ""


def list_runs(runs_dir: Path, limit: int = 30, bench: bool = False) -> list[RunSummary]:
    """I run più recenti; senza `bench` solo quelli dell'utente."""
    try:
        folders = [p for p in runs_dir.iterdir() if p.is_dir() and _when(p)]
    except OSError:
        return []
    if not bench:
        folders = [p for p in folders if is_own(p.name)]
    out = []
    for root in sorted(folders, key=lambda p: (_when(p), p.name), reverse=True):
        if len(out) == limit:
            break
        if root.name.startswith("join-") or not (root / "run.json").is_file():
            continue
        out.append(summary(root))
    return out


def summary(root: Path) -> RunSummary:
    """Il riassunto di un run dai suoi file piccoli."""
    state = _json(root / "state.json")
    source = _json(root / "run.json").get("input") or {}
    status = str(state.get("status") or "running")
    return RunSummary(
        run_id=printable(root.name), root=root,
        data=printable(str(source.get("file", "") if isinstance(source, dict) else "")),
        goal=printable(str(state.get("goal") or "")),
        status=STATUS.get(status, status),
        result=_result(_json(root / "artifacts" / "metrics.json")),
    )  # fmt: skip


def count_bench(runs_dir: Path) -> int:
    """Quanti run di benchmark ci sono (per "Mostra anche i benchmark")."""
    try:
        return sum(1 for p in runs_dir.iterdir() if p.is_dir() and _when(p) and _is_bench(p))
    except OSError:
        return 0


def label(s: RunSummary) -> str:
    """Una riga per l'elenco: id, file, esito in parole, risultato."""
    outcome = OUTCOME.get(s.status, (s.status, ""))[0]
    return " · ".join(x for x in (s.run_id, s.data, outcome, s.result) if x)
