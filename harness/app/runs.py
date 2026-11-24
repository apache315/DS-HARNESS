"""L'elenco dei run per `/runs`: solo i più recenti, letti dai file piccoli del run.

Non apre mai `events.jsonl`: in `runs/` possono esserci migliaia di run, e il log di uno grande pesa
megabyte. Da `run.json` il nome del file, da `state.json` obiettivo ed esito, da `metrics.json` il
risultato. Un JSON illeggibile vale come mancante. Piano: docs/PIANO_APP.md, sezione 5.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.live import OUTCOME, printable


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


def _is_run(path: Path) -> bool:
    name = path.name
    return name != "ui" and not name.startswith("join-") and (path / "run.json").is_file()


def list_runs(runs_dir: Path, limit: int = 30) -> list[RunSummary]:
    """I run più recenti: gli id iniziano con data e ora, quindi basta l'ordine dei nomi."""
    try:
        folders = sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True)
    except OSError:
        return []
    out = []
    for root in folders:
        if len(out) == limit:
            break
        if not _is_run(root):
            continue
        state = _json(root / "state.json")
        source = _json(root / "run.json").get("input") or {}
        out.append(RunSummary(
            run_id=printable(root.name), root=root,
            data=printable(str(source.get("file", "") if isinstance(source, dict) else "")),
            goal=printable(str(state.get("goal") or "")),
            status=str(state.get("status") or "running"),
            result=_result(_json(root / "artifacts" / "metrics.json")),
        ))  # fmt: skip
    return out


def label(s: RunSummary) -> str:
    """Una riga per l'elenco: id, file, esito in parole, risultato."""
    outcome = OUTCOME.get(s.status, (s.status, ""))[0]
    return " · ".join(x for x in (s.run_id, s.data, outcome, s.result) if x)
