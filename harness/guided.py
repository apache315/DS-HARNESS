"""Avvio guidato di `cli.py run` (CLI dal vivo, C.3): chiede file, obiettivo e dichiarazioni.

Le risposte diventano gli stessi argomenti di `cli.py run` (`--data`, `--goal`, `--spec`) e passano
dagli stessi controlli: `check_csv` per il file, `DataSpec` per le dichiarazioni, l'ingresso per i
nomi delle colonne. Nessuna regola ripetuta qui. Piano: docs/PIANO_CLI.md, sezione 3.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from harness.live import printable
from harness.schemas import DataSpec

GOAL_HINT = (
    "Scrivi cosa prevedere e con quale colonna, poi Invio. Per esempio:\n"
    "  Prevedi se un cliente abbandona (colonna churn = yes). Risultato minimo ROC-AUC 0.75.\n"
    "  Facoltativi: il risultato minimo, e come scegliere a chi dare l'allarme (massimo F1, o i\n"
    "  costi di un falso allarme e di un caso mancato). I numeri non scritti qui non si usano."
)
GOAL_PROMPT = "Obiettivo: "
GOAL_EMPTY = "  ✗ serve l'obiettivo: senza, il run non sa cosa prevedere"
COLUMNS_SHOWN = 12
HEADER_BYTES = 64 * 1024


@dataclass
class Answers:
    data: Path
    goal: str
    spec: DataSpec | None


def clean_path(text: str) -> Path:
    """Il percorso come arriva trascinando un file nel Terminale: tra apici o con `\\ `."""
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return Path(text.replace("\\ ", " ")).expanduser()


def columns_line(path: Path) -> str:
    """Quante colonne e i primi nomi, dalla prima riga: aiutano a rispondere alle dichiarazioni."""
    with path.open("rb") as f:
        head = f.read(HEADER_BYTES).decode("utf-8", errors="replace")
    first = head.splitlines()[0] if head else ""
    try:
        dialect = csv.Sniffer().sniff(first, delimiters=",;\t|")
        names = next(csv.reader([first], dialect))
    except (csv.Error, StopIteration):
        names = first.split(",")
    shown = ", ".join(printable(n.strip()) for n in names[:COLUMNS_SHOWN])
    more = ", …" if len(names) > COLUMNS_SHOWN else ""
    return f"{len(names)} colonne: {shown}{more}"


def _names(text: str) -> list[str]:
    return [n.strip() for n in text.split(",") if n.strip()]


def _spec(ask: Callable[[str], str], say: Callable[[str], None]) -> DataSpec | None:
    say("Dichiarazioni facoltative: Invio per saltarle. Poi parte il run.")
    while True:
        time = ask("  Colonna del tempo (lo split segue il tempo): ").strip()
        group = ask("  Colonna del gruppo (le righe della stessa entità restano insieme): ").strip()
        exclude = _names(ask("  Colonne da escludere, separate da virgole: "))
        if not (time or group or exclude):
            return None
        try:
            return DataSpec(time_column=time or None, group_column=group or None, exclude=exclude)
        except ValidationError as e:
            for err in e.errors():
                say(f"  ✗ {err['msg'].removeprefix('Value error, ')}")


def ask_run(
    data: Path | None,
    goal: str | None,
    ask_spec: bool,
    check: Callable[[Path], str | None],
    ask: Callable[[str], str] | None = None,
    say: Callable[[str], None] = print,
) -> Answers:
    """Chiede solo quello che manca, una domanda alla volta, finché la risposta è valida."""
    ask = ask or input  # letto alla chiamata, non all'import
    while data is None:
        text = ask("File CSV: ")
        if not text.strip():
            say("  ✗ serve il percorso di un file CSV (puoi trascinarlo qui dal Finder)")
            continue
        path = clean_path(text)
        if problem := check(path):
            say(f"  ✗ {problem}")
            continue
        say(f"  ✓ {columns_line(path)}")
        data = path
    if goal is None:
        say(GOAL_HINT)
    while goal is None:
        goal = ask(GOAL_PROMPT).strip() or None
        if goal is None:
            say(GOAL_EMPTY)
    return Answers(data, goal, _spec(ask, say) if ask_spec else None)
