"""I comandi dell'app nel terminale: elenco, completamento, lettura di una riga.

Logica pura, senza schermo: l'app (`app.py`) la mostra. Piano: docs/PIANO_APP.md, sezione 5.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    name: str  # con la barra, es. "/runs"
    args: str  # es. "[file]", vuoto se non ne prende
    help: str


COMMANDS = [
    Command("/nuova", "[file]", "una nuova analisi: scegli un CSV e cosa prevedere"),
    Command("/runs", "", "le analisi passate: risultati, file e report"),
    Command("/modello", "", "cambia modello o fornitore (sul computer o in cloud)"),
    Command(
        "/file", "", "i file del run; invio per l'anteprima (delle tabelle solo nome e dimensione)"
    ),  # fmt: skip
    Command("/report", "", "apre report.html nel browser"),
    Command("/web", "", "apre l'ufficio con gli omini nel browser"),
    Command("/stop", "", "ferma il run, dopo una conferma"),
    Command("/controlla", "", "rifà i controlli del modello e dell'ambiente"),
    Command("/aiuto", "", "comandi e tasti"),
    Command("/esci", "", "chiude l'app; il run, se c'è, continua"),
]
HINT = "Usa il menu con ↑↓ e invio, oppure scrivi un comando: /aiuto li elenca tutti."
_BY_NAME = {c.name: c for c in COMMANDS}


def complete(text: str) -> list[str]:
    """I comandi che iniziano con `text`, nell'ordine dell'elenco."""
    return [c.name for c in COMMANDS if c.name.startswith(text)]


def parse(text: str) -> tuple[Command, str] | None:
    """Il comando di una riga e il suo argomento, o None se la riga non è un comando noto."""
    name, _, arg = text.strip().partition(" ")
    command = _BY_NAME.get(name)
    return (command, arg.strip()) if command else None
