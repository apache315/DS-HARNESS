"""Testo per lo schermo, senza grafica: ripulito, numeri all'italiana, anteprime con un tetto.

Usato dall'app nel terminale, dalla pagina locale e dall'ufficio. Il testo che viene da agenti e
dati passa da `printable`: una sequenza di controllo del terminale potrebbe nascondere testo o
cambiare il titolo della finestra. Delle tabelle di dati si mostrano solo nome e dimensione.
"""

import re
from pathlib import Path

LABEL = {"plan": "PLAN", "prepare": "PREPARE", "model": "MODEL", "evaluate": "EVALUATE",
         "report": "REPORT"}  # fmt: skip
OUTCOME = {"approved": ("approvato", "green"), "not_converged": ("non convergente", "yellow"),
           "failed": ("fermato", "red"), "rejected": ("rifiutato all'ingresso", "yellow"),
           "awaiting": ("in attesa della conferma", "yellow"),
           "running": ("in corso", "cyan")}  # fmt: skip
TEXT_FILES = (".json", ".py", ".yaml", ".yml", ".md", ".txt")
PREVIEW_BYTES = 2048
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """Via i caratteri di controllo tranne a capo e tabulazione."""
    return CONTROL.sub("", text)


def it_number(n: float) -> str:
    """Un intero all'italiana: 16.640."""
    return f"{n:,.0f}".replace(",", ".")


def size_text(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB".replace(".", ",")
    return f"{n / 1024 / 1024:.1f} MB".replace(".", ",")


def clock(seconds: float) -> str:
    m, s = divmod(int(max(seconds, 0)), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m:02d}:{s:02d}"


def file_preview(root: Path, rel: str) -> str:
    """Le prime righe di un file di testo del run, mai di una tabella di dati."""
    path = root / rel
    if path.suffix.lower() not in TEXT_FILES:
        return "dati: si mostrano solo nome e dimensione"
    try:
        with path.open("rb") as f:
            head = f.read(PREVIEW_BYTES)
    except OSError:
        return ""
    text = printable(head.decode("utf-8", errors="replace"))
    return text + ("\n…" if path.stat().st_size > PREVIEW_BYTES else "")
