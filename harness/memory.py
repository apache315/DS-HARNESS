"""Lezioni apprese: `memory/lessons.md` si legge all'inizio delle fasi e si scrive a fine run.

Una lezione nasce solo da un problema che un controllo deterministico ha trovato, che un rimando ha
corretto e che si è chiuso con un run `approved`: un fatto verificato dal codice, non un'opinione.
Il testo è fisso per categoria (`GUIDANCE`), non testo libero degli agenti: un file che finisce nel
prompt dei run successivi non deve poter portare istruzioni altrui.
Gli agenti non scrivono in `memory/` (i loro tool scrivono solo in `artifacts/` e `scripts/`).
La fase EVALUATE non riceve lezioni: deve restare indipendente dal lavoro degli altri.

Formato del file: una riga per lezione, `- [agente] testo`; le altre righe si ignorano.
Interfaccia: `LessonStore(path).for_agent(agent)`, `.record(lessons)`, `lessons_from_state(state)`.
"""

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEADER = (
    "# Lezioni apprese\n\n"
    "<!-- Scritto dall'harness a fine run approvato dopo un rimando. Una riga per lezione. -->\n"
)
LINE = re.compile(r"^- \[(?P<agent>[a-z_]+)\] (?P<text>.+)$")
MAX_LESSONS = 20  # nel file: le più vecchie escono per prime
MAX_PER_AGENT_IN_PROMPT = 3  # il contesto è di 8192 token: la memoria non deve occuparlo
MAX_TEXT_CHARS = 400
RELEVANT_SEVERITY = {"blocker", "major"}

# categoria dell'issue -> (agente a cui si rivolge, testo). Solo ciò che si sa generalizzare e che
# l'agente può applicare da solo; le altre categorie non producono lezioni senza un dato.
GUIDANCE: dict[str, tuple[str, str]] = {
    "leakage": (
        "data_engineer",
        "In un run precedente il controllo ha rimandato indietro il lavoro perché clean.parquet "
        "conteneva una colonna con quasi il target. Applica subito la correzione: togli da "
        "clean.parquet le colonne con `suspect: true` nel tuo profilo e descrivile in "
        "`transformations`.",
    ),
}


@dataclass(frozen=True)
class Lesson:
    agent: str
    text: str

    def line(self) -> str:
        return f"- [{self.agent}] {self.text}"


def _clean(text: str) -> str:
    return " ".join(text.split())[:MAX_TEXT_CHARS]


class LessonStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[Lesson]:
        if not self.path.is_file():
            return []
        found = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            m = LINE.match(raw.strip())
            if m:
                found.append(Lesson(m["agent"], m["text"]))
        return found

    def for_agent(self, agent: str) -> list[str]:
        mine = [lesson.text for lesson in self.load() if lesson.agent == agent]
        return mine[-MAX_PER_AGENT_IN_PROMPT:]

    def record(self, lessons: list[Lesson]) -> int:
        """Aggiunge le lezioni nuove (senza duplicati) e restituisce quante ne ha aggiunte."""
        current = self.load()
        known = {(lesson.agent, lesson.text) for lesson in current}
        added = []
        for lesson in lessons:
            clean = Lesson(lesson.agent, _clean(lesson.text))
            if clean.text and (clean.agent, clean.text) not in known:
                known.add((clean.agent, clean.text))
                added.append(clean)
        if added:
            self._write((current + added)[-MAX_LESSONS:])
        return len(added)

    def _write(self, lessons: list[Lesson]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = HEADER + "\n".join(lesson.line() for lesson in lessons) + "\n"
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".lessons-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        os.replace(tmp, self.path)  # un run interrotto non lascia un file a metà


def lessons_from_state(state: dict[str, Any]) -> list[Lesson]:
    """Lezioni di un run approvato, ricavate dai rimandi che hanno portato alla correzione."""
    if state.get("status") != "approved":
        return []
    found: list[Lesson] = []
    for entry in state.get("history", []):
        for issue in entry.get("issues", []):
            guidance = GUIDANCE.get(issue.get("category"))
            if (
                guidance
                and issue.get("severity") in RELEVANT_SEVERITY
                and issue.get("send_back_to") == guidance[0]
            ):
                found.append(Lesson(*guidance))
    return found
