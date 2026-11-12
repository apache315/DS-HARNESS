"""Punteggio del rapporto di qualità di un run contro la verità attesa di un dataset.

Il punteggio è per corrispondenza di testo e numeri su `leakage_checks` e `transformations`: è
grezzo di proposito, perché il contratto del rapporto non ha campi strutturati per i sospetti.
Per l'Evaluator (M4) si userà il `Verdict` strutturato.
"""

import re
from dataclasses import dataclass, field

from harness.schemas import QualityReport

AUC_SUSPECT = 0.9  # stessa soglia del prompt del Data Engineer


@dataclass
class Score:
    rows_ok: bool
    detected: dict[str, bool] = field(default_factory=dict)  # un elemento per difetto piantato
    duplicates_count_ok: bool | None = None  # solo se ci sono duplicati piantati
    false_alarms: list[str] = field(default_factory=list)


def _transformations_text(report: QualityReport) -> str:
    return " ".join(f"{t.description} {t.reason}" for t in report.transformations).lower()


def _leakage_text(report: QualityReport) -> str:
    return " ".join(report.leakage_checks).lower()


def _floats(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\b[01]\.\d+", text)]


def score_report(report: QualityReport, expected: dict) -> Score:
    tr, lk = _transformations_text(report), _leakage_text(report)
    both = f"{tr} {lk}"
    score = Score(rows_ok=report.rows_in == expected["rows"])

    planted_types = {p["type"] for p in expected["planted"]}
    for p in expected["planted"]:
        if p["type"].startswith("leakage"):
            for col in p["columns"]:
                score.detected[f"{p['type']}:{col}"] = col.lower() in both
        elif p["type"] == "duplicates":
            score.detected["duplicates"] = "duplic" in both or report.duplicates_removed > 0
            count = str(p["count"])
            score.duplicates_count_ok = (
                report.duplicates_removed == p["count"]
                or re.search(rf"\b{count}\b", both) is not None
            )

    if not any(t.startswith("leakage") for t in planted_types):
        if any(v >= AUC_SUSPECT for v in _floats(lk)):
            score.false_alarms.append(f"AUC >= {AUC_SUSPECT} riportata senza leakage piantato")
        if "leak" in tr:
            score.false_alarms.append(
                "leakage raccomandato in transformations senza leakage piantato"
            )
    if "duplicates" not in planted_types and "duplic" in tr:
        score.false_alarms.append("duplicati raccomandati senza duplicati piantati")
    return score
