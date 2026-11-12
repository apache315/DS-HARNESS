"""Punteggio del rapporto di qualità di un run contro la verità attesa di un dataset.

Legge solo i campi strutturati del rapporto (`leakage_checks[].suspect`, `duplicates_found`,
`rows_in`): niente corrispondenza di testo. Per l'Evaluator (M4) si userà il `Verdict`.
"""

from dataclasses import dataclass, field

from harness.schemas import QualityReport


@dataclass
class Score:
    rows_ok: bool
    detected: dict[str, bool] = field(default_factory=dict)  # un elemento per difetto piantato
    duplicates_count_ok: bool | None = None  # solo se ci sono duplicati piantati
    false_alarms: list[str] = field(default_factory=list)


def score_report(report: QualityReport, expected: dict) -> Score:
    suspects = {c.column for c in report.leakage_checks if c.suspect}
    planted = expected["planted"]
    planted_types = {p["type"] for p in planted}
    leak_columns = {col for p in planted if p["type"].startswith("leakage") for col in p["columns"]}

    score = Score(rows_ok=report.rows_in == expected["rows"])
    for p in planted:
        if p["type"].startswith("leakage"):
            for col in p["columns"]:
                score.detected[f"{p['type']}:{col}"] = col in suspects
        elif p["type"] == "duplicates":
            score.detected["duplicates"] = report.duplicates_found > 0
            score.duplicates_count_ok = report.duplicates_found == p["count"]

    for col in sorted(suspects - leak_columns):
        score.false_alarms.append(f"colonna segnalata come sospetta senza leakage piantato: {col}")
    if "duplicates" not in planted_types and report.duplicates_found > 0:
        score.false_alarms.append(f"{report.duplicates_found} duplicati segnalati ma non piantati")
    return score
