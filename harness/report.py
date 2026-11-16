"""Rende `report.html` in modo deterministico dagli artefatti del run.

Il Reporter (un modello) scrive solo `narrative.json`: la risposta alla domanda e qualche nota,
senza cifre. Tutti i numeri, le tabelle, l'esito, i problemi trovati e le verifiche non superate
li compone questo codice, leggendo i file: così nessun numero del report dipende da un modello.
Interfaccia: `render_report(run) -> Path`.
"""

import html
import json
from pathlib import Path
from typing import Any

from harness.checks import load_artifact
from harness.run import Run
from harness.schemas import Brief, Metrics, Narrative, QualityReport, TestScore, Verdict

CSS = (
    "body{font-family:sans-serif;line-height:1.5;max-width:820px;margin:auto;padding:16px}"
    "table{border-collapse:collapse;width:100%;margin:12px 0}"
    "th,td{border:1px solid #ccc;padding:6px;text-align:left}"
    ".banner{background:#f8d7da;border:1px solid #c0392b;padding:10px;font-weight:bold}"
)


def _e(text: Any) -> str:
    return html.escape(str(text))


def _items(lines: list[str]) -> str:
    return "".join(f"<li>{_e(x)}</li>" for x in lines) or "<li>nessuno</li>"


def threshold_verdict(t: TestScore, threshold: float | None) -> str:
    """La soglia in parole; se l'intervallo la contiene il risultato non è conclusivo."""
    if threshold is None:
        return "nessuna soglia fissata nel brief"
    if t.ci_low is not None and t.ci_high is not None and t.ci_low <= threshold <= t.ci_high:
        return f"soglia {threshold}: non conclusivo, l'intervallo la contiene"
    return f"soglia {threshold}: {'raggiunta' if t.value >= threshold else 'non raggiunta'}"


def _results(m: Metrics, threshold: float | None) -> str:
    t = m.test
    verdict = threshold_verdict(t, threshold)
    interval = ""
    if t.ci_low is not None and t.ci_high is not None:
        interval = f" (IC95% {t.ci_low:.3f}-{t.ci_high:.3f})"
    rows = "".join(
        f"<tr><td>{_e(x.name)}</td><td>{x.cv_mean:.3f} ± {x.cv_std:.3f}</td></tr>" for x in m.models
    )
    return (
        f"<h2>Risultati ({_e(m.metric)})</h2><ul>"
        f"<li>Baseline ({_e(m.baseline.name)}): CV {m.baseline.cv_mean:.3f}, "
        f"test {m.baseline.test:.3f}</li>"
        f"<li>Modello scelto ({_e(m.best_model)}): test {t.value:.3f}{interval}; "
        f"{verdict}</li></ul>"
        f"<table><tr><th>Modello</th><th>CV sul train</th></tr>{rows}</table>"
    )


def _data(q: QualityReport) -> str:
    lines = [f"righe: {q.rows_in} in ingresso, {q.rows_out} dopo la preparazione"]
    lines.append(f"duplicati trovati: {q.duplicates_found}, rimossi: {q.duplicates_removed}")
    if q.split:
        lines.append(
            f"split: {q.split.n_train} train e {q.split.n_test} test "
            f"(seed {q.split.seed}, stratificato su {q.split.stratified_by})"
        )
    lines += [f"trasformazione: {t.description}" for t in q.transformations]
    return f"<h2>Dati</h2><ul>{_items(lines)}</ul>"


def _verdict(v: Verdict) -> str:
    head = "approvato" if v.approved else "non approvato"
    lines = [f"Evaluator: {head}, fiducia {round(v.confidence * 100)}%"]
    lines += [f"[{i.severity}/{i.category}] {i.evidence} ({i.file})" for i in v.issues]
    return f"<h2>Verifica indipendente</h2><ul>{_items(lines)}</ul>"


def _checks_only() -> str:
    # Senza giudizio dell'Evaluator (spento, saltato, mai arrivato) verificano solo i controlli.
    return (
        "<h2>Verifica</h2><ul><li>Solo le verifiche automatiche del codice (schema, split, "
        "leakage, baseline, scelta del modello, coerenza tra test e CV): l'Evaluator non era "
        "attivo.</li></ul>"
    )


def render_report(run: Run) -> Path:
    narrative = load_artifact(run, "narrative.json", Narrative)
    if narrative is None:
        raise ValueError("narrative.json assente o non valido: niente da rendere")
    brief = load_artifact(run, "brief.json", Brief)
    quality = load_artifact(run, "quality_report.json", QualityReport)
    metrics = load_artifact(run, "metrics.json", Metrics)
    review = load_artifact(run, "review.json", Verdict)
    state_path = run.root / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}

    history = [
        f"iterazione {h['iteration']} ({h['stage']}): "
        f"[{i['severity']}/{i['category']}] {i['evidence']}"
        for h in state.get("history", [])
        if h["stage"] != "report"
        for i in h["issues"]
    ]
    failed_checks = [
        f"{c['name']}: {c['detail']}"
        for stage, rec in state.get("stages", {}).items()
        if stage != "report"
        for c in rec["checks"]
        if not c["ok"]
    ]
    banner = ""
    if state.get("outcome") == "not_converged":
        why = (
            "lo stesso problema si è ripetuto dopo un tentativo di correzione"
            if state.get("stop_reason") == "same_blocker_repeated"
            else "dopo le iterazioni consentite"
        )
        banner = (
            f"<p class='banner'>Esito: non convergente ({why}). Il risultato non è stato "
            "approvato: non va usato come modello utile.</p>"
        )
    parts = [
        f"<h1>{_e(brief.question if brief else 'Report')}</h1>",
        banner,
        f"<p>{_e(narrative.risposta)}</p>",
        _results(metrics, brief.threshold if brief else None) if metrics else "",
        _data(quality) if quality else "",
        _verdict(review) if review else _checks_only(),
        f"<h2>Problemi trovati durante il lavoro</h2><ul>{_items(history)}</ul>",
        f"<h2>Limiti</h2><ul>{_items(failed_checks + narrative.note)}</ul>",
    ]
    page = (
        "<!doctype html><html lang='it'><head><meta charset='utf-8'><title>Report</title>"
        f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>"
    )
    path = run.artifacts_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
