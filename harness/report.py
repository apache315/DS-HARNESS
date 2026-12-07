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

from harness import ui_pages
from harness.checks import load_artifact
from harness.decision import load_decision
from harness.importance import load_importance, suspects, warning_text
from harness.ingest import load_ingest
from harness.join import JOIN_FILE, JoinReport, load_join_report
from harness.pii import QUASI
from harness.profile import load_profile
from harness.run import Run
from harness.schemas import (
    SUSPECT_AT,
    Brief,
    DataProfile,
    DecisionReport,
    IngestReport,
    Metrics,
    Narrative,
    QualityReport,
    TestScore,
    Toolbox,
    Verdict,
    strength,
)
from harness.toolbox import load_toolbox

CSS = ui_pages.CSS + (  # lo stesso aspetto della pagina locale; il report resta un file a sé
    ".banner{border-left:4px solid var(--stop);font-weight:600;padding:12px 16px;"
    "border-radius:6px;background:color-mix(in srgb,var(--stop) 9%,var(--surface))}"
)
CHART_ROWS = 15
TABLE_ROWS = 30
KIND_LABEL = {
    "numeric": "numerica", "categorical": "categorica", "text": "testo", "date": "data",
    "constant": "costante", "empty": "vuota",
}  # fmt: skip


def _e(text: Any) -> str:
    return html.escape(str(text))


def _items(lines: list[str]) -> str:
    return "".join(f"<li>{_e(x)}</li>" for x in lines) or "<li>nessuno</li>"


def threshold_verdict(t: TestScore, threshold: float | None) -> str:
    """La soglia in parole; se l'intervallo la contiene il risultato non è conclusivo."""
    if threshold is None:
        return "nessun risultato minimo indicato: si giudica rispetto alla baseline"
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
        f"{verdict}</li>{_secondary(m)}</ul>"
        f"<table><tr><th>Modello</th><th>CV sul train</th></tr>{rows}</table>"
    )


SECONDARY_LABEL = {"average_precision": "average precision", "prevalence": "prevalenza nel test"}


def _secondary(m: Metrics) -> str:
    # Solo i numeri dello script di riferimento: una soglia scelta sul test non si mostra.
    known = {k: v for k, v in (m.secondary or {}).items() if k in SECONDARY_LABEL}
    if not known:
        return ""
    shown = ", ".join(f"{SECONDARY_LABEL[k]} {v:.3f}" for k, v in known.items())
    return f"<li>Numeri secondari (non decidono l'esito): {_e(shown)}</li>"


RULE_TEXT = {"f1": "per il massimo F1", "costs": "per il costo minimo"}
# Oltre questo scarto relativo tra le prevalenze la soglia del train può valere meno sul test.
PREVALENCE_SHIFT = 0.2


def decision_section(d: DecisionReport | None) -> str:
    """Come usare il modello: punti di lavoro e, se chiesto, la soglia scelta (AF.2)."""
    if d is None:
        return ""
    rows = "".join(
        f"<tr><td>{p.share:.0%}</td><td>{p.threshold:.3f}</td><td>{p.precision:.2f}</td>"
        f"<td>{p.recall:.2f}</td></tr>"
        for p in d.points
    )
    lines = []
    c = d.chosen
    if c is not None:
        cost = f", costo medio per caso {c.test_cost:.3f}" if c.test_cost is not None else ""
        lines.append(
            f"Soglia scelta {RULE_TEXT[c.rule]} sulle previsioni fuori dal fold: "
            f"{c.threshold:.3f}. "
            f"Sul test, usato una volta, segnala il {c.test_flagged:.1%} dei casi: precisione "
            f"{c.test_precision:.2f} (IC95% {c.test_precision_ci[0]:.2f}-"
            f"{c.test_precision_ci[1]:.2f}), richiamo {c.test_recall:.2f} (IC95% "
            f"{c.test_recall_ci[0]:.2f}-{c.test_recall_ci[1]:.2f}), F1 {c.test_f1:.2f}{cost}."
        )
    else:
        lines.append(
            "L'obiettivo non chiede una regola: si sceglie una riga della tabella (per esempio "
            '"segnalo il 5% più a rischio"). Per farla scegliere al codice, scrivi '
            'nell\'obiettivo "massimizza F1" oppure quanto costano un falso allarme e un caso '
            "mancato."
        )
    if abs(d.prevalence_test - d.prevalence_oof) > PREVALENCE_SHIFT * d.prevalence_oof:
        lines.append(
            f"La quota di positivi cambia: {d.prevalence_oof:.1%} nelle righe usate per la soglia, "
            f"{d.prevalence_test:.1%} nel test. La soglia può valere meno sui dati nuovi."
        )
    return (
        "<h2>Come usarlo</h2><p>Il modello dà una probabilità; si segnala chi supera una soglia. "
        "Tabella calcolata dal codice sulle previsioni fuori dal fold del train "
        f"({d.rows_oof} righe).</p><ul>{_items(lines)}</ul><table><tr><th>Segnalati</th>"
        "<th>Probabilità da</th><th>Precisione</th><th>Richiamo</th></tr>"
        f"{rows}</table>"
    )


def _split_text(q: QualityReport) -> str:
    s = q.split
    how = {
        "random": f"casuale, seed {s.seed}, stratificato su {s.stratified_by}",
        "time": f"nel tempo ({s.column or 'ordine delle righe'}): test sulle righe più recenti",
        "group": f"per gruppo ({s.column}): ogni gruppo tutto nel train o tutto nel test",
    }[s.kind]
    return f"split: {s.n_train} train e {s.n_test} test ({how})"


def _warnings(
    p: DataProfile | None,
    q: QualityReport | None,
    joined: JoinReport | None = None,
    leaked: list[str] | None = None,
) -> str:
    """Ciò che il codice non può decidere: lo dice, con la domanda da porsi."""
    actions = p.ingest if p else []
    kind = q.split.kind if q and q.split else "random"
    out = []
    if joined:
        children = ", ".join(c.file for c in joined.children)
        out.append(f"La tabella viene dall'unione dichiarata di {joined.entities} (una riga per "
                   f"entità, chiave {joined.key}) con {children}.")  # fmt: skip
        out += [n[0].upper() + n[1:] + "." for n in joined.notes]
    repeated = p.target.repeated_entity if p and p.target else []
    if repeated and kind != "group":
        same = (
            "con un target che dipende molto dal valore"
            if p.target.task_type == "regression"
            else "sempre con lo stesso target"
        )
        out.append(
            f"Righe ripetute per la stessa entità ({', '.join(repeated)}): lo stesso valore torna "
            f"in più righe {same}. Se sono la stessa entità, la stessa può "
            "finire sia nel train sia nel test: dichiara `group_column`, oppure fai una riga per "
            "entità con `cli.py join`."
        )
    dates = [a.column for a in actions if a.label == "data" and a.column]
    if dates and kind == "random":
        out.append(
            f"Split casuale su dati con una data ({', '.join(dates)}): il risultato può essere "
            "ottimistico. Se conta l'ordine nel tempo, dichiara `time_column` nel file --spec."
        )
    if any(a.label == "quasi duplicati" for a in actions) and kind != "group":
        out.append(
            "Ci sono righe uguali tranne un identificativo: se sono la stessa entità il test è "
            "ottimistico. Dichiara `group_column` nel file --spec."
        )
    if out and p and p.target and p.target.association:
        top = ", ".join(a.column for a in p.target.association[:5])
        out.append(f"Colonne più legate al target: {top}. Era nota ciascuna al momento della "
                   "decisione? Se no, mettila in `exclude`.")  # fmt: skip
    if leaked:  # leakage combinato (AF.3): per primo, è il dubbio più grave
        out.insert(0, warning_text(leaked))
    return f"<h2>Avvertenze</h2><ul>{_items(out)}</ul>" if out else ""


def _data(q: QualityReport) -> str:
    lines = [f"righe: {q.rows_in} in ingresso, {q.rows_out} dopo la preparazione"]
    lines.append(f"duplicati trovati: {q.duplicates_found}, rimossi: {q.duplicates_removed}")
    if q.split:
        lines.append(_split_text(q))
    lines += [f"trasformazione: {t.description}" for t in q.transformations]
    return f"<h2>Dati</h2><ul>{_items(lines)}</ul>"


def _bars(title: str, items: list[tuple[str, float, str, bool]], top: float) -> str:
    """Grafico a barre orizzontali in SVG: (etichetta, valore, testo del valore, evidenziata)."""
    label_w, bar_w, row_h = 220, 420, 20
    height = row_h * len(items) + 8
    rows = []
    for i, (label, value, shown, hot) in enumerate(items):
        y = 4 + i * row_h
        w = 0 if top <= 0 else max(1.0, bar_w * value / top)
        short = label if len(label) <= 32 else label[:31] + "…"
        rows.append(
            f"<text x='{label_w - 6}' y='{y + 14}' text-anchor='end'>{_e(short)}</text>"
            f"<rect class='{'hot' if hot else 'bar'}' x='{label_w}' y='{y + 3}' width='{w:.1f}' "
            f"height='{row_h - 6}'/>"
            f"<text x='{label_w + w + 6:.1f}' y='{y + 14}'>{_e(shown)}</text>"
        )
    return (
        f"<h3>{_e(title)}</h3><svg role='img' width='{label_w + bar_w + 90}' height='{height}' "
        f"viewBox='0 0 {label_w + bar_w + 90} {height}'><title>{_e(title)}</title>"
        f"{''.join(rows)}</svg>"
    )


def _num(x: float | None) -> str:
    return "" if x is None else f"{x:.4g}"


def understanding(p: DataProfile) -> str:
    """Data understanding: grafici e tabelle dal profilo calcolato dal codice."""
    parts = [
        "<h2>Comprensione dei dati</h2>",
        f"<p>{p.rows} righe, {p.columns} colonne, {p.duplicates} duplicati esatti. Numeri "
        "calcolati dal codice sul file di ingresso, prima del lavoro degli agenti.</p>",
    ]
    t = p.target
    if t and t.counts:
        total = sum(t.counts.values())
        items = [(k, v, f"{v} ({v / total:.0%})", False) for k, v in t.counts.items()]
        parts.append(_bars(f"Target {t.name}: righe per classe", items, max(t.counts.values())))
    elif t and t.histogram:
        items = [(f"{_num(a)} – {_num(b)}", k, str(k), False) for a, b, k in t.histogram]
        parts.append(
            _bars(f"Target {t.name}: distribuzione", items, max(k for *_, k in t.histogram))
        )
    missing = sorted((c for c in p.column_profiles if c.missing), key=lambda c: -c.missing)
    if missing:
        items = [
            (c.name, c.missing, f"{c.missing} ({c.missing / p.rows:.0%})", False)
            for c in missing[:CHART_ROWS]
        ]
        parts.append(_bars("Valori mancanti per colonna", items, missing[0].missing))
    else:
        parts.append("<p>Nessun valore mancante.</p>")
    if t and t.association:
        top = t.association[:10]
        items = [
            (a.column, strength(a.method, a.value), f"{a.value:.3f} ({a.method})",
             a.value >= SUSPECT_AT[a.method])
            for a in top
        ]  # fmt: skip
        parts.append(
            _bars("Associazione con il target (in rosso: oltre la soglia del leakage)", items, 1.0)
        )
    rows = "".join(
        f"<tr><td>{_e(c.name)}</td><td>{KIND_LABEL[c.kind]}</td><td>{c.missing}</td>"
        f"<td>{c.distinct}</td><td>{_num(c.min)}</td><td>{_num(c.median)}</td>"
        f"<td>{_num(c.max)}</td></tr>"
        for c in p.column_profiles[:TABLE_ROWS]
    )
    more = len(p.column_profiles) - TABLE_ROWS
    parts.append(
        "<h3>Colonne</h3><table><tr><th>Colonna</th><th>Tipo</th><th>Mancanti</th>"
        f"<th>Distinti</th><th>Min</th><th>Mediana</th><th>Max</th></tr>{rows}</table>"
        + (
            f"<p class='small'>e altre {more} colonne (tutte in profile.json)</p>"
            if more > 0
            else ""
        )
    )
    if p.ingest:
        word = {"handled": "gestita", "excluded": "esclusa", "declared": "da verificare"}
        lines = [f"[{word[a.outcome]}] {a.column or 'file'}: {a.description}" for a in p.ingest]
        parts.append(
            "<h3>Ingresso dei dati</h3><p class='small'>Cosa il codice ha gestito, escluso o "
            f"lasciato da verificare prima dell'analisi.</p><ul>{_items(lines)}</ul>"
        )
    if p.warnings:
        parts.append(f"<h3>Avvisi sui dati</h3><ul>{_items(p.warnings)}</ul>")
    return "".join(parts)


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


PII_ACTION = {
    "tolta": "tolta",
    "pseudonimo": "sostituita da uno pseudonimo",
    "dichiarata": "lasciata, da controllare",
    "tenuta": "tenuta, come hai dichiarato",
}
PII_EVIDENCE = {"valori": "dai valori", "nome e valori": "dal nome e dai valori",
                "nome": "dal solo nome", "utente": "dichiarata da te"}  # fmt: skip


def known_columns(ingest: IngestReport | None) -> str:
    """KDD-20: le colonne che l'utente ha detto note prima dell'esito, e quelle note solo dopo."""
    if ingest is None or not (ingest.spec.known_before or ingest.spec.after_outcome):
        return ""
    lines = []
    if ingest.spec.known_before:
        lines.append("Note prima dell'esito (confermate): " + ", ".join(ingest.spec.known_before))
    if ingest.spec.after_outcome:
        lines.append("Note solo dopo l'esito (tolte prima del modello): "
                     + ", ".join(ingest.spec.after_outcome))  # fmt: skip
    return f"<h2>Colonne e momento della decisione</h2><ul>{_items(lines)}</ul>"


def privacy(ingest: IngestReport | None) -> str:
    """Le colonne personali: tipo, prova e azione, mai un valore."""
    if ingest is None:
        return ""
    return f"<h2>Dati personali</h2><ul>{_items(privacy_lines(ingest))}</ul>"


def privacy_lines(ingest: IngestReport) -> list[str]:
    """Le righe della sezione "Dati personali", in testo: anche per la CLI prima del cloud."""
    quasi = [f.column for f in ingest.pii if f.kind in QUASI]
    lines = []
    for f in ingest.pii:
        if f.kind in QUASI:
            continue
        kind = f.kind.replace("_", " ") if f.kind else "dato personale"
        lines.append(f"{f.column}: {kind}, riconosciuta {PII_EVIDENCE[f.evidence]}; "
                     f"{PII_ACTION[f.action]}")  # fmt: skip
    if not lines:
        lines.append("Nessun dato personale riconosciuto. Il riconoscimento è automatico e ha "
                     "limiti (nomi in colonne dal nome qualunque): se ce ne sono, dichiarali in "
                     "`pii_mask`.")  # fmt: skip
    elif any(f.action == "pseudonimo" for f in ingest.pii):
        lines.append("Lo pseudonimo è pseudonimizzazione, non anonimizzazione: per il GDPR i dati "
                     "restano personali.")  # fmt: skip
    lines += [f"{a.column}: {a.description}" for a in ingest.actions if a.label == "generalizzata"]
    lines += [a.description[0].upper() + a.description[1:] + "." for a in ingest.actions
              if a.label == "quasi-identificatori soppressi"]  # fmt: skip
    if quasi:
        lines.append(f"Quasi-identificatori: {', '.join(quasi)}. Da soli non identificano una "
                     "persona, insieme ad altre colonne sì: restano nella tabella.")  # fmt: skip
    return lines


def method(toolbox: Toolbox | None) -> str:
    """Le scelte di metodo del codice e il loro perché (P.1): non le scrive un agente."""
    if toolbox is None:
        return ""
    return f"<h2>Come ho lavorato</h2><ul>{_items(toolbox.sentences)}</ul>"


def render_report(run: Run) -> Path:
    narrative = load_artifact(run, "narrative.json", Narrative)
    if narrative is None:
        raise ValueError("narrative.json assente o non valido: niente da rendere")
    brief = load_artifact(run, "brief.json", Brief)
    quality = load_artifact(run, "quality_report.json", QualityReport)
    metrics = load_artifact(run, "metrics.json", Metrics)
    review = load_artifact(run, "review.json", Verdict)
    profile = load_profile(run)
    importance = load_importance(run)
    leaked = suspects(importance) if importance else []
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
        method(load_toolbox(run)),
        decision_section(load_decision(run)),
        _warnings(profile, quality, load_join_report(run.root / JOIN_FILE), leaked),
        understanding(profile) if profile else "",
        _data(quality) if quality else "",
        known_columns(load_ingest(run)),
        privacy(load_ingest(run)),
        _verdict(review) if review else _checks_only(),
        f"<h2>Problemi trovati durante il lavoro</h2><ul>{_items(history)}</ul>",
        f"<h2>Limiti</h2><ul>{_items(failed_checks + narrative.note)}</ul>",
    ]
    page = (
        "<!doctype html><html lang='it'><head><meta charset='utf-8'><title>Report</title>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>"
    )
    path = run.artifacts_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
