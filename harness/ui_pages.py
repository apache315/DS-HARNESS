"""HTML della pagina locale (R5.4): CSS in linea, nessuno script, nessuna risorsa esterna.

Ogni testo che viene dal run o dall'utente passa da `_e`. Il segno della pagina è la traccia delle
fasi: è l'unica cosa che si muove, e solo per la fase in corso.
"""

import html
import re
from dataclasses import dataclass
from typing import Any

REFRESH_S = 2
FINAL = ("approved", "not_converged", "rejected", "failed")
STATUS = {  # stato del run -> (parola, tono)
    "starting": ("In avvio", "run"), "running": ("In corso", "run"),
    "approved": ("Approvato", "ok"), "not_converged": ("Non convergente", "stop"),
    "rejected": ("Fermato", "stop"), "failed": ("Interrotto", "stop"),
    "not_started": ("Non partito", "idle"),
    "awaiting_confirmation": ("In attesa di conferma", "idle"),
}  # fmt: skip
STAGE_LABEL = {"ingest": "Ingresso", "plan": "Piano", "prepare": "Preparazione",
               "model": "Modello", "evaluate": "Revisione", "report": "Report"}  # fmt: skip
DEFAULT_STAGES = ["plan", "prepare", "model", "report"]
LOCAL = ("unsloth", "ollama", "lmstudio")
FIELDS = [  # le dichiarazioni del file --spec: chiave, etichetta, suggerimento
    ("exclude", "Colonne da escludere", "separate da virgole; per esempio quelle note solo dopo "
     "l'evento"),
    ("time_column", "Colonna del tempo", "il train usa il passato, il test il futuro"),
    ("group_column", "Colonna dell'entità", "le righe di una stessa entità restano tutte nel "
     "train o tutte nel test"),
    ("pii_mask", "Altri dati personali da togliere", "separati da virgole; quelli riconosciuti "
     "(codice fiscale, email, telefono…) li toglie già il codice"),
    ("pii_keep", "Non sono dati personali", "separate da virgole; solo con un modello su questo "
     "computer"),
    ("encoding", "Codifica", "per esempio cp1252 (Excel su Windows) o latin-1"),
    ("delimiter", "Separatore", "un carattere, oppure tab"),
    ("decimal", "Separatore decimale", ". oppure ,"),
    ("na_values", "Valori mancanti", "separati da virgole, per esempio -999, n/d"),
    ("date_format", "Formato delle date", "per esempio %d/%m/%Y"),
]  # fmt: skip

CSS = """
:root{color-scheme:light dark;--paper:#F4F0E6;--surface:#FFFDF8;--ink:#14272B;--muted:#5E6762;
--line:#DDD5C4;--accent:#0E6B70;--on-accent:#FFFFFF;--run:#A86A0C;--ok:#2B7A4B;--stop:#B3261E;
--serif:ui-serif,"New York",Charter,Georgia,serif;
--sans:-apple-system,BlinkMacSystemFont,ui-sans-serif,"Helvetica Neue",Arial,sans-serif}
@media (prefers-color-scheme:dark){:root{--paper:#0E1A1C;--surface:#152529;--ink:#E4EDEB;
--muted:#93A5A4;--line:#2B3F43;--accent:#5BB8B2;--on-accent:#0E1A1C;--run:#E0A440;--ok:#6CC08B;
--stop:#F08A80}}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans);
-webkit-font-smoothing:antialiased}
main{max-width:46rem;margin:0 auto;padding:24px 20px 72px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:16px;margin-bottom:44px;
font-size:14px;color:var(--muted)}
.brand{font-weight:650;color:var(--ink);letter-spacing:-.01em;display:inline-flex;gap:10px;
align-items:center}.team{display:block;margin:0;image-rendering:pixelated}
h1{font:600 clamp(28px,4.6vw,40px)/1.15 var(--serif);letter-spacing:-.015em;margin:0 0 12px;
text-wrap:balance}
h2{font:600 22px/1.25 var(--serif);margin:44px 0 12px}
p{margin:0 0 14px}
.lead{color:var(--muted);max-width:36rem;margin-bottom:32px}
a{color:var(--accent);text-underline-offset:3px}
.field{display:block;margin:0 0 22px}
.field>span{display:block;font-weight:600;margin-bottom:6px}
.hint{display:block;font-size:13px;line-height:1.45;color:var(--muted);font-weight:400;margin-top:2px}
.key{font:12px ui-monospace,Menlo,monospace;color:var(--muted);font-weight:400;margin-left:6px}
input[type=text],input[type=password],select,textarea{width:100%;font:inherit;color:inherit;
background:var(--surface);
border:1px solid var(--line);border-radius:8px;padding:10px 12px}
textarea{min-height:5.5em;resize:vertical}
:focus-visible{outline:3px solid color-mix(in srgb,var(--accent) 45%,transparent);
outline-offset:2px}
.drop{display:block;border:1.5px dashed var(--accent);border-radius:14px;padding:22px;
background:color-mix(in srgb,var(--accent) 7%,var(--surface));margin-bottom:12px}
.drop>span{display:block;font-weight:600;margin-bottom:10px}
.drop input{width:100%;font:inherit;color:var(--muted)}
.drop input::file-selector-button,.slot input::file-selector-button{font:inherit;font-weight:600;
border:0;border-radius:8px;padding:9px 16px;margin-right:14px;background:var(--accent);
color:var(--on-accent);cursor:pointer}
details{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0;
margin:6px 0 28px}
summary{cursor:pointer;font-weight:600}
.more{border:0;padding:0;margin:0 0 18px;font-size:14px;color:var(--muted)}
.more summary{font-weight:500;color:var(--accent)}.more p{margin:10px 0 0}
.slot{border:1px solid var(--line);border-radius:12px;padding:12px 18px 4px;margin:0 0 18px}
.slot legend{font-weight:600;padding:0 6px}.slot .hint{margin:0 0 10px}
.slot input[type=file]{width:100%;font:inherit;color:var(--muted);margin-bottom:12px}
summary .hint{display:inline;margin-left:8px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 22px;margin-top:20px}
.check{display:flex;gap:10px;align-items:flex-start;margin:0 0 22px;font-weight:600}
.check input{margin-top:5px}
button,.btn{display:inline-block;font:600 16px var(--sans);text-decoration:none;
background:var(--accent);color:var(--on-accent);border:0;border-radius:10px;padding:13px 22px;
cursor:pointer}
button.secondary{background:var(--surface);color:var(--ink);border:1px solid var(--line);
margin:0 12px 12px 0}
.err{border-left:4px solid var(--stop);background:color-mix(in srgb,var(--stop) 9%,var(--surface));
padding:12px 16px;border-radius:6px}
.err ul{margin:8px 0 0;padding-left:20px}.err p:last-child{margin:0}
.result{font-size:18px;font-variant-numeric:tabular-nums;max-width:38rem}
.state{display:flex;align-items:center;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:14px}
.pill{font-weight:650;font-size:14px;padding:3px 12px;border-radius:999px}
.pill.ok{color:var(--ok);background:color-mix(in srgb,var(--ok) 13%,transparent)}
.pill.run{color:var(--run);background:color-mix(in srgb,var(--run) 14%,transparent)}
.pill.stop{color:var(--stop);background:color-mix(in srgb,var(--stop) 12%,transparent)}
.pill.idle{color:var(--muted);background:color-mix(in srgb,var(--muted) 14%,transparent)}
.track{list-style:none;display:flex;padding:0;margin:30px 0 10px}
.track li{flex:1;position:relative;padding:30px 8px 0 0;font-size:14px;min-width:0}
.track li::before{content:"";position:absolute;top:8px;left:18px;right:0;height:2px;
background:var(--line)}
.track li:last-child::before{display:none}
.track li::after{content:"";position:absolute;top:0;left:0;width:18px;height:18px;
border-radius:50%;background:var(--paper);border:2px solid var(--line)}
.track b{display:block;font-weight:600;overflow-wrap:anywhere}
.track small{color:var(--muted);font-variant-numeric:tabular-nums}
.track .done::after{background:var(--ok);border-color:var(--ok)}
.track .done::before{background:var(--ok)}
.track .stopped::after{background:var(--stop);border-color:var(--stop)}
.track .running::after{border-color:var(--run);animation:pulse 1.6s ease-out infinite}
.track .running b{color:var(--run)}
@keyframes pulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--run) 60%,transparent)}
100%{box-shadow:0 0 0 11px transparent}}
@media (prefers-reduced-motion:reduce){.track .running::after{animation:none}}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:14px;
padding:2px 22px 18px;margin-top:36px}
.panel h2{margin-top:22px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px;
font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left}
svg{display:block;margin:8px 0;max-width:100%;height:auto}
svg text{font:12px var(--sans);fill:var(--ink)}
.bar{fill:var(--accent)}.hot{fill:var(--stop)}
.model{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline;font-size:14px;
color:var(--muted);border:1px solid var(--line);border-radius:10px;padding:10px 14px;
background:var(--surface);margin:0 0 28px}
.model b{color:var(--ink);font-weight:600;overflow-wrap:anywhere}
.scroll{overflow-x:auto}.scroll td,.scroll th{white-space:nowrap}.warn-text{color:var(--run)}
.warn{border-left:4px solid var(--run);background:color-mix(in srgb,var(--run) 10%,var(--surface));
padding:12px 16px;border-radius:6px}
.checks{list-style:none;padding:0;margin:16px 0}
.checks li{padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:12px;
align-items:baseline}
.checks b{min-width:6.5rem}
.small{font-size:13px;color:var(--muted)}.foot{margin-top:44px}
code{font:14px ui-monospace,Menlo,monospace}
pre{white-space:pre-wrap;background:var(--surface);border:1px solid var(--line);border-radius:8px;
padding:12px;font:13px/1.5 ui-monospace,Menlo,monospace}
@media (max-width:600px){.grid{grid-template-columns:1fr}.top{margin-bottom:28px}
.track{flex-direction:column;margin-top:22px}.track li{padding:0 0 16px 32px}
.track li::before{top:20px;left:8px;right:auto;width:2px;bottom:0;height:auto}}
"""


def more_tables(token: str) -> str:
    """R5.5: la spiegazione dell'unione, dove si sceglie il file, con il link alla pagina."""
    return (
        "<details class='more'><summary>Hai più tabelle, per esempio clienti e ordini?</summary>"
        "<p>L'analisi vuole una riga per ciò che prevedi: se prevedi l'abbandono dei clienti, una "
        "riga per cliente. Se hai <code>clienti.csv</code> (una riga per cliente, con il target) e "
        "<code>ordini.csv</code> (tante righe per cliente), uniscili prima, dicendo tu come si "
        "collegano: per esempio che <code>ordini.id_cliente</code> punta a "
        "<code>clienti.id_cliente</code>. Il programma controlla l'unione, riassume gli ordini di "
        "ogni cliente (quanti, somma, media, minimo, massimo) e prepara una sola tabella; se "
        "l'unione non torna si ferma e dice perché. Con le date contano solo gli ordini precedenti "
        f"al momento della previsione.</p><p><a href='/join?t={_e(token)}'>Unisci più tabelle"
        "</a></p></details>"
    )


SLOT_LABEL = {"entities": "Tabella delle entità", "child1": "Tabella collegata 1",
              "child2": "Tabella collegata 2", "child3": "Tabella collegata 3"}  # fmt: skip
SLOT_EXAMPLE = {"entities": "clienti.csv", "child1": "ordini.csv", "child2": "resi.csv",
                "child3": "contatti.csv"}  # fmt: skip
SLOT_HINT = {
    "entities": "una riga per ciò che prevedi (per esempio un cliente per riga), con il target",
    "child1": "tante righe per entità, per esempio gli ordini di ogni cliente",
    "child2": "facoltativa", "child3": "facoltativa",
}  # fmt: skip


def join_files(token: str, error: str | None = None) -> str:
    """Unione, passo 1: le tabelle, caricate o dal percorso."""
    slots = "".join(
        f"<fieldset class='slot'><legend>{SLOT_LABEL[s]}</legend>"
        f"<p class='hint'>{SLOT_HINT[s]}</p>"
        f"<input type='file' name='{s}_file' accept='.csv,text/csv'>"
        f"<label class='field'><span class='hint'>oppure il percorso del file</span>"
        f"<input type='text' name='{s}_path' placeholder='/Users/…/{SLOT_EXAMPLE[s]}'>"
        "</label></fieldset>"
        for s in SLOT_LABEL
    )
    body = (
        "<h1>Unisci più tabelle</h1><p class='lead'>L'analisi vuole una riga per ciò che prevedi. "
        "Indica la tabella con una riga per entità e quelle collegate: al passo dopo scegli dai "
        "menu le colonne che le collegano. Più livelli (pagamenti, ordini, clienti) si fanno "
        "in due unioni.</p>"
        + (f"<p class='err' role='alert'>{_e(error)}</p>" if error else "")
        + f"<form method='post' action='/join?t={_e(token)}' enctype='multipart/form-data'>"
        + slots
        + "<button type='submit'>Avanti: scegli le colonne</button></form>"
    )
    return page("Unisci più tabelle", body, token)


def _select(name: str, cols: list[str], chosen: str, optional: bool) -> str:
    empty = "<option value=''>nessuna</option>" if optional else ""
    options = "".join(f"<option value='{_e(c)}'{' selected' if c == chosen else ''}>{_e(c)}"
                      "</option>" for c in cols)  # fmt: skip
    return f"<select name='{name}'{'' if optional else ' required'}>{empty}{options}</select>"


@dataclass
class JoinPreview:
    """L'anteprima del passo 2: conti dell'unione e prime righe, nessun file scritto (U.2)."""

    report: Any  # JoinReport
    columns: list[str]
    rows: list[list[Any]]
    more_columns: int


PREVIEW_COLUMNS = 10


def _reason(reasons: dict, field: str) -> str:
    text, check = reasons.get(field, ("", False))
    if not text:
        return ""
    return f"<span class='hint{' warn-text' if check else ''}'>{_e(text)}</span>"


def _it(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def _preview(p: JoinPreview, entity: str) -> str:
    n = _it
    items = [f"<li><b>{_e(entity)}</b><span>{n(p.report.rows)} righe, una per entità</span></li>"]
    for c in p.report.children:
        late = (f", {n(c.after_time)} successive al momento della previsione, escluse"
                if c.time_filtered else "")  # fmt: skip
        how = "unione 1 a 1" if c.one_to_one else "aggregati"
        items.append(f"<li><b>{_e(c.file.split('/')[-1])}</b><span>{n(c.rows)} righe, "
                     f"{n(c.orphans)} senza entità{late}; {how}, {len(c.columns)} colonne "
                     f"nuove: {_e(', '.join(c.columns))}</span></li>")  # fmt: skip
    notes = "".join(f"<p class='warn'>{_e(x.split('/')[-1])}</p>" for x in p.report.notes)
    head = "".join(f"<th>{_e(c)}</th>" for c in p.columns)
    body = "".join("<tr>" + "".join(f"<td>{_e('' if v is None else v)}</td>" for v in row)
                   + "</tr>" for row in p.rows)  # fmt: skip
    word = "un'altra colonna" if p.more_columns == 1 else f"altre {p.more_columns} colonne"
    more = f"<p class='small'>… e {word}</p>" if p.more_columns else ""
    return (f"<h2>Anteprima</h2><p class='small'>Nessun file scritto finché non confermi.</p>"
            f"<ul class='checks'>{''.join(items)}</ul>{notes}"
            f"<div class='scroll'><table><tr>{head}</tr>{body}</table></div>{more}")  # fmt: skip


def join_columns(token: str, job: str, tables: list, chosen: dict, report: Any,
                 error: str | None = None, reasons: dict | None = None,
                 preview: JoinPreview | None = None) -> str:  # fmt: skip
    """Unione, passo 2: chiavi e date proposte dal codice, anteprima, poi la tabella unita."""
    reasons = reasons or {}
    entity = tables[0][1]
    blocks = []
    for slot, name, cols in tables:
        first = slot == "entities"
        key_label = (
            "La sua chiave (unica per riga)" if first else f"La colonna che punta a {entity}"
        )
        time_label = ("Il momento della previsione" if first
                      else "Quando è avvenuta la riga")  # fmt: skip
        blocks.append(
            f"<fieldset class='slot'><legend>{_e(SLOT_LABEL[slot])}: {_e(name)}</legend>"
            f"<label class='field'><span>{key_label}{_reason(reasons, f'{slot}_key')}</span>"
            + _select(f"{slot}_key", cols, chosen.get(f"{slot}_key", ""), False)
            + f"</label><label class='field'><span>{time_label}"
            f"{_reason(reasons, f'{slot}_time')}</span>"
            + _select(f"{slot}_time", cols, chosen.get(f"{slot}_time", ""), True)
            + "</label></fieldset>"
        )
    result = ""
    # Con il momento della previsione dichiarato, la pagina propone lo split nel tempo.
    proposed = {"time_column": chosen["entities_time"]} if chosen.get("entities_time") else None
    if report is not None:
        rows = "".join(
            f"<li><b>{_e(c.file.split('/')[-1])}</b><span>{_it(c.rows)} righe, {_it(c.used)} "
            "usate" + (" (solo le precedenti al momento della previsione)" if c.time_filtered
                       else "") + f", {_it(c.orphans)} senza entità, {len(c.columns)} colonne "
            "aggiunte</span></li>"
            for c in report.children
        )  # fmt: skip
        notes = "".join(f"<p class='warn'>{_e(n.split('/')[-1])}</p>" for n in report.notes)
        result = (
            "<h2>Tabella unita</h2><p class='state'><span class='pill ok'>Pronta</span>"
            f"{_it(report.rows)} righe, una per entità di {_e(entity)}</p>"
            f"<ul class='checks'>{rows}</ul>{notes}"
            "<h2>Analizza la tabella unita</h2>"
            + form(token, joined=job, joined_rows=report.rows, spec=proposed)
        )
    use = ("<button type='submit' name='action' value='use'>Usa questa tabella</button>"
           if preview is not None else "")  # fmt: skip
    columns_form = (
        f"<form method='post' action='/join/{_e(job)}?t={_e(token)}' "
        "enctype='multipart/form-data'>"
        + "".join(blocks)
        + "<button type='submit' name='action' value='preview' class='secondary'>Aggiorna "
        "l'anteprima</button>"
        + (_preview(preview, entity) if preview is not None else "")
        + use
        + "</form>"
    )
    alert = f"<p class='err' role='alert'>{_e(error)}</p>" if error else ""
    if report is not None:  # il risultato in alto; le colonne restano a portata, chiuse
        body = ("<h1>Tabella unita</h1>" + alert + result.removeprefix("<h2>Tabella unita</h2>")
                + "<details><summary>Cambia le colonne e unisci di nuovo</summary>"
                + columns_form + "</details>")  # fmt: skip
        return page("Tabella unita", body, token)
    body = (
        "<h1>Collega le tabelle</h1><p class='lead'>Il programma propone come si collegano, con "
        "il motivo di ogni scelta. Controlla, guarda l'anteprima e conferma: le verifiche "
        "(chiave unica, stesso tipo, quasi tutte le righe con la loro entità) girano comunque."
        "</p>" + alert + columns_form
    )
    return page("Collega le tabelle", body, token)


TEAM = ("#7f77dd", "#1d9e75", "#d85a30", "#888780", "#d4537e")  # i colori degli omini dell'ufficio


def team() -> str:
    """I cinque agenti in pixel art accanto al nome: lo stesso disegno dell'ufficio."""
    people = "".join(
        f"<g transform='translate({i * 10} 0)'>"
        "<rect x='2' y='0' width='4' height='2' fill='#3b2a1a'/>"
        "<rect x='2' y='2' width='4' height='3' fill='#f1c27d'/>"
        f"<rect x='1' y='5' width='6' height='5' fill='{color}'/>"
        "<rect x='2' y='10' width='1' height='3' fill='#3a3a48'/>"
        "<rect x='5' y='10' width='1' height='3' fill='#3a3a48'/></g>"
        for i, color in enumerate(TEAM)
    )
    return (f"<svg class='team' viewBox='0 0 50 13' width='75' height='20' aria-hidden='true' "
            f"shape-rendering='crispEdges'>{people}</svg>")  # fmt: skip


def _e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _code(escaped: str) -> str:
    """I `nomi` tra apici inversi del testo (già con escape) diventano codice."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def page(title: str, body: str, token: str | None = None, refresh: bool = False) -> str:
    meta = f"<meta http-equiv='refresh' content='{REFRESH_S}'>" if refresh else ""
    new = f"<a href='/?t={_e(token)}'>Nuova analisi</a>" if token else ""
    return (
        "<!doctype html><html lang='it'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>{meta}"
        f"<title>{_e(title)}</title><style>{CSS}</style></head><body><main>"
        f"<div class='top'><span class='brand'>{team()}DS-HARNESS</span>{new}</div>{body}"
        "</main></body></html>"
    )


def form(token: str, goal: str = "", spec: dict | None = None, origin: str | None = None,
         error: str | None = None, joined: str | None = None,
         joined_rows: int = 0) -> str:  # fmt: skip
    """Il modulo di avvio; con `origin` rilancia lo stesso file, con `joined` la tabella unita."""
    spec = spec or {}

    def field(key: str, label: str, hint: str) -> str:
        value = spec.get(key, "")
        value = ", ".join(value) if isinstance(value, list) else value
        value = "tab" if value == "\t" else value
        return (f"<label class='field'><span>{label}<span class='key'>{key}</span>"
                f"<span class='hint'>{hint}</span></span>"
                f"<input type='text' name='{key}' value='{_e(value)}'></label>")  # fmt: skip

    if joined:
        note = f"Si analizza la tabella unita ({joined_rows} righe)."
        source = (f"<input type='hidden' name='joined' value='{_e(joined)}'>"
                  f"<p class='small'>{note}</p>")  # fmt: skip
    elif origin:
        source = (f"<input type='hidden' name='origin' value='{_e(origin)}'>"
                  "<p class='small'>Si rilancia lo stesso file.</p>")  # fmt: skip
    else:
        source = (
            "<label class='drop'><span>Il file CSV</span>"
            "<input type='file' name='csv_file' accept='.csv,text/csv'>"
            "<span class='hint'>Scegli il file o trascinalo qui, fino a 200 MB.</span></label>"
            + more_tables(token)
            + "<label class='field'><span>Oppure il percorso del file su questo computer</span>"
            "<input type='text' name='csv_path' placeholder='/Users/…/dati.csv'></label>"
        )  # fmt: skip
    checked = " checked" if spec.get("time_order") else ""
    fields = [field(*f) for f in FIELDS]
    order = ("<label class='check'><input type='checkbox' name='time_order'" + checked + ">"
             "<span>Le righe sono già in ordine di tempo<span class='key'>time_order</span>"
             "<span class='hint'>il test sono le righe più recenti</span></span>"
             "</label>")  # fmt: skip
    opened = " open" if origin or spec else ""
    return (
        (f"<p class='err' role='alert'>{_e(error)}</p>" if error else "")
        + f"<form method='post' action='/start?t={_e(token)}' enctype='multipart/form-data'>"
        + source
        + "<label class='field'><span>Cosa vuoi prevedere?<span class='hint'>Nomina la colonna "
        "e, se le classi sono due, quella che ti interessa. Facoltativi: il risultato minimo per "
        "considerarlo utile (per esempio ROC-AUC 0,75) e come scegliere a chi dare l'allarme "
        "(massimo F1, oppure i costi di un falso allarme e di un caso mancato)."
        "</span></span><textarea name='goal' rows='3' required placeholder='Prevedi se il cliente "
        "abbandona (colonna churn = yes). Risultato minimo ROC-AUC 0,75.'>"
        + _e(goal)
        + f"</textarea></label><details{opened}><summary>Dichiarazioni sui dati"
        "<span class='hint'>facoltative: ciò che il codice non può sapere da solo</span></summary>"
        "<div class='grid'>"
        + "".join(fields[:3])
        + order
        + "".join(fields[3:])
        + "</div></details><button type='submit'>Avvia l'analisi</button></form>"
    )


def _where(info: dict) -> str:
    """Dove vanno i dati: un server remoto si dice prima di partire, non dopo."""
    d = info["destination"]
    if not d.ok:
        return f"<p class='err' role='alert'>{_e(d.detail)}</p>"
    if d.detail.startswith("server remoto"):
        text = d.detail[0].upper() + d.detail[1:]
        return f"<p class='warn'>{_e(text)}. Usalo solo con dati che possono uscire.</p>"
    return ""


def model_strip(token: str, info: dict) -> str:
    change = f"<a href='/model?t={_e(token)}'>Cambia</a>" if info.get("editable") else ""
    where = info["base_url"] if info["provider"] == "other" else info["provider_label"]
    return (
        f"<p class='model'><span>Modello <b>{_e(info['model'])}</b></span>"
        f"<span>con <b>{_e(where)}</b></span>{change}</p>" + _where(info)
    )


def _providers(info: dict) -> str:
    groups = [("Sul tuo computer", [p for p in info["providers"] if p[0] in LOCAL]),
              ("Servizi remoti, con una chiave",
               [p for p in info["providers"] if p[0] not in LOCAL and p[0] != "other"]),
              ("Altro", [p for p in info["providers"] if p[0] == "other"])]  # fmt: skip
    return "".join(
        f"<optgroup label='{_e(name)}'>"
        + "".join(
            f"<option value='{_e(p)}'{' selected' if p == info['provider'] else ''}>"
            f"{_e(label)}</option>"
            for p, label in items
        )  # fmt: skip
        + "</optgroup>"
        for name, items in groups
    )


def model(token: str, info: dict, error: str | None = None, checks: list | None = None) -> str:
    """Fornitore, modello e chiave. La chiave non torna mai nella pagina."""
    if info["has_key"]:
        key_hint = ("una chiave è salvata: lascia vuoto per tenerla (se cambi fornitore viene "
                    "tolta, perché non arrivi a un altro servizio)")  # fmt: skip
        forget = ("<label class='check'><input type='checkbox' name='forget_key'>"
                  "<span>Togli la chiave salvata</span></label>")  # fmt: skip
    else:
        key_hint, forget = "serve per i servizi remoti; la dà il fornitore nella sua console", ""
    result = ""
    if checks is not None:
        rows = "".join(
            f"<li><b>{_e(c.name)}</b><span class='pill {'ok' if c.ok else 'stop'}'>"
            f"{'ok' if c.ok else 'no'}</span><span>{_e(c.detail)}</span></li>"
            for c in checks
        )
        if all(c.ok for c in checks):
            verdict = ("<p class='state'><span class='pill ok'>Pronto</span>Salvato: i prossimi "
                       "run useranno questo modello.</p>")  # fmt: skip
        else:
            verdict = ("<p class='err' role='alert'>Salvato, ma qualcosa non va: correggi e "
                       "verifica di nuovo prima di avviare un'analisi.</p>")  # fmt: skip
        result = f"<h2>Verifica</h2>{verdict}<ul class='checks'>{rows}</ul>"
    custom_url = info["base_url"] if info["provider"] == "other" else ""
    body = (
        "<h1>Modello</h1><p class='lead'>Scegli chi fa girare il modello: un programma sul tuo "
        "computer, come Unsloth Studio con Gemma, oppure un servizio remoto con una chiave. "
        "L'indirizzo del servizio lo mette il programma.</p>"
        + model_strip("", {**info, "editable": False})
        + (f"<p class='err' role='alert'>{_e(error)}</p>" if error else "")
        + result
        + f"<form method='post' action='/model?t={_e(token)}' enctype='multipart/form-data'>"
        "<label class='field'><span>Fornitore</span><select name='provider'>"
        + _providers(info)
        + "</select></label>"
        "<label class='field'><span>Nome del modello<span class='key'>KDD_MODEL</span>"
        "<span class='hint'>come lo chiama il fornitore nella sua documentazione; con "
        f"Unsloth Studio vuoto = {_e(info['default_model'])}. Se sbagli, la verifica elenca "
        "quelli disponibili.</span></span>"
        f"<input type='text' name='model' value='{_e(info['custom_model'])}'></label>"
        "<label class='field'><span>Chiave API<span class='key'>KDD_API_KEY</span>"
        f"<span class='hint'>{_e(key_hint)}</span></span><input type='password' name='api_key' "
        "autocomplete='off' spellcheck='false'></label>"
        + forget
        + "<details><summary>Altro server e opzioni avanzate</summary><div class='grid'>"
        "<label class='field'><span>Indirizzo del server<span class='key'>KDD_BASE_URL</span>"
        "<span class='hint'>solo con «Altro server»: di solito finisce con /v1</span></span>"
        f"<input type='text' name='base_url' value='{_e(custom_url)}' "
        "placeholder='https://…/v1'></label>"
        "<label class='field'><span>Opzioni extra della richiesta<span class='key'>"
        "KDD_EXTRA_BODY</span><span class='hint'>JSON; vuoto = quelle adatte al fornitore"
        "</span></span>"
        f"<input type='text' name='extra_body' value='{_e(info['extra_body'])}'></label>"
        "</div></details>"
        "<button type='submit'>Salva e verifica</button></form>"
        "<p class='small foot'>Le impostazioni vanno nel file .env del progetto (righe KDD_*), "
        "leggibile solo da te, e valgono anche per <code>cli.py run</code>. Con un servizio "
        "remoto righe del CSV e uscite degli script lasciano il computer.</p>"
    )
    return page("Modello", body, token)


def home(token: str, busy: str | None, info: dict, error: str | None = None) -> str:
    note = (
        f"<p class='state'><span class='pill run'>In corso</span><a href='/run/{_e(busy)}"
        f"?t={_e(token)}'>Segui l'analisi in corso</a></p>" if busy else ""
    )  # fmt: skip
    body = (
        "<h1>Nuova analisi</h1><p class='lead'>Carica un CSV e scrivi cosa vuoi prevedere. "
        "Gli agenti preparano i dati, scelgono il modello e scrivono il report; il codice "
        "verifica ogni passo e si ferma se i dati sono ambigui.</p>"
        + model_strip(token, info)
        + note
        + form(token, error=error)
    )
    return page("Nuova analisi", body)


def track(state: dict, running: bool) -> str:
    """Le fasi del run come una traccia: fatte, in corso, ferme o ancora da fare."""
    stages = state.get("stages", {})
    status = state.get("status")
    steps = []
    if state.get("stopped_at") == "ingest":
        steps.append(("ingest", "stopped", ""))
    elif stages or status in FINAL or status == "running":
        steps.append(("ingest", "done", ""))
    else:
        steps.append(("ingest", "running" if running else "pending", ""))
    live = running and status == "running"
    for name in state.get("stage_names") or DEFAULT_STAGES:
        rec = stages.get(name)
        if rec:
            seconds = f"{rec.get('duration_s', 0):.0f} s"
            steps.append((name, "done" if rec.get("status") == "done" else "stopped", seconds))
        elif live and all(s[1] == "done" for s in steps):
            steps.append((name, "running", "in corso"))
        else:
            steps.append((name, "pending", ""))
    items = "".join(
        f"<li class='{kind}'><b>{STAGE_LABEL.get(name, _e(name))}</b><small>{note}</small></li>"
        for name, kind, note in steps
    )
    return f"<ol class='track' aria-label='Fasi'>{items}</ol>"


def progress(*, run_id: str, token: str, goal: str, state: dict, running: bool,
             has_report: bool, request: dict, log_tail: str, profile_html: str,
             run_dir: str, result: str = "") -> str:  # fmt: skip
    """La pagina di un run: stato, traccia delle fasi, rifiuto con il modulo, report, profilo."""
    raw = state.get("status") or ("starting" if running else "not_started")
    word, tone = STATUS.get(raw, (raw, "idle"))
    refresh = running and raw not in FINAL
    turn = f"giro {state['iteration'] + 1}" if state.get("iteration") else ""
    note = "si aggiorna da sola" if refresh else ""
    parts = [
        f"<h1>{_e(goal or 'Analisi')}</h1>",
        f"<p class='state'><span class='pill {tone}'>{_e(word)}</span>"
        f"<span>{', '.join(x for x in (turn, note) if x)}</span></p>",
        track(state, running),
    ]
    if result:
        parts.append(f"<p class='result'>{_e(result)}</p>")
    if has_report:
        parts.append(f"<p><a class='btn' href='/run/{_e(run_id)}/report?t={_e(token)}'>"
                     "Apri il report</a></p>")  # fmt: skip
    if raw not in ("not_started", "rejected"):
        parts.append(f"<p><a href='/run/{_e(run_id)}/office?t={_e(token)}'>Guarda l’ufficio: "
                     "gli agenti al lavoro</a></p>")  # fmt: skip
    if stop := state.get("rejected"):
        remedy = str(stop.get("remedy", "")).replace(" nel file --spec", " qui sotto")
        details = "".join(f"<li>{_e(d)}</li>" for d in stop.get("details", []))
        parts += [
            "<h2>L’analisi si è fermata</h2>",
            f"<div class='err' role='alert'><p>{_e(stop.get('reason', ''))}</p>"
            + (f"<ul>{details}</ul>" if details else "")
            + "</div>",
            f"<p>Cosa fare: {_code(_e(remedy))}</p>",
        ]
        if request:
            again = form(token, request.get("goal", ""), request.get("spec"), run_id)
            parts += ["<h2>Rilancia con le dichiarazioni</h2>", again]
    elif raw == "awaiting_confirmation":
        parts += [
            "<h2>Prima di inviare i dati al modello remoto</h2>",
            "<p>Il modello configurato non è su questo computer. Controlla qui sotto cosa è stato "
            "tolto o generalizzato e cosa resta: niente è ancora uscito. Se manca qualcosa, "
            "rilancia dichiarando le colonne in “Altri dati personali da togliere”.</p>",
            f"<form method='post' action='/run/{_e(run_id)}/confirm?t={_e(token)}'>"
            "<button type='submit'>Conferma e continua</button></form>",
        ]
    elif raw == "failed":
        resume = f"uv run python cli.py resume --run {run_dir}"
        parts.append("<p>Interrotta prima della fine. Per riprendere dall’ultima fase valida: "
                     f"<code>{_e(resume)}</code></p>")  # fmt: skip
    elif raw == "not_started":
        parts.append(f"<h2>Uscita del comando</h2><pre>{_e(log_tail)}</pre>")
    if profile_html:
        parts.append(f"<section class='panel'>{profile_html}</section>")
    parts.append(f"<p class='small foot'>Analisi {_e(run_id)}</p>")
    return page(goal or f"Analisi {run_id}", "".join(parts), token, refresh=refresh)


OFFICE_CSS = """
.office main{max-width:68rem}
[hidden]{display:none!important}
.office header{display:flex;justify-content:space-between;align-items:baseline;gap:16px;
flex-wrap:wrap;margin:0 0 10px}
.office h1{font-size:clamp(22px,3vw,30px);margin:0}
#meta{color:var(--muted);font-variant-numeric:tabular-nums;font-size:14px}
#office{width:100%;height:auto;display:block;image-rendering:pixelated;border-radius:12px;
border:1px solid var(--line);cursor:pointer;background:#e9e2d2}
#status{font-size:16px;margin:12px 0 4px;min-height:1.6em;font-variant-numeric:tabular-nums}
#detail{background:var(--surface);border:1px solid var(--line);border-radius:14px;
padding:4px 18px 14px;margin-top:14px}
#detail h2{margin:12px 0 2px;font-size:18px}
.tools{list-style:none;padding:0;margin:10px 0 0;font:13px/1.6 ui-monospace,Menlo,monospace}
.tools .ok{color:var(--ok)}.tools .ko{color:var(--stop)}.tools small{color:var(--muted)}
.files{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.files button{font:13px ui-monospace,Menlo,monospace;padding:6px 10px;margin:0}
.preview{max-height:22rem;overflow:auto}
"""


def office(run_id: str, token: str) -> str:
    """L'ufficio: il canvas e i pannelli; lo anima `static/office.js`, unico script ammesso."""
    body = (
        "<header><h1 id='title'>DS-HARNESS</h1><span id='meta'></span></header>"
        "<canvas id='office' aria-label='L’ufficio: gli agenti al lavoro sul run' role='img'>"
        "</canvas><p id='status' aria-live='polite'>in attesa del run…</p>"
        f"<p><a class='btn' id='report' hidden href='/run/{_e(run_id)}/report?t={_e(token)}'>"
        "Apri il report</a></p><section id='detail'></section>"
        f"<p class='small foot'>Analisi {_e(run_id)} · <a href='/run/{_e(run_id)}?t={_e(token)}'>"
        "pagina di avanzamento</a></p>"
    )
    return (
        "<!doctype html><html lang='it' class='office'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Ufficio · {_e(run_id)}</title><style>{CSS}{OFFICE_CSS}</style></head><body>"
        f"<main data-run='{_e(run_id)}' data-token='{_e(token)}'>"
        f"<div class='top'><span class='brand'>{team()}DS-HARNESS · ufficio</span>"
        f"<a href='/?t={_e(token)}'>Nuova analisi</a></div>{body}</main>"
        f"<script src='/office.js?t={_e(token)}'></script></body></html>"
    )


def error(message: str) -> str:
    return page("Errore", f"<p class='err' role='alert'>{_e(message)}</p>")
