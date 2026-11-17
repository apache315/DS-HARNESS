"""HTML della pagina locale (R5.4): CSS in linea, nessuno script, nessuna risorsa esterna.

Ogni testo che viene dal run o dall'utente passa da `_e`. Il segno della pagina è la traccia delle
fasi: è l'unica cosa che si muove, e solo per la fase in corso.
"""

import html
import re
from typing import Any

REFRESH_S = 2
FINAL = ("approved", "not_converged", "rejected", "failed")
STATUS = {  # stato del run -> (parola, tono)
    "starting": ("In avvio", "run"), "running": ("In corso", "run"),
    "approved": ("Approvato", "ok"), "not_converged": ("Non convergente", "stop"),
    "rejected": ("Fermato", "stop"), "failed": ("Interrotto", "stop"),
    "not_started": ("Non partito", "idle"),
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
    ("encoding", "Codifica", "per esempio cp1252 (Excel su Windows) o latin-1"),
    ("delimiter", "Separatore", "un carattere, oppure tab"),
    ("decimal", "Separatore decimale", ". oppure ,"),
    ("na_values", "Valori mancanti", "separati da virgole, per esempio -999, n/d"),
    ("date_format", "Formato delle date", "per esempio %d/%m/%Y"),
]  # fmt: skip

CSS = """
:root{color-scheme:light dark;--paper:#F2F5F4;--surface:#FFFFFF;--ink:#14272B;--muted:#5A6B6E;
--line:#D3DCDA;--accent:#0E6B70;--on-accent:#FFFFFF;--run:#A86A0C;--ok:#2B7A4B;--stop:#B3261E;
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
.brand{font-weight:650;color:var(--ink);letter-spacing:-.01em}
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
.drop input::file-selector-button{font:inherit;font-weight:600;border:0;border-radius:8px;
padding:9px 16px;margin-right:14px;background:var(--accent);color:var(--on-accent);cursor:pointer}
details{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0;
margin:6px 0 28px}
summary{cursor:pointer;font-weight:600}
.more{border:0;padding:0;margin:0 0 18px;font-size:14px;color:var(--muted)}
.more summary{font-weight:500;color:var(--accent)}.more p{margin:10px 0 0}
summary .hint{display:inline;margin-left:8px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 22px;margin-top:20px}
.check{display:flex;gap:10px;align-items:flex-start;margin:0 0 22px;font-weight:600}
.check input{margin-top:5px}
button,.btn{display:inline-block;font:600 16px var(--sans);text-decoration:none;
background:var(--accent);color:var(--on-accent);border:0;border-radius:10px;padding:13px 22px;
cursor:pointer}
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


MORE_TABLES = (  # R5.5: la spiegazione dell'unione, dove si sceglie il file
    "<details class='more'><summary>Hai più tabelle, per esempio clienti e ordini?</summary>"
    "<p>L'analisi vuole una riga per ciò che prevedi: se prevedi l'abbandono dei clienti, una riga "
    "per cliente. Se hai <code>clienti.csv</code> (una riga per cliente, con il target) e "
    "<code>ordini.csv</code> (tante righe per cliente), uniscili prima, dichiarando tu come si "
    "collegano: per esempio che <code>ordini.id_cliente</code> punta a "
    "<code>clienti.id_cliente</code>. Il programma controlla l'unione, riassume gli ordini di ogni "
    "cliente (quanti, somma, media, minimo, massimo) e scrive una sola tabella da caricare qui; se "
    "l'unione non torna si ferma e dice perché. Con le date, contano solo gli ordini precedenti al "
    "momento della previsione.</p><p>Per ora si fa dal Terminale: "
    "<code>uv run python cli.py join --spec unione.yaml --out tabella.csv</code>. Come scrivere "
    "<code>unione.yaml</code> è nel README, alla sezione «Più tabelle».</p></details>"
)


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
        f"<div class='top'><span class='brand'>kdd-agents</span>{new}</div>{body}"
        "</main></body></html>"
    )


def form(token: str, goal: str = "", spec: dict | None = None, origin: str | None = None,
         error: str | None = None) -> str:  # fmt: skip
    """Il modulo di avvio; con `origin` rilancia lo stesso file con le dichiarazioni aperte."""
    spec = spec or {}

    def field(key: str, label: str, hint: str) -> str:
        value = spec.get(key, "")
        value = ", ".join(value) if isinstance(value, list) else value
        value = "tab" if value == "\t" else value
        return (f"<label class='field'><span>{label}<span class='key'>{key}</span>"
                f"<span class='hint'>{hint}</span></span>"
                f"<input type='text' name='{key}' value='{_e(value)}'></label>")  # fmt: skip

    if origin:
        source = (f"<input type='hidden' name='origin' value='{_e(origin)}'>"
                  "<p class='small'>Si rilancia lo stesso file.</p>")  # fmt: skip
    else:
        source = (
            "<label class='drop'><span>Il file CSV</span>"
            "<input type='file' name='csv_file' accept='.csv,text/csv'>"
            "<span class='hint'>Scegli il file o trascinalo qui, fino a 200 MB.</span></label>"
            + MORE_TABLES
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
        "e, se le classi sono due, quella che ti interessa; aggiungi una soglia se la sai."
        "</span></span><textarea name='goal' rows='3' required placeholder='Prevedi se il cliente "
        "abbandona (colonna churn = yes). Soglia 0.75.'>"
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


def error(message: str) -> str:
    return page("Errore", f"<p class='err' role='alert'>{_e(message)}</p>")
