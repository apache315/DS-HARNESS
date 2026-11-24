"""L'app nel terminale (docs/PIANO_APP.md): un menu, il nome in grande, una riga per il modello.

Mostra soltanto: i comandi stanno in `commands.py`, l'elenco dei run in `runs.py`, i controlli del
modello arrivano come funzione (`run_preflight` in `cli.py`), la scelta del modello usa le regole
della pagina locale (`ui.settings_from`, `ui.write_env`). Tutto il testo va a schermo come `Text`
ripulito da `printable`, mai come markup di Rich: un nome di file con `[b]` resta testo.

Controlli e richieste al server girano in thread a sé (daemon): uscire non li aspetta, e ogni giro
ha un numero, così un risultato vecchio non sovrascrive quello nuovo.
"""

import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.events import Key
from textual.suggester import SuggestFromList
from textual.widgets import Input, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from harness.app.banner import logo
from harness.app.commands import COMMANDS, HINT, parse
from harness.app.runs import RunSummary, count_bench, label, list_runs, summary
from harness.app.transcript import lines, live_line, result_card
from harness.app.wizard import (
    Column,
    association,
    clean_path,
    compose_goal,
    csv_files,
    number_text,
    problem_of,
    run_args,
    summarize,
    summarize_all,
)
from harness.ingest import load_ingest
from harness.preflight import DEFAULT_BASE_URL, FIX, Check, failed, format_checks, list_models
from harness.report import privacy_lines
from harness.run import Run
from harness.run_state import RunReader
from harness.schemas import DataSpec
from harness.text import OUTCOME, file_preview, printable, size_text
from harness.ui import PROVIDERS, FormError, current_provider, settings_from, write_env

SUBTITLE = "analisi di dati tabellari, fatta da agenti e verificata dal codice"
TEAM = ("#7f77dd", "#1d9e75", "#d85a30", "#888780", "#d4537e")  # i colori degli omini dell'ufficio
AMBER = "#e8a65b"
LOCAL = ("unsloth", "ollama", "lmstudio")
CLOUD = ("anthropic", "openai", "google", "deepseek", "qwen", "kimi", "glm", "nvidia")
KEYS = ("Tasti: ↑↓ e invio nel menu · esc torna indietro · / per scrivere un comando (tab completa)"
        " · ctrl-c due volte o ctrl-d per uscire")  # fmt: skip
CTRL_C_S = 2.0  # entro quanto il secondo ctrl-c chiude l'app
PROMPT = "/ per un comando · /aiuto li elenca"
BIG_FILE = 50 * 1024 * 1024  # sopra, delle colonne solo nomi e tipi: il riassunto costerebbe troppo
METRIC_NAME = {"binary": "ROC-AUC", "multiclass": "F1 macro", "regression": "R²"}
BACK = {"w_file": "home", "w_target": "w_file", "w_positive": "w_target",
        "w_decision": "w_threshold", "w_costs": "w_decision", "w_pick": "w_spec",
        "w_summary": "w_spec", "w_edit": "w_summary", "w_goal": "w_file"}  # fmt: skip
HINTS = {
    "home": "↑↓ scegli · invio conferma · / scrivi un comando · ctrl-d esce",
    "list": "↑↓ scegli · invio apre · esc torna indietro",
    "ask": "scrivi e premi invio · esc annulla",
}


CLI = Path(__file__).resolve().parents[2] / "cli.py"
ADDRESS = re.compile(r"(http://127\.0\.0\.1:\d+)/\?t=([\w-]+)")  # la prima riga di `cli.py ui`
POLL_S = 0.25  # quante volte al secondo si legge il run
LOG_TAIL = 30  # righe dell'uscita del comando mostrate se il run non parte


def _models(url: str, key: str | None) -> list[str] | None:
    return list_models(url, key)


def _launch_web(argv: list[str]) -> subprocess.Popen:
    """La pagina locale (`cli.py ui`); la prima riga dice indirizzo e token. Nello stesso gruppo di
    processi dell'app, così chiudere il terminale la chiude: non resta in ascolto da sola."""
    return subprocess.Popen(  # noqa: S603  il nostro cli.py
        [sys.executable, str(CLI), *argv], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, text=True,
    )  # fmt: skip


def _launch(argv: list[str], log: Path) -> subprocess.Popen:
    """Il run in un processo a sé, senza shell: chiudere l'app non lo ferma."""
    with log.open("wb") as out:
        return subprocess.Popen(  # noqa: S603  il nostro cli.py
            [sys.executable, str(CLI), *argv], stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip


class KddApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "kdd-agents"
    BINDINGS = [
        Binding("ctrl+d", "quit", "esci", priority=True),
        Binding("ctrl+c", "interrupt", "esci", priority=True),
        Binding("escape", "back", "indietro", show=False),
    ]

    def __init__(
        self,
        runs_dir: Path,
        checks: Callable[[], list[Check]],
        env_file: Path | None = None,
        default_model: str = "",
        models: Callable[[str, str | None], list[str] | None] = _models,
        data_dirs: list[Path] | None = None,
        check: Callable[[Path], str | None] | None = None,
        launcher: Callable[[list[str], Path], subprocess.Popen] = _launch,
        follow: list[str] | None = None,
        follow_root: Path | None = None,
        watch: Path | None = None,
        start: str | None = None,
        start_data: Path | None = None,
        web_launcher: Callable[[list[str]], Any] | None = None,
    ) -> None:
        super().__init__()
        self.runs_dir, self.checks, self.env_file = runs_dir, checks, env_file
        self.default_model, self.models = default_model, models
        self.data_dirs = data_dirs if data_dirs is not None else [Path("data"), Path.cwd()]
        if check is None:  # le regole del file sono quelle di `cli.py run`, non copiate qui
            from cli import check_csv as check
        self.check = check
        self.wizard: dict[str, Any] = {}  # le scelte di "Nuova analisi"
        self.spec_file: Path | None = None  # lo YAML temporaneo delle dichiarazioni
        self.launcher, self._follow, self._watch, self._start = launcher, follow, watch, start
        self._follow_root, self._start_data = follow_root, start_data
        self.run_code: int | None = None  # uscita del run seguito, per `cli.py`
        self.left_awaiting: Path | None = None  # app chiusa sulla domanda del mascheramento
        self.left_log: Path | None = None
        self._seen: set[str] = set()  # eventi di fine visti da questa app (non dal log vecchio)
        self.web_launcher = web_launcher or _launch_web
        self._web: Any = None  # la pagina locale aperta da /web
        self._web_address: tuple[str, str] | None = None  # indirizzo e token
        self.proc: subprocess.Popen | None = None  # il run lanciato da qui
        self.reader: RunReader | None = None
        self.run_root: Path | None = None
        self.left_running: Path | None = None  # run ancora in corso all'uscita dall'app
        self._run_log: Path | None = None
        self._timer: Any = None
        self._cols: list[Column] = []
        self._file_round = 0  # numero dell'ultimo file aperto: i riassunti vecchi non contano
        self.history: list[str] = []
        self.welcome = ""
        self.problem = ""
        self.team_shown = False
        self.model_text = Text()
        self._last_menu: tuple[str, str, list] | None = None
        self.ready: bool | None = None
        self.last_checks: list[Check] = []
        self.current: RunSummary | None = None
        self.shown_files: list[str] = []
        self.busy = 0  # lavori in background in corso (i test li aspettano)
        self._round = 0  # numero dell'ultimo giro di controlli
        self._view = "home"
        self._items: list[tuple[str, Any]] = []  # (azione, valore) per ogni voce del menu
        self._runs: list[RunSummary] = []
        self._asking: str | None = None  # "url", "key" o "model" mentre la casella chiede
        self._choice: dict[str, str] = {}
        self._ctrl_c_at = 0.0

    def compose(self) -> ComposeResult:
        yield Static(id="banner")
        yield Static(id="model")
        yield Static(id="problem")
        yield Static(id="title")
        yield OptionList(id="menu", markup=False)
        yield RichLog(id="log", markup=False, highlight=False, wrap=True)
        yield Static(id="live")
        yield Input(
            placeholder=PROMPT, id="prompt", select_on_focus=False,  # la "/" del menu resta
            suggester=SuggestFromList([c.name for c in COMMANDS], case_sensitive=True),
        )  # fmt: skip
        yield Static(id="status")

    def on_mount(self) -> None:
        self.query_one("#log", RichLog).can_focus = False
        self.query_one("#problem", Static).display = False
        self.query_one("#live", Static).display = False
        self.show_banner()
        self.start_checks()
        if self._follow:
            self.start_run(self._follow, self._follow_root)
        elif self._watch:
            self.follow_run(self._watch, None)
        else:
            self.home()

    # ---------- testo a schermo ----------
    def say(self, text: str, style: str = "") -> None:
        """Righe nello storico, ripulite; `history` ne tiene una copia in chiaro."""
        log = self.query_one("#log", RichLog)
        for line in str(text).split("\n"):
            clean = printable(line)
            self.history.append(clean)
            log.write(Text(clean, style=style))

    def status(self, text: str) -> None:
        self.query_one("#status", Static).update(Text(printable(text)))

    def on_resize(self) -> None:
        """Al cambio di larghezza omini e descrizioni del menu si adattano: niente righe a capo."""
        self.show_banner()
        if self._last_menu:
            menu = self.query_one("#menu", OptionList)
            highlighted = menu.highlighted
            self.menu(*self._last_menu)
            menu.highlighted = highlighted

    def show_banner(self) -> None:
        lines = logo()
        art = Text(no_wrap=True, overflow="ellipsis")
        self.team_shown = self.size.width >= len(lines[0]) + 18  # 5 omini e i margini
        for i, line in enumerate(lines):
            art.append(" " + line, style=f"bold {AMBER}")
            if i == 1 and self.team_shown:
                art.append("    ")
                for color in TEAM:
                    art.append("█ ", style=color)
            art.append("\n")
        art.append(" " + SUBTITLE, style="dim")
        self.query_one("#banner", Static).update(art)
        self.welcome = "\n".join(lines) + "\n" + SUBTITLE

    def model_line(self) -> None:
        """Una riga: nome del modello, fornitore, dove gira, stato."""
        provider = current_provider()
        name = (os.environ.get("KDD_MODEL") or self.default_model).rsplit("/", 1)[-1]
        where = PROVIDERS[provider][0].split(",")[0]  # "Unsloth Studio", senza "su questo computer"
        if provider in LOCAL:
            where += " · locale"
        elif provider == "other":
            where = f"{os.environ.get('KDD_BASE_URL', DEFAULT_BASE_URL)}"
        state, color = {None: ("controllo…", "yellow"), True: ("pronto", "green"),
                        False: ("non pronto", "red")}[self.ready]  # fmt: skip
        line = Text(no_wrap=True, overflow="ellipsis")
        line.append(" ● ", style=color)
        line.append("Modello  ", style="dim")
        line.append(printable(name), style="bold")
        line.append(printable(f" · {where}"), style="dim")
        if provider in CLOUD:
            line.append(" · in cloud: i dati escono dal computer", style="yellow")
        if provider == "other":
            line.append(" · server compatibile OpenAI", style="dim")
        line.append(f"   {state}", style=f"bold {color}")
        self.model_text = line
        self.query_one("#model", Static).update(line)
        self.welcome = "\n".join(logo()) + f"\n{SUBTITLE}\n" + line.plain

    def show_problem(self) -> None:
        box = self.query_one("#problem", Static)
        bad = failed(self.last_checks)
        if not bad:
            self.problem = ""
            box.display = False
            return
        lines = [f"✗ {c.detail}" + (f"\n  → {FIX[c.name]}" if c.name in FIX else "") for c in bad]
        lines.append("Poi scegli Riprova, oppure Scegli un altro modello.")
        self.problem = printable(format_checks(bad) + "\n" + "\n".join(lines))
        box.update(Text(printable("\n".join(lines)), style="red"))
        box.display = True

    # ---------- lavori in background ----------
    def background(self, work: Callable[[], Any], done: Callable[[Any], None]) -> None:
        """`work` in un thread daemon; `done` sul thread dell'app, se l'app è ancora aperta."""
        self.busy += 1

        def run() -> None:
            try:
                result = work()
            except Exception as e:  # noqa: BLE001  un controllo rotto non deve chiudere l'app
                result = e
            if not self.is_running:  # l'app è già chiusa: il risultato non serve più
                return
            try:
                self.call_from_thread(self._finish, done, result)
            except RuntimeError:  # chiusa nel frattempo
                pass

        threading.Thread(target=run, daemon=True).start()

    def _finish(self, done: Callable[[Any], None], result: Any) -> None:
        self.busy -= 1
        done(result)

    def start_checks(self) -> None:
        self._round += 1
        number = self._round
        self.ready = None
        self.model_line()

        def done(result: Any) -> None:
            if number != self._round:  # un giro più nuovo è già partito
                return
            if isinstance(result, Exception):
                result = [Check("controlli", False, f"non riusciti: {result}")]
            self.last_checks = result
            self.ready = not failed(result)
            self.model_line()
            self.show_problem()
            if self._view == "home":
                self.home()
                if self._start == "new":  # `cli.py run` senza argomenti
                    self._start = None
                    self.do_new(str(self._start_data) if self._start_data else None)

        self.background(self.checks, done)

    # ---------- il menu ----------
    def menu(self, view: str, title: str, items: list[tuple[str, str, str, Any]]) -> None:
        """Voci (azione, nome, descrizione, valore); azione "" = intestazione non selezionabile."""
        self._view = view
        self._last_menu = (view, title, items)
        self.query_one("#title", Static).update(Text(printable(title), style="bold"))
        room = max(self.size.width - 8, 20)  # margini, bordo e barra di scorrimento
        menu = self.query_one("#menu", OptionList)
        menu.clear_options()
        self._items = []
        for action, name, desc, value in items:
            text = Text(printable(name), style="dim italic" if not action else "", no_wrap=True,
                        overflow="ellipsis")  # fmt: skip
            if desc:
                text.append(" " * max(2, 24 - len(name)) + printable(desc), style="dim")
            if len(text) > room:  # una voce sta sempre su una riga
                text.truncate(room - 1)
                text.append("…", style="dim")
            menu.add_option(Option(text, disabled=not action))
            self._items.append((action, value))
        menu.highlighted = next((i for i, (a, _) in enumerate(self._items) if a), None)
        if not self._asking:
            menu.focus()
        self.status(HINTS["home" if view == "home" else "list"])

    def menu_labels(self) -> list[str]:
        menu = self.query_one("#menu", OptionList)
        return [str(menu.get_option_at_index(i).prompt) for i in range(menu.option_count)]

    def home(self) -> None:
        if self.ready is False:
            items = [
                ("retry", "Riprova", "rifà i controlli del modello", None),
                ("model", "Scegli un altro modello", "sul computer o in cloud", None),
            ]
        else:
            items = [("new", "Nuova analisi", "scegli un file CSV e cosa vuoi prevedere", None)]
        items += [("runs", "Analisi passate", "rivedi risultati, file e report", None)]
        if self.ready is not False:
            items += [("model", "Modello", "cambia modello o fornitore (sul computer o in cloud)",
                       None)]  # fmt: skip
        items += [("help", "Aiuto", "come funziona, comandi e tasti", None)]
        self.menu("home", "Cosa vuoi fare?", items)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        action, value = self._items[event.option_index]
        getattr(self, "do_" + action)(value)

    def action_back(self) -> None:
        if self._asking:
            self.end_asking()
            self.say("Annullato.", "dim")
        if self._view.startswith("w_"):
            self.wizard_back()
            return
        if self._view == "stop":
            self.do_stop_no(None)
            return
        if self._view == "live":
            return  # durante il run Esc non porta via: ctrl-d esce, il run continua
        if self._view == "files" and self.current:
            self.do_run(self.current)
        elif self._view == "run":
            self.do_runs(False)
        else:
            self.home()

    # ---------- le voci ----------
    def do_retry(self, value: Any) -> None:
        self.say("Rifaccio i controlli del modello e dell'ambiente…", "dim")
        self.start_checks()

    def do_new(self, value: Any) -> None:
        if self.running():
            self.say("C'è già un run in corso: aspetta che finisca, oppure fermalo con /stop.")
            return
        if self.ready is None:
            self.say("Sto ancora controllando il modello: un momento.")
        elif not self.ready:
            why = failed(self.last_checks)[0].detail
            self.say(f"Il modello non è pronto: {why}. Sistema e scegli Riprova.", "red")
        else:
            self.wizard, self._cols = {}, []
            if value:
                self.w_path(str(value))
            else:
                self.w_file()

    def do_help(self, value: Any) -> None:
        self.say("kdd-agents fa un'analisi completa di un file CSV: gli agenti preparano i dati, "
                 "scelgono e addestrano il modello, scrivono il report; il codice verifica ogni "
                 "passo.")  # fmt: skip
        self.say("Comandi (scorciatoie del menu):", "bold")
        for c in COMMANDS:
            self.say(" ".join(x for x in (c.name, c.args) if x) + " — " + c.help)
        self.say(KEYS, "dim")

    def do_runs(self, bench: bool) -> None:
        self._runs = list_runs(self.runs_dir, bench=bool(bench))
        hidden = 0 if bench else count_bench(self.runs_dir)
        if not self._runs and not hidden:
            self.say(f"Nessuna analisi in {self.runs_dir}: scegli Nuova analisi per la prima.")
            self.home()
            return
        items = [("run", label(s), "", s) for s in self._runs]
        if hidden:
            items.append(("bench", f"Mostra anche i benchmark ({hidden})", "", None))
        title = "Analisi passate, dalla più recente" + (" (benchmark compresi)" if bench else "")
        self.menu("runs", title, items)

    def do_bench(self, value: Any) -> None:
        self.do_runs(True)

    def do_run(self, s: RunSummary) -> None:
        self.current = s
        self.say(f"Analisi {s.run_id}: {s.goal or 'obiettivo non registrato'}", "bold")
        self.say(label(s))
        items = []
        log = s.root / "events.jsonl"
        if s.status == "running" and log.is_file() and b'"pipeline_end"' not in log.read_bytes():
            items.append(("follow_old", "Segui il run", "è ancora in corso: lo segui qui", s))
        items.append(("files", "File del run", "script, metriche, report; invio per l'anteprima",
                      None))  # fmt: skip
        if (s.root / "artifacts" / "report.html").is_file():
            items.append(("report", "Apri il report", "nel browser", None))
        items.append(("home_", "Torna alla home", "", None))
        self.menu("run", f"Analisi {s.run_id}", items)
        outcome = OUTCOME.get(s.status, (s.status, ""))[0]
        self.status(f"{s.run_id} · {outcome} · " + HINTS["list"])

    def do_follow_old(self, s: RunSummary) -> None:
        self.follow_run(s.root, None)

    def do_home_(self, value: Any) -> None:
        self.home()

    def do_files(self, value: Any) -> None:
        if self.current is None:
            self.say("Prima scegli un'analisi in Analisi passate.")
            return
        if not self.current.root.is_dir():
            self.say(f"La cartella dell'analisi non c'è più: {self.current.root}")
            return
        files = RunReader(self.current.root).update().files
        if not files:
            self.say("Questa analisi non ha ancora file.")
            return
        self.shown_files = [rel for rel, _ in files]
        items = [("file", rel, size_text(n), rel) for rel, n in files]
        self.menu("files", f"File dell'analisi {self.current.run_id}", items)

    def do_file(self, rel: str) -> None:
        assert self.current is not None
        if not (self.current.root / rel).is_file():
            self.say(f"{rel}: il file non c'è più.")
            return
        self.say(rel, "bold")
        self.say(file_preview(self.current.root, rel) or "(vuoto)")

    def do_report(self, value: Any) -> None:
        assert self.current is not None
        report = self.current.root / "artifacts" / "report.html"
        webbrowser.open(report.resolve().as_uri())
        self.say(f"Report aperto nel browser: {report}", "dim")

    # ---------- il modello, model agnostic ----------
    def do_model(self, value: Any) -> None:
        used = current_provider()

        def item(p: str) -> tuple[str, str, str, Any]:
            name, url, _ = PROVIDERS[p]
            if p == used:
                desc = "in uso · " + (os.environ.get("KDD_MODEL") or self.default_model)
            elif p in LOCAL:
                desc = (url or "").removeprefix("http://").removesuffix("/v1")
            else:
                desc = "scrivi l'indirizzo" if p == "other" else "serve una chiave"
            return ("provider", ("● " if p == used else "  ") + name.split(",")[0], desc, p)

        items = [("", "Su questo computer · i dati restano qui", "", None)]
        items += [item(p) for p in LOCAL]
        items += [("", "In cloud · solo dati pubblici · serve una chiave", "", None)]
        items += [item(p) for p in CLOUD]
        items += [("", "Altro", "", None), item("other")]
        self.menu("providers", "Quale modello usare?", items)

    def do_provider(self, p: str) -> None:
        self._choice = {"provider": p}
        if p in CLOUD:
            self.say(f"{PROVIDERS[p][0]} è in cloud: i dati escono dal computer.", "yellow")
            self.say(
                "Usalo solo con dati pubblici; prima di ogni run vedrai cosa viene mascherato."
            )
        if p == "other":
            self.ask("url", "Indirizzo del server compatibile OpenAI, es. http://127.0.0.1:8000/v1")
        else:
            self._choice["base_url"] = PROVIDERS[p][1] or ""
            self.after_url()

    def after_url(self) -> None:
        p = self._choice["provider"]
        same = p == current_provider() and os.environ.get("KDD_API_KEY")
        if p in CLOUD:
            hint = "Invio per tenere quella attuale" if same else "la trovi nel sito del fornitore"
            self.ask("key", f"Chiave API di {PROVIDERS[p][0]} ({hint})", password=True)
        elif p == "other":
            self.ask("key", "Chiave API, se il server la chiede (Invio se non serve)", True)
        else:
            self.fetch_models()

    def fetch_models(self) -> None:
        url = self._choice["base_url"]
        key = self._choice.get("api_key") or (
            os.environ.get("KDD_API_KEY") if self._choice["provider"] == current_provider()
            else None
        )  # fmt: skip
        self.say(f"Chiedo l'elenco dei modelli a {url}…", "dim")

        def done(result: Any) -> None:
            if isinstance(result, list) and result:
                self.menu("models", "Quale modello?", [("pick_model", m, "", m) for m in result])
            else:
                self.say("Il server non ha dato l'elenco dei modelli: scrivi il nome del modello "
                         "come lo indica il fornitore.")  # fmt: skip
                self.ask("model", "Nome del modello")

        self.background(lambda: self.models(url, key), done)

    def do_pick_model(self, name: str) -> None:
        self.save_model(name)

    def save_model(self, name: str) -> None:
        p = self._choice["provider"]
        fields = {"provider": p, "base_url": self._choice.get("base_url", ""), "model": name,
                  "api_key": self._choice.get("api_key", "")}  # fmt: skip
        current = {"provider": current_provider(),
                   "base_url": os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL),
                   "api_key": os.environ.get("KDD_API_KEY")}  # fmt: skip
        try:
            values = settings_from(fields, current)
        except FormError as e:
            self.say(f"Non salvato: {e}", "red")
            self.home()
            return
        if self.env_file is not None:
            write_env(self.env_file, values)
        for key, value in values.items():
            if value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
        self.say(f"Modello salvato: {name} · {PROVIDERS[p][0]}. Ricontrollo…", "green")
        self._view = "home"
        self.start_checks()
        self.home()

    # ---------- Nuova analisi ----------
    def wizard_back(self) -> None:
        view, kind = self._view, self.wizard.get("kind")
        if view == "w_threshold":
            target = "w_known" if self.wizard.get("known") else (
                "w_positive" if kind == "binary" else "w_target")  # fmt: skip
        elif view == "w_known":
            target = "w_positive" if kind == "binary" else "w_target"
        elif view == "w_spec":
            target = "w_decision" if kind == "binary" else "w_threshold"
        elif (
            view == "w_summary" and kind is None
        ):  # obiettivo scritto a mano: niente passi intermedi
            target = "w_file"
        else:
            target = BACK.get(view, "home")
        {"home": self.home, "w_file": self.w_file, "w_target": self.w_target_menu,
         "w_positive": self.w_positive, "w_threshold": self.w_threshold,
         "w_decision": self.w_decision, "w_spec": self.w_spec, "w_known": self.w_known_menu,
         "w_summary": self.w_summary}[target]()  # fmt: skip

    def w_file(self) -> None:
        files = csv_files(self.data_dirs)
        items = [("w_pickfile", f.path.name, f"{size_text(f.size)} · {f.columns} colonne · "
                  f"{f.path.parent}", f.path) for f in files]  # fmt: skip
        items.append(("w_other", "Altro percorso…", "scrivilo o trascina qui il file", None))
        self.menu("w_file", "Quale file? (1 di 7)", items)

    def do_w_pickfile(self, path: Path) -> None:
        self.w_path(str(path))

    def do_w_other(self, value: Any) -> None:
        self.ask("path", "Percorso del file CSV (puoi trascinarlo qui dal Finder)")

    def w_path(self, text: str) -> None:
        path = clean_path(text) if text else None
        if path is None:
            self.say("Serve il percorso di un file CSV.")
            return
        if problem := self.check(path):
            self.say(f"✗ {problem}", "red")
            if not self._asking:
                self.ask("path", "Percorso del file CSV (puoi trascinarlo qui dal Finder)")
            return
        self.end_asking()
        resolved = path.resolve()
        self.wizard, self._cols = {"data": resolved}, []
        self.say(f"File: {path}", "bold")
        self.status("leggo le colonne…")
        big = path.stat().st_size > BIG_FILE
        self._file_round += 1
        number = self._file_round

        def done(result: Any) -> None:
            # Un file scelto dopo, o una procedura lasciata, rendono vecchio questo risultato.
            if number != self._file_round or self.wizard.get("data") != resolved:
                return
            if not self._view.startswith("w_"):
                return
            if isinstance(result, Exception) or result is None:
                self.free_goal("Non riesco a leggere le colonne di questo file (codifica, "
                               "separatore o decimali).")  # fmt: skip
                return
            self._cols = result
            self.w_target_menu()

        self.background(lambda: summarize_all(path, big), done)

    def free_goal(self, why: str) -> None:
        """Colonne illeggibili: l'obiettivo si scrive a mano, e l'ingresso dirà il resto."""
        self.wizard["kind"] = None
        self._cols = []
        self.say(f"{why} Scrivi l'obiettivo a mano: l'ingresso del run ti dirà cosa dichiarare.",
                 "yellow")  # fmt: skip
        self._view = "w_goal"
        self.ask("goal", "Obiettivo: cosa prevedere e con quale colonna")

    def w_target_menu(self) -> None:
        items = []
        for c in self._cols:
            if c.kind == "number" and c.low is not None:
                desc = (
                    f"numeri · da {number_text(round(c.low, 4))} a {number_text(round(c.high, 4))}"
                )
            elif c.top:
                desc = "testo · " + " · ".join(f"{v} {n}" for v, n in c.top[:3])
            elif c.distinct:
                about = "" if c.counted else "circa "
                desc = (f"{'numeri' if c.kind == 'number' else 'testo'} · {about}{c.distinct} "
                        "valori diversi")  # fmt: skip
            else:
                desc = "numeri" if c.kind == "number" else "testo"
            items.append(("w_target", c.name, desc, c))
        items.append(("w_free", "Scrivi l'obiettivo a mano…", "se nessuna colonna va bene", None))
        self.menu("w_target", "Cosa vuoi prevedere? (2 di 7)", items)
        chosen = self.wizard.get("target")
        names = [c.name for c in self._cols]
        if chosen in names:
            self.query_one("#menu", OptionList).highlighted = names.index(chosen)

    def do_w_free(self, value: Any) -> None:
        self.wizard["kind"] = None
        self._view = "w_goal"
        self.ask("goal", "Obiettivo: cosa prevedere e con quale colonna")

    def do_w_target(self, col: Column) -> None:
        if col.exact:
            self.choose_target(col)
            return
        data, number = self.wizard["data"], self._file_round  # file grande: questa colonna a parte
        self.status(f"conto i valori di {col.name}…")

        def done(result: Any) -> None:
            if number != self._file_round or self._view != "w_target":
                return
            if isinstance(result, Exception):
                self.free_goal(f"Non riesco a contare i valori di {col.name}.")
                return
            self.choose_target(result)

        self.background(lambda: summarize(data, col.name), done)

    def choose_target(self, col: Column) -> None:
        kind = problem_of(col)
        if col.distinct == 0:
            self.say(f"{col.name}: la colonna è vuota. Scegline un'altra.", "red")
            return
        if kind == "unsupported":
            self.say(f"{col.name}: troppi valori diversi ({col.distinct}) per essere una classe, e "
                     f"non è un numero. Scegli un'altra colonna.", "red")  # fmt: skip
            return
        if self.wizard.get("target") != col.name:  # scelte legate alla colonna di prima: via
            for key in ("positive", "threshold", "decision", "fp", "fn", "edited", "known",
                        "after", "before"):  # fmt: skip
                self.wizard.pop(key, None)
        self.wizard.update(target=col.name, kind=kind, column=col)
        if kind == "binary":
            self.w_positive()
        else:
            self.w_known()

    def w_positive(self) -> None:
        col = self.wizard["column"]
        items = [("w_positive", v, f"{n} righe", v) for v, n in col.top]
        self.menu("w_positive", "Quale caso vuoi trovare? (3 di 7)", items)
        chosen = self.wizard.get("positive")
        if chosen in [v for v, _ in col.top]:
            self.query_one("#menu", OptionList).highlighted = [v for v, _ in col.top].index(chosen)

    def do_w_positive(self, value: str) -> None:
        if self.wizard.get("positive") != value:
            self.wizard.pop("known", None)  # le misure dipendono dal caso da trovare
        self.wizard["positive"] = value
        self.w_known()

    def w_known(self) -> None:
        """KDD-20: le colonne più legate all'esito, e per ciascuna "nota prima o solo dopo?"."""
        w = self.wizard
        if "known" in w:
            self.w_known_menu()
            return
        data, target, kind, positive = w["data"], w["target"], w["kind"], w.get("positive")
        number = self._file_round
        self.status("misuro quanto ogni colonna è legata all'esito…")

        def done(result: Any) -> None:
            if number != self._file_round or self._view not in ("w_positive", "w_target"):
                return
            w["known"] = [] if isinstance(result, Exception) else result
            w.setdefault("after", [])
            if not w["known"]:
                self.w_threshold()  # niente da chiedere (o misura non riuscita): si va avanti
                return
            self.w_known_menu()

        self.background(lambda: association(data, target, kind, positive), done)

    def w_known_menu(self) -> None:
        from harness.checks import LEAKAGE_LABEL  # sklearn e scipy solo in questo passo

        after = self.wizard.setdefault("after", [])
        items = [("w_known_done", "Fatto", "le colonne non segnate sono note prima dell'esito",
                  None)]  # fmt: skip
        for col, method, value in self.wizard["known"]:
            mark = "✗ dopo   " if col in after else "  prima  "
            measure = f"{LEAKAGE_LABEL.get(method, method)} {value:.2f}".replace(".", ",")
            items.append(("w_known", mark + col, measure, col))
        self.menu("w_known", "Quali di queste si conoscono solo DOPO l'esito? (4 di 7)", items)
        self.say("Le più legate all'esito: se una si conosce solo dopo, il modello barerebbe. "
                 "Invio segna o toglie «dopo».", "dim")  # fmt: skip

    def do_w_known(self, col: str) -> None:
        after = self.wizard.setdefault("after", [])
        after.remove(col) if col in after else after.append(col)
        menu = self.query_one("#menu", OptionList)
        where = menu.highlighted
        self.w_known_menu()
        menu.highlighted = where

    def do_w_known_done(self, value: Any) -> None:
        w = self.wizard
        w["before"] = [c for c, _, _ in w["known"] if c not in w.get("after", [])]
        self.w_threshold()

    def w_threshold(self) -> None:
        kind = self.wizard["kind"]
        span = "tra 0 e 1" if kind != "regression" else "R² tra 0 e 1, per esempio 0.5"
        self._view = "w_threshold"
        before = self.wizard.get("threshold")
        self.ask("threshold", f"Risultato minimo di {METRIC_NAME[kind]} ({span}). Invio per "
                              "nessuno: il modello si giudica sulla baseline",
                 value=number_text(before) if before is not None else "")  # fmt: skip

    def w_threshold_answer(self, text: str) -> None:
        kind = self.wizard["kind"]
        if not text:
            self.wizard["threshold"] = None
        else:
            try:
                value = float(text.replace(",", "."))
            except ValueError:
                self.say("Serve un numero, per esempio 0.75, oppure Invio per nessuno.")
                return
            if not (math.isfinite(value) and 0 < value <= 1):  # AF.1 non legge i segni meno
                self.say(f"{METRIC_NAME[kind]}: serve un numero tra 0 e 1, per esempio 0.75.")
                return
            self.wizard["threshold"] = value
        self.end_asking()
        if kind == "binary":
            self.w_decision()
        else:
            self.w_spec()

    def w_decision(self) -> None:
        items = [("w_decision", "Nessuna regola", "allarme sopra il 50% di probabilità", None),
                 ("w_decision", "Massimo F1", "equilibrio tra falsi allarmi e casi mancati", "f1"),
                 ("w_decision", "Costi", "quanto costa un falso allarme e un caso mancato",
                  "costs")]  # fmt: skip
        self.menu("w_decision", "Come scegliere a chi dare l'allarme? (5 di 7)", items)

    def do_w_decision(self, value: str | None) -> None:
        self.wizard["decision"] = value
        if value == "costs":
            self._view = "w_costs"
            before = self.wizard.get("fp")
            self.ask("cost_fp", "Quanto costa un falso allarme? (un numero, es. 5)",
                     value=number_text(before) if before else "")  # fmt: skip
        else:
            self.w_spec()

    def w_cost_answer(self, what: str, text: str) -> None:
        try:
            value = float(text.replace(",", "."))
        except ValueError:
            value = 0
        if not (math.isfinite(value) and value > 0):
            self.say("Serve un numero maggiore di zero, per esempio 5.")
            return
        self.end_asking()
        if what == "cost_fp":
            self.wizard["fp"] = value
            before = self.wizard.get("fn")
            self.ask("cost_fn", "E quanto costa un caso mancato? (es. 50)",
                     value=number_text(before) if before else "")  # fmt: skip
        else:
            self.wizard["fn"] = value
            self.w_spec()

    def w_spec(self) -> None:
        w = self.wizard
        excluded = ", ".join(w.get("exclude", [])) or "nessuna"
        declared = w.get("time") or w.get("group") or w.get("exclude")
        items = [("w_spec_done", "Vai al riepilogo" if declared else "Nessuna, vai al riepilogo",
                  "", None),
                 ("w_spec_pick", f"Colonna del tempo: {w.get('time') or 'nessuna'}",
                  "il train usa il passato, il test il futuro", "time"),
                 ("w_spec_pick", f"Colonna del gruppo: {w.get('group') or 'nessuna'}",
                  "le righe della stessa entità restano insieme", "group"),
                 ("w_spec_pick", f"Colonne da escludere: {excluded}",
                  "per esempio quelle note solo dopo l'esito", "exclude")]  # fmt: skip
        self.menu("w_spec", "Dichiarazioni facoltative (6 di 7)", items)

    def do_w_spec_pick(self, what: str) -> None:
        names = [c.name for c in self._cols if c.name != self.wizard.get("target")]
        self.wizard["picking"] = what
        if what == "exclude":
            chosen = set(self.wizard.get("exclude", []))
            items = [("w_pick_done", "Fatto", "torna alle dichiarazioni", None)]
            items += [("w_pick", ("✓ " if n in chosen else "  ") + n, "", n) for n in names]
            title = "Colonne da escludere: invio aggiunge o toglie"
        else:
            items = [("w_pick", "Nessuna", "", None)] + [("w_pick", n, "", n) for n in names]
            title = "Colonna del tempo" if what == "time" else "Colonna del gruppo"
        self.menu("w_pick", title, items)

    def do_w_pick(self, name: str | None) -> None:
        what = self.wizard["picking"]
        if what != "exclude":
            self.wizard[what] = name
            self.w_spec()
            return
        chosen = self.wizard.setdefault("exclude", [])
        chosen.remove(name) if name in chosen else chosen.append(name)
        menu = self.query_one("#menu", OptionList)
        where = menu.highlighted
        self.do_w_spec_pick("exclude")
        menu.highlighted = where

    def do_w_pick_done(self, value: Any) -> None:
        self.w_spec()

    def do_w_spec_done(self, value: Any) -> None:
        w = self.wizard
        try:
            spec = DataSpec(time_column=w.get("time"), group_column=w.get("group"),
                            exclude=w.get("exclude", []), after_outcome=w.get("after", []),
                            known_before=w.get("before", []))  # fmt: skip
        except ValidationError as e:  # le regole delle dichiarazioni sono quelle di DataSpec
            for err in e.errors():
                self.say(f"✗ {err['msg'].removeprefix('Value error, ')}", "red")
            return
        w["spec"] = spec if spec != DataSpec() else None
        if w.get("edited"):  # l'obiettivo modificato a mano vince sulle scelte
            self.w_summary()
            return
        w["goal"] = compose_goal(w["target"], w["kind"], positive=w.get("positive"),
                                 threshold=w.get("threshold"), decision=w.get("decision"),
                                 costs=(w["fp"], w["fn"]) if w.get("decision") == "costs" else None,
                                 classes=w["column"].distinct)  # fmt: skip
        self.w_summary()

    def w_summary(self) -> None:
        w = self.wizard
        self.say("Riepilogo", "bold")
        self.say(f"File: {w['data']}")
        self.say(f"Obiettivo: {w['goal']}")
        if w.get("spec"):
            self.say(
                "Dichiarazioni: "
                + ", ".join(
                    f"{k} = {v}" for k, v in w["spec"].model_dump(exclude_defaults=True).items()
                )
            )
        items = [("w_start", "Avvia l'analisi", "parte il run, e lo segui qui", None),
                 ("w_edit", "Modifica l'obiettivo", "il testo che leggerà il Planner", None),
                 ("w_again", "Cambia le scelte", "ricomincia dal file", None),
                 ("home_", "Annulla", "torna alla home", None)]  # fmt: skip
        self.menu("w_summary", "Tutto pronto (7 di 7)", items)

    def do_w_edit(self, value: Any) -> None:
        self._view = "w_edit"
        self.ask("goal", "Obiettivo: modificalo e premi invio", value=self.wizard["goal"])

    def do_w_again(self, value: Any) -> None:
        self.w_file()

    def do_w_start(self, value: Any) -> None:
        w = self.wizard
        argv, self.spec_file = run_args(w["data"], w["goal"], w.get("spec"))
        self.start_run(argv)

    # ---------- il run nell'app ----------
    def start_run(self, argv: list[str], root: Path | None = None) -> None:
        """Lancia `cli.py run` (o `resume`) in un processo a sé e lo segue.

        `root` viene da argparse in `cli.py` (anche `--runs-dir` e `--run=…`); senza, è un run nuovo
        della procedura, con un id scelto qui.
        """
        if root is None:
            if "--run-id" not in argv:
                argv = [*argv, "--run-id", Run.new_id()]
            root = self.runs_dir / argv[argv.index("--run-id") + 1]
        argv = [*argv, "--no-live"] if "--no-live" not in argv else argv
        reader = None
        if (root / "events.jsonl").is_file():  # ripresa: il log vecchio si legge prima e si salta
            reader = RunReader(root)
            reader.update()
            self.say(f"Riprendo l'analisi {root.name}…", "bold")
        else:
            self.say(f"Avvio dell'analisi {root.name}…", "bold")
        fd, name = tempfile.mkstemp(prefix="kdd-run-", suffix=".log")
        os.close(fd)
        self._run_log = Path(name)
        self.proc = self.launcher(argv, self._run_log)
        self.follow_run(root, self.proc, reader)

    def follow_run(self, root: Path, proc: subprocess.Popen | None, reader: RunReader | None = None,
                   ) -> None:  # fmt: skip
        self.run_root, self.proc, self.reader = root, proc, reader
        self.current, self._seen, self.run_code = None, set(), None
        self._view = "live"
        title = Text(printable(f"Analisi {root.name}"), style="bold")
        self.query_one("#title", Static).update(title)
        self.query_one("#menu", OptionList).clear_options()
        self._items = []
        self.query_one("#live", Static).display = True
        self.status(f"{root.name} · ctrl-c ferma il run · ctrl-d esce (il run continua)")
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_interval(POLL_S, self.poll_run)
        self.poll_run()

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def poll_run(self) -> None:
        root = self.run_root
        if root is None:
            return
        if self.reader is None:
            if not (root / "events.jsonl").is_file():
                if self.proc is not None and self.proc.poll() is not None:
                    self.run_failed_to_start()
                return
            self.reader = RunReader(root)
            self.drop_spec()  # il run l'ha già letto: viene prima di events.jsonl
        state = self.reader.update()
        for event in self.reader.last_events:
            self._seen.add(str(event.get("kind")))
            for text, style in lines(event, state):
                self.say(text, style)
        if self.proc is None:  # `watch`: vale quello che dice il log
            awaiting, ended = state.status == "awaiting", state.finished
        else:  # con un processo, solo gli eventi letti da quando è partito
            awaiting = "awaiting_confirmation" in self._seen
            ended = "pipeline_end" in self._seen
        if awaiting:
            self.stop_polling()
            self.awaiting(root)
        elif ended:
            self.stop_polling()
            self.finished(root, state)
        elif self.proc is not None and self.proc.poll() is not None:
            state = self.reader.update()  # le ultime righe scritte prima di uscire
            for event in self.reader.last_events:
                self._seen.add(str(event.get("kind")))
                for text, style in lines(event, state):
                    self.say(text, style)
            self.stop_polling()
            if "pipeline_end" in self._seen:
                self.finished(root, state)
            else:
                self.say("Il run si è interrotto prima della fine.", "red")
                self.show_log_tail()
                self.finished(root, state, interrupted=True)
        else:
            live = self.query_one("#live", Static)
            live.update(Text(live_line(state, datetime.now(UTC)), style="yellow"))

    def drop_spec(self) -> None:
        if self.spec_file is not None:
            self.spec_file.unlink(missing_ok=True)
            self.spec_file = None

    def drop_log(self) -> None:
        if self._run_log is not None:
            self._run_log.unlink(missing_ok=True)
            self._run_log = None

    def stop_polling(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.query_one("#live", Static).display = False

    def show_log_tail(self) -> None:
        if self._run_log is None or not self._run_log.is_file():
            return
        text = self._run_log.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines()[-LOG_TAIL:]:
            self.say(line, "dim")

    def run_failed_to_start(self) -> None:
        self.stop_polling()
        self.say("Il run non è partito. Ecco cosa ha detto:", "red")
        self.show_log_tail()
        self.drop_log()
        self.drop_spec()
        self.run_code = self.proc.poll() if self.proc else None
        self.menu("result", "Il run non è partito", [
            ("home_", "Torna alla home", "", None),
            ("model", "Scegli un altro modello", "se il problema è il modello", None),
        ])  # fmt: skip

    def finished(self, root: Path, state: Any, interrupted: bool = False) -> None:
        self.say("")
        for text, style in result_card(root, state, interrupted=interrupted):
            self.say(text, style)
        self.drop_log()
        if self.proc is not None:
            self.run_code = self.proc.poll()
        if self._view != "live":  # l'utente è altrove (Analisi passate, Modello…): non lo si sposta
            self.say(f"Analisi {root.name} finita: la scheda è qui sopra.", "dim")
            return
        self.current = summary(root)
        items = []
        if (root / "artifacts" / "report.html").is_file():
            items.append(("report", "Apri il report", "nel browser", None))
        items += [("files", "File dell'analisi", "script, metriche, dati preparati", None),
                  ("web", "Guarda l'ufficio", "gli omini al lavoro, nel browser", None),
                  ("new", "Nuova analisi", "", None),
                  ("home_", "Torna alla home", "", None)]  # fmt: skip
        self.menu("result", f"Analisi {root.name}", items)

    def awaiting(self, root: Path) -> None:
        self.say("Modello remoto: prima di inviare i dati controlla il mascheramento.", "bold")
        try:
            ingest = load_ingest(Run(root))
        except (OSError, ValueError):
            ingest = None
        for line in privacy_lines(ingest) if ingest else []:
            self.say(f"  - {line}")
        self.menu("awaiting", "Confermi il mascheramento?", [
            ("confirm", "Conferma e prosegui", "i dati mascherati vanno al modello remoto", None),
            ("home_", "Ferma qui", "niente esce dal computer", None),
        ])  # fmt: skip

    def do_confirm(self, value: Any) -> None:
        assert self.run_root is not None
        self.start_run(["resume", "--run", str(self.run_root), "--confirm-pii"])

    def do_web(self, value: Any) -> None:
        self.cmd_web("")

    def ask_stop(self) -> None:
        self.menu("stop", "Fermare il run?", [
            ("stop_yes", "Sì, fermalo", "lo script in sandbox finisce entro il suo tempo massimo",
             None),
            ("stop_no", "No, continua", "", None),
        ])  # fmt: skip

    def do_stop_yes(self, value: Any) -> None:
        if self.running():
            assert self.proc is not None
            try:
                os.killpg(
                    self.proc.pid, signal.SIGTERM
                )  # capo di una sessione a sé: anche gli script
            except ProcessLookupError:
                pass
            self.say("Run fermato.", "red")

    def do_stop_no(self, value: Any) -> None:
        self._view = "live"
        self.query_one("#menu", OptionList).clear_options()
        self._items = []

    def on_unmount(self) -> None:
        if self.running():
            self.left_running, self.left_log = self.run_root, self._run_log
            if self.reader is not None:  # se il run non è ancora partito, lo YAML gli serve
                self.drop_spec()
        else:
            self.drop_spec()
            self.drop_log()
        if self._view == "awaiting":
            self.left_awaiting = self.run_root
        if self._web is not None and self._web.poll() is None:
            self._web.terminate()  # la pagina vive con l'app; il run no

    # ---------- la casella ----------
    def ask(self, what: str, placeholder: str, password: bool = False, value: str = "") -> None:
        self._asking = what
        prompt = self.query_one("#prompt", Input)
        prompt.password, prompt.placeholder, prompt.value = password, placeholder, value
        prompt.cursor_position = len(value)
        prompt.focus()
        self.say(placeholder, "bold")
        self.status(HINTS["ask"])

    def end_asking(self) -> None:
        self._asking = None
        prompt = self.query_one("#prompt", Input)
        prompt.password, prompt.value, prompt.placeholder = False, "", PROMPT

    def on_key(self, event: Key) -> None:
        """`/` dal menu porta nella casella; tab nella casella completa il comando."""
        prompt = self.query_one("#prompt", Input)
        if event.character == "/" and self.focused is not prompt:
            prompt.focus()
            prompt.value = "/"
            prompt.cursor_position = 1
            event.stop()
        elif event.key == "tab" and self.focused is prompt:
            if prompt._suggestion:  # il completamento proposto, come con →
                prompt.value = prompt._suggestion
                prompt.cursor_position = len(prompt.value)
            event.stop()
            event.prevent_default()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if self._asking:
            self.answer(self._asking, text)
            return
        event.input.value = ""
        if text:
            self.say(f"> {text}", "dim")
        if not text.startswith("/"):
            self.say(HINT)
            return
        found = parse(text)
        if found is None:
            self.say(f"Comando sconosciuto: {text.split()[0]}. {HINT}")
            return
        command, arg = found
        getattr(self, "cmd_" + command.name[1:])(arg)

    def answer(self, what: str, text: str) -> None:
        if what == "url":
            if not text:
                self.say("Serve l'indirizzo del server, es. http://127.0.0.1:8000/v1")
                return
            self.say(f"> {text}", "dim")
            self._choice["base_url"] = text
            self.end_asking()
            self.after_url()
        elif what == "key":
            p = self._choice["provider"]
            keep = p == current_provider() and os.environ.get("KDD_API_KEY")
            if not text and p in CLOUD and not keep:
                self.say("Serve la chiave API: senza, il fornitore non risponde.")
                return
            self.say("> " + ("•" * 8 if text else "(chiave invariata)"), "dim")
            self._choice["api_key"] = text
            self.end_asking()
            self.fetch_models()
        elif what == "model":
            if not text:
                self.say("Serve il nome del modello, come lo indica il fornitore.")
                return
            self.say(f"> {text}", "dim")
            self.end_asking()
            self.save_model(text)
        elif what == "path":
            self.w_path(text)
        elif what == "threshold":
            self.w_threshold_answer(text)
        elif what in ("cost_fp", "cost_fn"):
            self.w_cost_answer(what, text)
        elif what == "goal":
            if not text:
                self.say("Serve l'obiettivo: cosa prevedere e con quale colonna.")
                return
            self.end_asking()
            if self._view == "w_edit":
                self.wizard["edited"] = True
            self.wizard["goal"] = text
            self.w_summary()

    # ---------- i comandi (scorciatoie) ----------
    def cmd_nuova(self, arg: str) -> None:
        self.do_new(arg or None)

    def cmd_runs(self, arg: str) -> None:
        self.do_runs(False)

    def cmd_modello(self, arg: str) -> None:
        self.do_model(None)

    def cmd_file(self, arg: str) -> None:
        self.do_files(None)

    def cmd_aiuto(self, arg: str) -> None:
        self.do_help(None)

    def cmd_controlla(self, arg: str) -> None:
        self.do_retry(None)

    def cmd_report(self, arg: str) -> None:
        if self.current and (self.current.root / "artifacts" / "report.html").is_file():
            self.do_report(None)
        else:
            self.say("Prima scegli un'analisi con il report in Analisi passate.")

    def cmd_web(self, arg: str) -> None:
        """L'ufficio con gli omini nel browser (O.3), per il run in corso o quello scelto."""
        root = self.run_root or (self.current.root if self.current else None)
        if root is None:
            self.say("Prima scegli un'analisi in Analisi passate, oppure avviane una nuova.")
            return
        alive = self._web is not None and self._web.poll() is None
        if self._web_address and alive:
            self.open_office(root)
            return
        if alive:
            self.say("Sto aprendo la pagina locale: un momento.")
            return
        self._web_address = None
        self.say("Apro la pagina locale…", "dim")
        try:
            self._web = self.web_launcher(["ui", "--no-browser", "--runs-dir",
                                           str(self.runs_dir.resolve())])  # fmt: skip
        except OSError as e:
            self._web = None
            self.say(f"La pagina locale non è partita ({e}): prova uv run python cli.py ui", "red")
            return
        web = self._web

        def first_line() -> str:
            return web.stdout.readline() if web.stdout else ""

        def done(result: Any) -> None:
            found = ADDRESS.search(result) if isinstance(result, str) else None
            if not found:
                self.say("La pagina locale non è partita: prova uv run python cli.py ui", "red")
                return
            self._web_address = (found.group(1), found.group(2))
            self.open_office(root)

        self.background(first_line, done)

    def open_office(self, root: Path) -> None:
        assert self._web_address is not None
        base, token = self._web_address
        url = f"{base}/run/{root.name}/office?t={token}"
        webbrowser.open(url)
        self.say(f"Ufficio aperto nel browser: {base}/run/{root.name}/office", "dim")

    def cmd_stop(self, arg: str) -> None:
        if self.running():
            self.ask_stop()
        else:
            self.say("Nessun run in corso da fermare.")

    def cmd_esci(self, arg: str) -> None:
        self.exit()

    # ---------- tasti ----------
    def action_interrupt(self) -> None:
        if self.running():
            self.ask_stop()
            return
        now = time.monotonic()
        if now - self._ctrl_c_at < CTRL_C_S:
            self.exit()
            return
        self._ctrl_c_at = now
        self.say("ctrl-c di nuovo per uscire", "yellow")
