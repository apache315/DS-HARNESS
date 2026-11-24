"""L'app nel terminale (docs/PIANO_APP.md): un menu, il nome in grande, una riga per il modello.

Mostra soltanto: i comandi stanno in `commands.py`, l'elenco dei run in `runs.py`, i controlli del
modello arrivano come funzione (`run_preflight` in `cli.py`), la scelta del modello usa le regole
della pagina locale (`ui.settings_from`, `ui.write_env`). Tutto il testo va a schermo come `Text`
ripulito da `printable`, mai come markup di Rich: un nome di file con `[b]` resta testo.

Controlli e richieste al server girano in thread a sé (daemon): uscire non li aspetta, e ogni giro
ha un numero, così un risultato vecchio non sovrascrive quello nuovo.
"""

import os
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.events import Key
from textual.suggester import SuggestFromList
from textual.widgets import Input, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from harness.app.banner import logo
from harness.app.commands import COMMANDS, HINT, parse
from harness.app.runs import RunSummary, count_bench, label, list_runs
from harness.live import OUTCOME, file_preview, printable
from harness.live import _size as size_text
from harness.preflight import DEFAULT_BASE_URL, FIX, Check, failed, format_checks, list_models
from harness.run_state import RunReader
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
HINTS = {
    "home": "↑↓ scegli · invio conferma · / scrivi un comando · ctrl-d esce",
    "list": "↑↓ scegli · invio apre · esc torna indietro",
    "ask": "scrivi e premi invio · esc annulla",
}


def _models(url: str, key: str | None) -> list[str] | None:
    return list_models(url, key)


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
    ) -> None:
        super().__init__()
        self.runs_dir, self.checks, self.env_file = runs_dir, checks, env_file
        self.default_model, self.models = default_model, models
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
        yield Input(
            placeholder=PROMPT, id="prompt", select_on_focus=False,  # la "/" del menu resta
            suggester=SuggestFromList([c.name for c in COMMANDS], case_sensitive=True),
        )  # fmt: skip
        yield Static(id="status")

    def on_mount(self) -> None:
        self.query_one("#log", RichLog).can_focus = False
        self.query_one("#problem", Static).display = False
        self.show_banner()
        self.start_checks()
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
        if self.ready is None:
            self.say("Sto ancora controllando il modello: un momento.")
        elif not self.ready:
            why = failed(self.last_checks)[0].detail
            self.say(f"Il modello non è pronto: {why}. Sistema e scegli Riprova.", "red")
        else:
            self.say("La procedura guidata per una nuova analisi arriva nella prossima versione "
                     "(A.2). Per ora: uv run python cli.py run --data … --goal …")  # fmt: skip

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
        items = [("files", "File del run", "script, metriche, report; invio per l'anteprima", None)]
        if (s.root / "artifacts" / "report.html").is_file():
            items.append(("report", "Apri il report", "nel browser", None))
        items.append(("home_", "Torna alla home", "", None))
        self.menu("run", f"Analisi {s.run_id}", items)
        outcome = OUTCOME.get(s.status, (s.status, ""))[0]
        self.status(f"{s.run_id} · {outcome} · " + HINTS["list"])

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

    # ---------- la casella ----------
    def ask(self, what: str, placeholder: str, password: bool = False) -> None:
        self._asking = what
        prompt = self.query_one("#prompt", Input)
        prompt.password, prompt.placeholder, prompt.value = password, placeholder, ""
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

    # ---------- i comandi (scorciatoie) ----------
    def cmd_nuova(self, arg: str) -> None:
        self.do_new(arg)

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
        self.say("L'ufficio con gli omini si apre dall'app con il run dentro (A.3); per ora dalla "
                 "pagina locale: uv run python cli.py ui")  # fmt: skip

    def cmd_stop(self, arg: str) -> None:
        self.say("Fermare un run arriva con il run nell'app (A.3).")

    def cmd_esci(self, arg: str) -> None:
        self.exit()

    # ---------- tasti ----------
    def action_interrupt(self) -> None:
        now = time.monotonic()
        if now - self._ctrl_c_at < CTRL_C_S:
            self.exit()
            return
        self._ctrl_c_at = now
        self.say("ctrl-c di nuovo per uscire", "yellow")
