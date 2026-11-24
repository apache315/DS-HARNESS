"""L'app nel terminale (docs/PIANO_APP.md): benvenuto, storico, casella dei comandi, riga di stato.

Mostra soltanto: i comandi stanno in `commands.py`, l'elenco dei run in `runs.py`, i controlli del
modello arrivano come funzione (`run_preflight` in `cli.py`). Tutto il testo va a schermo come
`Text` ripulito da `printable`, mai come markup di Rich: un nome di file con `[b]` resta testo.
"""

import time
from collections.abc import Callable
from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.suggester import SuggestFromList
from textual.widgets import Input, OptionList, RichLog, Static

from harness.app.commands import COMMANDS, HINT, parse
from harness.app.runs import RunSummary, label, list_runs
from harness.live import OUTCOME, file_preview, printable
from harness.live import _size as size_text
from harness.preflight import Check, failed, format_checks
from harness.run_state import RunReader

TIPS = "/nuova per un'analisi · /runs per quelle passate · /aiuto per i comandi"
KEYS = "Tasti: ↑↓ e invio nelle liste · esc chiude una lista · ctrl-c due volte esce · ctrl-d esce"
LATER = "Arriva con il run nell'app (A.3)."
CTRL_C_S = 2.0  # entro quanto il secondo ctrl-c chiude l'app


class KddApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "kdd-agents"
    BINDINGS = [
        Binding("ctrl+d", "quit", "esci", priority=True),
        Binding("ctrl+c", "interrupt", "esci", priority=True),
        Binding("escape", "close_picker", "chiudi", show=False),
    ]

    def __init__(self, runs_dir: Path, checks: Callable[[], list[Check]]) -> None:
        super().__init__()
        self.runs_dir, self.checks = runs_dir, checks
        self.history: list[str] = []
        self.welcome = ""
        self.ready: bool | None = None
        self.last_checks: list[Check] = []
        self.current: RunSummary | None = None
        self.shown_files: list[str] = []
        self._picking: str | None = None  # "runs" o "files" mentre la lista è aperta
        self._runs: list[RunSummary] = []
        self._ctrl_c_at = 0.0

    def compose(self) -> ComposeResult:
        yield Static(id="welcome")
        yield RichLog(id="log", markup=False, highlight=False, wrap=True)
        yield OptionList(id="picker", markup=False)
        yield Input(
            placeholder="/nuova per un'analisi · /aiuto per i comandi", id="prompt",
            suggester=SuggestFromList([c.name for c in COMMANDS], case_sensitive=True),
        )  # fmt: skip
        yield Static(id="status")

    def on_mount(self) -> None:
        self.status("nessun run · /aiuto per i comandi · ctrl-d esce")
        self.query_one("#prompt", Input).focus()
        self.start_checks()

    # ---------- testo a schermo ----------
    def say(self, text: str, style: str = "") -> None:
        """Righe nello storico, ripulite; `history` ne tiene una copia in chiaro."""
        log = self.query_one("#log", RichLog)
        for line in str(text).split("\n"):
            clean = printable(line)
            self.history.append(clean)
            log.write(Text(clean, style=style))

    def set_welcome(self, body: str) -> None:
        self.welcome = printable(f"✻ kdd-agents\n{body}\n{TIPS}")
        self.query_one("#welcome", Static).update(Text(self.welcome))

    def status(self, text: str) -> None:
        self.query_one("#status", Static).update(Text(printable(text)))

    # ---------- controlli del modello ----------
    def start_checks(self) -> None:
        self.ready = None
        self.set_welcome("controllo il modello e l'ambiente…")
        self.run_worker(self._run_checks, thread=True, exclusive=True, group="checks")

    def _run_checks(self) -> None:
        try:
            checks = self.checks()
        except Exception as e:  # noqa: BLE001  un controllo rotto non deve chiudere l'app
            checks = [Check("controlli", False, f"non riusciti: {e}")]
        self.call_from_thread(self._checked, checks)

    def _checked(self, checks: list[Check]) -> None:
        self.last_checks = checks
        self.ready = not failed(checks)
        self.set_welcome(format_checks(checks))

    # ---------- casella ----------
    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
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

    def cmd_aiuto(self, arg: str) -> None:
        for c in COMMANDS:
            self.say(" ".join(x for x in (c.name, c.args) if x) + " — " + c.help)
        self.say(KEYS)

    def cmd_controlla(self, arg: str) -> None:
        self.say("Rifaccio i controlli del modello e dell'ambiente…")
        self.start_checks()

    def cmd_nuova(self, arg: str) -> None:
        if self.ready is None:
            self.say("Sto ancora controllando il modello…")
        elif not self.ready:
            why = failed(self.last_checks)[0].detail
            self.say(f"Il modello non è pronto: {why}. Sistema e scrivi /controlla.", "red")
        else:
            self.say("La procedura guidata arriva nella prossima versione (A.2).")

    def cmd_runs(self, arg: str) -> None:
        self._runs = list_runs(self.runs_dir)
        if not self._runs:
            self.say(f"Nessun run in {self.runs_dir}: /nuova per il primo.")
            return
        self.open_picker("runs", [label(s) for s in self._runs])

    def cmd_file(self, arg: str) -> None:
        if self.current is None:
            self.say("Prima scegli un run con /runs.")
            return
        files = RunReader(self.current.root).update().files
        if not files:
            self.say("Il run non ha ancora file.")
            return
        self.shown_files = [rel for rel, _ in files]
        self.open_picker("files", [f"{rel} · {size_text(n)}" for rel, n in files])

    # ---------- liste da scegliere ----------
    def open_picker(self, kind: str, labels: list[str]) -> None:
        picker = self.query_one("#picker", OptionList)
        picker.clear_options()
        picker.add_options([printable(x) for x in labels])
        picker.highlighted = 0
        picker.display = True
        picker.focus()
        self._picking = kind
        self.say("↑↓ scegli · invio apre · esc chiude", "dim")

    def action_close_picker(self) -> None:
        picker = self.query_one("#picker", OptionList)
        picker.display = False
        self._picking = None
        self.query_one("#prompt", Input).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        kind, index = self._picking, event.option_index
        self.action_close_picker()
        if kind == "runs":
            self.choose_run(self._runs[index])
        elif kind == "files":
            rel = self.shown_files[index]
            self.say(rel, "bold")
            self.say(file_preview(self.current.root, rel))

    def choose_run(self, s: RunSummary) -> None:
        self.current = s
        self.say(f"Run {s.run_id}: {s.goal or 'obiettivo non registrato'}", "bold")
        self.say(label(s))
        self.say("/file per i suoi file", "dim")
        outcome = OUTCOME.get(s.status, (s.status, ""))[0]
        self.status(f"run {s.run_id} · {outcome} · /file per i file · ctrl-d esce")

    def cmd_report(self, arg: str) -> None:
        self.say(LATER)

    def cmd_web(self, arg: str) -> None:
        self.say(LATER)

    def cmd_stop(self, arg: str) -> None:
        self.say(LATER)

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
