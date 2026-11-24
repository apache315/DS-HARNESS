"""Vista dal vivo di un run nel terminale (CLI dal vivo, C.2): disegna un `RunState` con Rich.

Solo lettura: lo stato viene da `run_state.RunReader`, i file si leggono con un tetto e dei dati si
mostrano solo nome e dimensione. Il testo che viene da agenti e dati passa da `printable`: una
sequenza di controllo del terminale potrebbe nascondere testo o cambiare il titolo della finestra.
Il ciclo con i tasti sta in `follow`; il run gira in un altro processo e chiudere la vista non lo
ferma. Piano: docs/PIANO_CLI.md, sezioni 3 e 4.
"""

import os
import re
import select
import signal
import subprocess
import sys
import termios
import time
import tty
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from harness.run_state import RunReader, RunState

LABEL = {"plan": "PLAN", "prepare": "PREPARE", "model": "MODEL", "evaluate": "EVALUATE",
         "report": "REPORT"}  # fmt: skip
MARK = {"waiting": ("·", "dim"), "running": ("▶", "bold cyan"), "done": ("✓", "green"),
        "failed": ("✗", "red"), "skipped": ("↷", "dim")}  # fmt: skip
OUTCOME = {"approved": ("approvato", "green"), "not_converged": ("non convergente", "yellow"),
           "failed": ("fermato", "red"), "rejected": ("rifiutato all'ingresso", "yellow"),
           "awaiting": ("in attesa della conferma", "yellow"),
           "running": ("in corso", "cyan")}  # fmt: skip
TEXT_FILES = (".json", ".py", ".yaml", ".yml", ".md", ".txt")
PREVIEW_BYTES = 2048
FILES_SHOWN = 12
REFRESH_S = 0.25
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """Via i caratteri di controllo tranne a capo e tabulazione."""
    return CONTROL.sub("", text)


def _it(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def _size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB".replace(".", ",")
    return f"{n / 1024 / 1024:.1f} MB".replace(".", ",")


def _clock(seconds: float) -> str:
    m, s = divmod(int(max(seconds, 0)), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m:02d}:{s:02d}"


def _since(start: datetime | None, now: datetime) -> float:
    return (now - start).total_seconds() if start else 0.0


def file_preview(root: Path, rel: str) -> str:
    """Le prime righe di un file di testo del run, mai di una tabella di dati."""
    path = root / rel
    if path.suffix.lower() not in TEXT_FILES:
        return "dati: si mostrano solo nome e dimensione"
    try:
        with path.open("rb") as f:
            head = f.read(PREVIEW_BYTES)
    except OSError:
        return ""
    text = printable(head.decode("utf-8", errors="replace"))
    return text + ("\n…" if path.stat().st_size > PREVIEW_BYTES else "")


def _stages(state: RunState, now: datetime) -> Table:
    out = Table.grid(padding=(0, 1))
    out.add_column(no_wrap=True, min_width=1)
    out.add_column(no_wrap=True, min_width=8)
    out.add_column(no_wrap=True, justify="right")
    for st in state.stages.values():
        mark, style = MARK.get(st.status, ("?", ""))
        end = st.ended if st.status != "running" else now
        took = f"{_since(st.started, end):.0f} s" if st.started else ""
        info = f"{st.steps} step · {_it(st.tokens)} t" if state.finished and st.steps else took
        out.add_row(Text(mark, style=style), Text(LABEL.get(st.name, st.name.upper()), style=style),
                    Text(info))  # fmt: skip
    return out


def _work(state: RunState, now: datetime) -> Text:
    out = Text()
    if state.finished:
        label, style = OUTCOME.get(state.status, (state.status, ""))
        out.append(f"Esito: {label}\n", style=f"bold {style}")
        if state.result:
            r = state.result
            lo, hi = r["ci"]
            ci = f" [{lo:.3f}-{hi:.3f}]".replace(".", ",") if lo is not None else ""
            out.append(printable(f"{r['model']} · {r['metric']} {r['value']:.3f}".replace(".", ",")
                                 + ci) + "\n")  # fmt: skip
        if state.stopped_at:
            out.append(f"fermato in {LABEL.get(state.stopped_at, state.stopped_at)}\n")
        report = state.root / "artifacts" / "report.html"
        if report.is_file():
            out.append("report: artifacts/report.html (r per aprirlo)\n")
        return out
    if state.agent:
        cap = f" di {state.max_steps}" if state.max_steps else ""
        # Lo step si conta a chiamata finita: durante la prima si mostra 1, non 0.
        out.append(f"{state.agent} · step {max(state.step, 1)}{cap}\n", style="bold")
    for t in state.tools[-3:]:
        out.append("✓ " if t.ok else "✗ ", style="green" if t.ok else "red")
        out.append(printable(f"{t.tool} {t.target}") + f"  {t.duration_s:.1f} s\n")
    script = state.script
    if script and not script.finished:
        cap = f" (max {script.timeout_s} s)" if script.timeout_s else ""
        out.append("▶ ", style="bold cyan")
        out.append(printable(f"{script.script} in esecuzione da "
                             f"{_since(script.started, now):.0f} s{cap}") + "\n")  # fmt: skip
    elif state.agent and state.last_event:
        out.append(f"… il modello pensa da {_since(state.last_event, now):.0f} s\n", style="dim")
    checked = [s for s in state.stages.values() if s.status == "done" and s.checks_total]
    if checked:
        last = checked[-1]
        out.append(f"\nVerifiche di {LABEL.get(last.name, last.name)}: {last.checks_ok} su "
                   f"{last.checks_total}\n")  # fmt: skip
    return out


def _files(state: RunState, selected: int | None) -> RenderableType:
    out = Table.grid(padding=(0, 1))
    out.add_column(overflow="ellipsis", no_wrap=True)
    out.add_column(no_wrap=True, justify="right")
    shown = state.files[-FILES_SHOWN:]
    folder = None
    for i, (rel, size) in enumerate(shown):
        head, _, name = rel.partition("/")
        if head != folder:
            folder = head
            out.add_row(Text(f"{head}/", style="bold"), Text(""))
        style = "reverse" if selected is not None and i == selected % len(shown) else ""
        out.add_row(Text("  " + printable(name), style=style), Text(_size(size), style="dim"))
    if selected is None or not shown:
        return out
    rel = shown[selected % len(shown)][0]
    return Group(out, Text("\n" + file_preview(state.root, rel), style="dim"))


def render(state: RunState, now: datetime, selected: int | None = None) -> RenderableType:
    """La schermata: fasi, lavoro in corso o risultato, file; in alto tempo, token e costo."""
    end = now if not state.finished else (state.last_event or now)
    cost = state.cost_usd
    money = f"{cost:.2f} $".replace(".", ",") if cost is not None else "costo n/d"
    title = printable(f"kdd-agents · {state.data or state.root.name}")
    head = (
        f"{_clock(_since(state.started, end))} · {_it(state.input_tokens + state.output_tokens)} "
        f"token · {money}"
    )
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(width=30, no_wrap=True)  # fasi: una riga ciascuna
    grid.add_column(ratio=5)
    grid.add_column(ratio=4, min_width=28)
    middle = "Lavoro" if not state.finished else "Risultato"
    grid.add_row(*(Text(t, style="bold") for t in ("Fasi", middle, "File")))
    grid.add_row(_stages(state, now), _work(state, now), _files(state, selected))
    keys = "r apre il report · f mostra un file (di nuovo f: il successivo) · q esci"
    keys += "" if state.finished else " (il run continua)"
    return Panel(Group(grid, Text(keys, style="dim")), title=title, subtitle=head,
                 subtitle_align="right", title_align="left")  # fmt: skip


@contextmanager
def keys() -> Iterator[Callable[[float], str | None]]:
    """Un tasto alla volta senza Invio (termios), con un'attesa massima."""
    if not sys.stdin.isatty():
        yield lambda timeout: (time.sleep(timeout), None)[1]
        return
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)

        def read(timeout: float) -> str | None:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
            return sys.stdin.read(1) if ready else None

        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def stop_run(proc: subprocess.Popen) -> None:
    """Ferma il run e i suoi script: il processo è capo di una sessione a sé."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def follow(
    root: Path,
    proc: subprocess.Popen | None = None,
    console: Console | None = None,
    getkey: Callable[[float], str | None] | None = None,
    ask: Callable[[str], str] = input,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    stay: bool = False,
) -> str:
    """Segue il run fino alla fine, a `q` o a Ctrl-C. Restituisce come è finita la vista.

    `finished` (run concluso), `left` (vista chiusa, il run continua), `stopped` (run fermato).
    Con `stay` (`cli.py watch`) a run finito resta aperta fino a `q`, per usare `r` e `f`.
    """
    from rich.live import Live

    console = console or Console()
    reader, selected = RunReader(root), None
    with keys() if getkey is None else _given(getkey) as read:
        with Live(console=console, refresh_per_second=4, transient=False) as live:
            try:
                while True:
                    state = reader.update()
                    done = state.finished or (proc is not None and proc.poll() is not None)
                    live.update(render(state, clock(), selected))
                    if done and not stay:
                        live.update(render(reader.update(), clock(), selected))
                        return "finished"
                    key = read(REFRESH_S)
                    if key == "q":
                        return "finished" if done else "left"
                    if key == "f":
                        selected = 0 if selected is None else selected + 1
                    if key == "r" and (report := root / "artifacts" / "report.html").is_file():
                        webbrowser.open(report.resolve().as_uri())
            except KeyboardInterrupt:
                if proc is None or proc.poll() is not None:
                    return "left"
                live.stop()
                if ask("\nFermare anche il run? [s/N] ").strip().lower() in ("s", "si", "sì"):
                    stop_run(proc)
                    return "stopped"
                return "left"


@contextmanager
def _given(getkey: Callable[[float], str | None]) -> Iterator[Callable[[float], str | None]]:
    yield getkey
