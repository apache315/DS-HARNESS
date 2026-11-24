"""Il run dentro l'app (docs/PIANO_APP.md, A.3): storico, riga viva, scheda del risultato."""

import json
from datetime import UTC, datetime

import pytest

from harness.app.transcript import lines, live_line, result_card
from harness.run_state import RunReader, RunState, ScriptView, StageView, ToolView
from tests.test_run_state import lines_of, recorded  # noqa: F401  fixture del run registrato

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def logs_in_the_test_folder(tmp_path, monkeypatch):
    """I log temporanei dei run (anche quelli tenuti apposta) nella cartella del test."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def replay(recorded, tmp_path):  # noqa: F811
    """Il run registrato riletto evento per evento: le righe dello storico, in ordine."""
    copy = tmp_path / "run"
    copy.mkdir()
    reader, out = RunReader(copy), []
    for line in lines_of(recorded):
        with (copy / "events.jsonl").open("ab") as f:
            f.write(line)
        state = reader.update()
        for event in reader.last_events:
            out += [text for text, _ in lines(event, state)]
    return out


def test_every_stage_tool_and_script_appears_once_in_order(recorded, tmp_path):  # noqa: F811
    """Criterio 5: lo storico dice il vero."""
    out = replay(recorded, tmp_path)
    events = [json.loads(x) for x in lines_of(recorded)]
    starts = [e["stage"] for e in events if e["kind"] == "stage_start"]
    shown = [x.split(" · ")[0].split()[-1] for x in out if x.startswith(("▶ ", "↺ "))]
    assert shown == [s.upper() for s in starts]
    tools = [e for e in events if e["kind"] == "tool_call"]
    assert sum(1 for x in out if x.lstrip().startswith("⏺ ") and "sandbox" not in x) == len(tools)
    scripts = [e["script"] if e["kind"] == "script_run" else "scripts/importanza.py"
               for e in events if e["kind"] in ("script_run", "importance")]  # fmt: skip
    shown = [x.split("⏺ sandbox · ")[1].split()[0] for x in out if "⏺ sandbox · " in x]
    assert shown == scripts  # anche lo script dell'harness (AF.3), una volta e in ordine
    ends = [x for x in out if x.startswith(("✓ ", "✗ "))]
    assert len(ends) == sum(1 for e in events if e["kind"] == "stage_end")


def test_the_result_card_matches_metrics_json(recorded):  # noqa: F811
    state = RunReader(recorded).update()
    card = "\n".join(text for text, _ in result_card(recorded, state))
    metrics = json.loads((recorded / "artifacts" / "metrics.json").read_text())
    value = f"{metrics['test']['value']:.3f}".replace(".", ",")
    low = f"{metrics['test']['ci_low']:.3f}".replace(".", ",")
    assert "Approvato" in card and value in card and low in card
    assert metrics["best_model"] in card and "baseline" in card


def test_live_line_says_who_thinks_or_what_runs(tmp_path):
    later = datetime(2026, 11, 24, 12, 0, 12, tzinfo=UTC)
    stage = StageView(name="prepare", status="running", agent="data_engineer", started=NOW,
                      input_tokens=16000, output_tokens=640)  # fmt: skip
    state = RunState(root=tmp_path, agent="data_engineer", stage="prepare", step=3, max_steps=25,
                     started=NOW, last_event=NOW, stages={"prepare": stage})  # fmt: skip
    assert live_line(state, later) == "✻ Data Engineer pensa… 12 s · step 3 di 25 · 16.640 token"
    state.script = ScriptView(script="scripts/prepara.py", started=NOW, timeout_s=62)
    assert live_line(state, later).startswith("▶ sandbox · scripts/prepara.py 12 s di max 62")


def test_text_from_the_run_is_cleaned(tmp_path):
    evil = "\x1b]0;titolo\x07x"
    state = RunState(root=tmp_path, agent="planner", stage="plan",
                     tools=[ToolView(tool="write_file", target=evil, ok=True, duration_s=0.1,
                                     preview="", seq=1)])  # fmt: skip
    event = {"kind": "tool_call", "tool": "write_file", "args": {"path": evil}, "ok": True,
             "duration_s": 0.1}  # fmt: skip
    text = " ".join(t for t, _ in lines(event, state))
    assert "\x1b" not in text and "\x07" not in text and "titolo" in text


# ---------- il run nell'app, con un lanciatore finto ----------
import asyncio  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

from harness.app.app import KddApp  # noqa: E402
from tests.test_app import OK, clean_env  # noqa: E402

REPLAY = """
import pathlib, shutil, sys, time
src, root, stop = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
root.mkdir(parents=True, exist_ok=True)
for name in ("artifacts", "scripts"):
    shutil.copytree(src / name, root / name, dirs_exist_ok=True)
shutil.copy2(src / "run.json", root / "run.json")
for line in (src / "events.jsonl").read_bytes().splitlines(keepends=True):
    with (root / "events.jsonl").open("ab") as f:
        f.write(line)
    time.sleep(0.003)
    if stop and stop.encode() in line:
        time.sleep(600)
shutil.copy2(src / "state.json", root / "state.json")
print("riepilogo del run")
"""


class Launcher:
    """Registra gli argomenti; il processo riscrive il run registrato nella cartella del run."""

    def __init__(self, source, runs, stop="", script=None):
        self.recorded, self.runs, self.stop, self.script = source, runs, stop, script
        self.calls, self.procs = [], []

    def __call__(self, argv, log):
        self.calls.append(argv)
        if "--run" in argv:  # resume
            root = __import__("pathlib").Path(argv[argv.index("--run") + 1])
        else:
            root = self.runs / argv[argv.index("--run-id") + 1]
        code = self.script or REPLAY
        args = [sys.executable, "-c", code, str(self.recorded), str(root), self.stop]
        with open(log, "wb") as out:
            proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
        self.procs.append(proc)
        return proc


async def until(pilot, check, timeout=15.0):
    end = time.monotonic() + timeout
    while not check() and time.monotonic() < end:
        await pilot.pause(0.05)


def run_in_app(tmp_path, launcher, keys=(), wait=lambda app: app._view == "result", **kw):
    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env", launcher=launcher,
                     **kw)  # fmt: skip
        async with app.run_test(size=(110, 40)) as pilot:
            await until(pilot, lambda: wait(app))
            for key in keys:
                await pilot.press(key)
                await pilot.pause(0.1)
            await pilot.pause(0.3)
            return app, app.menu_labels(), app.is_running

    return asyncio.run(go())


ARGV = ["run", "--data", "dati.csv", "--goal=Prevedi esito = bad."]


def test_the_run_is_followed_in_the_app_and_ends_with_the_card(recorded, tmp_path, monkeypatch):  # noqa: F811
    clean_env(monkeypatch)
    launcher = Launcher(recorded, tmp_path / "runs")
    app, menu, _ = run_in_app(tmp_path, launcher, follow=ARGV)
    argv = launcher.calls[0]
    assert argv[:4] == ARGV and "--no-live" in argv and "--run-id" in argv
    text = "\n".join(app.history)
    assert "▶ PLAN · Planner" in text and "✓ REPORT" in text and "Approvato" in text
    assert [m.split("  ")[0] for m in menu][:3] == ["Apri il report", "File dell'analisi",
                                                     "Guarda l'ufficio"]  # fmt: skip


def test_a_run_that_stops_at_the_checks_shows_the_command_output(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    fail = ("import sys; print('[KO] server: non raggiungibile'); "
            "print('ambiente non pronto'); sys.exit(2)")  # fmt: skip
    launcher = Launcher(None, tmp_path / "runs", script=fail)
    app, menu, _ = run_in_app(tmp_path, launcher, follow=ARGV)
    assert "ambiente non pronto" in app.history and "[KO] server: non raggiungibile" in app.history
    assert menu[0].startswith("Torna alla home")


def test_the_masking_pause_asks_and_resumes_with_confirm(recorded, tmp_path, monkeypatch):  # noqa: F811
    clean_env(monkeypatch)
    pause = recorded.parent / "pausa"
    if not pause.exists():
        __import__("shutil").copytree(recorded, pause)
        lines = (recorded / "events.jsonl").read_text().splitlines()
        first = [x for x in lines if '"stage_start"' not in x][:2]
        first.append('{"kind": "awaiting_confirmation", "ts": "2026-11-24T10:00:01+00:00"}')
        (pause / "events.jsonl").write_text("\n".join(first) + "\n")
        (pause / "state.json").write_text('{"status": "awaiting_confirmation", "stages": {}}')
    launcher = Launcher(pause, tmp_path / "runs")
    app, menu, _ = run_in_app(tmp_path, launcher, keys=["enter"], follow=ARGV,
                              wait=lambda app: app._view == "awaiting")  # fmt: skip
    assert any("mascheramento" in line for line in app.history)
    assert launcher.calls[1][0] == "resume" and launcher.calls[1][3] == "--confirm-pii"


def test_stop_asks_then_stops_the_run(recorded, tmp_path, monkeypatch):  # noqa: F811
    clean_env(monkeypatch)
    launcher = Launcher(recorded, tmp_path / "runs", stop='"stage_start"')
    app, menu, _ = run_in_app(tmp_path, launcher, keys=["ctrl+c", "enter"], follow=ARGV,
                              wait=lambda app: app.reader is not None)  # fmt: skip
    proc = launcher.procs[0]
    proc.wait(timeout=5)
    assert proc.returncode is not None and any("fermato" in line.lower() for line in app.history)


def test_leaving_the_app_leaves_the_run_running(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Criterio 6: chiudere l'app non ferma il run."""
    clean_env(monkeypatch)
    launcher = Launcher(recorded, tmp_path / "runs", stop='"stage_start"')
    app, _, alive = run_in_app(tmp_path, launcher, keys=["ctrl+d"], follow=ARGV,
                               wait=lambda app: app.reader is not None)  # fmt: skip
    proc = launcher.procs[0]
    try:
        assert not alive and proc.poll() is None and app.left_running is not None
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


# ---------- /web: l'ufficio con gli omini (O.3) ----------
import io  # noqa: E402

import harness.app.app as app_module  # noqa: E402


class FakeWeb:
    """La pagina locale finta: stampa il suo indirizzo come `cli.py ui`."""

    def __init__(self):
        self.stdout = io.StringIO("pagina: http://127.0.0.1:5555/?t=tok-1\n(Ctrl+C per fermarla)\n")
        self.pid, self.terminated = 0, False

    def poll(self):
        return 1 if self.terminated else None

    def terminate(self):
        self.terminated = True


def test_web_opens_the_office_of_the_run(recorded, tmp_path, monkeypatch):  # noqa: F811
    clean_env(monkeypatch)
    opened, web = [], FakeWeb()
    monkeypatch.setattr(app_module.webbrowser, "open", lambda url: opened.append(url))
    launcher = Launcher(recorded, tmp_path / "runs")

    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env", launcher=launcher,
                     follow=ARGV, web_launcher=lambda argv: web)  # fmt: skip
        async with app.run_test(size=(110, 40)) as pilot:
            await until(pilot, lambda: app._view == "result")
            await pilot.press("down", "down", "enter")  # Guarda l'ufficio
            await until(pilot, lambda: bool(opened))
            return app

    app = asyncio.run(go())
    run_id = app.run_root.name
    assert opened == [f"http://127.0.0.1:5555/run/{run_id}/office?t=tok-1"]
    assert web.terminated  # la pagina si chiude con l'app


def test_web_without_a_run_says_what_to_do(tmp_path, monkeypatch):
    clean_env(monkeypatch)

    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env")
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            for key in [*"/web", "enter"]:
                await pilot.press(key)
            await pilot.pause()
            return app.history

    assert any("Prima scegli un'analisi" in line for line in asyncio.run(go()))


def test_watch_on_a_finished_run_shows_the_card_without_a_process(recorded, tmp_path, monkeypatch):  # noqa: F811
    clean_env(monkeypatch)
    app, menu, _ = run_in_app(tmp_path, Launcher(None, tmp_path), watch=recorded)
    assert any("Approvato" in line for line in app.history) and app.proc is None


# ---------- correzioni della revisione di A.3 ----------
def test_after_confirm_the_resumed_run_is_followed_not_the_old_pause(
    recorded,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """Revisione, punto 1: la ripresa non deve rileggere la pausa vecchia e fermarsi lì."""
    clean_env(monkeypatch)
    runs = tmp_path / "runs"
    root = runs / "20261124-120000-pausa"
    root.mkdir(parents=True)
    events = (recorded / "events.jsonl").read_text().splitlines()
    pause = [*events[:2], '{"kind": "awaiting_confirmation", "ts": "2026-11-24T10:00:01+00:00"}']
    (root / "events.jsonl").write_text("\n".join(pause) + "\n")
    (root / "state.json").write_text('{"status": "awaiting_confirmation", "stages": {}}')
    resume = """
import pathlib, shutil, sys, time
src, root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
time.sleep(0.5)  # controlli e ingresso prima di scrivere
for name in ("artifacts", "scripts"):
    shutil.copytree(src / name, root / name, dirs_exist_ok=True)
for line in (src / "events.jsonl").read_bytes().splitlines(keepends=True)[2:]:
    with (root / "events.jsonl").open("ab") as f:
        f.write(line)
shutil.copy2(src / "state.json", root / "state.json")
"""
    launcher = Launcher(recorded, runs, script=resume)
    app, menu, _ = run_in_app(tmp_path, launcher, follow=["resume", "--run", str(root)],
                              follow_root=root)  # fmt: skip
    assert app._view == "result" and any("Approvato" in line for line in app.history)
    assert len(launcher.calls) == 1


def test_runs_dir_and_run_equals_form_come_from_the_parser(tmp_path, monkeypatch):
    """Revisione, punti 2 e 3: la cartella del run viene da argparse, non da una ricerca in argv."""
    import cli

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    opened = []
    monkeypatch.setattr(KddApp, "run", lambda self: opened.append(self))
    other = tmp_path / "altrove"
    cli.main(["run", "--data", "x.csv", "--goal", "g", "--runs-dir", str(other), "--run-id", "r1"])
    assert opened[-1]._follow_root == other / "r1" and opened[-1].runs_dir == other
    cli.main(["resume", f"--run={tmp_path / 'r2'}"])
    assert opened[-1]._follow_root == tmp_path / "r2" and "--run-id" not in opened[-1]._follow


def test_escape_on_a_past_run_goes_back_to_the_list(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Revisione, punto 4."""
    clean_env(monkeypatch)
    runs = tmp_path / "runs"
    __import__("shutil").copytree(recorded, runs / "20261124-101451-5cbc")

    async def go():
        app = KddApp(runs, lambda: OK, env_file=tmp_path / ".env")
        async with app.run_test(size=(110, 40)) as pilot:
            await until(pilot, lambda: app.ready is not None)
            await pilot.pause(0.2)
            for key in ["down", "enter", "enter", "escape"]:
                await pilot.press(key)
                await pilot.pause(0.2)
            return app._view

    assert asyncio.run(go()) == "runs"


def test_the_run_log_is_removed_when_the_run_ends(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Revisione, punto 5: nessun log lasciato nella cartella temporanea."""
    clean_env(monkeypatch)
    launcher = Launcher(recorded, tmp_path / "runs")
    app, _, _ = run_in_app(tmp_path, launcher, follow=ARGV)
    assert app._run_log is None or not app._run_log.exists()


def test_a_second_run_is_refused_while_one_is_running(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Revisione, punto 6."""
    clean_env(monkeypatch)
    launcher = Launcher(recorded, tmp_path / "runs", stop='"stage_start"')
    app, _, _ = run_in_app(tmp_path, launcher, keys=[*"/nuova", "enter"], follow=ARGV,
                           wait=lambda app: app.reader is not None)  # fmt: skip
    try:
        assert len(launcher.calls) == 1
        assert any("già un run in corso" in line for line in app.history)
    finally:
        os.killpg(launcher.procs[0].pid, signal.SIGKILL)
        launcher.procs[0].wait()


def test_a_stopped_run_ends_with_interrupted_not_in_corso(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Revisione, punto 8."""
    clean_env(monkeypatch)
    launcher = Launcher(recorded, tmp_path / "runs", stop='"stage_start"')
    app, _, _ = run_in_app(tmp_path, launcher, keys=["ctrl+c", "enter"], follow=ARGV,
                           wait=lambda app: app.reader is not None)  # fmt: skip

    launcher.procs[0].wait(timeout=5)
    text = "\n".join(app.history)
    assert "In corso ·" not in text


def test_esci_and_ctrl_c_no_leave_the_run_running(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Criterio 6, revisione punto 15: anche /esci e ctrl-c con "No"."""
    clean_env(monkeypatch)
    for keys in ([*"/esci", "enter"], ["ctrl+c", "down", "enter"]):
        launcher = Launcher(recorded, tmp_path / "runs", stop='"stage_start"')
        app, _, alive = run_in_app(tmp_path, launcher, keys=keys, follow=ARGV,
                                   wait=lambda app: app.reader is not None)  # fmt: skip
        proc = launcher.procs[0]
        try:
            assert proc.poll() is None
        finally:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def test_a_run_still_going_can_be_followed_from_past_runs(recorded, tmp_path, monkeypatch):  # noqa: F811
    """Revisione, punto 11: da Analisi passate si segue un run ancora in corso."""
    clean_env(monkeypatch)
    runs = tmp_path / "runs"
    root = runs / "20261124-130000-vivo"
    root.mkdir(parents=True)
    (root / "run.json").write_text('{"input": {"file": "dati.csv"}}')
    head = (recorded / "events.jsonl").read_text().splitlines()[:6]
    (root / "events.jsonl").write_text("\n".join(head) + "\n")

    async def go():
        app = KddApp(runs, lambda: OK, env_file=tmp_path / ".env")
        async with app.run_test(size=(110, 40)) as pilot:
            await until(pilot, lambda: app.ready is not None)
            await pilot.pause(0.2)
            for key in ["down", "enter", "enter"]:
                await pilot.press(key)
                await pilot.pause(0.2)
            labels = app.menu_labels()
            await pilot.press("enter")  # Segui il run
            await pilot.pause(0.3)
            return labels, app._view, app.run_root

    labels, view, followed = asyncio.run(go())
    assert labels[0].startswith("Segui il run") and view == "live" and followed == root


def test_web_that_cannot_start_says_so(tmp_path, monkeypatch):
    """Revisione, punto 12."""
    clean_env(monkeypatch)

    def broken(argv):
        raise OSError("niente")

    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env",
                     web_launcher=broken)  # fmt: skip
        app.run_root = tmp_path / "runs" / "x"
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            for key in [*"/web", "enter"]:
                await pilot.press(key)
            await pilot.pause()
            return app.history

    assert any("pagina locale non è partita" in line for line in asyncio.run(go()))


def test_cli_watch_without_a_terminal_prints_the_card(recorded, monkeypatch, capsys):  # noqa: F811
    """Revisione, punto 13: watch senza terminale non apre Textual."""
    import cli

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["watch", str(recorded)]) == 0
    assert "Approvato" in capsys.readouterr().out


def test_run_with_data_but_no_goal_keeps_the_file(tmp_path, monkeypatch):
    import cli

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    opened = []
    monkeypatch.setattr(KddApp, "run", lambda self: opened.append(self))
    cli.main(["run", "--data", "data/credit_g.csv"])
    assert opened[-1]._start == "new" and opened[-1]._start_data == cli.Path("data/credit_g.csv")


def test_the_importance_script_is_shown_while_it_runs_and_when_it_ends(tmp_path):
    """AF.3 nell'app: lo script dell'harness compare come gli altri, senza un `script_run` (che le
    verifiche delle fasi leggono come script dell'agente)."""
    events = [
        {"kind": "stage_start", "stage": "prepare", "agent": "data_engineer",
         "ts": "2026-11-24T12:00:00+00:00"},
        {"kind": "script_start", "script": "scripts/importanza.py", "timeout_s": 120,
         "ts": "2026-11-24T12:00:01+00:00"},
    ]  # fmt: skip
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    reader = RunReader(tmp_path)
    state = reader.update()
    assert state.script.script == "scripts/importanza.py" and not state.script.finished
    end = {"kind": "importance", "exit_code": 0, "seconds": 61.3, "peak_memory_mb": 1700,
           "suspects": [], "ts": "2026-11-24T12:01:02+00:00"}  # fmt: skip
    with log.open("a") as f:
        f.write(json.dumps(end) + "\n")
    state = reader.update()
    assert state.script.finished and state.script.exit_code == 0
    text = " ".join(t for e in reader.last_events for t, _ in lines(e, state))
    assert "⏺ sandbox · scripts/importanza.py  ⎿ ok · 61,3 s · 1700 MB" in text
