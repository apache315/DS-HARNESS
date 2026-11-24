"""Il run dentro l'app (docs/PIANO_APP.md, A.3): storico, riga viva, scheda del risultato."""

import json
from datetime import UTC, datetime

from harness.app.transcript import lines, live_line, result_card
from harness.run_state import RunReader, RunState, ScriptView, StageView, ToolView
from tests.test_run_state import lines_of, recorded  # noqa: F401  fixture del run registrato

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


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
    scripts = [e["script"] for e in events if e["kind"] == "script_run"]
    assert [x for x in out if "⏺ sandbox · " in x] == [x for x in out if any(
        f"sandbox · {s}" in x for s in scripts)]  # fmt: skip
    assert len([x for x in out if "⏺ sandbox · " in x]) == len(scripts)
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
