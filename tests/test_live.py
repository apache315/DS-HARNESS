"""Vista dal vivo (CLI dal vivo, C.2): criteri 4-7 di docs/PIANO_CLI.md."""

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rich.console import Console

import cli
from harness.live import file_preview, follow, render
from harness.run_state import RunReader, RunState, StageView, ToolView
from tests.test_run_state import lines_of, recorded  # noqa: F401  fixture del run registrato

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def text_of(renderable, width=100) -> str:
    console = Console(width=width, record=True, file=open("/dev/null", "w"))  # noqa: SIM115
    console.print(renderable)
    return console.export_text(styles=False)


def test_a_finished_run_shows_outcome_phases_and_result(recorded):  # noqa: F811
    state = RunReader(recorded).update()
    out = text_of(render(state, NOW))
    assert "Esito: approvato" in out and "PREPARE" in out and "REPORT" in out
    metrics = json.loads((recorded / "artifacts" / "metrics.json").read_text())
    assert f"{metrics['test']['value']:.3f}".replace(".", ",") in out
    assert "metrics.json" in out and "(il run continua)" not in out


def test_a_running_script_is_shown_with_its_time(recorded, tmp_path):  # noqa: F811
    copy = tmp_path / "run"
    copy.mkdir()
    data = b"".join(lines_of(recorded))
    cut = data.index(b'"script": "scripts/modello.py"')
    cut = data.index(b"\n", cut) + 1  # fino a script_start di modello.py compreso
    (copy / "events.jsonl").write_bytes(data[:cut])
    state = RunReader(copy).update()
    out = text_of(render(state, state.script.started), width=140)
    assert "scripts/modello.py in esecuzione da" in out and "(il run continua)" in out


def test_the_first_model_call_is_step_1_not_0(tmp_path):
    plan = StageView(name="plan", status="running", started=NOW)
    state = RunState(root=tmp_path, agent="planner", max_steps=10, started=NOW, last_event=NOW,
                     stages={"plan": plan})  # fmt: skip
    out = text_of(render(state, NOW))
    assert "planner · step 1 di 10" in out and "step 0" not in out


def test_control_characters_never_reach_the_screen(tmp_path):
    """Criterio 5: testo da agenti e dati ripulito (titolo della finestra, testo nascosto)."""
    evil = "\x1b]0;titolo\x07\x1b[8mnascosto"
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "brief.json").write_text(json.dumps({"q": evil}))
    state = RunState(root=tmp_path, data=evil, agent="modeler", started=NOW, last_event=NOW,
                     stages={"model": StageView(name="model", status="running", started=NOW)},
                     tools=[ToolView(tool="write_file", target=evil, ok=True, duration_s=0.1,
                                     preview=evil)],
                     files=[("artifacts/brief.json", 40)])  # fmt: skip
    out = text_of(render(state, NOW, selected=0))
    assert "\x1b" not in out and "\x07" not in out and "nascosto" in out


def test_data_files_are_never_opened_for_the_preview(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "clean.parquet").write_bytes(b"PAR1 dati veri")
    assert file_preview(tmp_path, "artifacts/clean.parquet").startswith("dati: si mostrano solo")
    big = tmp_path / "artifacts" / "big.json"
    big.write_text("x" * 10_000)
    assert len(file_preview(tmp_path, "artifacts/big.json")) < 2100  # tetto di 2 KB


@pytest.fixture
def child():
    """Un processo che fa da run: capo di una sessione a sé, come quello lanciato dalla vista."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            start_new_session=True)  # fmt: skip
    yield proc
    proc.kill()
    proc.wait()


def keys(*pressed):
    queue = list(pressed)

    def read(timeout):
        if not queue:
            return None
        key = queue.pop(0)
        if key == "ctrl-c":
            raise KeyboardInterrupt
        return key

    return read


def quiet():
    return Console(file=open("/dev/null", "w"))  # noqa: SIM115


def running_run(tmp_path, recorded):  # noqa: F811
    root = tmp_path / "run"
    root.mkdir()
    (root / "events.jsonl").write_bytes(b"".join(lines_of(recorded)[:5]))  # a metà
    return root


def test_closing_the_view_leaves_the_run_running(tmp_path, recorded, child):  # noqa: F811
    """Criterio 4: `q`, oppure Ctrl-C con "no": il run continua."""
    root = running_run(tmp_path, recorded)
    assert follow(root, child, quiet(), keys(None, "f", "q")) == "left"
    assert follow(root, child, quiet(), keys("ctrl-c"), ask=lambda _: "") == "left"
    time.sleep(0.2)
    assert child.poll() is None


def test_ctrl_c_with_yes_stops_the_run(tmp_path, recorded, child):  # noqa: F811
    root = running_run(tmp_path, recorded)
    assert follow(root, child, quiet(), keys("ctrl-c"), ask=lambda _: "s") == "stopped"
    assert child.wait(timeout=5) != 0


def test_the_view_ends_by_itself_when_the_run_ends(recorded):  # noqa: F811
    assert follow(recorded, None, quiet(), keys()) == "finished"


def test_watch_on_a_finished_run_stays_open_until_q(recorded):  # noqa: F811
    """`cli.py watch` per rivedere un run: i tasti `f` e `r` servono anche a run finito."""
    pressed = keys(None, "f", None, "q")
    assert follow(recorded, None, quiet(), pressed, stay=True) == "finished"
    assert pressed(0) is None  # letti tutti, fino a `q`


def test_live_view_only_in_a_real_terminal(monkeypatch):
    """Criterio 6: benchmark, script e pipe restano come prima."""
    args = argparse.Namespace(command="run", no_live=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert not cli.live_mode(args, None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    assert cli.live_mode(args, None)
    assert not cli.live_mode(argparse.Namespace(command="run", no_live=True), None)
    assert not cli.live_mode(args, client=object())
    assert not cli.live_mode(argparse.Namespace(command="join", no_live=False), None)


def test_reading_a_long_log_costs_only_the_new_lines(tmp_path):
    """Criterio 7: a ogni giro si leggono solo le righe nuove."""
    line = {"kind": "tool_call", "tool": "query_duckdb", "args": {"sql": "SELECT 1"}, "ok": True,
            "duration_s": 0.1, "result_preview": "x" * 400, "ts": NOW.isoformat()}  # fmt: skip
    (tmp_path / "events.jsonl").write_text((json.dumps(line) + "\n") * 20_000)
    reader = RunReader(tmp_path)
    reader.update()
    started = time.perf_counter()
    for _ in range(20):
        reader.update()
    assert (time.perf_counter() - started) / 20 < 0.01  # un giro a vuoto: millisecondi
    assert reader.state.events == 20_000


def test_the_live_command_runs_the_pipeline_apart_and_prints_its_summary(
    tmp_path,
    recorded,  # noqa: F811
    monkeypatch,
    capsys,
):
    """Il run è un processo a sé: qui un figlio finto riscrive gli eventi del run registrato."""
    root = tmp_path / "runs" / "rid"
    script = (f"import pathlib, time\nroot = pathlib.Path({str(root)!r})\n"
              "root.mkdir(parents=True)\n"
              f"lines = pathlib.Path({str(recorded / 'events.jsonl')!r}).read_bytes()"
              ".splitlines(keepends=True)\n"
              "for line in lines:\n"
              "    with (root / 'events.jsonl').open('ab') as f: f.write(line)\n"
              "    time.sleep(0.005)\n"
              "print('riepilogo del run')\n")  # fmt: skip
    seen, real = {}, subprocess.Popen

    def fake_popen(argv, **kw):
        seen["argv"], seen["session"] = argv, kw.get("start_new_session")
        return real([sys.executable, "-c", script], **kw)

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)  # il modulo vero: si salva prima
    args = argparse.Namespace(command="run", run_id="rid", runs_dir=tmp_path / "runs")
    code = cli.live_command(args, ["run", "--data", "x.csv", "--goal", "g", "--run-id", "rid"])
    assert code == 0 and "riepilogo del run" in capsys.readouterr().out
    assert seen["session"] and seen["argv"][-1] == "--no-live"
    assert Path(seen["argv"][1]).name == "cli.py"
