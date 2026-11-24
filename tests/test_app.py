"""L'app nel terminale (docs/PIANO_APP.md, fase A.1): comandi, elenco dei run, schermate."""

import asyncio
import shutil

from harness.app.app import KddApp
from harness.app.commands import COMMANDS, HINT, complete, parse
from harness.app.runs import label, list_runs
from harness.preflight import Check
from tests.test_run_state import recorded  # noqa: F401  fixture del run registrato


def test_commands_complete_and_parse():
    assert [c.name for c in COMMANDS][:2] == ["/nuova", "/runs"]
    assert complete("/r") == ["/runs", "/report"]
    assert complete("/") == [c.name for c in COMMANDS]
    cmd, arg = parse("/nuova  data/x.csv ")
    assert (cmd.name, arg) == ("/nuova", "data/x.csv")
    assert parse("/sconosciuto") is None and parse("ciao") is None and parse("") is None
    assert "/aiuto" in HINT


def test_list_runs_reads_only_the_newest_and_skips_what_is_not_a_run(recorded, tmp_path):  # noqa: F811
    runs = tmp_path / "runs"
    for i in range(40):
        shutil.copytree(recorded, runs / f"2026010{i // 10}-1200{i % 10:02d}-aaaa")
    (runs / "ui").mkdir()
    (runs / "join-1").mkdir()
    (runs / "20991231-000000-zzzz").mkdir()  # senza run.json: non è un run
    broken = runs / "20991230-000000-bad"
    shutil.copytree(recorded, broken)
    (broken / "state.json").write_text("{rotto")
    (broken / "artifacts" / "metrics.json").unlink()
    got = list_runs(runs, limit=30)
    assert len(got) == 30 and got[0].run_id == "20991230-000000-bad"
    assert got[0].status == "running" and got[1].status == "approved"
    assert "approvato" in label(got[1]) and "roc_auc" not in label(got[0])
    assert got[1].data == "dati.csv" and got[1].goal


KO = [Check("server", False, "http://127.0.0.1:8888/v1 non raggiungibile")]
OK = [Check("server", True, "http://127.0.0.1:8888/v1")]


def run_app(checks, keys, runs_dir):
    """L'app nel pilota di Textual: senza terminale, i tasti premuti uno alla volta."""

    async def go():
        app = KddApp(runs_dir, checks)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            for key in keys:
                await pilot.press(key)
            await pilot.pause()
            alive = app.is_running  # letto dentro il pilota: dopo, l'app è sempre chiusa
        return app, alive

    return asyncio.run(go())


def typed(text):
    return [*text, "enter"]


def test_the_model_is_checked_first_and_nuova_says_why_it_cannot_start(tmp_path):
    """Criterio 1: con il server spento il benvenuto lo dice, e /nuova non fa domande."""
    app, alive = run_app(lambda: KO, typed("/nuova"), tmp_path)
    assert app.ready is False and "[KO] server" in app.welcome
    assert "come risolvere" in app.welcome
    assert any("Il modello non è pronto" in line and "non raggiungibile" in line
               for line in app.history)  # fmt: skip


def test_no_silent_prompt(tmp_path):
    """Criterio 2: Invio a vuoto, testo libero e comandi sconosciuti dicono cosa scrivere."""
    app, alive = run_app(lambda: OK, ["enter", *typed("ciao"), *typed("/boh")], tmp_path)
    assert app.ready is True and "[ok] server" in app.welcome
    assert app.history.count(HINT) == 2
    assert any(line.startswith("Comando sconosciuto: /boh") for line in app.history)


def test_aiuto_lists_every_command(tmp_path):
    app, alive = run_app(lambda: OK, typed("/aiuto"), tmp_path)
    assert all(any(line.startswith(c.name) for line in app.history) for c in COMMANDS)
    assert any("ctrl-c" in line for line in app.history)


def test_esci_closes_the_app(tmp_path):
    app, alive = run_app(lambda: OK, typed("/esci"), tmp_path)
    assert not alive


def test_ctrl_c_once_asks_before_leaving(tmp_path):
    app, alive = run_app(lambda: OK, ["ctrl+c"], tmp_path)
    assert alive and "ctrl-c di nuovo per uscire" in app.history
