"""L'app nel terminale (docs/PIANO_APP.md, fase A.1): comandi, elenco dei run, schermate."""

import shutil

from harness.app.commands import COMMANDS, HINT, complete, parse
from harness.app.runs import label, list_runs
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
