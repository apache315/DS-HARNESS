"""Avvio guidato (CLI dal vivo, C.3): criterio 8 di docs/PIANO_CLI.md."""

import sys

import pytest

import cli
from harness.guided import ask_run, clean_path, columns_line
from harness.schemas import DataSpec


def answers(*given):
    queue = list(given)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return queue.pop(0)

    return ask, asked


def csv_file(tmp_path, name="dati.csv", rows=40, header="eta,reddito,esito"):
    path = tmp_path / name
    path.write_text(header + "\n" + "".join(f"{i},{i * 10},{i % 2}\n" for i in range(rows)))
    return path


def test_the_answers_become_the_arguments_of_run(tmp_path):
    data = csv_file(tmp_path)
    ask, asked = answers(str(data), "Prevedi esito (colonna esito = 1).", "", "", "")
    said = []
    got = ask_run(None, None, True, cli.check_csv, ask, said.append)
    assert (got.data, got.goal, got.spec) == (data, "Prevedi esito (colonna esito = 1).", None)
    assert len(asked) == 5 and any("3 colonne" in s for s in said)


def test_errors_are_those_of_check_csv_and_dataspec(tmp_path):
    """Nessuna regola doppia: i messaggi sono quelli di check_csv e di DataSpec, poi si richiede."""
    small = csv_file(tmp_path, "poche.csv", rows=5)
    data = csv_file(tmp_path)
    ask, _ = answers(str(tmp_path / "manca.csv"), str(small), str(data), "Prevedi esito.",
                     "eta", "", "eta",  # tempo ed esclusa insieme: DataSpec lo vieta
                     "", "reddito", "")  # fmt: skip
    said = []
    got = ask_run(None, None, True, cli.check_csv, ask, said.append)
    assert any(cli.check_csv(tmp_path / "manca.csv") in s for s in said)
    assert any(cli.check_csv(small) in s for s in said)
    with pytest.raises(ValueError) as e:
        DataSpec(time_column="eta", exclude=["eta"])
    assert any("la colonna del tempo non può stare anche in exclude" in s for s in said)
    assert "exclude" in str(e.value)
    assert got.spec == DataSpec(group_column="reddito")


def test_only_the_missing_answers_are_asked(tmp_path):
    data = csv_file(tmp_path)
    ask, asked = answers("Prevedi esito.")
    got = ask_run(data, None, False, cli.check_csv, ask, lambda _: None)
    assert got.goal == "Prevedi esito." and got.spec is None and len(asked) == 1


def test_an_empty_answer_is_asked_again_saying_why(tmp_path):
    """Invio a vuoto: la domanda torna con il motivo, non un prompt muto."""
    data = csv_file(tmp_path)
    ask, asked = answers("", str(data), "  ", "Prevedi esito.")
    said = []
    assert ask_run(None, None, False, cli.check_csv, ask, said.append).goal == "Prevedi esito."
    assert asked == ["File CSV: ", "File CSV: ", "Obiettivo: ", "Obiettivo: "]
    assert any("serve il percorso" in s for s in said)
    assert any("serve l'obiettivo" in s for s in said)


def test_a_dragged_path_is_cleaned(tmp_path):
    folder = tmp_path / "miei dati"
    folder.mkdir()
    data = csv_file(folder)
    assert clean_path(f"'{data}' ") == data  # Finder trascinato nel Terminale: tra apici
    assert clean_path(str(data).replace(" ", "\\ ")) == data  # oppure con gli spazi preceduti da \


def test_column_names_are_shown_cleaned_and_capped(tmp_path):
    many = csv_file(tmp_path, header=",".join(f"c{i}" for i in range(30)) + ",\x1b]0;x\x07z")
    line = columns_line(many)
    assert line.startswith("31 colonne: c0, c1") and "…" in line and "\x1b" not in line
    semi = tmp_path / "punto_e_virgola.csv"
    semi.write_text("a;b;c\n1;2;3\n")
    assert columns_line(semi).startswith("3 colonne")


def test_run_without_arguments_outside_a_terminal_is_an_error(monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit):
        cli.main(["run"])
    assert "--data" in capsys.readouterr().err


def test_guided_run_passes_the_same_arguments_to_the_pipeline(tmp_path, monkeypatch):
    data = csv_file(tmp_path)
    ask, _ = answers(str(data), "Prevedi esito.", "", "reddito", "")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False, raising=False)  # niente vista
    monkeypatch.setattr("builtins.input", ask)
    seen = {}

    def fake_pipeline(args, parser, registry, client):
        seen["args"] = args
        seen["spec"] = cli.load_data_spec(args.spec)  # come lo legge il run
        return 0

    monkeypatch.setattr(cli, "_pipeline_command", fake_pipeline)
    assert cli.main(["run", "--runs-dir", str(tmp_path / "runs")]) == 0
    args = seen["args"]
    assert (args.data, args.goal) == (data, "Prevedi esito.")
    assert seen["spec"] == DataSpec(group_column="reddito")
    assert not args.spec.exists()  # file temporaneo: le dichiarazioni restano in ingest.json


def test_guided_live_run_gets_the_arguments_in_argv(tmp_path, monkeypatch):
    data = csv_file(tmp_path)
    ask, _ = answers(str(data), "Prevedi esito.", "", "", "")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", ask)
    seen = {}

    def fake_live(args, argv):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr(cli, "live_command", fake_live)
    assert cli.main(["run"]) == 0
    argv = seen["argv"]
    assert argv[:5] == ["run", "--data", str(data), "--goal", "Prevedi esito."]
    assert argv[5] == "--run-id" and len(argv) == 7  # serve a riprendere dopo la conferma


def test_with_a_remote_model_the_guided_run_asks_before_resuming(tmp_path, monkeypatch):
    """La pausa di R4: dopo l'ingresso si chiede, e con il sì si riprende con --confirm-pii."""
    data = csv_file(tmp_path)
    ask, asked = answers(str(data), "Prevedi esito.", "", "", "", "s")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", ask)
    calls = []

    def fake_live(args, argv):
        calls.append(argv)
        return cli.WAITING_EXIT if len(calls) == 1 else 0

    monkeypatch.setattr(cli, "live_command", fake_live)
    assert cli.main(["run", "--run-id", "r1", "--runs-dir", str(tmp_path / "runs")]) == 0
    assert "Confermi" in asked[-1]
    assert calls[1] == ["resume", "--run", str(tmp_path / "runs" / "r1"), "--confirm-pii"]


def test_a_no_to_the_masking_stops_there(tmp_path, monkeypatch):
    data = csv_file(tmp_path)
    ask, _ = answers(str(data), "Prevedi esito.", "", "", "", "")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", ask)
    calls = []
    monkeypatch.setattr(cli, "live_command",
                        lambda args, argv: calls.append(argv) or cli.WAITING_EXIT)  # fmt: skip
    assert cli.main(["run", "--run-id", "r1", "--runs-dir", str(tmp_path / "runs")]) == (
        cli.WAITING_EXIT)  # fmt: skip
    assert len(calls) == 1


def test_ctrl_d_cancels_the_guided_start(monkeypatch, capsys):
    def eof(_):
        raise EOFError

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", eof)
    assert cli.main(["run"]) == 130
    assert "annullato" in capsys.readouterr().out
