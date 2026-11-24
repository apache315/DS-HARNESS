"""L'app nel terminale (docs/PIANO_APP.md, fase A.1): comandi, elenco dei run, schermate."""

from harness.app.commands import COMMANDS, HINT, complete, parse


def test_commands_complete_and_parse():
    assert [c.name for c in COMMANDS][:2] == ["/nuova", "/runs"]
    assert complete("/r") == ["/runs", "/report"]
    assert complete("/") == [c.name for c in COMMANDS]
    cmd, arg = parse("/nuova  data/x.csv ")
    assert (cmd.name, arg) == ("/nuova", "data/x.csv")
    assert parse("/sconosciuto") is None and parse("ciao") is None and parse("") is None
    assert "/aiuto" in HINT
