"""L'app nel terminale (docs/PIANO_APP.md, fase A.1 e ridisegno della home)."""

import asyncio
import json
import shutil
import sys
import threading
import time

import pytest

import cli
from harness.app.app import KddApp
from harness.app.banner import logo
from harness.app.commands import COMMANDS, HINT, complete, parse
from harness.app.runs import label, list_runs
from harness.preflight import Check, list_models
from harness.text import file_preview
from tests.test_run_state import recorded  # noqa: F401  fixture del run registrato

KO = [Check("server", False, "http://127.0.0.1:8888/v1 non raggiungibile")]
OK = [Check("server", True, "http://127.0.0.1:8888/v1")]
ENV_KEYS = ("KDD_PROVIDER", "KDD_BASE_URL", "KDD_MODEL", "KDD_API_KEY", "KDD_EXTRA_BODY",
            "KDD_MAX_TOKENS_FIELD", "KDD_TEMPERATURE")  # fmt: skip


# ---------- logica pura ----------
def test_commands_complete_and_parse():
    assert [c.name for c in COMMANDS][:3] == ["/nuova", "/runs", "/modello"]
    assert complete("/r") == ["/runs", "/report"]
    cmd, arg = parse("/nuova  data/x.csv ")
    assert (cmd.name, arg) == ("/nuova", "data/x.csv")
    assert parse("/sconosciuto") is None and parse("ciao") is None and parse("") is None
    assert "/aiuto" in HINT


def test_logo_is_three_lines_of_blocks():
    lines = logo("KDD-AGENTS")
    assert len(lines) == 3 and len({len(x) for x in lines}) == 1
    assert set("".join(lines)) <= set(" █▀▄") and len(lines[0]) <= 60


def test_list_models_reads_the_server_list():
    seen = {}

    def fetch(url, headers, timeout):
        seen["url"], seen["headers"] = url, headers
        return {"data": [{"id": "b"}, {"id": "a"}]}

    assert list_models("http://h/v1/", "k", fetch=fetch) == ["a", "b"]
    assert seen == {"url": "http://h/v1/models", "headers": {"Authorization": "Bearer k"}}

    def down(url, headers, timeout):
        raise OSError("giù")

    assert list_models("http://h/v1", None, fetch=down) is None


def test_own_runs_first_newest_by_the_time_in_the_name(recorded, tmp_path):  # noqa: F811
    """Revisione, punto 1: i prefissi dei benchmark non devono nascondere i run dell'utente."""
    runs = tmp_path / "runs"
    for name in ("bench-20261122-180000-a", "real-20261122-170000-b", "20261124-101451-5cbc",
                 "ui-20261118-090000-c", "20261116-131603-1022"):  # fmt: skip
        shutil.copytree(recorded, runs / name)
    (runs / "ui").mkdir()
    (runs / "join-20261120-1").mkdir()
    (runs / "20991231-000000-zzzz").mkdir()  # senza run.json: non è un run
    broken = runs / "20991230-000000-bad"
    shutil.copytree(recorded, broken)
    (broken / "state.json").write_text("{rotto")
    (broken / "artifacts" / "metrics.json").unlink()
    own = [s.run_id for s in list_runs(runs)]
    assert own == ["20991230-000000-bad", "20261124-101451-5cbc", "ui-20261118-090000-c",
                   "20261116-131603-1022"]  # fmt: skip
    every = [s.run_id for s in list_runs(runs, bench=True)]
    assert every[:3] == ["20991230-000000-bad", "20261124-101451-5cbc", "bench-20261122-180000-a"]
    first, second = list_runs(runs)[:2]
    assert first.status == "running" and "roc_auc" not in label(first)
    assert second.status == "approved" and "approvato" in label(second)
    assert second.data == "dati.csv" and second.goal


def test_a_run_waiting_for_the_masking_confirmation_is_in_italian(recorded, tmp_path):  # noqa: F811
    runs = tmp_path / "runs"
    root = runs / "20261124-120000-wait"
    shutil.copytree(recorded, root)
    state = json.loads((root / "state.json").read_text())
    (root / "state.json").write_text(json.dumps({**state, "status": "awaiting_confirmation"}))
    assert "in attesa della conferma" in label(list_runs(runs)[0])


# ---------- l'app nel pilota di Textual ----------
def clean_env(monkeypatch):
    """Toglie le KDD_*; setenv prima di delenv, così pytest le rimette com'erano anche se l'app
    (salvando un modello) ne scrive di nuove."""
    for key in ENV_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


async def settle(app, pilot, timeout=5.0):
    """Aspetta i lavori in background dell'app (controlli, elenco dei modelli)."""
    end = time.monotonic() + timeout
    while app.busy and time.monotonic() < end:
        await pilot.pause(0.02)
    await pilot.pause()


def run_app(tmp_path, checks, keys, models=lambda url, key: ["m1", "m2"], runs=None):
    env = tmp_path / ".env"
    seen = {}

    async def go():
        app = KddApp(runs or tmp_path / "runs", checks, env_file=env, default_model="gemma-test",
                     models=models)  # fmt: skip
        async with app.run_test(size=(110, 36)) as pilot:
            await settle(app, pilot)
            for key in keys:
                await pilot.press(key)
                if key == "enter":
                    await settle(app, pilot)
            await settle(app, pilot)
            seen["alive"] = app.is_running  # letto dentro il pilota: dopo, l'app è sempre chiusa
            seen["menu"] = app.menu_labels()
        return app

    app = asyncio.run(go())
    return app, env, seen


def typed(text):
    return [*text, "enter"]


def test_home_is_a_menu_with_one_line_for_the_model(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    app, _, seen = run_app(tmp_path, lambda: OK, [])
    assert [x.split("  ")[0] for x in seen["menu"]] == ["Nuova analisi", "Analisi passate",
                                                        "Modello", "Aiuto"]  # fmt: skip
    assert "█" in app.welcome and "gemma-test" in app.welcome
    assert "Unsloth Studio" in app.welcome and "pronto" in app.welcome
    assert "[ok]" not in app.welcome and "[KO]" not in app.welcome


def test_model_not_ready_says_what_to_do_and_retry_comes_first(tmp_path, monkeypatch):
    """Criterio 1: niente domande con il modello giù; il rimedio è scritto."""
    clean_env(monkeypatch)
    calls = []

    def checks():
        calls.append(1)
        return KO

    app, _, seen = run_app(tmp_path, checks, ["enter"])  # invio su "Riprova"
    assert seen["menu"][0].startswith("Riprova") and "Nuova analisi" not in " ".join(seen["menu"])
    assert "non raggiungibile" in app.problem and "Unsloth Studio" in app.problem
    assert len(calls) == 2


def test_shortcuts_and_no_silent_prompt(tmp_path, monkeypatch):
    """Criterio 2: Invio a vuoto e comandi sconosciuti dicono cosa scrivere."""
    clean_env(monkeypatch)
    keys = [*typed("/boh"), "enter", *typed("/aiuto")]
    app, _, _ = run_app(tmp_path, lambda: OK, keys)
    assert any(line.startswith("Comando sconosciuto: /boh") for line in app.history)
    assert HINT in app.history
    assert all(any(line.startswith(c.name) for line in app.history) for c in COMMANDS)


def test_tab_completes_and_keeps_the_cursor_in_the_box(tmp_path, recorded, monkeypatch):  # noqa: F811
    """Revisione, punto 4: Tab completa il comando invece di portare via il cursore."""
    clean_env(monkeypatch)
    runs = tmp_path / "runs"
    shutil.copytree(recorded, runs / "20261124-101451-5cbc")
    app, _, seen = run_app(tmp_path, lambda: OK, [*"/ru", "tab", "enter"], runs=runs)
    assert any(line.startswith("> /runs") for line in app.history)
    assert seen["menu"][0].startswith("20261124-101451-5cbc")


def test_past_run_files_and_preview(tmp_path, recorded, monkeypatch):  # noqa: F811
    clean_env(monkeypatch)
    runs = tmp_path / "runs"
    shutil.copytree(recorded, runs / "20261124-101451-5cbc")
    shutil.copytree(recorded, runs / "bench-20261122-180000-a")
    # home → Analisi passate → il run → File del run → il primo file
    keys = ["down", "enter", "enter", "enter", "enter"]
    app, _, seen = run_app(tmp_path, lambda: OK, keys, runs=runs)
    assert app.current.run_id == "20261124-101451-5cbc"
    first = app.shown_files[0]
    assert file_preview(app.current.root, first).splitlines()[0] in app.history
    app, _, seen = run_app(tmp_path, lambda: OK, ["down", "enter"], runs=runs)
    assert seen["menu"][-1].startswith("Mostra anche i benchmark")
    app, _, seen = run_app(tmp_path, lambda: OK, ["down", "enter", "escape"], runs=runs)
    assert seen["menu"][0].startswith("Nuova analisi")  # esc torna alla home


def test_names_with_markup_and_control_characters_stay_text(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    runs = tmp_path / "r"
    root = runs / "20261124-000000-evil"
    (root / "artifacts").mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"input": {"file": "[b]x\x1b[8m.csv"}}))
    app, _, seen = run_app(tmp_path, lambda: OK, ["down", "enter"], runs=runs)
    shown = " ".join(seen["menu"])
    assert "[b]x" in shown and "\x1b" not in shown


def test_quitting_does_not_wait_for_a_slow_check(tmp_path, monkeypatch):
    """Revisione, punto 2: ctrl-d esce subito anche con un controllo lento in corso."""
    clean_env(monkeypatch)

    def slow():
        time.sleep(3)
        return OK

    async def go():
        app = KddApp(tmp_path / "runs", slow, env_file=tmp_path / ".env")
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("ctrl+d")

    started = time.monotonic()
    asyncio.run(go())
    assert time.monotonic() - started < 2.0


def test_an_old_check_does_not_overwrite_a_newer_one(tmp_path, monkeypatch):
    """Revisione, punto 3: il primo giro lento e fallito arriva dopo il secondo, e non conta."""
    clean_env(monkeypatch)
    first = threading.Event()

    def checks():
        if not first.is_set():
            first.set()
            time.sleep(0.8)
            return KO
        return OK

    async def go():
        app = KddApp(tmp_path / "runs", checks, env_file=tmp_path / ".env")
        async with app.run_test() as pilot:
            await pilot.pause()
            for key in typed("/controlla"):
                await pilot.press(key)
            await pilot.pause(1.2)
            return app.ready

    assert asyncio.run(go()) is True


def test_esci_closes_the_app(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    _, _, seen = run_app(tmp_path, lambda: OK, typed("/esci"))
    assert not seen["alive"]


def test_ctrl_c_once_asks_before_leaving(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    app, _, seen = run_app(tmp_path, lambda: OK, ["ctrl+c"])
    assert seen["alive"] and "ctrl-c di nuovo per uscire" in app.history


# ---------- il modello, model agnostic ----------
def test_modello_with_a_local_server(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    calls = []

    def checks():
        calls.append(1)
        return OK

    # home → Modello → Ollama (secondo della lista) → il secondo modello del server
    keys = ["down", "down", "enter", "down", "enter", "down", "enter"]
    app, env, seen = run_app(tmp_path, checks, keys)
    text = env.read_text()
    assert "KDD_BASE_URL=http://127.0.0.1:11434/v1" in text and "KDD_MODEL=m2" in text
    assert len(calls) == 2  # all'apertura e dopo il salvataggio
    assert any("Modello salvato" in line for line in app.history)
    assert seen["menu"][0].startswith("Nuova analisi")


def test_the_provider_list_covers_local_cloud_and_any_server(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    _, _, seen = run_app(tmp_path, lambda: OK, ["down", "down", "enter"])
    shown = " ".join(seen["menu"])
    for name in ("Su questo computer", "Ollama", "LM Studio", "In cloud", "Anthropic", "OpenAI",
                 "Google Gemini", "NVIDIA", "compatibile OpenAI"):  # fmt: skip
        assert name in shown, name


def test_modello_in_the_cloud_asks_the_key_and_never_shows_it(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    seen_key = {}

    def models(url, key):
        seen_key["key"] = key
        return ["gpt-x"]

    keys = ["down", "down", "enter", *["down"] * 4, "enter", *typed("sk-segreta"), "enter"]
    app, env, _ = run_app(tmp_path, lambda: OK, keys, models=models)
    text = env.read_text()
    assert seen_key["key"] == "sk-segreta" and "KDD_API_KEY=sk-segreta" in text
    assert "KDD_MODEL=gpt-x" in text and "api.openai.com" in text
    assert not any("sk-segreta" in line for line in app.history)
    assert any("i dati escono dal computer" in line for line in app.history)
    assert oct(env.stat().st_mode & 0o777) == "0o600"


def test_modello_when_the_server_does_not_list_models(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    keys = ["down", "down", "enter", "down", "enter", *typed("llama-a-mano")]
    app, env, _ = run_app(tmp_path, lambda: OK, keys, models=lambda url, key: None)
    assert "KDD_MODEL=llama-a-mano" in env.read_text()
    assert any("scrivi il nome del modello" in line for line in app.history)


# ---------- cli.py ----------
def test_cli_without_a_command(monkeypatch, capsys):
    """Senza terminale l'aiuto di sempre; in un terminale l'app."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main([]) == 0 and "run" in capsys.readouterr().out
    opened = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(KddApp, "run", lambda self: opened.append(self))
    assert cli.main([]) == 0 and len(opened) == 1
    assert opened[0].runs_dir == cli.Path("runs") and opened[0].env_file == cli.ROOT / ".env"


def test_a_narrow_terminal_keeps_every_line_on_one_row(tmp_path, monkeypatch):
    """Nel pannello stretto (72 colonne) niente righe spezzate: omini solo se c'è spazio."""
    clean_env(monkeypatch)
    monkeypatch.setenv("KDD_MODEL", "unsloth/gemma-4-26B-A4B-it-qat-GGUF")

    async def go(width):
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env")
        async with app.run_test(size=(width, 30)) as pilot:
            await settle(app, pilot)
            model = app.model_text
            return app.team_shown, model.plain, model.no_wrap, app.menu_labels()

    team, line, no_wrap, menu = asyncio.run(go(72))
    assert not team and no_wrap
    assert "gemma-4-26B-A4B-it-qat-GGUF" in line and "unsloth/" not in line
    assert "Unsloth Studio · locale" in line
    assert all(len(x) <= 72 - 6 for x in menu)
    team, *_ = asyncio.run(go(120))
    assert team


def test_run_resume_and_watch_in_a_terminal_open_the_app(tmp_path, monkeypatch):
    """A.3: in un terminale `run` e `resume` si seguono nell'app, `watch` riapre un run; senza
    argomenti `run` apre Nuova analisi."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    opened = []
    monkeypatch.setattr(KddApp, "run", lambda self: opened.append(self))
    argv = ["run", "--data", "data/x.csv", "--goal", "Prevedi esito = bad."]
    assert cli.main(argv) == 0 and opened[-1]._follow[:5] == argv
    assert opened[-1]._follow_root.parent == cli.Path("runs")  # la cartella da argparse
    assert cli.main(["resume", "--run", str(tmp_path)]) == 0
    assert opened[-1]._follow == ["resume", "--run", str(tmp_path)]
    (tmp_path / "events.jsonl").write_text("")
    assert cli.main(["watch", str(tmp_path)]) == 0 and opened[-1]._watch == tmp_path
    assert cli.main(["run"]) == 0 and opened[-1]._start == "new"
    with pytest.raises(SystemExit):  # con --no-live come oggi: "file non trovato", niente app
        cli.main(["run", "--no-live", "--data", "x.csv", "--goal", "g"])
    assert len(opened) == 4


def test_run_without_a_terminal_is_unchanged(monkeypatch, capsys):
    """Criterio 8: benchmark, script e pipe restano come prima."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit):
        cli.main(["run"])
    assert "--data" in capsys.readouterr().err
