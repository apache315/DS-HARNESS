"""La procedura "Nuova analisi" nell'app (docs/PIANO_APP.md, A.2), con il pilota di Textual."""

import asyncio
import subprocess
import sys
import time

import duckdb

import harness.app.app as app_module
from harness.app.app import KddApp
from tests.test_app import OK, clean_env, settle


def dataset(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [f"{'bad' if i % 3 == 0 else 'good'},{20 + i},p{i}@x.it" for i in range(40)]
    path = folder / "dati.csv"
    path.write_text("esito,età,email\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


class Recorder:
    """Lanciatore finto: registra gli argomenti del run, e il processo finisce subito."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, log):
        self.calls.append(argv)
        return subprocess.Popen([sys.executable, "-c", "pass"])


def drive(tmp_path, keys, extra=None):
    """Home → Nuova analisi e poi i tasti; restituisce l'app (con i lanci registrati)."""
    data = dataset(tmp_path / "data")
    seen = {}

    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env",
                     data_dirs=[tmp_path / "data"], launcher=Recorder())  # fmt: skip
        async with app.run_test(size=(110, 40)) as pilot:
            await settle(app, pilot)
            for key in ["enter", *keys]:  # "enter" sceglie Nuova analisi
                if len(key) > 1 and key not in ("enter", "down", "up", "escape", "tab"):
                    for ch in key:  # testo da scrivere nella casella
                        await pilot.press(ch)
                    continue
                await pilot.press(key)
                if key in ("enter", "escape"):
                    await settle(app, pilot)
            seen["view"], seen["menu"] = app._view, app.menu_labels()
            seen["wizard"] = dict(app.wizard)
            seen["prompt"] = app.query_one("#prompt").value
            seen["alive"] = app.is_running
            if extra:
                await extra(app, pilot, seen)
        return app

    return asyncio.run(go()), data, seen


GOAL_F1 = ("Prevedi esito = good. Metrica ROC-AUC, soglia 0.75. Per scegliere a chi dare l'allarme "
           "usa il massimo F1.")  # fmt: skip


def test_the_whole_procedure_gives_the_arguments_of_cli_run(tmp_path, monkeypatch):
    """Criteri 3 e 4: file, colonna, caso, soglia, F1, nessuna dichiarazione, avvio."""
    clean_env(monkeypatch)
    keys = [
        "enter",  # il file
        "enter",  # la colonna: esito
        "enter",  # il caso: good (il più frequente, primo)
        "enter",  # note prima dell'esito: Fatto
        "0.75",
        "enter",  # il risultato minimo
        "down",
        "enter",  # la decisione: massimo F1
        "enter",  # dichiarazioni: nessuna
        "enter",
    ]  # fmt: skip  riepilogo: avvia
    app, data, _ = drive(tmp_path, keys)
    assert app.launcher.calls[0][:4] == ["run", "--data", str(data.resolve()),
                                         f"--goal={GOAL_F1}"]  # fmt: skip
    assert app.spec_file is None


def test_escape_goes_back_one_step_keeping_the_choices(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    app, _, seen = drive(tmp_path, ["enter", "enter", "down", "enter", "escape"])
    assert seen["view"] == "w_positive" and seen["wizard"]["positive"] == "bad"


def test_the_goal_can_be_edited_by_hand_and_wins(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    keys = [
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",  # fino al riepilogo, senza soglia
        "down",
        "enter",
        " Usa anche le date.",
        "enter",  # modifica l'obiettivo
        "enter",
    ]  # fmt: skip  avvia
    app, _, _ = drive(tmp_path, keys)
    assert (
        app.launcher.calls[0][3]
        == "--goal=Prevedi esito = good. Metrica ROC-AUC. Usa anche le date."
    )


def test_another_path_is_checked_like_cli_run(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    app, _, seen = drive(tmp_path, ["down", "enter", "manca.csv", "enter"])
    assert any("file non trovato: manca.csv" in line for line in app.history)
    assert app._asking == "path"


def test_a_column_with_too_many_values_is_not_a_class_and_values_never_show(tmp_path, monkeypatch):
    """Criterio 7: dell'email solo quanti valori ha, mai quali."""
    clean_env(monkeypatch)
    app, _, seen = drive(tmp_path, ["enter", "down", "down", "enter"])
    assert any("troppi valori diversi" in line for line in app.history)
    assert seen["view"] == "w_target"
    everything = " ".join(app.history + seen["menu"])
    assert "@x.it" not in everything and "valori diversi" in everything


def test_declarations_go_through_dataspec(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    keys = [
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",  # file, esito, good, note prima: Fatto, nessuna soglia, regola
        "down",
        "enter",
        "down",
        "enter",  # colonna del tempo: età
        "down",
        "down",
        "down",
        "enter",
        "down",
        "enter",  # da escludere: età
        "up",
        "enter",  # Fatto
        "enter",
    ]  # fmt: skip  al riepilogo: DataSpec dice di no
    app, _, seen = drive(tmp_path, keys)
    assert any(
        "la colonna del tempo non può stare anche in exclude" in line for line in app.history
    )
    assert seen["view"] == "w_spec" and app.launcher.calls == []


def test_unreadable_file_falls_back_to_a_written_goal(tmp_path, monkeypatch):
    """Revisione, punto 2: con l'obiettivo scritto a mano, Esc non deve chiudere l'app."""
    clean_env(monkeypatch)
    monkeypatch.setattr(app_module, "summarize_all", lambda path, big=False: None)
    keys = ["enter", "Prevedi esito = bad.", "enter", "escape", "escape"]
    app, _, seen = drive(tmp_path, keys)
    assert seen["alive"] and app.wizard.get("kind") is None
    assert seen["view"] in ("w_file", "home")


def test_changing_the_target_drops_the_old_rule_and_threshold(tmp_path, monkeypatch):
    """Revisione, punto 3: F1 e soglia di "esito" non finiscono nell'obiettivo di "età"."""
    clean_env(monkeypatch)
    keys = [
        "enter",
        "enter",
        "enter",
        "enter",
        "0.75",
        "enter",
        "down",
        "enter",  # esito, good, note prima: Fatto, 0.75, F1
        "escape",
        "escape",
        "escape",
        "escape",
        "escape",  # indietro fino alla colonna
        "down",
        "enter",
        "enter",
        "enter",
        "enter",
    ]  # fmt: skip  età, note prima: Fatto, nessuna soglia, al riepilogo
    app, _, seen = drive(tmp_path, keys)
    assert seen["view"] == "w_summary"
    assert seen["wizard"]["goal"] == "Prevedi età (un numero). Metrica R²."


def test_going_back_keeps_the_threshold_written(tmp_path, monkeypatch):
    """Revisione, punto 4: tornando alla soglia, il numero scritto è ancora lì."""
    clean_env(monkeypatch)
    keys = ["enter", "enter", "enter", "enter", "0.75", "enter", "escape"]
    app, _, seen = drive(tmp_path, keys)
    assert app._asking == "threshold" and seen["prompt"] == "0.75"


def test_a_goal_edited_by_hand_survives_going_back(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    keys = [
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",  # fino al riepilogo
        "down",
        "enter",
        " X.",
        "enter",  # modificato a mano
        "escape",
        "enter",
    ]  # fmt: skip  indietro e di nuovo al riepilogo
    app, _, seen = drive(tmp_path, keys)
    assert seen["wizard"]["goal"].endswith(" X.")


def test_a_slow_old_file_does_not_take_over(tmp_path, monkeypatch):
    """Revisione, punto 5: il riassunto lento del primo file arriva dopo e non conta."""
    clean_env(monkeypatch)
    data = dataset(tmp_path / "data")
    other = tmp_path / "data" / "altro.csv"
    other.write_text("peso,classe\n" + "\n".join(f"{i},{i % 2}" for i in range(40)) + "\n")
    real = app_module.summarize_all

    def slow_for_dati(path, big=False):
        if path.name == "dati.csv":
            time.sleep(0.6)
        return real(path, big)

    monkeypatch.setattr(app_module, "summarize_all", slow_for_dati)
    order = [f.path.name for f in app_module.csv_files([tmp_path / "data"])]

    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env",
                     data_dirs=[tmp_path / "data"], launcher=Recorder())  # fmt: skip
        async with app.run_test(size=(110, 40)) as pilot:
            await settle(app, pilot)
            await pilot.press("enter")  # Nuova analisi
            await pilot.pause()
            dati, altro = order.index("dati.csv"), order.index("altro.csv")
            for _ in range(dati):
                await pilot.press("down")
            await pilot.press("enter")  # dati.csv: lento
            await pilot.press("escape")  # subito indietro (alla home), senza aspettare
            await pilot.pause()
            await pilot.press("enter")  # di nuovo Nuova analisi
            await pilot.pause()
            for _ in range(altro):
                await pilot.press("down")
            await pilot.press("enter")  # altro.csv: veloce
            await pilot.pause(1.2)  # ora arriva anche il risultato vecchio
            return app.menu_labels(), app.wizard.get("data")

    menu, chosen = asyncio.run(go())
    assert chosen == other.resolve() and data.exists()
    assert menu[0].startswith("peso")


def test_big_files_summarize_the_chosen_column_in_the_background(tmp_path, monkeypatch):
    """Revisione, punto 6: sopra la soglia il riassunto è in background, e un errore non chiude."""
    clean_env(monkeypatch)
    monkeypatch.setattr(app_module, "BIG_FILE", 0)

    def broken(path, name):
        raise duckdb.ConversionException("valore strano alla riga 30002")

    monkeypatch.setattr(app_module, "summarize", broken)
    app, _, seen = drive(tmp_path, ["enter", "enter"])
    assert seen["alive"] and app._asking == "goal"
    assert any("scrivi l'obiettivo" in line.lower() for line in app.history)


def test_a_column_known_only_after_the_outcome_is_declared_and_left_out(tmp_path, monkeypatch):
    """KDD-20: le colonne più legate all'esito, e quella segnata "dopo" va in after_outcome."""
    clean_env(monkeypatch)
    keys = [
        "enter",
        "enter",
        "enter",  # file, esito, good
        "down",
        "enter",
        "up",
        "enter",  # età segnata "dopo", poi Fatto
        "enter",
        "enter",
        "enter",
    ]  # fmt: skip  nessuna soglia, nessuna regola, al riepilogo
    app, _, seen = drive(tmp_path, keys)
    assert seen["view"] == "w_summary"
    spec = seen["wizard"]["spec"]
    assert spec.after_outcome == ["età"] and "email" not in spec.known_before
