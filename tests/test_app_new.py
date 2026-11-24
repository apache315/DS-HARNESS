"""La procedura "Nuova analisi" nell'app (docs/PIANO_APP.md, A.2), con il pilota di Textual."""

import asyncio

from harness.app.app import KddApp
from tests.test_app import OK, clean_env, settle


def dataset(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [f"{'bad' if i % 3 == 0 else 'good'},{20 + i},p{i}@x.it" for i in range(40)]
    path = folder / "dati.csv"
    path.write_text("esito,età,email\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def drive(tmp_path, keys, typed_after=None):
    """Home → Nuova analisi e poi i tasti; restituisce l'app (con return_value) e cosa si vedeva."""
    data = dataset(tmp_path / "data")
    seen = {}

    async def go():
        app = KddApp(tmp_path / "runs", lambda: OK, env_file=tmp_path / ".env",
                     data_dirs=[tmp_path / "data"])  # fmt: skip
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
        "0.75",
        "enter",  # il risultato minimo
        "down",
        "enter",  # la decisione: massimo F1
        "enter",  # dichiarazioni: nessuna
        "enter",
    ]  # fmt: skip  riepilogo: avvia
    app, data, _ = drive(tmp_path, keys)
    assert app.return_value == ["run", "--data", str(data.resolve()), "--goal", GOAL_F1]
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
        "enter",  # fino al riepilogo, senza soglia
        "down",
        "enter",
        " Usa anche le date.",
        "enter",  # modifica l'obiettivo
        "enter",
    ]  # fmt: skip  avvia
    app, _, _ = drive(tmp_path, keys)
    assert app.return_value[-1] == "Prevedi esito = good. Metrica ROC-AUC. Usa anche le date."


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
    assert "@x.it" not in everything and "40 valori diversi" in everything


def test_declarations_go_through_dataspec(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    keys = [
        "enter",
        "enter",
        "enter",
        "enter",
        "enter",  # file, esito, good, nessuna soglia, regola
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
    assert seen["view"] == "w_spec" and app.return_value is None
