"""La procedura "Nuova analisi" senza schermo (docs/PIANO_APP.md, A.2): criteri 3, 4 e 7."""

import os
import time

import cli
from harness.app.wizard import (
    columns,
    compose_goal,
    csv_files,
    problem_of,
    run_args,
    summarize,
    summarize_all,
)
from harness.schemas import _F1, DataSpec, goal_numbers


def test_binary_goal_is_read_by_af1_like_a_hand_written_one():
    """Criterio 4: la soglia e i costi sono i soli numeri; F1 solo se chiesto."""
    plain = compose_goal("class", "binary", positive="bad")
    assert plain == "Prevedi class = bad. Metrica ROC-AUC."
    assert goal_numbers(plain) == set() and not _F1.search(plain)
    f1 = compose_goal("class", "binary", positive="bad", threshold=0.75, decision="f1")
    assert f1 == ("Prevedi class = bad. Metrica ROC-AUC, soglia 0.75. Per scegliere a chi dare "
                  "l'allarme usa il massimo F1.")  # fmt: skip
    # "F1" porta con sé un 1 anche quando l'obiettivo lo scrive a mano: conta solo che sia uguale
    assert goal_numbers(f1) == goal_numbers("soglia 0.75, massimo F1") and _F1.search(f1)
    costs = compose_goal("class", "binary", positive="bad", decision="costs", costs=(5, 50))
    assert costs.endswith(" Un falso allarme costa 5, un caso mancato 50.")
    assert goal_numbers(costs) == {5, 50} and not _F1.search(costs)


def test_multiclass_and_regression_goals():
    three = compose_goal("cultivar", "multiclass", classes=3, threshold=0.8)
    assert three == "Prevedi cultivar (tre classi). Metrica F1 macro, soglia 0.8."
    # il numero di classi è in lettere, così non diventa una soglia; l'1 viene da "F1"
    assert goal_numbers(three) == goal_numbers("F1 macro, soglia 0.8")
    reg = compose_goal("progression", "regression")
    assert reg == "Prevedi progression (un numero). Metrica R²." and goal_numbers(reg) == set()


def write_csv(path, rows):
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_columns_and_summaries_never_show_many_values(tmp_path):
    """Criterio 7: valori solo per colonne con al massimo 20 valori diversi; nomi strani ok."""
    header = 'esito,età,email,"[b]x","a""b"'
    rows = [f"{'bad' if i % 3 == 0 else 'good'},{20 + i},p{i}@x.it,v{i % 4},{i % 2}"
            for i in range(40)]  # fmt: skip
    data = write_csv(tmp_path / "dati.csv", [header, *rows])
    cols = {c.name: c for c in columns(data)}
    assert set(cols) == {"esito", "età", "email", "[b]x", 'a"b'}
    esito = summarize(data, "esito")
    assert esito.distinct == 2 and dict(esito.top) == {"good": 26, "bad": 14}
    assert problem_of(esito) == "binary"
    eta = summarize(data, "età")
    assert eta.kind == "number" and (eta.low, eta.high) == (20, 59)
    assert problem_of(eta) == "regression"
    email = summarize(data, "email")
    assert email.distinct == 40 and email.top == [] and problem_of(email) == "unsupported"
    assert summarize(data, "[b]x").distinct == 4 and problem_of(summarize(data, "[b]x")) == (
        "multiclass")  # fmt: skip
    assert summarize(data, 'a"b').distinct == 2


def test_semicolons_and_decimal_commas_are_read(tmp_path):
    data = write_csv(tmp_path / "it.csv", ["peso;esito", *[f"{i},5;{'sì' if i % 2 else 'no'}"
                                                        for i in range(30)]])  # fmt: skip
    assert [c.name for c in columns(data)] == ["peso", "esito"]
    assert dict(summarize(data, "esito").top) == {"sì": 15, "no": 15}


def test_a_csv_duckdb_cannot_read_gives_none_not_an_error(tmp_path):
    assert columns(tmp_path / "manca.csv") is None
    assert summarize_all(tmp_path / "manca.csv") is None


def test_yes_no_columns_keep_their_words(tmp_path):
    """Revisione, punto 1: DuckDB legge yes/no come vero/falso; l'obiettivo deve dire "yes"."""
    data = write_csv(tmp_path / "bank.csv", ["eta,y", *[f"{20 + i},{'yes' if i % 4 == 0 else 'no'}"
                                                      for i in range(40)]])  # fmt: skip
    y = summarize(data, "y")
    assert dict(y.top) == {"no": 30, "yes": 10} and problem_of(y) == "binary"
    assert {c.name: dict(c.top) for c in summarize_all(data)}["y"] == {"no": 30, "yes": 10}
    assert compose_goal("y", "binary", positive="yes").startswith("Prevedi y = yes.")


def test_all_columns_in_one_pass_even_when_wide(tmp_path):
    """Revisione, punto 5: 500 colonne in pochi secondi, non minuti."""
    header = ",".join(f"c{i}" for i in range(500))
    rows = [",".join(str((r * i) % 7) for i in range(500)) for r in range(300)]
    data = write_csv(tmp_path / "largo.csv", [header, *rows])
    started = time.monotonic()
    cols = summarize_all(data)
    assert len(cols) == 500 and time.monotonic() - started < 10
    assert all(c.distinct <= 7 for c in cols)
    big = summarize_all(data, big=True)  # file grandi: nomi, tipi e minimo/massimo, niente valori
    assert len(big) == 500 and not big[0].exact and big[0].top == []


def test_personal_columns_never_show_their_values(tmp_path):
    """Revisione, punto 8: nomi e cognomi hanno pochi valori ma sono dati personali (R4)."""
    names = ["Paolo", "Giorgio", "Anna", "Maria"]
    rows = [f"{names[i % 4]},{'MF'[i % 2]},{i % 2}" for i in range(40)]
    data = write_csv(tmp_path / "p.csv", ["nome,sesso,esito", *rows])
    cols = {c.name: c for c in summarize_all(data)}
    assert cols["nome"].top == [] and cols["nome"].distinct == 4
    assert dict(cols["sesso"].top) == {"M": 20, "F": 20}
    assert summarize(data, "nome").top == []


def test_big_numbers_stay_plain_so_af1_keeps_them():
    """Revisione, punto 7: 1500000 non diventa 1.5e+06, che AF.1 non riconosce."""
    goal = compose_goal("esito", "binary", positive="bad", decision="costs",
                        costs=(1500000, 25000000.0))  # fmt: skip
    assert "1500000" in goal and "25000000" in goal and "e+" not in goal
    assert {1500000, 25000000} <= goal_numbers(goal)


def test_decision_only_for_two_classes():
    """Revisione, punto 3: una regola di decisione non finisce nell'obiettivo di una regressione."""
    goal = compose_goal("eta", "regression", decision="f1", costs=(5, 50))
    assert goal == "Prevedi eta (un numero). Metrica R²."


def test_csv_files_newest_first_with_column_counts(tmp_path):
    old = write_csv(tmp_path / "vecchio.csv", ["a,b", "1,2"])
    new = write_csv(tmp_path / "nuovo.csv", ["a,b,c", "1,2,3"])
    (tmp_path / "note.txt").write_text("x")
    past = time.time() - 3600
    os.utime(old, (past, past))
    found = csv_files([tmp_path, tmp_path / "manca"])
    assert [f.path for f in found] == [new, old] and found[0].columns == 3


def test_run_args_match_cli_run(tmp_path):
    """Criterio 3: gli stessi argomenti di `cli.py run`; le dichiarazioni nel file --spec."""
    data = tmp_path / "dati.csv"
    argv, spec_file = run_args(data, "Prevedi esito = bad. Metrica ROC-AUC.", None)
    assert argv == ["run", "--data", str(data), "--goal=Prevedi esito = bad. Metrica ROC-AUC."]
    assert run_args(data, "-x", None)[0][-1] == "--goal=-x"  # un obiettivo con "-" davanti
    assert spec_file is None
    spec = DataSpec(time_column="data", exclude=["id"])
    argv, spec_file = run_args(data, "g", spec)
    assert argv[-2:] == ["--spec", str(spec_file)]
    assert cli.load_data_spec(spec_file) == spec
    spec_file.unlink()
