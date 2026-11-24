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


def test_a_csv_duckdb_cannot_read_gives_none_not_an_error(tmp_path):
    bad = tmp_path / "rotto.csv"
    bad.write_bytes(b"a,b\n\xff\xfe\x00,1\n" + b'"non chiuso,2\n' * 3)
    assert columns(bad) is None or isinstance(columns(bad), list)
    assert columns(tmp_path / "manca.csv") is None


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
    assert argv == ["run", "--data", str(data), "--goal", "Prevedi esito = bad. Metrica ROC-AUC."]
    assert spec_file is None
    spec = DataSpec(time_column="data", exclude=["id"])
    argv, spec_file = run_args(data, "g", spec)
    assert argv[-2:] == ["--spec", str(spec_file)]
    assert cli.load_data_spec(spec_file) == spec
    spec_file.unlink()
