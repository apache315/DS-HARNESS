"""Proposta dell'unione (Unione semplice, U.1): il codice propone, una persona conferma."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.make_relational import SPEC, sources
from harness.join import load_join_spec, run_join, suggest


@pytest.fixture(scope="module")
def tables():
    return sources(np.random.default_rng(7), n=300)


def write(tmp_path, **frames):
    paths = {}
    for name, df in frames.items():
        paths[name] = tmp_path / f"{name}.csv"
        df.to_csv(paths[name], index=False)
    return paths


def test_the_benchmark_join_is_found_exactly(tmp_path, tables):
    customers, orders = tables
    p = write(tmp_path, clienti=customers, ordini=orders)
    s = suggest(p["clienti"], [p["ordini"]])
    (tmp_path / "unione.yaml").write_text(SPEC, encoding="utf-8")
    assert s.spec() == load_join_spec(tmp_path / "unione.yaml")  # criterio 1
    assert "valori tutti diversi in 300 righe" in s.key.reason
    assert s.children[0].key.reason.startswith("stesso nome; 100%")
    assert not s.children[0].key.check and not s.notes


def test_the_proposal_passes_the_usual_checks(tmp_path, tables):
    customers, orders = tables
    p = write(tmp_path, clienti=customers, ordini=orders)
    report = run_join(suggest(p["clienti"], [p["ordini"]]).spec(), tmp_path, tmp_path / "t.csv")
    assert report.rows == 300 and report.children[0].time_filtered


def test_a_small_number_column_inside_the_key_range_does_not_win_over_the_name(tmp_path, tables):
    customers, orders = tables
    orders = orders.assign(eta=np.random.default_rng(0).integers(18, 80, len(orders)))
    p = write(tmp_path, clienti=customers, ordini=orders)
    assert suggest(p["clienti"], [p["ordini"]]).children[0].key.column == "id_cliente"


def test_a_link_found_only_from_the_values_is_marked_to_check(tmp_path, tables):
    customers, orders = tables
    p = write(tmp_path, clienti=customers, ordini=orders.rename(columns={"id_cliente": "codice"}))
    child = suggest(p["clienti"], [p["ordini"]]).children[0].key
    assert child.column == "codice" and child.check and "da controllare" in child.reason


def test_two_equal_candidates_give_no_proposal(tmp_path, tables):
    customers, orders = tables
    orders = orders.assign(cliente_id=orders["id_cliente"], id_cliente_bis=orders["id_cliente"])
    orders = orders.drop(columns="id_cliente")
    p = write(tmp_path, clienti=customers, ordini=orders)
    s = suggest(p["clienti"], [p["ordini"]])
    assert s.children[0].key.column is None and "scegli tu" in s.children[0].key.reason
    assert s.spec() is None


def test_tables_without_a_plausible_link_give_no_proposal_and_say_why(tmp_path, tables):
    customers, _ = tables
    other = pd.DataFrame({"codice": np.arange(5000, 5100), "valore": np.arange(100) / 3})
    p = write(tmp_path, clienti=customers, altro=other)
    s = suggest(p["clienti"], [p["altro"]])
    assert s.spec() is None and "nessuna colonna con almeno il 90%" in s.children[0].key.reason


def test_more_than_one_date_column_is_left_to_the_user(tmp_path, tables):
    customers, orders = tables
    customers = customers.assign(data_iscrizione=customers["data_rif"])
    p = write(tmp_path, clienti=customers, ordini=orders)
    s = suggest(p["clienti"], [p["ordini"]])
    assert s.time.column is None and "data_iscrizione" in s.time.reason
    spec = s.spec()
    assert spec.time is None and spec.children[0].time is None  # senza riferimento, niente filtro
    assert "non filtrano niente" in s.notes[0]


def test_decimals_and_dates_are_never_keys(tmp_path):
    entities = pd.DataFrame({"reddito": np.random.default_rng(1).normal(size=50),
                             "giorno": pd.date_range("2024-01-01", periods=50).astype(str),
                             "y": [0, 1] * 25})  # fmt: skip
    p = write(tmp_path, e=entities, c=entities[["reddito"]])
    s = suggest(p["e"], [p["c"]])
    assert s.key.column is None and "nessuna colonna intera o di testo" in s.key.reason


def test_one_to_one_with_another_unique_number_picks_the_linked_key(tmp_path):
    """Come IEEE: `TransactionDT` è unico quanto `TransactionID`, ma solo il secondo è collegato."""
    rng = np.random.default_rng(2)
    ids = np.arange(3_000_000, 3_002_000)
    tx = pd.DataFrame({"TransactionID": ids, "TransactionDT": np.arange(2000) * 37 + 86_400,
                       "isFraud": rng.integers(0, 2, 2000)})  # fmt: skip
    ident = pd.DataFrame({"TransactionID": rng.choice(ids, 900, replace=False),
                          "DeviceType": rng.choice(["mobile", "desktop"], 900)})  # fmt: skip
    p = write(tmp_path, tx=tx, ident=ident)
    s = suggest(p["tx"], [p["ident"]])
    assert s.key.column == "TransactionID" and s.children[0].key.column == "TransactionID"


def test_the_main_table_looks_swapped(tmp_path, tables):
    customers, orders = tables
    p = write(tmp_path, clienti=customers, ordini=orders)
    s = suggest(p["ordini"], [p["clienti"]])
    assert s.key.column is None and "forse la tabella principale è clienti.csv" in s.notes[0]


def test_join_with_two_files_writes_only_the_proposal_and_it_joins(tmp_path, tables, capsys):
    from cli import main

    customers, orders = tables
    p = write(tmp_path, clienti=customers, ordini=orders)
    assert main(["join", str(p["clienti"]), str(p["ordini"])]) == 0
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "clienti.csv",
        "ordini.csv",
        "unione.yaml",
    ]
    (tmp_path / "atteso.yaml").write_text(SPEC, encoding="utf-8")
    proposed = load_join_spec(tmp_path / "unione.yaml")
    assert proposed == load_join_spec(tmp_path / "atteso.yaml")
    assert "stesso nome; 100%" in capsys.readouterr().out
    out = tmp_path / "tabella.csv"
    assert main(["join", "--spec", str(tmp_path / "unione.yaml"), "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 300
    assert main(["join", str(p["clienti"]), str(p["ordini"])]) == 2  # non sovrascrive
    assert "esiste già" in capsys.readouterr().err


def test_without_a_key_the_proposal_marks_what_to_choose(tmp_path, tables, capsys):
    from cli import main

    customers, orders = tables
    orders = orders.assign(cliente_id=orders["id_cliente"], id_cliente_bis=orders["id_cliente"])
    p = write(tmp_path, clienti=customers, ordini=orders.drop(columns="id_cliente"))
    assert main(["join", str(p["clienti"]), str(p["ordini"])]) == 0
    text = (tmp_path / "unione.yaml").read_text()
    assert "DA SCEGLIERE" in text and "manca una chiave" in capsys.readouterr().out


def test_files_in_different_folders_are_refused(tmp_path, tables):
    from cli import main

    customers, orders = tables
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    customers.to_csv(tmp_path / "a" / "clienti.csv", index=False)
    orders.to_csv(tmp_path / "b" / "ordini.csv", index=False)
    assert (
        main(["join", str(tmp_path / "a" / "clienti.csv"), str(tmp_path / "b" / "ordini.csv")]) == 2
    )


def test_the_preview_tells_the_truth_and_writes_nothing(tmp_path, tables):
    """Criteri 3 e 4 di PIANO_UNIONE: numeri uguali al rapporto finale, nessun file prima."""
    from harness.join import plan_join

    customers, orders = tables
    p = write(tmp_path, clienti=customers, ordini=orders)
    spec = suggest(p["clienti"], [p["ordini"]]).spec()
    before = sorted(f.name for f in tmp_path.iterdir())
    plan = plan_join(spec, tmp_path)
    head = plan.rows(5)
    assert sorted(f.name for f in tmp_path.iterdir()) == before
    report = run_join(spec, tmp_path, tmp_path / "t.csv")
    assert plan.report == report
    child = report.children[0]
    assert child.after_time == child.rows - child.orphans - child.used > 0
    full = pd.read_csv(tmp_path / "t.csv")
    assert head["id_cliente"].tolist() == full["id_cliente"].head(5).tolist()


def test_preview_command_shows_the_counts_without_joining(tmp_path, tables, capsys):
    from cli import main

    customers, orders = tables
    write(tmp_path, clienti=customers, ordini=orders)
    (tmp_path / "unione.yaml").write_text(SPEC, encoding="utf-8")
    assert main(["join", "--spec", str(tmp_path / "unione.yaml"), "--preview"]) == 0
    out = capsys.readouterr().out
    assert "nessun file di dati scritto" in out and "successive al momento della previsione" in out
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "clienti.csv",
        "ordini.csv",
        "unione.yaml",
    ]


def test_control_characters_from_the_data_do_not_reach_the_terminal(tmp_path, tables, capsys):
    from cli import main

    customers, orders = tables
    customers = customers.assign(regione="\x1b]0;titolo\x07nord")  # sequenza del terminale
    p = write(tmp_path, clienti=customers, ordini=orders)
    assert main(["join", str(p["clienti"]), str(p["ordini"])]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out and "titolonord" in out
