"""Unione di più CSV (R5.5): numeri uguali a pandas, invarianza al futuro, arresti chiari."""

import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.make_relational import SPEC, by_hand, sources
from cli import main
from harness.join import JoinError, JoinSpec, load_join_spec, report_path, run_join
from harness.profile import repeated_entities


@pytest.fixture(scope="module")
def tables():
    return sources(np.random.default_rng(7), n=300)


def write(tmp_path, customers, orders, spec=SPEC):
    customers.to_csv(tmp_path / "clienti.csv", index=False)
    orders.to_csv(tmp_path / "ordini.csv", index=False)
    (tmp_path / "unione.yaml").write_text(spec, encoding="utf-8")
    return load_join_spec(tmp_path / "unione.yaml")


def test_join_gives_the_numbers_pandas_gives_one_row_per_entity(tmp_path, tables):
    customers, orders = tables
    report = run_join(write(tmp_path, customers, orders), tmp_path, tmp_path / "out.csv")
    got = pd.read_csv(tmp_path / "out.csv")
    expected = by_hand(customers, orders)
    assert len(got) == len(customers) == report.rows and got["id_cliente"].is_unique
    pd.testing.assert_frame_equal(got[expected.columns], expected, check_dtype=False)
    child = report.children[0]
    assert child.orphans == 0 and child.time_filtered and child.used < child.rows  # futuro fuori
    assert json.loads(report_path(tmp_path / "out.csv").read_text())["rows"] == len(customers)


def test_rows_after_the_reference_time_change_nothing(tmp_path, tables):
    """Invarianza del piano: aggiungere righe figlie future non cambia nessun aggregato."""
    customers, orders = tables
    spec = write(tmp_path, customers, orders)
    run_join(spec, tmp_path, tmp_path / "prima.csv")
    future = customers[["id_cliente", "data_rif"]].assign(
        data_ordine=lambda d: (pd.to_datetime(d["data_rif"]) + pd.Timedelta(days=3)).astype(str),
        importo=9999.0, categoria="futuro").drop(columns="data_rif")  # fmt: skip
    pd.concat([orders, future]).to_csv(tmp_path / "ordini.csv", index=False)
    run_join(spec, tmp_path, tmp_path / "dopo.csv")
    assert (tmp_path / "prima.csv").read_text() == (tmp_path / "dopo.csv").read_text()


def test_without_time_columns_the_future_leaks_and_the_report_says_so(tmp_path, tables):
    customers, orders = tables
    spec = "entities: clienti.csv\nkey: id_cliente\nchildren:\n"
    spec += "  - file: ordini.csv\n    key: id_cliente\n"
    report = run_join(write(tmp_path, customers, orders, spec), tmp_path, tmp_path / "out.csv")
    assert report.children[0].used == len(orders) and "senza filtro nel tempo" in report.notes[0]


def stop(tmp_path, customers, orders, spec=SPEC):
    with pytest.raises(JoinError) as e:
        run_join(write(tmp_path, customers, orders, spec), tmp_path, tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()  # niente tabella a metà
    return str(e.value)


def test_a_repeated_or_missing_entity_key_stops(tmp_path, tables):
    customers, orders = tables
    twice = pd.concat([customers, customers.head(3)])
    assert "non è unica (3 valori ripetuti)" in stop(tmp_path, twice, orders)
    holes = customers.astype({"id_cliente": "Int64"})
    holes.loc[:4, "id_cliente"] = pd.NA
    assert "5 righe senza 'id_cliente'" in stop(tmp_path, holes, orders)


def test_keys_of_different_types_or_many_orphans_stop(tmp_path, tables):
    customers, orders = tables
    text_keys = orders.assign(id_cliente="c" + orders["id_cliente"].astype(str))
    assert "stesso tipo" in stop(tmp_path, customers, text_keys)
    strangers = orders.assign(id_cliente=orders["id_cliente"] + 10_000 * (orders.index % 4 == 0))
    assert "non c'è in clienti.csv" in stop(tmp_path, customers, strangers)


def test_unknown_columns_bad_dates_and_half_declared_time_stop(tmp_path, tables):
    customers, orders = tables
    wrong = SPEC.replace("key: id_cliente\ntime", "key: cliente\ntime", 1)
    assert "la colonna 'cliente' non c'è" in stop(tmp_path, customers, orders, wrong)
    odd = orders.astype({"data_ordine": str})
    odd.loc[:9, "data_ordine"] = "31/02/2024"
    assert "10 valori di 'data_ordine' non sono date leggibili" in stop(tmp_path, customers, odd)
    with pytest.raises(ValueError, match="serve anche `time`"):
        JoinSpec(entities="a.csv", key="k", children=[{"file": "b.csv", "key": "k", "time": "t"}])


def test_join_command_writes_the_table_and_run_carries_the_join_into_the_report(
    tmp_path, tables, capsys
):
    customers, orders = tables
    write(tmp_path, customers, orders)
    assert main(["join", "--spec", str(tmp_path / "unione.yaml"),
                 "--out", str(tmp_path / "tab.csv")]) == 0  # fmt: skip
    assert "300 righe" in capsys.readouterr().out
    assert main(["join", "--spec", str(tmp_path / "manca.yaml"), "--out", "x.csv"]) == 2
    assert "file non trovato" in capsys.readouterr().err


def test_a_folder_as_data_says_to_join_first(tmp_path):
    from cli import check_csv

    assert "cli.py join" in check_csv(tmp_path)


def test_rows_repeated_for_the_same_entity_are_recognised(tables):
    customers, orders = tables
    flat = orders.merge(customers, on="id_cliente")
    assert repeated_entities(flat, "abbandona") == ["id_cliente"]
    assert repeated_entities(customers, "abbandona") == []  # una riga per cliente: nulla
