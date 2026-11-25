"""Ingresso dei dati (R5.2): ogni caso è gestito, escluso, dichiarato o fermato, mai indovinato."""

import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from harness.ingest import (
    INGEST_FILE,
    MAX_COLUMNS,
    ingest_file,
    ingest_run,
)
from harness.run import Run
from harness.schemas import DataSpec


@pytest.fixture
def clean():
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "amount": rng.integers(100, 9000, n),
            "housing": rng.choice(["own", "rent", "free"], n),
            "class": rng.choice(["good", "bad"], n),
        }
    )


def write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
    return path


def canonical_frame(table):
    buffer = io.StringIO()
    table.to_csv(buffer, index=False)
    return pd.read_csv(io.StringIO(buffer.getvalue()))


def labels(report):
    return {(a.column, a.outcome, a.label) for a in report.actions}


def test_a_clean_file_is_accepted_without_changes(clean, tmp_path):
    path = tmp_path / "dati.csv"
    clean.to_csv(path, index=False)
    report, table = ingest_file(path)
    assert report.rejected is None and not report.changed
    assert canonical_frame(table).equals(pd.read_csv(path))


def test_semicolon_and_bom_give_the_same_table_as_the_clean_file(clean, tmp_path):
    for name, text in {
        "semicolon": clean.to_csv(index=False, sep=";"),
        "bom": "﻿" + clean.to_csv(index=False),
        "tab": clean.to_csv(index=False, sep="\t"),
    }.items():
        report, table = ingest_file(write(tmp_path, f"{name}.csv", text))
        assert report.rejected is None and report.changed, name
        assert canonical_frame(table).equals(clean), name


def test_numbers_in_local_formats_and_coded_missing_are_converted_and_declared(tmp_path):
    rows = [
        f'{i},"{i}.234,5 €",{"?" if i % 10 == 0 else i * 2},{"a" if i % 2 else "b"}'
        for i in range(1, 61)
    ]
    path = write(tmp_path, "d.csv", "x,amount,score,c\n" + "\n".join(rows) + "\n")
    report, table = ingest_file(path)
    out = canonical_frame(table)
    assert out["amount"].iloc[0] == 1234.5 and out["amount"].iloc[1] == 2234.5
    assert out["score"].isna().sum() == 6 and out["score"].iloc[0] == 2
    assert ("amount", "handled", "formato dei numeri") in labels(report)
    assert ("score", "handled", "mancanti codificati") in labels(report)
    assert "'?'" in next(a.description for a in report.actions if a.column == "score")


def test_spaces_after_the_separator_are_removed_and_declared(tmp_path):
    rows = [f"{i}, {'ab'[i % 2]} , {i * 3}, {'?' if i % 7 == 0 else 'x'}" for i in range(60)]
    report, table = ingest_file(write(tmp_path, "d.csv", "n,c,v,k\n" + "\n".join(rows)))
    out = canonical_frame(table)
    assert set(out["c"]) == {"a", "b"} and out["v"].iloc[2] == 6
    assert set(out["k"]) == {"?", "x"}  # in una categorica il punto di domanda resta una categoria
    assert {("c", "handled", "spazi"), ("v", "handled", "spazi")} <= labels(report)
    assert report.changed


def test_in_a_categorical_column_a_question_mark_stays_a_category(tmp_path):
    rows = [f"{i},{'?' if i % 5 == 0 else ('red' if i % 2 else 'blue')}" for i in range(60)]
    report, table = ingest_file(write(tmp_path, "d.csv", "x,colour\n" + "\n".join(rows)))
    assert report.rejected is None and set(table["colour"]) == {"?", "red", "blue"}


@pytest.mark.parametrize(
    ("name", "column", "cause"),
    [
        ("mixed", '"1.234,5"', "formati diversi"),
        ("ambiguous", '"1,234"', "formato dei numeri ambiguo"),
        ("nearly", "abc", "dei valori sono numeri"),
    ],
)
def test_ambiguous_numbers_stop_with_cause_and_remedy(tmp_path, name, column, cause):
    def value(i):
        if name == "mixed":
            return column if i % 2 else '"1,234.5"'
        if name == "ambiguous":
            return f'"{i},234"'
        return column if i == 7 else str(i)

    rows = [f"{i},{value(i)},{'a' if i % 2 else 'b'}" for i in range(1, 61)]
    report, table = ingest_file(write(tmp_path, f"{name}.csv", "x,v,c\n" + "\n".join(rows)))
    assert table is None and cause in report.rejected.reason
    assert "--spec" in report.rejected.remedy and report.rejected.details


def test_italian_thousands_without_decimals_are_not_read_as_pandas_would(tmp_path):
    rows = [f"{i},{'1.169' if i % 2 else '250'},{'a' if i % 2 else 'b'}" for i in range(60)]
    path = write(tmp_path, "d.csv", "x,amount,c\n" + "\n".join(rows))
    report, table = ingest_file(path)
    assert table is None and "ambiguo" in report.rejected.reason
    _, table = ingest_file(path, DataSpec(decimal=","))
    assert table["amount"].iloc[1] == 1169


def test_a_declaration_resolves_the_ambiguity(tmp_path):
    rows = [f'{i},"{i},234",{"a" if i % 2 else "b"}' for i in range(1, 61)]
    path = write(tmp_path, "d.csv", "x,v,c\n" + "\n".join(rows))
    _, table = ingest_file(path, DataSpec(decimal=","))
    assert table["v"].iloc[0] == pytest.approx(1.234)
    _, table = ingest_file(path, DataSpec(decimal="."))
    assert table["v"].iloc[0] == 1234


def test_an_encoding_that_is_not_utf8_is_never_guessed(tmp_path):
    text = "x,città\n" + "\n".join(f"{i},{'Forlì' if i % 2 else 'Roma'}" for i in range(60))
    path = write(tmp_path, "d.csv", text, encoding="cp1252")
    report, table = ingest_file(path)
    assert table is None and "UTF-8" in report.rejected.reason
    assert "encoding: cp1252" in report.rejected.remedy
    report, table = ingest_file(path, DataSpec(encoding="cp1252"))
    assert set(table["città"]) == {"Forlì", "Roma"} and ("codifica" in str(labels(report)))


def test_rows_with_a_different_number_of_fields_are_shown(tmp_path):
    rows = [f"{i},{i},a" + (",extra" if i == 7 else "") for i in range(60)]
    report, _ = ingest_file(write(tmp_path, "d.csv", "x,v,c\n" + "\n".join(rows)))
    assert "numero diverso di colonne" in report.rejected.reason
    assert report.rejected.details == ["riga 9 del file: 4 campi"]


def test_columns_without_usable_information_are_excluded_and_declared(tmp_path):
    n = 60
    df = pd.DataFrame(
        {
            "x": [i * 7 % n for i in range(n)],
            "country": "IT",
            "empty": "",
            "note": [f"nota numero {i}" for i in range(n)],
            "when": [f"2024-01-{i % 28 + 1:02d}" for i in range(n)],
            "ambiguous_day": [f"{i % 12 + 1:02d}/{(i + 3) % 12 + 1:02d}/2024" for i in range(n)],
            "c": ["a", "b"] * 30,
        }
    )
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    report, table = ingest_file(path)
    assert list(table.columns) == ["x", "c"]
    got = labels(report)
    for col, label in [("country", "costante"), ("empty", "vuota"), ("note", "testo"),
                       ("when", "data"), ("ambiguous_day", "data")]:  # fmt: skip
        assert (col, "excluded", label) in got
    ambiguous = next(a for a in report.actions if a.column == "ambiguous_day")
    assert "ambigue" in ambiguous.description


def test_sentinels_ids_and_duplicates_are_declared_without_changing_the_data(clean, tmp_path):
    df = clean.copy()
    df.loc[::10, "amount"] = -999
    with_id = df.copy()
    with_id.insert(0, "customer_id", np.random.default_rng(0).permutation(len(df)) + 1000)
    with_id.to_csv(tmp_path / "id.csv", index=False)
    report, table = ingest_file(tmp_path / "id.csv")
    assert not report.changed and canonical_frame(table).equals(with_id)
    got = labels(report)
    assert ("amount", "declared", "valori sentinella") in got
    assert ("customer_id", "declared", "interi tutti distinti") in got
    pd.concat([df, df.iloc[:2]]).to_csv(tmp_path / "dup.csv", index=False)
    report, _ = ingest_file(tmp_path / "dup.csv")
    assert not report.changed and (None, "declared", "duplicati") in labels(report)


def test_a_row_counter_is_excluded_and_a_file_in_time_order_is_pointed_out(clean, tmp_path):
    """KDD-54, su IEEE: TransactionID sale di 1 a ogni riga, TransactionDT ordina il file."""
    df = clean.copy()
    df.insert(0, "transaction_id", range(2987000, 2987000 + len(df)))
    df.insert(1, "seconds", np.sort(np.random.default_rng(0).integers(0, 10**6, len(df))))
    df.to_csv(tmp_path / "t.csv", index=False)
    report, table = ingest_file(tmp_path / "t.csv")
    assert "transaction_id" not in table.columns and "seconds" in table.columns
    got = labels(report)
    assert ("transaction_id", "excluded", "contatore di riga") in got
    assert ("seconds", "declared", "file in ordine") in got
    hint = next(a for a in report.actions if a.label == "file in ordine")
    assert "time_column" in hint.description

    # Con uno split dichiarato l'avviso tace; detta "nota prima dell'esito" la colonna resta.
    spec = DataSpec(time_column="seconds", known_before=["transaction_id"])
    report, table = ingest_file(tmp_path / "t.csv", spec)
    assert "transaction_id" in table.columns
    assert not {"contatore di riga", "file in ordine"} & {a.label for a in report.actions}


def test_user_exclusions_and_missing_codes(clean, tmp_path):
    df = clean.copy().astype({"amount": object})
    df.loc[::7, "amount"] = "-999"
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    report, table = ingest_file(path, DataSpec(exclude=["housing"], na_values=["-999"]))
    assert "housing" not in table.columns and table["amount"].isna().sum() == 9
    report, table = ingest_file(path, DataSpec(exclude=["Housing"]))
    assert table is None and "Housing" in report.rejected.reason


def test_limits_of_this_version(tmp_path, monkeypatch):
    cols = MAX_COLUMNS + 1
    wide = pd.DataFrame(np.zeros((40, cols)), columns=[f"c{i}" for i in range(cols)])
    wide.to_csv(tmp_path / "wide.csv", index=False)
    assert "colonne" in ingest_file(tmp_path / "wide.csv")[0].rejected.reason
    monkeypatch.setattr("harness.ingest.MAX_FILE_BYTES", 100)
    report, table = ingest_file(write(tmp_path, "big.csv", "a,b\n" + "1,2\n" * 60))
    assert table is None and "2 GB" in report.rejected.reason and len(report.source_sha256) == 64


def test_beyond_the_row_limit_a_declared_random_sample(tmp_path, monkeypatch):
    """R5.6: oltre MAX_ROWS righe un campione casuale con seed, dichiarato e ripetibile."""
    monkeypatch.setattr("harness.ingest.MAX_ROWS", 1000)
    rng = np.random.default_rng(5)
    n = 25_000
    df = pd.DataFrame({"i": np.arange(n), "x": rng.normal(size=n).round(4),
                       "y": rng.choice(["a", "b"], n)})  # fmt: skip
    df.to_csv(tmp_path / "lungo.csv", index=False)
    report, table = ingest_file(tmp_path / "lungo.csv")
    rows = table["i"].astype(int)
    assert len(table) == 1000 and rows.is_unique and rows.is_monotonic_increasing
    sample = next(a for a in report.actions if a.label == "campione")
    assert sample.description.startswith(f"analisi su 1000 righe di {n}")
    assert rows.max() > 0.9 * n and rows.min() < 0.1 * n  # da tutto il file
    assert ingest_file(tmp_path / "lungo.csv")[1]["i"].equals(table["i"])  # ripetibile
    assert report.rows == 1000 and report.changed


def test_every_changed_cell_is_explained_by_an_action(tmp_path):
    """Criterio (a) di R5.2: nessuna modifica non dichiarata."""
    rng = np.random.default_rng(3)
    n = 80
    original = pd.DataFrame(
        {
            "x": rng.integers(0, 50, n).astype(str),
            "amount": [
                f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
                for v in rng.uniform(100, 5000, n)
            ],  # fmt: skip
            "score": [("n.d." if i % 9 == 0 else str(i % 13)) for i in range(n)],
            "c": rng.choice(["a", "b", "?"], n),
            "constant": "k",
        }
    )
    path = tmp_path / "d.csv"
    original.to_csv(path, index=False, sep=";")
    report, table = ingest_file(path)
    explained = {a.column for a in report.actions if a.column}
    for col in original.columns:
        if col not in table.columns:
            assert col in explained, col
            continue
        before = original[col].astype(str).tolist()
        after = canonical_frame(table)[col].tolist()
        if before != [str(v) for v in after]:
            assert col in explained, col


def test_the_run_reads_only_the_canonical_table_and_keeps_no_copy(tmp_path, clean):
    path = tmp_path / "dati.csv"
    path.write_text(clean.to_csv(index=False, sep=";"))
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    report = ingest_run(run)
    canonical = run.input_dir / "dati.csv"
    assert pd.read_csv(canonical).equals(clean)
    assert not (run.root / "source").exists()  # R4: l'originale non resta nel run
    assert report.source_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report.canonical_sha256 == hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert ingest_run(run) == report  # una volta sola per run
    with pytest.raises(ValueError):
        run.resolve(INGEST_FILE, write=True)
    kinds = [json.loads(x)["kind"] for x in (run.root / "events.jsonl").read_text().splitlines()]
    assert "ingest" in kinds


def test_a_clean_file_in_a_run_keeps_its_hash(tmp_path, clean):
    path = tmp_path / "dati.csv"
    clean.to_csv(path, index=False)
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    report = ingest_run(run)
    assert report.canonical_sha256 == report.source_sha256
    assert (run.input_dir / "dati.csv").read_bytes() == path.read_bytes()


def test_declared_time_and_group_columns_are_kept_and_never_features(tmp_path):
    n = 80
    days = [f"{(i % 28) + 1:02d}/{(i // 28) % 12 + 1:02d}/2024" for i in range(n)]
    df = pd.DataFrame({"quando": days, "cliente": [f"c{i % 20}" for i in range(n)],
                       "x": range(n), "y": ["a", "b"] * (n // 2)})  # fmt: skip
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    report, table = ingest_file(path, DataSpec(time_column="quando", date_format="%d/%m/%Y"))
    assert table["quando"].iloc[0] == "2024-01-01" and "quando" in table.columns
    assert ("quando", "handled", "colonna del tempo") in labels(report)
    report, table = ingest_file(path, DataSpec(group_column="cliente"))
    assert ("cliente", "declared", "gruppo") in labels(report) and "cliente" in table.columns
    report, _ = ingest_file(path, DataSpec(time_column="Quando"))
    assert "Quando" in report.rejected.reason


def test_an_ambiguous_or_incomplete_time_column_stops(tmp_path):
    days = [f"{i % 12 + 1:02d}/{(i + 3) % 12 + 1:02d}/2024" for i in range(60)]
    path = write(tmp_path, "d.csv", "t,x\n" + "\n".join(f"{d},{i}" for i, d in enumerate(days)))
    report, _ = ingest_file(path, DataSpec(time_column="t"))
    assert "date_format" in report.rejected.remedy
    path = write(
        tmp_path, "e.csv", "t,x\n" + "\n".join(f"{'' if i == 3 else i},{i}" for i in range(60))
    )
    report, _ = ingest_file(path, DataSpec(time_column="t"))
    assert "1 righe senza valore" in report.rejected.reason


def test_rows_equal_but_for_an_identifier_are_declared_as_near_duplicates(clean, tmp_path):
    df = pd.concat([clean, clean.iloc[:12]], ignore_index=True)
    df.insert(0, "pratica", range(5000, 5000 + len(df)))
    df.to_csv(tmp_path / "d.csv", index=False)
    report, _ = ingest_file(tmp_path / "d.csv")
    near = next(a for a in report.actions if a.label == "quasi duplicati")
    assert near.description.startswith("12 righe") and "group_column" in near.description


def test_one_chance_near_duplicate_in_many_rows_is_not_an_entity(tmp_path):
    rows = ["id,a,y"] + [f"{i},{i * 1.5},{i % 2}" for i in range(500)] + ["9999,0.0,0"]
    path = tmp_path / "d.csv"
    path.write_text("\n".join(rows) + "\n")
    report, _ = ingest_file(path)
    assert not [a for a in report.actions if a.label == "quasi duplicati"]  # 1 su 501: caso
