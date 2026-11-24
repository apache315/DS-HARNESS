"""KDD-20: le colonne note solo dopo l'esito, dichiarate dall'utente, non arrivano al Modeler."""

import pandas as pd
import pytest
from pydantic import ValidationError

from harness.ingest import ingest_file
from harness.report import known_columns
from harness.schemas import DataSpec


@pytest.fixture
def data(tmp_path):
    n = 60
    df = pd.DataFrame({
        "eta": range(20, 20 + n),
        "importo": [100 + 7 * i for i in range(n)],
        "rimborsato": [i % 2 for i in range(n)],  # noto solo dopo l'esito
        "esito": ["bad" if i % 2 else "good" for i in range(n)],
    })  # fmt: skip
    path = tmp_path / "dati.csv"
    df.to_csv(path, index=False)
    return path


def test_a_column_known_only_after_the_outcome_never_reaches_the_modeler(data):
    spec = DataSpec(after_outcome=["rimborsato"], known_before=["eta", "importo"])
    report, table = ingest_file(data, spec)
    assert report.rejected is None and "rimborsato" not in table.columns
    actions = {(a.column, a.outcome, a.label) for a in report.actions}
    assert ("rimborsato", "excluded", "nota dopo l'esito") in actions
    assert {"eta", "importo", "esito"} <= set(table.columns)


def test_without_answers_nothing_changes(data):
    report, table = ingest_file(data)
    assert "rimborsato" in table.columns and report.spec.after_outcome == []


def test_the_same_column_cannot_be_before_and_after():
    with pytest.raises(ValidationError, match="prima e dopo"):
        DataSpec(after_outcome=["x"], known_before=["x"])
    with pytest.raises(ValidationError, match="colonna del tempo"):
        DataSpec(time_column="x", after_outcome=["x"])


def test_unknown_names_stop_like_exclude(data):
    report, _ = ingest_file(data, DataSpec(after_outcome=["manca"]))
    assert report.rejected is not None and "manca" in report.rejected.reason


def test_the_report_lists_confirmed_and_excluded_columns(data):
    report, _ = ingest_file(data, DataSpec(after_outcome=["rimborsato"], known_before=["eta"]))
    html = __import__("html").unescape(known_columns(report))
    assert "Note prima dell'esito" in html and "eta" in html
    assert "Note solo dopo l'esito" in html and "rimborsato" in html
    plain, _ = ingest_file(data)
    assert known_columns(plain) == ""  # run da script: niente di nuovo nel report


def test_columns_are_ranked_by_strength_on_one_scale(tmp_path):
    """AUC 0,5 vuol dire nessun legame, V di Cramér 0 pure: si confrontano su una scala sola."""
    from harness.app.wizard import association

    n = 200
    df = pd.DataFrame({
        "rumore": [(i * 37) % 101 for i in range(n)],  # AUC ~0,5: nessun legame
        # legame moderato, come checking_status in credit-g (V ~0,4)
        "stato": [("A" if i % 10 < 7 else "B") if i % 2 else ("A" if i % 10 < 3 else "B")
                  for i in range(n)],
        "esito": ["bad" if i % 2 else "good" for i in range(n)],
    })  # fmt: skip
    path = tmp_path / "x.csv"
    df.to_csv(path, index=False)
    ranked = [c for c, _, _ in association(path, "esito", "binary", "bad")]
    assert ranked[0] == "stato"
