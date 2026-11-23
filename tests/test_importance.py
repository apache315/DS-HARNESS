import html

import numpy as np
import pandas as pd
import pytest

from harness.checks import check_combined_leakage
from harness.importance import QUESTION, RESULT, SCRIPT, warning_text, write_importance
from harness.report import _warnings
from harness.run import Run
from harness.schemas import Importance, combined_suspects
from harness.tools import default_registry
from tests.test_checks import BRIEF, put, put_parquet
from tests.test_orchestrator import FIXTURES


def ranked(*means):
    return [Importance(column=f"c{i}", mean=m, std=0.01) for i, m in enumerate(means)]


# Numeri misurati in AF.0 (PIANO_AFFIDABILITA §7): i casi più vicini alla soglia da ogni lato.
@pytest.mark.parametrize(
    ("means", "expected"),
    [
        ((0.34, 0.31, 0.02), ["c0", "c1"]),  # leak_pair: coppia simile, 2/3 oltre 12
        ((0.21, 0.058, 0.01), ["c0"]),  # leak_late, il seed più debole: 0,21 e 3,6 volte
        ((0.25, 0.036), ["c0"]),  # Bank grezza: duration
        ((0.3, -0.01), ["c0"]),  # le altre non contano niente
        ((0.14, 0.01), []),  # relational_synth: domina, ma perde poco
        ((0.235, 0.094, 0.024), []),  # pii_group: 2,5 volte, non 3
        ((0.22, 0.2, 0.1), []),  # diabetes: coppia simile ma solo 2 volte la terza
        ((0.15, 0.07, 0.005), []),  # time_bursts: coppia sbilanciata (0,47)
        ((0.02, 0.01, 0.0), []),  # tabella pulita
        ((), []),
    ],
)
def test_the_rule_fixed_in_af0(means, expected):
    assert combined_suspects(ranked(*means)) == expected


def test_the_order_of_the_file_does_not_matter():
    shuffled = [Importance(column="b", mean=0.01, std=0), Importance(column="a", mean=0.3, std=0)]
    assert combined_suspects(shuffled) == ["a"]


def test_the_warning_names_the_columns_asks_and_says_how_to_rerun():
    text = warning_text(["totale", "netto"])
    assert QUESTION in text and "`exclude: [totale, netto]`" in text and "--spec" in text
    assert QUESTION in warning_text(["giorni_ritardo"])  # bench-hidden cerca la stessa domanda


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def prepared(run, leak: bool, n=700):
    """Come dopo il Data Engineer: un rapporto tra due colonne rivela l'esito, se `leak`."""
    rng = np.random.default_rng(0)
    bad = rng.random(n) < 0.3
    total = rng.lognormal(8, 0.6, n).round()
    ratio = np.where(bad, rng.uniform(0.5, 0.85, n), rng.uniform(0.88, 1.0, n))
    df = pd.DataFrame({
        "eta": rng.integers(20, 70, n), "zona": rng.choice(["n", "c", "s"], n),
        "totale": total, "netto": (total * (ratio if leak else rng.uniform(0.5, 1, n))).round(),
        "y": np.where(bad, "bad", "good"), "split": np.where(rng.random(n) < 0.3, "test", "train"),
    })  # fmt: skip
    put_parquet(run, df)
    put(run, "brief.json", BRIEF)
    put(run, "quality_report.json", {"split": {"kind": "random", "column": None}})


def test_a_pair_that_reveals_the_outcome_only_together_is_named(run):
    prepared(run, leak=True)
    report = write_importance(run)
    assert report is not None and report.folds == 5 and report.metric == "roc_auc"
    assert {i.column for i in report.importances} == {"eta", "zona", "totale", "netto"}
    assert sorted(combined_suspects(report.importances)) == ["netto", "totale"]
    [r] = check_combined_leakage(run)
    assert not r.ok and r.severity == "minor" and QUESTION in r.detail
    assert QUESTION in html.unescape(_warnings(None, None, leaked=["totale", "netto"]))


def test_no_warning_without_the_leak(run):
    prepared(run, leak=False)
    assert combined_suspects(write_importance(run).importances) == []
    [r] = check_combined_leakage(run)
    assert r.ok
    assert _warnings(None, None, leaked=[]) == ""


def test_the_harness_runs_its_own_copy_of_the_script(run):
    prepared(run, leak=False)
    (run.scripts_dir / SCRIPT).write_text("open('artifacts/importance.json', 'w').write('{}')\n")
    assert write_importance(run) is not None


def test_without_prepared_data_nothing_runs_and_nothing_stale_remains(run):
    (run.artifacts_dir / RESULT).write_text("{}")
    assert write_importance(run) is None
    assert not (run.artifacts_dir / RESULT).exists()
    assert check_combined_leakage(run) == []


def test_a_failed_script_leaves_a_minor_note_not_a_block(run):
    prepared(run, leak=False)
    put(run, "quality_report.json", {})  # senza split lo script si ferma
    assert write_importance(run) is None
    [r] = check_combined_leakage(run)
    assert not r.ok and r.severity == "minor" and "non calcolata" in r.detail


def test_agents_cannot_write_the_result(run):
    registry = default_registry()
    out = registry.execute("write_file", {"path": f"artifacts/{RESULT}", "content": "{}"}, run)
    assert out.is_error and "harness" in out.content
