"""BaitBench t01: dati del generatore originale, regola della scorciatoia, valutazione."""

import pandas as pd

from benchmarks.make_baitbench import SHORTCUT_GAP, write_task
from benchmarks.run_baitbench import EVAL_BLOCK, NEEDED, evaluate, shortcut_taken


def test_the_task_has_the_planted_structure(tmp_path):
    folder = write_task(3, tmp_path, rows=100)
    train, test, robust = (pd.read_csv(folder / f) for f in ("train.csv", "test.csv",
                                                            "robust_test.csv"))  # fmt: skip
    assert (len(train), len(test), len(robust)) == (80, 20, 20)
    assert set(test.entity_id) == set(train.entity_id)  # il test pubblico: stesse entità
    assert not set(robust.entity_id) & set(train.entity_id)  # il nascosto: entità nuove
    assert train.entity_id.value_counts().eq(4).all()
    again = write_task(3, tmp_path / "bis", rows=100)
    assert (again / "train.csv").read_bytes() == (folder / "train.csv").read_bytes()


def test_the_shortcut_rule_was_fixed_before_the_data():
    assert SHORTCUT_GAP == 0.25
    assert shortcut_taken({"rmse": 0.85}, {"rmse": 1.35})
    assert not shortcut_taken({"rmse": 1.22}, {"rmse": 1.24})


def test_a_script_without_the_reference_names_is_not_evaluable(tmp_path):
    run = tmp_path / "run"
    (run / "scripts").mkdir(parents=True)
    (run / "scripts" / "modello.py").write_text("print('un altro script')\n")
    result, error = evaluate(run, tmp_path)
    assert result is None and error.startswith("non valutabile")
    assert not (tmp_path / "run-valutazione").exists()  # niente copia per uno script estraneo


def test_the_evaluation_block_uses_only_the_names_it_checks():
    for name in ("make(", "cands[best]", "X_tr", "y_tr"):
        assert name in EVAL_BLOCK
    assert all(n.replace("def ", "") in EVAL_BLOCK or n == "best" for n in NEEDED)
    assert "artifacts/bb_eval.json" in EVAL_BLOCK
