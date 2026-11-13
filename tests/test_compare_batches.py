import json

import pytest

from benchmarks.compare_batches import compare, format_comparison, load, main, per_dataset
from benchmarks.run_benchmark import _rate


def batch(
    tokens=1000, seconds=100.0, iterations=0, removed=5, useful=0, false=0, failures=0, drops=0
):
    def record(dataset, i):
        return {
            "dataset": dataset, "repeat": i, "outcome": "valid", "status": "approved",
            "iterations": iterations, "duration_s": seconds,
            "input_tokens": tokens, "output_tokens": 0,
        }  # fmt: skip

    summary = [
        {"dataset": "leak_numeric", "agent_failures": failures,
         "leakage_removed": _rate(removed, 5), "declared_useful": _rate(5, 5),
         "false_alarms": _rate(0, 5), "false_drops": _rate(drops, 5)},
        {"dataset": "no_signal", "agent_failures": 0, "leakage_removed": None,
         "declared_useful": _rate(useful, 5), "false_alarms": _rate(false, 5),
         "false_drops": _rate(0, 5)},
    ]  # fmt: skip
    records = [record(d, i) for d in ("leak_numeric", "no_signal") for i in range(5)]
    return {"kind": "pipeline", "summary": summary, "records": records}


def test_per_dataset_averages_only_valid_runs():
    data = batch(tokens=1000)
    data["records"][0]["outcome"] = "agent_failure"
    data["records"][0]["input_tokens"] = 999999
    assert per_dataset(data)["leak_numeric"]["tokens"] == 1000.0
    assert per_dataset(data)["leak_numeric"]["valid"] == 4


def test_less_tokens_with_the_same_rates_meets_the_criterion():
    r = compare(batch(tokens=1000, seconds=100), batch(tokens=800, seconds=80))
    assert r["criterion"] and r["worsened"] == []
    assert r["tokens"] == (1000.0, 800.0) and r["seconds"] == (100.0, 80.0)


def test_fewer_iterations_at_equal_tokens_meets_the_criterion():
    r = compare(batch(iterations=1), batch(iterations=0))
    assert r["criterion"] and r["iterations"] == (1.0, 0.0)


def test_time_is_reported_but_does_not_decide():
    assert compare(batch(seconds=100), batch(tokens=800, seconds=130))["criterion"]
    assert not compare(batch(seconds=100), batch(seconds=50))["criterion"]  # solo tempo: no


def test_cheaper_but_leaving_leakage_in_the_data_fails_the_criterion():
    r = compare(batch(), batch(tokens=500, seconds=50, removed=3))
    assert not r["criterion"] and r["worsened"] == ["leak_numeric: leakage_removed"]


def test_cheaper_but_dropping_columns_that_were_not_planted_fails():
    r = compare(batch(), batch(tokens=500, seconds=50, drops=1))
    assert not r["criterion"] and r["worsened"] == ["leak_numeric: false_drops"]


def test_an_older_batch_without_false_drops_is_still_comparable():
    old = batch()
    for row in old["summary"]:
        del row["false_drops"]
    assert compare(old, batch(tokens=500))["criterion"]


def test_cheaper_but_declaring_a_useless_model_useful_fails():
    r = compare(batch(), batch(tokens=500, seconds=50, useful=1))
    assert not r["criterion"] and r["worsened"] == ["no_signal: declared_useful"]


def test_cheaper_but_with_more_false_alarms_or_agent_failures_fails():
    assert compare(batch(), batch(tokens=500, seconds=50, false=1))["worsened"] == [
        "no_signal: false_alarms"
    ]
    assert compare(batch(), batch(tokens=500, seconds=50, failures=1))["worsened"] == [
        "leak_numeric: fallimenti dell'agente"
    ]


def test_more_tokens_or_more_iterations_fails_even_if_the_other_goes_down():
    assert not compare(batch(), batch(tokens=1100, seconds=50))["criterion"]
    assert not compare(batch(iterations=0), batch(tokens=900, iterations=1))["criterion"]
    assert not compare(batch(), batch())["criterion"]  # nessun miglioramento


def test_nothing_in_common_is_not_a_pass():
    other = batch()
    other["summary"] = [dict(s, dataset="altro") for s in other["summary"]]
    other["records"] = [dict(r, dataset="altro") for r in other["records"]]
    assert not compare(batch(), other)["criterion"]


def test_the_table_shows_before_and_after_and_the_verdict():
    text = format_comparison(compare(batch(), batch(tokens=800, seconds=80)))
    assert "1000.0 -> 800.0" in text and "100.0 -> 80.0" in text
    assert "Criterio M5 (token e iterazioni giù, tassi non peggiori): soddisfatto" in text
    assert "indicativi, non decidono" in text


def test_main_exit_code_follows_the_criterion_and_rejects_other_files(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(batch()))
    b.write_text(json.dumps(batch(tokens=800, seconds=80)))
    assert main([str(a), str(b)]) == 0
    assert main([str(b), str(a)]) == 1  # al contrario: peggiora
    wrong = tmp_path / "c.json"
    wrong.write_text(json.dumps({"kind": "dataset"}))
    with pytest.raises(SystemExit) as e:
        main([str(a), str(wrong)])
    assert e.value.code == 2
    with pytest.raises(ValueError):
        load(wrong)
    capsys.readouterr()
