import json

import pytest

from benchmarks.compare_batches import compare, format_comparison, load, main, per_dataset
from benchmarks.run_benchmark import _rate


def batch(tokens=1000, seconds=100.0, iterations=0, found=5, useful=0, false=0, failures=0):
    def record(dataset, i):
        return {
            "dataset": dataset, "repeat": i, "outcome": "valid", "status": "approved",
            "iterations": iterations, "duration_s": seconds,
            "input_tokens": tokens, "output_tokens": 0,
        }  # fmt: skip

    summary = [
        {"dataset": "leak_numeric", "agent_failures": failures, "leakage_found": _rate(found, 5),
         "declared_useful": _rate(5, 5), "false_alarms": _rate(0, 5)},
        {"dataset": "no_signal", "agent_failures": 0, "leakage_found": None,
         "declared_useful": _rate(useful, 5), "false_alarms": _rate(false, 5)},
    ]  # fmt: skip
    records = [record(d, i) for d in ("leak_numeric", "no_signal") for i in range(5)]
    return {"kind": "pipeline", "summary": summary, "records": records}


def test_per_dataset_averages_only_valid_runs():
    data = batch(tokens=1000)
    data["records"][0]["outcome"] = "agent_failure"
    data["records"][0]["input_tokens"] = 999999
    assert per_dataset(data)["leak_numeric"]["tokens"] == 1000.0
    assert per_dataset(data)["leak_numeric"]["valid"] == 4


def test_less_tokens_and_time_with_the_same_rates_meets_the_criterion():
    r = compare(batch(tokens=1000, seconds=100), batch(tokens=800, seconds=80, iterations=0))
    assert r["criterion"] and r["worsened"] == []
    assert r["tokens"] == (1000.0, 800.0) and r["seconds"] == (100.0, 80.0)


def test_cheaper_but_finding_less_leakage_fails_the_criterion():
    r = compare(batch(), batch(tokens=500, seconds=50, found=3))
    assert not r["criterion"] and r["worsened"] == ["leak_numeric: leakage_found"]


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


def test_more_tokens_or_more_time_does_not_meet_the_criterion_even_with_equal_rates():
    assert not compare(batch(), batch(tokens=1100, seconds=50))["criterion"]
    assert not compare(batch(), batch(tokens=900, seconds=120))["criterion"]
    assert not compare(batch(), batch())["criterion"]  # nessun miglioramento


def test_nothing_in_common_is_not_a_pass():
    other = batch()
    other["summary"] = [dict(s, dataset="altro") for s in other["summary"]]
    other["records"] = [dict(r, dataset="altro") for r in other["records"]]
    assert not compare(batch(), other)["criterion"]


def test_the_table_shows_before_and_after_and_the_verdict():
    text = format_comparison(compare(batch(), batch(tokens=800, seconds=80)))
    assert "1000.0 -> 800.0" in text and "100.0 -> 80.0" in text
    assert "Criterio M5 (token e tempo giù, tassi non peggiori): soddisfatto" in text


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
