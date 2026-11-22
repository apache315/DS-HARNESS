import pytest
from pydantic import ValidationError

from harness.schemas import QualityReport, SpecError, load_spec

VALID_SPEC = """---
name: data_engineer
model: some-model
tools: [read_file, write_file]
inputs: [dataset]
outputs: [quality_report.json]
max_steps: 5
max_tokens: 1000
---
Sei il Data Engineer.

---
Una riga orizzontale nel corpo non deve rompere il parsing.
"""
TOOLS = {"read_file", "write_file", "list_files"}


def spec_file(tmp_path, text):
    p = tmp_path / "agent.md"
    p.write_text(text)
    return p


def test_load_spec_ok(tmp_path):
    spec = load_spec(spec_file(tmp_path, VALID_SPEC), TOOLS)
    assert spec.name == "data_engineer" and spec.max_steps == 5
    assert spec.system_prompt.startswith("Sei il Data Engineer.")
    assert "riga orizzontale" in spec.system_prompt


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        ("tools: [read_file, write_file]", "tools: [read_file, rm_rf]", "tool sconosciuto: rm_rf"),
        ("outputs: [quality_report.json]", "outputs: [boh.json]", "output sconosciuto: boh.json"),
        ("inputs: [dataset]", "inputs: [boh.json]", "input sconosciuto: boh.json"),
        ("max_steps: 5", "max_steps: 0", "max_steps"),
        ("max_tokens: 1000\n", "max_tokens: 1000\nextra: 1\n", "extra"),
        ("outputs: [quality_report.json]", "outputs: []", "outputs"),
    ],
)
def test_load_spec_rejects_invalid(tmp_path, old, new, fragment):
    with pytest.raises(SpecError, match=fragment):
        load_spec(spec_file(tmp_path, VALID_SPEC.replace(old, new)), TOOLS)


def test_load_spec_requires_frontmatter(tmp_path):
    with pytest.raises(SpecError, match="frontmatter"):
        load_spec(spec_file(tmp_path, "solo prompt"), TOOLS)


def test_quality_report_validation():
    ok = {
        "rows_in": 10,
        "rows_out": 9,
        "missing_by_column": {"a": 1},
        "duplicates_found": 1,
        "duplicates_removed": 1,
        "transformations": [{"description": "d", "reason": "r", "script": "scripts/p.py"}],
        "leakage_checks": [{"column": "a", "method": "cramers_v", "value": 0.2, "suspect": False}],
    }
    assert QualityReport(**ok).transformations[0].script == "scripts/p.py"
    with pytest.raises(ValidationError):
        QualityReport(**{**ok, "rows_in": -1})
    with pytest.raises(ValidationError):
        QualityReport(**{**ok, "campo_extra": 1})
    no_script = [{"description": "d", "reason": "r"}]
    with pytest.raises(ValidationError, match="script"):
        QualityReport(**{**ok, "transformations": no_script})


def leakage_report(values, suspects=()):
    checks = [
        {"column": c, "method": m, "value": v, "suspect": c in suspects} for c, m, v in values
    ]
    return {
        "rows_in": 10, "rows_out": 10, "missing_by_column": {}, "duplicates_found": 0,
        "duplicates_removed": 0, "transformations": [], "leakage_checks": checks,
    }  # fmt: skip


HARD = [(f"c{i}", "single_feature_auc", 0.6) for i in range(8)]  # come credit-g


def test_a_column_over_the_threshold_that_stands_out_is_suspect():
    values = HARD + [("leak", "single_feature_auc", 0.96)]
    assert QualityReport.model_validate(leakage_report(values, {"leak"}))
    with pytest.raises(ValidationError, match="leak"):
        QualityReport.model_validate(leakage_report(values))  # non dichiararla: rifiutato


def test_on_an_easy_problem_strong_columns_are_not_leakage():
    easy = [(f"c{i}", "single_feature_auc", 0.95) for i in range(6)] + HARD[:3]  # come wine
    assert QualityReport.model_validate(leakage_report(easy))
    with pytest.raises(ValidationError, match="nessuna colonna"):
        QualityReport.model_validate(
            leakage_report(easy, {"c0"})
        )  # la soglia 0.6 sull'AUC di Gemma


def test_a_column_that_nearly_determines_the_target_is_always_suspect():
    easy = [(f"c{i}", "single_feature_auc", 0.95) for i in range(6)]
    values = easy + [("copy", "cramers_v", 0.99)]
    assert QualityReport.model_validate(leakage_report(values, {"copy"}))


def test_regression_methods_follow_the_same_rule():
    values = [(f"c{i}", "abs_spearman", 0.4) for i in range(6)] + [
        ("leak", "abs_spearman", 0.97),
        ("group", "correlation_ratio", 0.3),
    ]
    assert QualityReport.model_validate(leakage_report(values, {"leak"}))


def test_a_group_of_strong_real_columns_is_not_leakage():
    # tumori al seno: 5 misure del tumore molto predittive, tra colonne più deboli (misurato in M8)
    group = [(f"misura{i}", "single_feature_auc", 0.97) for i in range(5)]
    weaker = [(f"c{i}", "single_feature_auc", 0.75) for i in range(10)]
    assert QualityReport.model_validate(leakage_report(group + weaker))


def test_two_leaks_are_still_found_and_a_near_copy_always_is():
    two = HARD + [("leak_a", "single_feature_auc", 0.96), ("leak_b", "single_feature_auc", 0.95)]
    assert QualityReport.model_validate(leakage_report(two, {"leak_a", "leak_b"}))
    group = [(f"misura{i}", "single_feature_auc", 0.97) for i in range(5)] + HARD
    copy = group + [("copia", "single_feature_auc", 0.995)]
    assert QualityReport.model_validate(leakage_report(copy, {"copia"}))


# --- soglia e punto di decisione solo dall'utente (KDD-22) ----------------------------------

IEEE_GOAL = "Prevedi se una transazione è fraudolenta (colonna isFraud = 1). Ottimizza per AUC-ROC e scegli una soglia che massimizzi F1."  # noqa: E501


def brief(**kw):
    from harness.schemas import Brief

    base = {"question": "q", "task_type": "classification", "target": "isFraud",
            "positive_class": "1", "success_metric": "roc_auc"}  # fmt: skip
    return Brief(**{**base, **kw})


def test_goal_numbers_read_commas_and_percent():
    from harness.schemas import goal_numbers

    assert goal_numbers("soglia 0,75 o 80%; costi 5 e 50") >= {0.75, 0.8, 80.0, 5.0, 50.0}


def test_invented_threshold_is_removed_and_the_f1_request_kept():
    from harness.schemas import keep_user_numbers

    fixed, notes = keep_user_numbers(brief(threshold=0.5, decision="f1"), IEEE_GOAL)
    assert fixed.threshold is None and fixed.decision == "f1"
    assert notes == ["soglia 0.5 non indicata dall'utente: tolta"]
    assert notes[0] in fixed.constraints


def test_user_threshold_and_costs_stay():
    from harness.schemas import keep_user_numbers

    goal = "Prevedi churn = yes. ROC-AUC, soglia 0,75. Un falso allarme costa 5, un caso perso 50."
    b = brief(threshold=0.75, decision="costs", costs={"false_positive": 5, "false_negative": 50})
    assert keep_user_numbers(b, goal) == (b, [])


def test_invented_costs_and_unasked_decision_are_removed():
    from harness.schemas import keep_user_numbers

    b = brief(decision="costs", costs={"false_positive": 1, "false_negative": 10})
    fixed, notes = keep_user_numbers(b, "Prevedi churn = yes.")
    assert fixed.costs is None and fixed.decision is None and len(notes) == 2
    fixed, _ = keep_user_numbers(brief(decision="f1"), "Prevedi churn = yes.")
    assert fixed.decision is None


def test_costs_need_both_keys_and_decision_needs_costs():
    with pytest.raises(ValidationError):
        brief(costs={"false_positive": 1})
    with pytest.raises(ValidationError):
        brief(decision="costs")
