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


def test_suspect_follows_the_threshold_of_its_method():
    from harness.schemas import SUSPECT_AT, LeakageCheck

    def check(method, value, suspect):
        return LeakageCheck(column="c", method=method, value=value, suspect=suspect)

    assert check("single_feature_auc", SUSPECT_AT["single_feature_auc"], True).suspect
    assert not check("single_feature_auc", 0.63, False).suspect
    assert check("cramers_v", 0.63, True).suspect  # stessa cifra, metodo diverso: sospetta
    with pytest.raises(ValidationError, match="soglia 0.9"):
        check("single_feature_auc", 0.63, True)  # la soglia di 0.6 applicata all'AUC: rifiutata
    with pytest.raises(ValidationError, match="suspect deve essere true"):
        check("cramers_v", 0.74, False)
