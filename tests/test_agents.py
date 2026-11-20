from pathlib import Path

from harness.schemas import load_spec
from harness.tools import default_registry

AGENTS = Path(__file__).parent.parent / "agents"


def test_data_engineer_spec_is_valid_against_real_registry():
    spec = load_spec(AGENTS / "data_engineer.md", default_registry().names())
    assert spec.name == "data_engineer" and spec.outputs == ["quality_report.json"]
    assert {"write_file", "run_python", "query_duckdb"} <= set(spec.tools)
    assert "Regole di onestà" in spec.system_prompt


def test_data_engineer_prompt_matches_the_report_contract():
    spec = load_spec(AGENTS / "data_engineer.md", default_registry().names())
    profile = (AGENTS / "reference" / "profilo.py").read_text(encoding="utf-8")  # nel task (R4.3)
    for field in ("duplicates_found", "leakage_checks"):
        assert field in spec.system_prompt
    for field in ("schema_version", "duplicates_found", "leakage_checks", "single_feature_auc",
                  "cramers_v"):  # fmt: skip
        assert field in profile
    assert len(spec.source_sha256) == 64
