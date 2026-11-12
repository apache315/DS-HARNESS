from pathlib import Path

from harness.schemas import load_spec
from harness.tools import default_registry

AGENTS = Path(__file__).parent.parent / "agents"


def test_data_engineer_spec_is_valid_against_real_registry():
    spec = load_spec(AGENTS / "data_engineer.md", default_registry().names())
    assert spec.name == "data_engineer" and spec.outputs == ["quality_report.json"]
    assert {"write_file", "run_python", "query_duckdb"} <= set(spec.tools)
    assert "Regole di onestà" in spec.system_prompt
