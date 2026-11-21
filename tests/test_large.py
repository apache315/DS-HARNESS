"""R5.6: criteri di scala del giudice (tempi, memoria, risultati dei tool, campione)."""

from pathlib import Path

from benchmarks.run_real import scale_problem
from harness.run import Run

FIXTURES = Path(__file__).parent / "fixtures"
SCALE = {"max_minutes": 15, "max_tool_chars": 6000, "sample": False}


def fresh(tmp_path, name):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id=name)


def test_scale_criteria(tmp_path):
    ok = fresh(tmp_path, "ok")
    ok.log("script_run", script="scripts/m.py", exit_code=0, timed_out=False, peak_memory_mb=900.0,
           memory_exceeded=False)  # fmt: skip
    ok.log("tool_call", result_chars=5000)
    assert scale_problem(ok, {"scale": SCALE}) is None
    assert scale_problem(ok, {}) is None  # dataset senza criteri di scala
    assert scale_problem(ok, {"scale": {**SCALE, "sample": True}}) == (
        "campione atteso ma non dichiarato")  # fmt: skip

    late = fresh(tmp_path, "late")
    late.log("script_run", script="scripts/m.py", exit_code=None, timed_out=True)
    assert "timeout" in scale_problem(late, {"scale": SCALE})
    heavy = fresh(tmp_path, "heavy")
    heavy.log("script_run", script="scripts/m.py", exit_code=None, timed_out=False,
              memory_exceeded=True)  # fmt: skip
    assert "memoria" in scale_problem(heavy, {"scale": SCALE})
    long = fresh(tmp_path, "long")
    long.log("tool_call", result_chars=9000)
    assert "9000 caratteri" in scale_problem(long, {"scale": SCALE})
