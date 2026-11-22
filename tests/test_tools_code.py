from pathlib import Path

import pandas as pd
import pytest

from harness.events import read_events
from harness.run import Run
from harness.tools import default_registry

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


@pytest.fixture
def reg():
    return default_registry()


def write_script(run, code, name="s.py"):
    (run.scripts_dir / name).write_text(code)
    return f"scripts/{name}"


# --- run_python -----------------------------------------------------------------------------


def test_run_python_returns_stdout_and_logs_script_run(reg, run):
    path = write_script(run, "import pandas as pd; print(pd.read_csv('input/sample.csv').shape)")
    out = reg.execute("run_python", {"path": path}, run)
    assert not out.is_error and "(8, 4)" in out.content and "exit_code=0" in out.content
    ev = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "script_run"]
    assert ev[0]["script"] == path and ev[0]["exit_code"] == 0 and ev[0]["timed_out"] is False


def test_run_python_failure_is_an_error_with_traceback(reg, run):
    path = write_script(run, "print('prima'); raise KeyError('colonna_inesistente')")
    out = reg.execute("run_python", {"path": path}, run)
    assert out.is_error and "exit_code=1" in out.content
    assert "prima" in out.content and "KeyError" in out.content and "stderr" in out.content


def test_run_python_timeout_is_an_error(reg, run):
    path = write_script(run, "while True:\n    pass")
    out = reg.execute("run_python", {"path": path, "timeout_s": 1}, run)
    assert out.is_error and "TIMEOUT" in out.content


def test_run_python_only_executes_scripts_in_scripts_dir(reg, run):
    out = reg.execute("run_python", {"path": "input/sample.csv"}, run)
    assert out.is_error and "scripts/" in out.content
    out = reg.execute("run_python", {"path": "scripts/manca.py"}, run)
    assert out.is_error and "non trovato" in out.content
    assert reg.execute("run_python", {"path": "../x.py"}, run).is_error
    assert reg.execute("run_python", {"path": "scripts/a.py", "timeout_s": 9999}, run).is_error


def test_run_python_script_cannot_modify_input(reg, run):
    before = (run.input_dir / "sample.csv").read_text()
    path = write_script(run, "open('input/sample.csv', 'w').write('boom')")
    out = reg.execute("run_python", {"path": path}, run)
    assert out.is_error and "PermissionError" in out.content
    assert (run.input_dir / "sample.csv").read_text() == before


# --- query_duckdb ---------------------------------------------------------------------------


def q(reg, run, sql, **kw):
    return reg.execute("query_duckdb", {"sql": sql, **kw}, run)


def test_query_counts_rows_and_lists_views(reg, run):
    out = q(reg, run, "SELECT count(*) AS n, count(income) AS non_null FROM sample")
    assert not out.is_error
    header, cols, row = out.content.split("\n")
    assert "viste disponibili: sample" in header and cols == "n\tnon_null" and row == "8\t6"


def test_query_summarize_and_describe_are_allowed(reg, run):
    assert not q(reg, run, "SUMMARIZE sample").is_error
    assert not q(reg, run, "DESCRIBE sample").is_error


def test_query_max_rows_truncates(reg, run):
    out = q(reg, run, "SELECT * FROM sample", max_rows=3)
    assert "righe mostrate: 3" in out.content and "max_rows=3" in out.content
    assert len(out.content.split("\n")) == 2 + 3


def test_query_sees_parquet_artifacts(reg, run):
    pd.DataFrame({"x": [1, 2, 3]}).to_parquet(run.artifacts_dir / "clean.parquet")
    out = q(reg, run, "SELECT sum(x) FROM clean")
    assert not out.is_error and out.content.endswith("6")
    assert "sample, clean" in out.content


@pytest.mark.parametrize(
    "sql",
    [
        "DROP VIEW sample",
        "CREATE TABLE t AS SELECT 1",
        "INSERT INTO sample VALUES (1,1,1,1)",
        "COPY sample TO 'artifacts/out.csv'",
        "ATTACH 'x.db'",
        "INSTALL httpfs",
        "SET enable_external_access=true",
        "SELECT 1; SELECT 2",
        "PRAGMA database_list",
    ],
)
def test_query_rejects_anything_but_one_read_only_statement(reg, run, sql):
    out = q(reg, run, sql)
    assert out.is_error
    assert not (run.artifacts_dir / "out.csv").exists()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('/etc/hosts')",
        "SELECT * FROM read_text('/etc/hosts')",
        "SELECT * FROM glob('/*')",
        "SELECT * FROM read_csv('../../../../etc/hosts')",
    ],
)
def test_query_cannot_read_files_outside_input_and_artifacts(reg, run, sql):
    out = q(reg, run, sql)
    assert out.is_error and "Error" in out.content


def test_query_bad_sql_and_unknown_table_are_clean_errors(reg, run):
    assert "Error" in q(reg, run, "SELEC 1").content
    out = q(reg, run, "SELECT * FROM inesistente")
    assert out.is_error and "inesistente" in out.content


def test_query_input_file_is_untouched(reg, run):
    before = (run.input_dir / "sample.csv").read_text()
    q(reg, run, "COPY sample TO 'input/sample.csv'")
    assert (run.input_dir / "sample.csv").read_text() == before


# --- controllo statico sugli errori inghiottiti ---------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "try:\n    x = 1 / 0\nexcept:\n    pass",
        "try:\n    x = 1 / 0\nexcept Exception:\n    pass",
        "for i in range(3):\n    try:\n        1 / 0\n    except ValueError:\n        continue",
        "try:\n    x = 1 / 0\nexcept Exception:\n    'ignorato'",
        "def f():\n    try:\n        1 / 0\n    except Exception:\n        pass\n",
    ],
)
def test_run_python_rejects_scripts_that_swallow_errors(reg, run, body):
    path = write_script(run, body + "\nprint('eseguito')")
    out = reg.execute("run_python", {"path": path}, run)
    assert out.is_error and "rifiutato" in out.content and "non eseguito" in out.content
    assert "eseguito'" not in out.content
    assert not [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "script_run"]


@pytest.mark.parametrize(
    "body",
    [
        "try:\n    1 / 0\nexcept ZeroDivisionError as e:\n    print('errore:', e)",
        "try:\n    1 / 0\nexcept ZeroDivisionError:\n    raise",
        "try:\n    1 / 0\nexcept ZeroDivisionError:\n    x = 0\n    print(x)",
        "try:\n    pass\nfinally:\n    print('ok')",
    ],
)
def test_run_python_accepts_handlers_that_do_something(reg, run, body):
    out = reg.execute("run_python", {"path": write_script(run, body)}, run)
    assert "rifiutato" not in out.content


def test_syntax_errors_are_not_rejected_by_the_check_but_fail_normally(reg, run):
    out = reg.execute("run_python", {"path": write_script(run, "def (:")}, run)
    assert out.is_error and "SyntaxError" in out.content and "rifiutato" not in out.content


def test_no_tool_result_can_fill_the_context_of_a_small_model(reg, run):
    from harness.tools import MAX_RESULT_CHARS

    # 150 colonne: 5 righe di CSV erano 14.218 caratteri, ~12.000 token su 8.192 (misurato in R1).
    wide = run.input_dir / "largo.csv"
    header = ",".join(f"feature_numerica_{i:03d}" for i in range(150))
    wide.write_text(header + "\n" + "\n".join(",".join(["0.123456789"] * 150) for _ in range(9)))
    (run.scripts_dir / "stampa.py").write_text("print('z' * 50_000)")
    results = [
        reg.execute("read_file", {"path": "input/largo.csv", "limit": 5}, run),
        reg.execute("query_duckdb", {"sql": "SELECT * FROM largo", "max_rows": 9}, run),
        reg.execute("run_python", {"path": "scripts/stampa.py"}, run),
    ]
    assert MAX_RESULT_CHARS <= 6_000
    for r in results:
        assert not r.is_error and len(r.content) < MAX_RESULT_CHARS + 300, r.content[:80]
    assert "ne restano" in results[0].content.split("\n", 1)[0]


def test_script_time_grows_with_the_data_and_has_a_ceiling(tmp_path):
    from harness.profile import write_profile
    from harness.schemas import DataProfile
    from harness.tools import MAX_SCRIPT_S, script_seconds

    run = Run.create(Path(__file__).parent / "fixtures" / "sample.csv", base=tmp_path, run_id="r")
    assert script_seconds(run, 5) == 5  # senza profilo né ingresso decide l'agente
    from harness.ingest import INGEST_FILE
    from harness.schemas import IngestReport

    report = IngestReport(source_file="x.csv", source_sha256="0" * 64, rows=120_000)
    (run.root / INGEST_FILE).write_text(report.model_dump_json())
    assert script_seconds(run, 60) == 60 + 120_000 // 500  # profilo fallito: le righe dell'ingresso
    for rows, expected in [(1_000, 62), (50_000, 160), (100_000, 260), (10_000_000, MAX_SCRIPT_S)]:
        profile = DataProfile(file="x.csv", rows=rows, columns=3, duplicates=0, column_profiles=[])
        write_profile(run, profile)
        assert script_seconds(run, 30) == expected
    assert script_seconds(run, 300) == MAX_SCRIPT_S
    wide = DataProfile(file="x.csv", rows=20_000, columns=500, duplicates=0, column_profiles=[])
    write_profile(run, wide)  # R5.6: 145 s misurati; le sole righe davano 100 s
    assert script_seconds(run, 30) == 260


def test_agent_time_covers_two_runs_of_the_longest_script(tmp_path):
    from harness.profile import write_profile
    from harness.schemas import DataProfile
    from harness.tools import agent_seconds

    run = Run.create(Path(__file__).parent / "fixtures" / "sample.csv", base=tmp_path, run_id="r")
    assert agent_seconds(run, 300) == 300  # senza profilo: quello della spec
    write_profile(run, DataProfile(file="x.csv", rows=1_000, columns=21, duplicates=0,
                                   column_profiles=[]))  # fmt: skip
    assert agent_seconds(run, 300) == 300  # credit-g: invariato
    write_profile(run, DataProfile(file="x.csv", rows=20_000, columns=500, duplicates=0,
                                   column_profiles=[]))  # fmt: skip
    assert agent_seconds(run, 300) == 2 * 260 + 120


def test_query_reads_a_csv_like_pandas(reg, tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("flag,day,n\n" + "yes,2024-01-02,NA\nno,2024-01-03,4\n" * 3)
    run = Run.create(data, base=tmp_path / "runs", run_id="r")
    out = q(reg, run, "SELECT DISTINCT flag, day FROM d ORDER BY flag").content
    assert "yes" in out and "True" not in out and "2024-01-02" in out
    out = q(reg, run, "SELECT count(n) AS present FROM d").content
    assert out.endswith("\n3")  # "NA" è un mancante, come per pandas
