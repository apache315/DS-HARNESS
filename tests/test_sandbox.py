import socket
from pathlib import Path

import pytest

from harness.run import Run
from harness.sandbox import (
    SandboxUnavailableError,
    build_profile,
    default_denied_reads,
    run_python,
    sandbox_available,
)

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def execute(run, code, timeout=20, **kw):
    script = run.scripts_dir / "s.py"
    script.write_text(code)
    return run_python(script, run.root, timeout, **kw)


def test_runs_script_with_cwd_at_run_root(run):
    res = execute(run, "print(open('input/sample.csv').readline().strip())")
    assert res.exit_code == 0 and res.stdout.strip() == "id,age,income,default"
    assert not res.timed_out and res.stderr == ""


def test_pandas_is_usable_inside_the_sandbox(run):
    res = execute(run, "import pandas as pd; print(len(pd.read_csv('input/sample.csv')))")
    assert res.exit_code == 0 and res.stdout.strip() == "8"


def test_nonzero_exit_keeps_traceback(run):
    res = execute(run, "raise ValueError('rotto')")
    assert res.exit_code == 1 and "ValueError: rotto" in res.stderr


def test_timeout_kills_the_process(run):
    res = execute(run, "while True:\n    pass", timeout=1)
    assert res.timed_out and res.exit_code is None and res.duration_s < 10


def test_timeout_kills_child_processes_too(run, tmp_path):
    marker = tmp_path / "figlio_vivo.txt"
    code = (
        "import subprocess\n"
        f"subprocess.Popen(['/bin/sh', '-c', 'sleep 3; echo vivo > {marker}'])\n"
        "import time; time.sleep(60)\n"
    )
    res = execute(run, code, timeout=1)
    assert res.timed_out
    import time

    time.sleep(4)
    assert not marker.exists()


def attempt(path, mode="w"):
    return (
        "try:\n"
        f"    open({str(path)!r}, {mode!r}).write('x')\n"
        "    print('PERMESSO')\n"
        "except OSError as e:\n"
        "    print('BLOCCATO', type(e).__name__)\n"
    )


def test_writes_outside_the_run_are_blocked(run, tmp_path):
    outside = tmp_path / "fuori.txt"
    res = execute(run, attempt(outside))
    assert res.stdout.strip() == "BLOCCATO PermissionError" and not outside.exists()


def test_relative_escape_is_blocked(run, tmp_path):
    res = execute(run, attempt("../../fuori_relativo.txt"))
    assert res.stdout.strip().startswith("BLOCCATO")
    assert not (tmp_path / "fuori_relativo.txt").exists()


def test_input_is_not_writable_even_by_path_games(run):
    before = (run.input_dir / "sample.csv").read_text()
    for target in ("input/sample.csv", "input/nuovo.csv", "events.jsonl", "artifacts/../input/x"):
        assert execute(run, attempt(target)).stdout.strip().startswith("BLOCCATO"), target
    assert (run.input_dir / "sample.csv").read_text() == before
    assert not (run.input_dir / "nuovo.csv").exists()


def test_writes_inside_artifacts_scripts_and_tmp_are_allowed(run):
    for target in ("artifacts/out.txt", "scripts/aux.txt", "tmp/x.txt"):
        assert execute(run, attempt(target)).stdout.strip() == "PERMESSO", target
    assert (run.artifacts_dir / "out.txt").read_text() == "x"


def test_network_is_blocked_even_on_loopback(run):
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        code = (
            "import socket\n"
            "try:\n"
            f"    socket.create_connection(('127.0.0.1', {port}), timeout=3)\n"
            "    print('CONNESSO')\n"
            "except OSError as e:\n"
            "    print('BLOCCATO', type(e).__name__)\n"
        )
        res = execute(run, code)
    assert res.stdout.strip() == "BLOCCATO PermissionError"


def test_denied_reads_are_blocked_and_other_reads_work(run, tmp_path):
    secret = tmp_path / "segreto.env"
    secret.write_text("TOKEN=abc")
    open_ok = tmp_path / "pubblico.txt"
    open_ok.write_text("ciao")
    code = (
        f"for p in ({str(secret)!r}, {str(open_ok)!r}):\n"
        "    try:\n"
        "        print('LETTO', open(p).read())\n"
        "    except OSError as e:\n"
        "        print('BLOCCATO', type(e).__name__)\n"
    )
    res = execute(run, code, denied_reads=[secret])
    assert res.stdout.splitlines() == ["BLOCCATO PermissionError", "LETTO ciao"]


def test_default_denied_reads_cover_project_env_and_credentials():
    denied = {str(p) for p in default_denied_reads()}
    assert any(p.endswith("/.env") for p in denied)
    assert any(p.endswith("/.ssh") for p in denied) and any(p.endswith("/.aws") for p in denied)


def test_environment_is_clean(run, monkeypatch):
    monkeypatch.setenv("KDD_API_KEY", "segreto")
    res = execute(run, "import os; print(sorted(os.environ))")
    assert "KDD_API_KEY" not in res.stdout and "HOME" in res.stdout


def test_huge_output_is_clipped_keeping_head_and_tail(run):
    code = "import sys; print('A' * 50000); print('FINE', file=sys.stderr)"
    res = execute(run, code, max_output_chars=1000)
    assert len(res.stdout) < 1200 and "troncati" in res.stdout and res.stdout.startswith("AAAA")
    assert res.stderr.strip() == "FINE"


def test_script_must_be_inside_the_run(run, tmp_path):
    outside = tmp_path / "x.py"
    outside.write_text("print(1)")
    with pytest.raises(ValueError, match="dentro il run"):
        run_python(outside, run.root, 5)


def test_profile_quotes_paths_with_spaces(tmp_path):
    root = tmp_path / "con spazi"
    root.mkdir()
    assert f'(subpath "{root / "artifacts"}")' in build_profile(root, [])


def test_refuses_to_run_without_sandbox(run, monkeypatch):
    monkeypatch.setattr("harness.sandbox.sandbox_available", lambda: False)
    with pytest.raises(SandboxUnavailableError):
        execute(run, "print(1)")
