"""Attacchi a sandbox e tool emersi dalla revisione del 2026-11-12: ognuno è un test di regressione.

Le sonde sono codice ostile eseguito solo dentro la sandbox: se la difesa regge, stampano BLOCCATO.
I run stanno dentro la home, perché la lista bianca delle letture vale per la home.
"""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from harness.run import Run
from harness.sandbox import PROJECT_ROOT, run_python, sandbox_available
from harness.tools import default_registry

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
FIXTURES = Path(__file__).parent / "fixtures"
HOME = Path.home().resolve()


@pytest.fixture
def base():
    d = Path(tempfile.mkdtemp(prefix=".kdd-sec-", dir=HOME)).resolve()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def run(base):
    return Run.create(FIXTURES / "sample.csv", base=base / "runs", run_id="r1")


@pytest.fixture
def reg():
    return default_registry()


def execute(run, code, timeout=20, **kw):
    script = run.scripts_dir / "s.py"
    script.write_text(code)
    return run_python(script, run.root, timeout, **kw)


def blocked(code_that_must_fail: str) -> str:
    """Script che stampa BLOCCATO se l'istruzione fallisce con OSError, PERMESSO altrimenti."""
    body = "\n".join("    " + line for line in code_that_must_fail.strip().splitlines())
    return (
        "import os, signal, subprocess, sys\n"
        "try:\n" + body + "\n    print('PERMESSO')\n"
        "except OSError as e:\n    print('BLOCCATO', type(e).__name__)\n"
    )


def finishes_within(fn, seconds):
    result = {}
    t = threading.Thread(target=lambda: result.update(value=fn()), daemon=True)
    t.start()
    t.join(seconds)
    return None if t.is_alive() else result["value"]


# --- segnali --------------------------------------------------------------------------------


def test_script_cannot_kill_other_processes(run):
    decoy = subprocess.Popen(["sleep", "30"])
    try:
        res = execute(run, blocked(f"os.kill({decoy.pid}, signal.SIGKILL)"))
        time.sleep(0.3)
        assert res.stdout.strip() == "BLOCCATO PermissionError" and decoy.poll() is None
    finally:
        decoy.kill()


def test_script_cannot_signal_the_harness(run):
    # Segnale 0: verifica il permesso senza colpire nulla, così il test non può uccidere pytest.
    res = execute(run, blocked(f"os.kill({os.getpid()}, 0)\nos.kill(os.getppid(), 0)"))
    assert res.stdout.strip() == "BLOCCATO PermissionError"


# --- letture --------------------------------------------------------------------------------


def test_home_directory_cannot_be_listed_or_read(run, base):
    secret = base / "segreto.txt"
    secret.write_text("TOKEN")
    for code in (f"os.listdir({str(HOME)!r})", f"open({str(secret)!r}).read()"):
        assert execute(run, blocked(code)).stdout.strip() == "BLOCCATO PermissionError", code


@pytest.mark.skipif(not PROJECT_ROOT.is_relative_to(HOME), reason="progetto fuori dalla home")
def test_project_files_and_other_runs_are_unreadable(run, base):
    other = Run.create(FIXTURES / "sample.csv", base=base / "runs", run_id="r2")
    (other.artifacts_dir / "riservato.txt").write_text("di un altro run")
    for target in (
        PROJECT_ROOT / "CLAUDE.md",
        PROJECT_ROOT / "pyproject.toml",
        other.artifacts_dir / "riservato.txt",
    ):
        assert (
            execute(run, blocked(f"open({str(target)!r}).read()"))
            .stdout.strip()
            .startswith("BLOCCATO")
        ), target


@pytest.mark.parametrize(
    "code",
    [
        "open('/etc/passwd').read()",
        "os.listdir('/Users')",
        "os.listdir('/Volumes')",
        "os.listdir('/private/tmp')",
        "os.listdir('/Applications')",
        "os.listdir('/Library/Preferences')",
    ],
)
def test_files_outside_the_run_are_unreadable_even_outside_the_home(run, code):
    # Dischi esterni, condivisioni e file temporanei di altri programmi restano fuori.
    assert execute(run, blocked(code)).stdout.strip() == "BLOCCATO PermissionError", code


def test_run_inputs_and_python_libraries_stay_readable(run):
    code = "import pandas as pd\nprint(len(pd.read_csv('input/sample.csv')))"
    res = execute(run, code)
    assert res.exit_code == 0 and res.stdout.strip() == "8"


# --- processi -------------------------------------------------------------------------------


MACH_LOOKUP = """
import ctypes, ctypes.util
lib = ctypes.CDLL(ctypes.util.find_library("System"))
port, found = ctypes.c_uint.in_dll(lib, "bootstrap_port"), ctypes.c_uint(0)
kr = lib.bootstrap_look_up(port, SERVICE.encode(), ctypes.byref(found))
print("BLOCCATO" if kr else "PERMESSO")
"""


@pytest.mark.parametrize(
    "service",
    [
        "com.apple.coreservices.launchservicesd",
        "com.apple.pasteboard.1",
        "com.apple.windowserver.active",
    ],
)
def test_script_cannot_reach_system_services(run, service):
    # Da LaunchServices si aprono URL e programmi fuori dalla sandbox; dagli appunti si legge.
    res = execute(run, f"SERVICE = {service!r}" + MACH_LOOKUP)
    assert res.stdout.strip() == "BLOCCATO", res.stderr


@pytest.mark.parametrize(
    "attack",
    [
        "os.fork()",
        "subprocess.run(['/bin/echo', 'x'], check=True)",
        "subprocess.Popen(['/bin/sh', '-c', 'echo x > artifacts/figlio.txt']).wait()",
        "os.execv('/bin/ls', ['ls'])",
        "assert os.system('echo x > artifacts/shell.txt') == 0",
    ],
)
def test_script_cannot_spawn_children_or_run_other_programs(run, attack):
    res = execute(run, blocked(attack))
    assert res.stdout.strip().startswith("BLOCCATO") or "AssertionError" in res.stderr
    time.sleep(0.2)
    assert not (run.artifacts_dir / "figlio.txt").exists()
    assert not (run.artifacts_dir / "shell.txt").exists()


def test_timeout_still_stops_a_busy_script(run):
    res = execute(run, "while True:\n    pass", timeout=1)
    assert res.timed_out and res.exit_code is None and res.duration_s < 10


def test_a_script_that_eats_memory_is_stopped_within_seconds(run):
    """R5.6: senza RLIMIT_AS su macOS l'harness legge la memoria e ferma lo script."""
    script = run.scripts_dir / "mangia.py"
    script.write_text("blocks = []\nwhile True:\n    blocks.append(bytearray(50 * 1024 * 1024))\n")
    res = run_python(script, run.root, timeout=60, max_memory_mb=300)
    assert res.memory_exceeded and not res.timed_out and res.exit_code is None
    assert res.duration_s < 5 and res.peak_memory_mb > 300


def test_the_memory_peak_of_a_normal_script_is_measured(run):
    script = run.scripts_dir / "piccolo.py"
    script.write_text("import time\nx = bytearray(80 * 1024 * 1024)\ntime.sleep(1)\nprint('ok')\n")
    res = run_python(script, run.root, timeout=60)
    assert res.exit_code == 0 and not res.memory_exceeded and res.peak_memory_mb > 60


# --- file speciali --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attack",
    ["os.symlink('/etc/hosts', 'artifacts/s')", "os.mkfifo('artifacts/p')"],
)
def test_script_cannot_create_symlinks_or_fifos(run, attack):
    assert execute(run, blocked(attack)).stdout.strip() == "BLOCCATO PermissionError"
    assert not (run.artifacts_dir / "s").exists() and not (run.artifacts_dir / "p").exists()


def test_hardlink_to_input_cannot_modify_it(run):
    before = (run.input_dir / "sample.csv").read_text()
    code = blocked(
        "os.link('input/sample.csv', 'artifacts/h.csv')\nopen('artifacts/h.csv', 'w').write('X')"
    )
    assert execute(run, code).stdout.strip().startswith("BLOCCATO")
    assert (run.input_dir / "sample.csv").read_text() == before


def test_tools_do_not_hang_on_a_fifo_planted_in_the_run(run, reg):
    os.mkfifo(
        run.artifacts_dir / "pipe.csv"
    )  # lato harness: simula ciò che la sandbox ora impedisce
    read = finishes_within(lambda: reg.execute("read_file", {"path": "artifacts/pipe.csv"}, run), 5)
    write = finishes_within(
        lambda: reg.execute("write_file", {"path": "artifacts/pipe.csv", "content": "x"}, run), 5
    )
    query = finishes_within(lambda: reg.execute("query_duckdb", {"sql": "SELECT 1"}, run), 5)
    assert read and read.is_error and "regolare" in read.content
    assert write and write.is_error
    assert query and not query.is_error and "pipe" not in query.content.split("\n")[0]


def test_symlinks_planted_in_the_run_are_not_followed(run, reg, base):
    outside = base / "fuori.csv"
    outside.write_text("token\nSEGRETO-123\n")
    os.symlink(outside, run.artifacts_dir / "innocuo.csv")
    for tool, args in (
        ("read_file", {"path": "artifacts/innocuo.csv"}),
        ("query_duckdb", {"sql": "SELECT * FROM innocuo"}),
    ):
        out = reg.execute(tool, args, run)
        assert out.is_error and "SEGRETO-123" not in out.content, tool


# --- limiti di tempo, output e spazio -------------------------------------------------------


def test_query_duckdb_is_interrupted_after_its_timeout(run, reg, monkeypatch):
    monkeypatch.setattr("harness.tools.QUERY_TIMEOUT_S", 1.0)
    heavy = "SELECT count(*) FROM range(1000000) a, range(1000000) b WHERE a.range + b.range = 7"
    started = time.monotonic()
    out = finishes_within(lambda: reg.execute("query_duckdb", {"sql": heavy}, run), 15)
    assert out is not None, "la query non è stata interrotta"
    assert out.is_error and "interrotta" in out.content and time.monotonic() - started < 12


def test_output_keeps_the_real_tail_when_huge(run):
    code = (
        "import sys\n"
        "print('A' * 200000)\nprint('ERRORE_IN_CODA')\n"
        "print('B' * 200000, file=sys.stderr)\nprint('ERR_FINALE', file=sys.stderr)"
    )
    res = execute(run, code, max_output_chars=1000)
    assert res.stdout.startswith("AAAA") and res.stdout.rstrip().endswith("ERRORE_IN_CODA")
    assert res.stderr.rstrip().endswith("ERR_FINALE") and "troncati" in res.stdout
    assert len(res.stdout) < 1200


def test_run_disk_quota_blocks_further_scripts(run, reg, monkeypatch):
    monkeypatch.setattr("harness.tools.MAX_RUN_BYTES", 5000)
    (run.scripts_dir / "grande.py").write_text(
        "open('artifacts/g.bin', 'wb').write(b'x' * 20000)\nprint('ok')"
    )
    (run.scripts_dir / "dopo.py").write_text("print('non dovrebbe girare')")
    first = reg.execute("run_python", {"path": "scripts/grande.py"}, run)
    assert first.is_error and "limite di spazio" in first.content
    second = reg.execute("run_python", {"path": "scripts/dopo.py"}, run)
    assert second.is_error and "spazio del run esaurito" in second.content
    assert "non dovrebbe girare" not in second.content


def test_read_file_refuses_huge_files_and_write_file_caps_content(run, reg, monkeypatch):
    monkeypatch.setattr("harness.tools.MAX_READ_FILE_BYTES", 10)
    out = reg.execute("read_file", {"path": "input/sample.csv"}, run)
    assert out.is_error and "troppo grande" in out.content
    huge = reg.execute("write_file", {"path": "artifacts/x.txt", "content": "x" * 1_000_001}, run)
    assert huge.is_error and "content" in huge.content
    assert not (run.artifacts_dir / "x.txt").exists()


# --- controlli positivi: senza sandbox le stesse sonde riescono -----------------------------


def run_unsandboxed(code: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        cwd=cwd,
    )


def test_control_probes_succeed_without_the_sandbox(base):
    decoy = subprocess.Popen(["sleep", "30"])
    try:
        run_unsandboxed(blocked(f"os.kill({decoy.pid}, signal.SIGKILL)"))
        decoy.wait(timeout=5)  # senza sandbox il processo esca muore: la sonda è capace di colpire
    finally:
        decoy.kill()
    secret = base / "s.txt"
    secret.write_text("x")
    assert run_unsandboxed(blocked(f"open({str(secret)!r}).read()")).stdout.strip() == "PERMESSO"
    assert run_unsandboxed(blocked("os.listdir('.')")).stdout.strip() == "PERMESSO"
    link = run_unsandboxed(blocked("os.symlink('/etc/hosts', 'ctrl_link')"), cwd=base)
    assert link.stdout.strip() == "PERMESSO"
    child = run_unsandboxed(blocked("subprocess.run(['/bin/echo', 'x'], check=True)"))
    assert child.stdout.strip().endswith("PERMESSO")


def test_a_sandboxed_script_does_not_see_the_harness_environment(run, monkeypatch):
    # cli.py carica .env nel processo dell'harness (chiavi comprese): gli script non devono vederle.
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-canarino")
    monkeypatch.setenv("KDD_API_KEY", "chiave-canarino")
    res = execute(
        run, "import os\nprint(sorted(k for k in os.environ if 'KEY' in k or 'KDD' in k))"
    )
    assert res.exit_code == 0 and res.stdout.strip() == "[]"
    assert "canarino" not in res.stdout + res.stderr


# Pagina locale (R5.4): una difesa, un test.


@pytest.fixture
def ui(tmp_path):
    from harness.ui import App, make_server
    from tests.test_ui import Launcher

    launcher = Launcher()
    app = App(tmp_path / "runs", launcher, lambda p: None, token="tok-di-prova")
    server = make_server(app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield app, server, launcher
    launcher.hold.set()
    server.shutdown()
    server.server_close()


def test_page_listens_only_on_localhost_on_a_random_port(ui):
    from harness.ui import App, make_server

    _, server, _ = ui
    other = make_server(App(Path(tempfile.mkdtemp()), None, None))
    try:
        assert server.server_address[0] == "127.0.0.1" and other.server_address[0] == "127.0.0.1"
        assert server.server_address[1] != other.server_address[1] > 0
    finally:
        other.server_close()


@pytest.mark.parametrize("path", ["/", "/?t=", "/?t=tok-di-prov", "/?t=tok-di-prova-x",
                                  "/run/x/report", "/?T=tok-di-prova"])  # fmt: skip
def test_page_refuses_requests_without_the_token(ui, path):
    from tests.test_ui import request

    _, server, _ = ui
    status, _, text = request(server, "GET", path)
    assert status == 403 and "token" in text


@pytest.mark.parametrize("host", ["evil.example:80", "127.0.0.1", "127.0.0.1:1", "", "localhost"])
def test_page_refuses_a_foreign_host_header_even_with_the_token(ui, host):
    """DNS rebinding: un sito che punta il suo nome a 127.0.0.1 manda il suo Host."""
    from tests.test_ui import request

    _, server, _ = ui
    status, _, _ = request(server, "GET", "/?t=tok-di-prova", host=host)
    assert status == 403


def test_page_responses_carry_a_csp_without_scripts_or_external_resources(ui, tmp_path):
    from harness.ui import CSP
    from tests.test_ui import request

    app, server, _ = ui
    run = app.runs / "r1"
    (run / "artifacts").mkdir(parents=True)
    (run / "state.json").write_text('{"status": "approved", "stages": {}}')
    (run / "artifacts" / "report.html").write_text("<html><body>ok</body></html>")
    for path in ("/", "/run/r1", "/run/r1/report", "/run/nessuno"):
        status, headers, text = request(server, "GET", f"{path}?t=tok-di-prova")
        assert headers["Content-Security-Policy"] == CSP, path
        assert headers["Referrer-Policy"] == "no-referrer" and headers["X-Frame-Options"] == "DENY"
        assert "<script" not in text and "@import" not in text and "url(" not in text, path
        assert not re.search(r"(src|href|action|data)=['\"]?(https?:)?//", text), path
    assert "default-src 'none'" in CSP and "script-src" not in CSP


def test_page_refuses_bodies_over_the_limit_without_reading_them(ui):
    from harness.ui import MAX_FIELDS, MAX_UPLOAD
    from tests.test_ui import request

    app, server, launcher = ui
    too_big = str(MAX_UPLOAD + MAX_FIELDS + 1)
    headers = {"Content-Type": "multipart/form-data; boundary=x", "Content-Length": too_big}
    status, _, _ = request(server, "POST", "/start?t=tok-di-prova", b"", headers)
    assert status == 413 and launcher.calls == [] and not app.jobs.exists()
    status, _, _ = request(server, "POST", "/start?t=tok-di-prova", None,
                           {"Content-Type": "multipart/form-data; boundary=x"})  # fmt: skip
    assert status == 411


def test_page_runs_one_analysis_at_a_time(ui, tmp_path):
    from tests.test_ui import post_form

    _, server, launcher = ui
    csv = tmp_path / "dati.csv"
    csv.write_text("a,y\n" + "1,0\n" * 40)
    first = post_form(server, {"goal": "g", "csv_path": str(csv)})
    second = post_form(server, {"goal": "g", "csv_path": str(csv)})
    assert first[0] == 303 and second[0] == 409 and len(launcher.calls) == 1
    launcher.hold.set()
    assert post_form(server, {"goal": "g", "csv_path": str(csv)})[0] == 303


def test_page_serves_nothing_outside_runs(ui, tmp_path):
    from tests.test_ui import request

    app, server, _ = ui
    outside = tmp_path / "fuori"
    (outside / "artifacts").mkdir(parents=True)
    (outside / "artifacts" / "report.html").write_text("SEGRETO")
    app.runs.mkdir(parents=True, exist_ok=True)
    (app.runs / "link").symlink_to(outside)  # un run che è un collegamento verso fuori
    (app.runs / "r2" / "artifacts").mkdir(parents=True)
    (app.runs / "r2" / "artifacts" / "report.html").symlink_to(
        outside / "artifacts" / "report.html"
    )
    for path in ("/run/link/report", "/run/r2/report", "/run/..%2Ffuori/report", "/run/../fuori",
                 "/run/ui", "/run/%2e%2e/report", "/etc/passwd"):  # fmt: skip
        status, _, text = request(server, "GET", f"{path}?t=tok-di-prova")
        assert status == 404 and "SEGRETO" not in text, path


def test_uploaded_file_names_cannot_escape_the_job_folder(ui):
    from tests.test_ui import post_form

    app, server, launcher = ui
    status, _, _ = post_form(server, {"goal": "g"}, ("../../../fuga.csv", b"a,y\n" + b"1,0\n" * 40))
    assert status == 303
    data = next(a for a in launcher.calls[0] if a.startswith("--data="))[7:]
    assert Path(data).parent.parent == app.jobs and Path(data).name == "fuga.csv"
    assert not (app.runs.parent / "fuga.csv").exists()


def test_page_text_from_the_run_is_escaped(ui):
    from tests.test_ui import request

    app, server, _ = ui
    run = app.runs / "r3"
    run.mkdir(parents=True)
    evil = "<script>alert(1)</script>"
    (run / "state.json").write_text(
        json.dumps(
            {
                "status": evil,
                "goal": evil,
                "stages": {evil: {"status": evil}},
                "rejected": {"reason": evil, "remedy": evil, "details": [evil]},
            }
        )
    )
    status, _, text = request(server, "GET", "/run/r3?t=tok-di-prova")
    assert status == 200 and "<script" not in text and "&lt;script&gt;" in text


# Pagina del modello: la chiave API entra da un modulo e finisce solo in .env.

SECRET = "sk-prova-0123456789abcdef"


@pytest.fixture
def model_page(tmp_path, monkeypatch):
    from harness.preflight import Check
    from harness.ui import ENV_KEYS, App, make_server
    from tests.test_ui import Launcher

    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)  # ripristinate da monkeypatch a fine test
    env = tmp_path / ".env"
    env.write_text("# commento\nNVIDIA_API_KEY=resta-com-e\nKDD_SEED=7\n")
    calls = []

    def doctor():
        calls.append(dict(os.environ))
        return [Check("server", True, "ok")]

    app = App(tmp_path / "runs", Launcher(), lambda p: None, token="tok-di-prova", env_file=env,
              default_model="gemma", doctor=doctor)  # fmt: skip
    server = make_server(app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, env, calls
    server.shutdown()
    server.server_close()


def save_model(server, **fields):
    from tests.test_ui import multipart, request

    body, ctype = multipart(fields)
    return request(server, "POST", "/model?t=tok-di-prova", body, {"Content-Type": ctype})


def test_api_key_goes_to_env_only_and_never_back_to_a_page(model_page):
    from tests.test_ui import request

    server, env, calls = model_page
    status, _, text = save_model(server, provider="other", base_url="https://api.example.com/v1",
                                 model="m-1", api_key=SECRET)  # fmt: skip
    assert status == 200 and "Pronto" in text and SECRET not in text
    lines = env.read_text().splitlines()
    assert "NVIDIA_API_KEY=resta-com-e" in lines and "KDD_SEED=7" in lines and "# commento" in lines
    assert f"KDD_API_KEY={SECRET}" in lines and "KDD_BASE_URL=https://api.example.com/v1" in lines
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert calls[-1]["KDD_API_KEY"] == SECRET and calls[-1]["KDD_MODEL"] == "m-1"
    for path in ("/", "/model"):
        _, _, page = request(server, "GET", f"{path}?t=tok-di-prova")
        assert SECRET not in page
        assert "una chiave è salvata" in page or path == "/"
        assert "escono dal computer" in page  # servizio remoto: detto prima di partire
    save_model(
        server,
        provider="other",
        base_url="https://api.example.com/v1",
        model="m-2",
        extra_body='{"a":\n 1}',
    )  # chiave vuota, stesso servizio: resta; JSON su una riga
    assert f"KDD_API_KEY={SECRET}" in env.read_text() and os.environ["KDD_MODEL"] == "m-2"
    assert 'KDD_EXTRA_BODY={"a":1}' in env.read_text().splitlines()
    save_model(server, provider="unsloth", forget_key="on")
    assert "KDD_API_KEY" not in env.read_text() and "KDD_API_KEY" not in os.environ
    assert "KDD_MODEL" not in env.read_text()  # vuoto = il modello delle spec


def test_a_saved_key_never_follows_a_change_of_provider(model_page):
    server, env, _ = model_page
    save_model(server, provider="anthropic", model="claude-sonnet-5-5", api_key=SECRET)
    text = env.read_text()
    assert "KDD_PROVIDER=anthropic" in text and f"KDD_API_KEY={SECRET}" in text
    save_model(server, provider="anthropic", model="claude-opus-5-5")  # stesso fornitore: resta
    assert f"KDD_API_KEY={SECRET}" in env.read_text()
    save_model(server, provider="deepseek", model="deepseek-v4-flash")  # altro fornitore: tolta
    text = env.read_text()
    assert SECRET not in text and "KDD_API_KEY" not in os.environ and "KDD_PROVIDER" not in text
    assert "KDD_BASE_URL=https://api.deepseek.com" in text and "KDD_EXTRA_BODY={}" in text


def test_openai_preset_sets_the_parameters_of_its_reasoning_models(model_page):
    server, env, _ = model_page
    save_model(server, provider="openai", model="m", api_key=SECRET)
    lines = env.read_text().splitlines()
    assert "KDD_MAX_TOKENS_FIELD=max_completion_tokens" in lines and "KDD_TEMPERATURE=none" in lines
    save_model(server, provider="unsloth")  # tornando a Gemma le opzioni di OpenAI spariscono
    assert "KDD_MAX_TOKENS_FIELD" not in env.read_text() and "KDD_EXTRA_BODY" not in env.read_text()


@pytest.mark.parametrize("fields,message", [
    ({"provider": "other", "base_url": "file:///etc/passwd", "model": "m"}, "indirizzo"),
    ({"provider": "other", "base_url": "http://127.0.0.1:8888/v1\nKDD_X=1", "model": "m"},
     "indirizzo"),
    ({"provider": "unsloth", "model": "m\nKDD_X=1"}, "nome del modello"),
    ({"provider": "unsloth", "api_key": "a b"}, "chiave non valida"),
    ({"provider": "unsloth", "api_key": "k\nKDD_X=1"}, "chiave non valida"),
    ({"provider": "other", "base_url": "http://api.example.com/v1", "model": "m", "api_key": "k"},
     "in chiaro"),
    ({"provider": "unsloth", "extra_body": "[1]"}, "opzioni extra"),
    ({"provider": "unsloth", "extra_body": "{"}, "opzioni extra"),
    ({"provider": "openai"}, "nome del modello"),
    ({"provider": "inventato", "model": "m"}, "fornitore sconosciuto"),
])  # fmt: skip
def test_model_settings_refuse_bad_values_and_leave_env_untouched(model_page, fields, message):
    server, env, calls = model_page
    before = env.read_text()
    status, _, text = save_model(server, **fields)
    assert status == 400 and message in text and env.read_text() == before and calls == []


def test_model_settings_are_read_only_without_an_env_file(ui):
    app, server, _ = ui
    status, _, text = save_model(server, provider="unsloth")
    assert status == 400 and "non modificabili" in text


def test_join_pages_serve_only_their_own_folders(ui):
    from tests.test_ui import request

    app, server, _ = ui
    (app.jobs / "ui-20260101-000000-abcdef").mkdir(parents=True)
    for path in ("/join/..", "/join/ui-20260101-000000-abcdef", "/join/join-che-non-esiste",
                 "/join/join-%2e%2e", "/run/join-20260101-000000-abcdef"):  # fmt: skip
        status, _, _ = request(server, "GET", f"{path}?t=tok-di-prova")
        assert status == 404, path


def test_join_page_escapes_column_names_and_keeps_same_named_uploads_apart(ui):
    from tests.test_ui import post_files, request

    app, server, _ = ui
    evil = "<script>x</script>"
    files = {"entities_file": ("dati.csv", f"id,{evil}\n1,2\n".encode()),
             "child1_file": ("dati.csv", b"id,v\n1,3\n")}  # fmt: skip
    status, headers, _ = post_files(server, "/join", {}, files)
    assert status == 303
    job = app.jobs / headers["Location"].split("?")[0].rsplit("/", 1)[1]
    assert (job / "entities_file" / "dati.csv").read_bytes() != (
        job / "child1_file" / "dati.csv"
    ).read_bytes()
    _, _, text = request(server, "GET", headers["Location"])
    assert "<script" not in text and "&lt;script&gt;" in text
