"""Pagina locale di R5.4: run completo dalla pagina con il modello finto, rifiuto, dichiarazioni.

Le difese della pagina stanno in `tests/test_security.py`; qui gli strumenti comuni e i percorsi
normali. Il run è `cli.main` in un thread con un modello finto al posto del sottoprocesso.
"""

import html
import http.client
import re
import threading
import time
from pathlib import Path

import pytest

import cli
from harness.sandbox import sandbox_available
from harness.ui import App, make_server, read_multipart, safe_name, spec_from
from tests.replay import ReplayClient
from tests.test_pipeline_e2e import PolicyClient, dataset  # noqa: F401  fixture del CSV

TOKEN = "tok-di-prova"


class ThreadRun:
    """`cli.py run` in un thread con un modello finto: stessa interfaccia di un processo."""

    def __init__(self, args: list[str], client) -> None:
        self.args, self.code = args, None
        self.thread = threading.Thread(target=self._go, args=(client,), daemon=True)
        self.thread.start()

    def _go(self, client) -> None:
        self.code = cli.main(self.args, client=client)

    def poll(self) -> int | None:
        return None if self.thread.is_alive() else self.code


class Launcher:
    """Registra gli argomenti di ogni lancio; `client` = modello finto, None = non parte nulla."""

    def __init__(self, client_factory=None) -> None:
        self.calls: list[list[str]] = []
        self.client_factory = client_factory
        self.hold = threading.Event()

    def __call__(self, args: list[str], log: Path):
        self.calls.append(args)
        if self.client_factory:
            return ThreadRun(args, self.client_factory())
        hold = self.hold

        class Held:
            def poll(self):
                return 0 if hold.is_set() else None

        return Held()


@pytest.fixture
def page(tmp_path):
    def start(launcher, runs=None):
        app = App(runs or tmp_path / "runs", launcher, cli.check_csv, token=TOKEN)
        server = make_server(app)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return app, server

    servers: list = []
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def multipart(fields: dict[str, str], file: tuple[str, bytes] | None = None,
              boundary: str = "kddconfine") -> tuple[bytes, str]:  # fmt: skip
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    ]
    if file:
        name, data = file
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="csv_file"; '
                f'filename="{name}"\r\nContent-Type: text/csv\r\n\r\n')  # fmt: skip
        parts.append(head.encode() + data + b"\r\n")
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def request(server, method: str, path: str, body: bytes | None = None,
            headers: dict | None = None, host: str | None = None):  # fmt: skip
    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", f"127.0.0.1:{port}" if host is None else host)
    for k, v in (headers or {}).items():
        conn.putheader(k, v)
    if body is not None and "Content-Length" not in (headers or {}):
        conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)
    r = conn.getresponse()
    text = r.read().decode("utf-8")
    conn.close()
    return r.status, dict(r.getheaders()), text


def post_form(server, fields, file=None):
    body, ctype = multipart(fields, file)
    return request(server, "POST", f"/start?t={TOKEN}", body, {"Content-Type": ctype})


def wait_done(app, timeout=240):
    end = time.monotonic() + timeout
    while app.running() and time.monotonic() < end:
        time.sleep(0.2)
    assert app.running() is None, "il run non è finito in tempo"


def test_upload_name_is_reduced_to_a_safe_csv_name():
    assert safe_name("../../etc/dati clienti.csv") == "dati_clienti.csv"
    assert safe_name("C:\\Users\\x\\.dati.CSV") == "dati.CSV"
    for bad in ("dati.xlsx", ".csv", "../", "script.csv.py"):
        with pytest.raises(ValueError):
            safe_name(bad)


def test_multipart_body_is_read_from_disk_with_fields_and_file(tmp_path):
    body, _ = multipart({"goal": "Prevedi y", "exclude": "a, b"}, ("x.csv", b"a,y\n1,0\n" * 3))
    (tmp_path / "body").write_bytes(body)
    fields, saved = read_multipart(tmp_path / "body", "kddconfine", tmp_path)
    assert fields == {"goal": "Prevedi y", "exclude": "a, b"}
    assert saved == tmp_path / "x.csv" and saved.read_bytes() == b"a,y\n1,0\n" * 3


@pytest.mark.parametrize("body", [b"", b"--altro\r\n", b"--kddconfine\r\nsenza fine",
                                  b"--kddconfine\r\nContent-Disposition: form-data\r\n\r\nx\r\n"
                                  b"--kddconfine--"])  # fmt: skip
def test_malformed_multipart_is_a_form_error(tmp_path, body):
    (tmp_path / "body").write_bytes(body)
    with pytest.raises(ValueError):
        read_multipart(tmp_path / "body", "kddconfine", tmp_path)


def test_form_declarations_become_a_data_spec():
    assert spec_from({"goal": "g"}) is None
    spec = spec_from({"exclude": "a, b", "time_column": "data", "delimiter": "tab"})
    assert spec.exclude == ["a", "b"] and spec.time_column == "data" and spec.delimiter == "\t"
    with pytest.raises(ValueError, match="un solo split"):
        spec_from({"time_column": "data", "group_column": "cliente"})


@pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec non disponibile")
def test_a_whole_run_from_the_page_with_the_recorded_model(page, dataset):  # noqa: F811
    app, server = page(Launcher(PolicyClient))
    status, _, home = request(server, "GET", f"/?t={TOKEN}")
    assert status == 200 and "Nuova analisi" in home
    status, headers, _ = post_form(server, {"goal": "Prevedi i cattivi pagatori"},
                                   (dataset.name, dataset.read_bytes()))  # fmt: skip
    assert status == 303
    run_page = headers["Location"]
    run_id = re.fullmatch(rf"/run/(ui-[\w-]+)\?t={TOKEN}", run_page).group(1)
    wait_done(app)
    status, _, text = request(server, "GET", run_page)
    assert status == 200 and ">Approvato<" in text and "refresh" not in text
    assert "Apri il report" in text and "roc_auc sul test" in text  # il numero che decide
    status, _, report = request(server, "GET", f"/run/{run_id}/report?t={TOKEN}")
    assert status == 200 and "Sì, con riserve" in report
    uploaded = app.jobs / run_id / dataset.name
    assert uploaded.read_bytes() == dataset.read_bytes()
    assert (app.runs / run_id / "input" / dataset.name).read_bytes() == dataset.read_bytes()


def test_rejected_data_show_the_cause_and_rerun_with_the_declaration(page, tmp_path):
    bad = tmp_path / "dati.csv"
    bad.write_bytes(("x,città\n" + "\n".join(f"{i},Forlì" for i in range(40))).encode("cp1252"))
    launcher = Launcher(lambda: ReplayClient([]))  # l'ingresso si ferma prima del modello
    app, server = page(launcher)
    status, headers, _ = post_form(server, {"goal": "Prevedi x", "csv_path": str(bad)})
    assert status == 303
    wait_done(app)
    status, _, text = request(server, "GET", headers["Location"])
    first = re.search(r"/run/(ui-[\w-]+)", headers["Location"]).group(1)
    assert ">Fermato<" in text and "L’analisi si è fermata" in text and "cp1252" in text
    assert f"name='origin' value='{first}'" in text  # il modulo per rilanciare lo stesso file
    launcher.client_factory = None
    status, headers, _ = post_form(server, {"goal": "Prevedi x", "origin": first,
                                            "encoding": "cp1252"})  # fmt: skip
    assert status == 303
    args = launcher.calls[-1]
    assert f"--data={bad}" in args and any(a.startswith("--spec=") for a in args)
    spec = Path(next(a for a in args if a.startswith("--spec="))[7:])
    assert spec.read_text(encoding="utf-8").strip() == "encoding: cp1252"
    launcher.hold.set()


@pytest.mark.parametrize("fields,message", [
    ({"goal": "g"}, "carica un file CSV"),
    ({"goal": "g", "csv_path": "dati.csv"}, "percorso completo"),
    ({"goal": "g", "csv_path": "/non/esiste.csv"}, "file non trovato"),
    ({"csv_path": "/x.csv"}, "scrivi l'obiettivo"),
    ({"goal": "g", "origin": "ui-che-non-esiste"}, "run precedente non trovato"),
    ({"goal": "g", "csv_path": __file__}, "serve un file CSV"),
])  # fmt: skip
def test_form_errors_are_shown_and_nothing_starts(page, fields, message):
    launcher = Launcher()
    app, server = page(launcher)
    status, _, text = post_form(server, fields)
    assert status == 400 and html.escape(message) in text and launcher.calls == []
    assert not any(app.jobs.iterdir())  # nessuna cartella lasciata da un modulo sbagliato


def test_the_run_page_answers_before_the_run_folder_exists(page, tmp_path):
    """Prima della cartella del run `cli.py` controlla l'ambiente: la pagina dice "in avvio"."""
    csv = tmp_path / "dati.csv"
    csv.write_text("a,y\n" + "1,0\n" * 40)
    launcher = Launcher()
    app, server = page(launcher)
    status, headers, _ = post_form(server, {"goal": "g", "csv_path": str(csv)})
    status, _, text = request(server, "GET", headers["Location"])
    assert status == 200 and ">In avvio<" in text and "http-equiv='refresh'" in text
    launcher.hold.set()
    status, _, text = request(server, "GET", headers["Location"])
    assert status == 200 and "Uscita del comando" in text and "refresh" not in text


def kinds(html_text: str) -> list[str]:
    return re.findall(r"<li class='(\w+)'>", html_text)


def test_the_phase_track_follows_the_run_state():
    from harness.ui_pages import track

    assert kinds(track({}, running=True)) == ["running", "pending", "pending", "pending", "pending"]
    stopped = {"status": "rejected", "stopped_at": "ingest"}
    assert kinds(track(stopped, running=False))[0] == "stopped"
    done = {"status": "done", "duration_s": 3.2}
    midway = {"status": "running", "stages": {"plan": done, "prepare": done}}
    assert kinds(track(midway, running=True)) == ["done", "done", "done", "running", "pending"]
    failed = {"status": "failed", "stages": {"plan": done, "prepare": {"status": "failed"}}}
    assert kinds(track(failed, running=False)) == ["done", "done", "stopped", "pending", "pending"]


def test_the_rejection_points_to_the_fields_below_not_to_the_spec_file():
    from harness.ui_pages import progress

    remedy = "dichiara la codifica nel file --spec, per esempio `encoding: cp1252`"
    stop = {"reason": "il file non è in UTF-8", "details": [], "remedy": remedy}
    state = {"status": "rejected", "stopped_at": "ingest", "rejected": stop}
    text = progress(
        run_id="r", token="t", goal="g", state=state, running=False, has_report=False,
        request={"goal": "g"}, log_tail="", profile_html="", run_dir="runs/r",
    )  # fmt: skip
    assert "dichiara la codifica qui sotto" in text and "--spec" not in text
    assert "<table" not in text and "<details open>" in text  # niente tabella vuota
