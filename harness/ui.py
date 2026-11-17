"""Pagina locale (R5.4): lancia `cli.py run`, ne mostra avanzamento, profilo, rifiuto e report.

Nessuna logica della pipeline qui: il run è un sottoprocesso di `cli.py run` e la pagina legge i
file del run. Difese, ognuna con un test in `tests/test_security.py`: solo 127.0.0.1 e porta
casuale; token nell'indirizzo; intestazione `Host` controllata (DNS rebinding); limite di
dimensione; un run alla volta; solo file sotto `runs/`; CSP senza script né risorse esterne.
Nessun JavaScript: durante il run la pagina si ricarica da sola.
"""

import email.message
import hmac
import html
import json
import mmap
import re
import secrets
import shutil
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Callable
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

import yaml
from pydantic import ValidationError

from harness.profile import load_profile
from harness.report import understanding
from harness.run import RUN_ID, Run
from harness.schemas import DataSpec, Rejection

MAX_UPLOAD = 200 * 1024 * 1024  # il CSV caricato
MAX_FIELDS = 64 * 1024  # tutto il resto del modulo
MAX_HEADERS = 4096
CHUNK = 1024 * 1024
REFRESH_S = 2
CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; form-action 'self'; "
    "frame-ancestors 'none'; base-uri 'none'"
)
STATUS = {"running": "in corso", "approved": "approvato", "not_converged": "non convergente",
          "rejected": "fermato", "failed": "interrotto", "done": "fatto", "starting": "in avvio",
          "not_started": "non partito"}  # fmt: skip
TEXT_FIELDS = ("encoding", "delimiter", "decimal", "date_format", "time_column", "group_column")
LIST_FIELDS = ("na_values", "exclude")  # separati da virgole nel modulo
STYLE = (
    ":root{color-scheme:light}body{font-family:sans-serif;line-height:1.5;max-width:820px;"
    "margin:auto;padding:16px;background:#fff;color:#222}"
    "label{display:block;margin-top:10px}input[type=text],textarea{width:100%}"
    "fieldset{margin-top:14px}table{border-collapse:collapse;width:100%;margin:12px 0}"
    "th,td{border:1px solid #ccc;padding:6px;text-align:left}.err{background:#f8d7da;"
    "border:1px solid #c0392b;padding:10px}svg{display:block;margin:8px 0}"
    "svg text{font:12px sans-serif;fill:#222}.bar{fill:#4a78a8}.hot{fill:#c0392b}"
    ".small{font-size:13px;color:#555}pre{white-space:pre-wrap}"
)


class Handle(Protocol):
    def poll(self) -> int | None: ...


Launcher = Callable[[list[str], Path], Handle]  # argomenti di `cli.py`, file del log


def subprocess_launcher(cli: Path) -> Launcher:
    """Il run vero: `cli.py run` in un processo a sé, con l'uscita nel log del run."""

    def launch(args: list[str], log: Path) -> Handle:
        with log.open("wb") as out:
            return subprocess.Popen(
                [sys.executable, str(cli), *args], stdout=out, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, cwd=cli.parent,
            )  # fmt: skip

    return launch


class FormError(ValueError):
    """Un modulo da correggere: il messaggio va all'utente."""


def safe_name(filename: str) -> str:
    """Il nome del file caricato ridotto a un nome sicuro, sempre `.csv`."""
    base = re.split(r"[/\\]", filename)[-1]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")[-100:]
    if not name.lower().endswith(".csv") or len(name) <= 4:
        raise FormError("serve un file CSV (.csv); da Excel: File > Salva come > CSV")
    return name


def _disposition(head: bytes) -> tuple[str | None, str | None]:
    msg = email.message.Message()
    msg["content-disposition"] = ""
    for line in head.decode("utf-8", "replace").split("\r\n"):
        key, _, value = line.partition(":")
        if key.strip().lower() == "content-disposition":
            msg.replace_header("content-disposition", value.strip())
    name = msg.get_param("name", header="content-disposition")
    return (str(name) if name else None), msg.get_filename()


def read_multipart(body: Path, boundary: str, dest_dir: Path) -> tuple[dict[str, str], Path | None]:
    """Campi di testo e file `csv_file` da un corpo multipart su disco, senza caricarlo in memoria.

    Il file finisce in `dest_dir` con un nome ripulito; ogni deviazione dal formato è un errore.
    """
    delim = b"--" + boundary.encode("ascii")
    fields: dict[str, str] = {}
    saved = None
    if body.stat().st_size == 0:
        raise FormError("modulo vuoto")
    with body.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if m[: len(delim)] != delim:
            raise FormError("modulo non valido")
        pos = len(delim)
        while m[pos : pos + 2] != b"--":
            head_end = m.find(b"\r\n\r\n", pos)
            if m[pos : pos + 2] != b"\r\n" or head_end < 0 or head_end - pos > MAX_HEADERS:
                raise FormError("modulo non valido")
            name, filename = _disposition(m[pos + 2 : head_end])
            start = head_end + 4
            end = m.find(b"\r\n" + delim, start)
            if end < 0 or not name:
                raise FormError("modulo non valido")
            if filename is not None:
                if name == "csv_file" and filename and end > start:
                    saved = dest_dir / safe_name(filename)
                    with saved.open("wb") as out:
                        for i in range(start, end, CHUNK):
                            out.write(m[i : min(i + CHUNK, end)])
            elif end - start <= MAX_FIELDS:
                fields[name] = m[start:end].decode("utf-8", "replace")
            else:
                raise FormError("campo troppo lungo")
            pos = end + 2 + len(delim)
    return fields, saved


def spec_from(fields: dict[str, str]) -> DataSpec | None:
    """Le dichiarazioni del modulo come `DataSpec` (le stesse del file --spec), o None se vuote."""
    data: dict[str, Any] = {}
    for key in TEXT_FIELDS:
        if value := fields.get(key, "").strip():
            data[key] = "\t" if key == "delimiter" and value.lower() == "tab" else value
    for key in LIST_FIELDS:
        if items := [x.strip() for x in fields.get(key, "").split(",") if x.strip()]:
            data[key] = items
    if fields.get("time_order"):
        data["time_order"] = True
    if not data:
        return None
    try:
        return DataSpec.model_validate(data)
    except ValidationError as e:
        raise FormError("; ".join(str(x["msg"]) for x in e.errors())) from None


class App:
    """Stato della pagina: dove stanno i run, il token, il run in corso."""

    def __init__(self, runs_dir: Path, launcher: Launcher, check: Callable[[Path], str | None],
                 token: str | None = None) -> None:  # fmt: skip
        self.runs = runs_dir.resolve()
        self.jobs = self.runs / "ui"  # caricamenti, dichiarazioni e log dei run lanciati da qui
        self.launcher, self.check = launcher, check
        self.token = token or secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        self._current: tuple[str, Handle] | None = None

    def running(self) -> str | None:
        with self._lock:
            if self._current and self._current[1].poll() is None:
                return self._current[0]
            return None

    def new_job(self) -> tuple[str, Path]:
        run_id = f"ui-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        job = self.jobs / run_id
        job.mkdir(parents=True)
        return run_id, job

    def request_of(self, run_id: str) -> dict[str, Any] | None:
        return _read_json(self.jobs / run_id / "request.json") or None

    def start(self, run_id: str, job: Path, data: Path, goal: str, spec: DataSpec | None) -> None:
        """Lancia `cli.py run`; un solo run alla volta (409 alla pagina se ce n'è già uno)."""
        args = ["run", f"--data={data}", f"--goal={goal}", f"--runs-dir={self.runs}",
                f"--run-id={run_id}"]  # fmt: skip
        if spec:
            path = job / "spec.yaml"
            path.write_text(yaml.safe_dump(spec.model_dump(exclude_defaults=True),
                                           allow_unicode=True), encoding="utf-8")  # fmt: skip
            args.append(f"--spec={path}")
        request = {"data": str(data), "goal": goal,
                   "spec": spec.model_dump(exclude_defaults=True) if spec else {}}  # fmt: skip
        (job / "request.json").write_text(json.dumps(request, ensure_ascii=False), "utf-8")
        with self._lock:
            if self._current and self._current[1].poll() is None:
                raise RuntimeError(self._current[0])
            self._current = (run_id, self.launcher(args, job / "log.txt"))

    def run_dir(self, run_id: str) -> Path | None:
        """La cartella di un run sotto `runs/`, o None: mai un percorso fuori."""
        if not RUN_ID.fullmatch(run_id) or run_id == "ui":
            return None
        path = (self.runs / run_id).resolve()
        started_here = (self.jobs / run_id).is_dir()  # `cli.py` non ha ancora creato il run
        return path if path.parent == self.runs and (path.is_dir() or started_here) else None


def _e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _page(title: str, body: str, refresh: bool = False) -> str:
    meta = f"<meta http-equiv='refresh' content='{REFRESH_S}'>" if refresh else ""
    return (
        "<!doctype html><html lang='it'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>{meta}"
        f"<title>{_e(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>"
    )


def _form(token: str, goal: str = "", spec: dict | None = None, origin: str | None = None,
          error: str | None = None) -> str:  # fmt: skip
    spec = spec or {}

    def text(key: str, label: str, hint: str) -> str:
        value = spec.get(key, "")
        value = ", ".join(value) if isinstance(value, list) else value
        value = "tab" if value == "\t" else value
        return (f"<label>{label} <span class='small'>{hint}</span>"
                f"<input type='text' name='{key}' value='{_e(value)}'></label>")  # fmt: skip

    source = (
        f"<input type='hidden' name='origin' value='{_e(origin)}'>"
        "<p class='small'>Stesso file del run precedente.</p>"
        if origin else
        "<label>File CSV (fino a 200 MB) <input type='file' name='csv_file' accept='.csv'></label>"
        "<label>oppure percorso del CSV su questo computer "
        "<span class='small'>(nel Finder: tasto destro con ⌥ premuto, Copia come percorso)</span>"
        "<input type='text' name='csv_path'></label>"
    )  # fmt: skip
    checked = " checked" if spec.get("time_order") else ""
    return (
        (f"<p class='err'>{_e(error)}</p>" if error else "")
        + f"<form method='post' action='/start?t={_e(token)}' enctype='multipart/form-data'>"
        + source
        + "<label>Obiettivo <span class='small'>cosa prevedere, con la colonna e una soglia se la "
        "sai</span><textarea name='goal' rows='3' required>"
        + _e(goal)
        + "</textarea></label><fieldset><legend>Dichiarazioni (facoltative: ciò che il codice non "
        "può sapere)</legend>"
        + text("exclude", "Colonne da escludere", "separate da virgole")
        + text("time_column", "Colonna del tempo", "train sul passato, test sul futuro")
        + f"<label><input type='checkbox' name='time_order'{checked}> Le righe sono già in "
        "ordine di tempo</label>"
        + text(
            "group_column",
            "Colonna dell'entità",
            "le righe di una stessa entità non stanno sia nel train sia nel test",
        )
        + text("encoding", "Codifica", "es. latin-1")
        + text("delimiter", "Separatore", "un carattere, oppure tab")
        + text("decimal", "Separatore decimale", ". oppure ,")
        + text("na_values", "Valori mancanti", "es. -999, n/d")
        + text("date_format", "Formato delle date", "es. %d/%m/%Y")
        + "</fieldset><p><button type='submit'>Avvia il run</button></p></form>"
    )


def _stages(state: dict) -> str:
    rows = "".join(
        f"<tr><td>{_e(name)}</td><td>{_e(STATUS.get(rec.get('status', ''), rec.get('status')))}"
        f"</td><td>{_e(rec.get('duration_s') or '')}</td></tr>"
        for name, rec in state.get("stages", {}).items()
    )
    return f"<table><tr><th>Fase</th><th>Stato</th><th>Secondi</th></tr>{rows}</table>"


def _read_json(path: Path) -> dict:
    """Un file del run, che il run può star riscrivendo: illeggibile = non ancora pronto."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _profile(run_dir: Path) -> str:
    try:
        profile = load_profile(Run(run_dir))
    except (OSError, ValueError):
        return ""
    return understanding(profile) if profile else ""


def _log_tail(job: Path, lines: int = 20) -> str:
    log = job / "log.txt"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    return "\n".join(text.splitlines()[-lines:])


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "kdd"
    sys_version = ""
    timeout = 60

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"{self.command} {urlsplit(self.path).path}\n")  # mai il token

    def _send(self, status: int, body: str, location: str | None = None) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        for key, value in (
            ("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(data))),
            ("Content-Security-Policy", CSP), ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"),
            ("X-Frame-Options", "DENY"),
        ):  # fmt: skip
            self.send_header(key, value)
        if location:
            self.send_header("Location", location)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self.close_connection = True
        self._send(status, _page("Errore", f"<p class='err'>{_e(message)}</p>"))

    def _allowed(self) -> bool:
        """Host atteso e token giusto, prima di qualunque altra cosa."""
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._error(HTTPStatus.FORBIDDEN, "indirizzo non permesso")
            return False
        token = parse_qs(urlsplit(self.path).query).get("t", [""])[0]
        if not hmac.compare_digest(token.encode(), self.app.token.encode()):
            self._error(HTTPStatus.FORBIDDEN, "token mancante o sbagliato: usa l'indirizzo "
                        "stampato da `cli.py ui`")  # fmt: skip
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        path = urlsplit(self.path).path
        if path == "/":
            return self._home()
        found = re.fullmatch(r"/run/([^/]+)(/report)?", path)
        run_dir = self.app.run_dir(found.group(1)) if found else None
        if run_dir is None:
            return self._error(HTTPStatus.NOT_FOUND, "pagina non trovata")
        if found.group(2):
            return self._report(run_dir)
        return self._progress(run_dir)

    def do_POST(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        if urlsplit(self.path).path != "/start":
            return self._error(HTTPStatus.NOT_FOUND, "pagina non trovata")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            return self._error(HTTPStatus.LENGTH_REQUIRED, "manca la lunghezza della richiesta")
        if int(length) > MAX_UPLOAD + MAX_FIELDS:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "file oltre 200 MB")
        boundary = self.headers.get_param("boundary")
        if self.headers.get_content_type() != "multipart/form-data" or not isinstance(
            boundary, str
        ) or not re.fullmatch(r"[0-9A-Za-z'()+_,./:=?-]{1,70}", boundary):  # fmt: skip
            return self._error(HTTPStatus.BAD_REQUEST, "modulo non valido")
        if busy := self.app.running():
            return self._error(HTTPStatus.CONFLICT, f"un run è già in corso: {busy}")
        run_id, job = self.app.new_job()
        body = job / "request.body"
        try:
            with body.open("wb") as out:  # su disco a blocchi: 200 MB non passano dalla memoria
                left = int(length)
                while left:
                    chunk = self.rfile.read(min(CHUNK, left))
                    if not chunk:
                        raise FormError("richiesta interrotta")
                    out.write(chunk)
                    left -= len(chunk)
            fields, upload = read_multipart(body, boundary, job)
            data, goal, spec = self._inputs(fields, upload)
            self.app.start(run_id, job, data, goal, spec)
        except FormError as e:
            shutil.rmtree(job, ignore_errors=True)
            return self._home(error=str(e), status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as e:
            shutil.rmtree(job, ignore_errors=True)
            return self._error(HTTPStatus.CONFLICT, f"un run è già in corso: {e}")
        finally:
            body.unlink(missing_ok=True)
        self._send(HTTPStatus.SEE_OTHER, "", f"/run/{run_id}?t={self.app.token}")

    def _inputs(
        self, fields: dict[str, str], upload: Path | None
    ) -> tuple[Path, str, DataSpec | None]:
        goal = fields.get("goal", "").strip()
        if not goal:
            raise FormError("scrivi l'obiettivo: cosa prevedere, con la colonna")
        origin = fields.get("origin", "").strip()
        if origin:
            previous = self.app.request_of(origin) if RUN_ID.fullmatch(origin) else None
            if previous is None:
                raise FormError("run precedente non trovato: ricarica il file")
            data = Path(previous["data"])
        elif upload is not None:
            data = upload
        elif typed := fields.get("csv_path", "").strip():
            data = Path(typed).expanduser()
            if not data.is_absolute():
                raise FormError("serve il percorso completo del file, es. /Users/…/dati.csv")
        else:
            raise FormError("carica un file CSV o indicane il percorso")
        if problem := self.app.check(data):
            raise FormError(problem)
        return data, goal, spec_from(fields)

    def _home(self, error: str | None = None, status: int = HTTPStatus.OK) -> None:
        busy = self.app.running()
        note = (
            f"<p>Un run è in corso: <a href='/run/{_e(busy)}?t={_e(self.app.token)}'>"
            f"{_e(busy)}</a>.</p>" if busy else ""
        )  # fmt: skip
        body = "<h1>Nuova analisi</h1>" + note + _form(self.app.token, error=error)
        self._send(status, _page("Nuova analisi", body))

    def _progress(self, run_dir: Path) -> None:
        run_id, token = run_dir.name, self.app.token
        state = _read_json(run_dir / "state.json")
        request = self.app.request_of(run_id) or {}
        running = self.app.running() == run_id
        raw = state.get("status") or ("starting" if running else "not_started")
        status = STATUS.get(raw, raw)
        live = " (la pagina si aggiorna da sola)" if running else ""
        parts = [f"<h1>Run {_e(run_id)}</h1>",
                 f"<p>{_e(request.get('goal', state.get('goal', '')))}</p>",
                 f"<p><b>Stato: {_e(status)}</b>{live}</p>"]  # fmt: skip
        if state:
            parts.append(_stages(state))
        report = run_dir / "artifacts" / "report.html"
        if report.is_file():
            parts.append(
                f"<p><a href='/run/{_e(run_id)}/report?t={_e(token)}'>Apri il report</a></p>"
            )
        if raw := state.get("rejected"):
            stop = Rejection.model_validate(raw)
            parts += [
                "<h2>Il run si è fermato</h2>",
                f"<p class='err'>{_e(stop.reason)}</p>",
                "<ul>" + "".join(f"<li>{_e(d)}</li>" for d in stop.details) + "</ul>",
                f"<p>Cosa fare: {_e(stop.remedy)}</p>",
            ]
            if request:
                again = _form(token, request.get("goal", ""), request.get("spec"), run_id)
                parts += ["<h2>Rilancia con le dichiarazioni</h2>", again]
        elif state.get("status") == "failed":
            parts.append(f"<p>Interrotto. Per riprendere: <code>uv run python cli.py resume --run "
                         f"{_e(run_dir)}</code></p>")  # fmt: skip
        elif not state and not running:
            parts.append(
                f"<h2>Uscita del comando</h2><pre>{_e(_log_tail(self.app.jobs / run_id))}</pre>"
            )
        if not report.is_file():
            parts.append(_profile(run_dir))
        parts.append(f"<p><a href='/?t={_e(token)}'>Nuova analisi</a></p>")
        self._send(HTTPStatus.OK, _page(f"Run {run_id}", "".join(parts), refresh=running))

    def _report(self, run_dir: Path) -> None:
        report = (run_dir / "artifacts" / "report.html").resolve()
        if not report.is_file() or not report.is_relative_to(self.app.runs):
            return self._error(HTTPStatus.NOT_FOUND, "report non ancora pronto")
        self._send(HTTPStatus.OK, report.read_text(encoding="utf-8"))


def make_server(app: App) -> ThreadingHTTPServer:
    """Server su 127.0.0.1 e porta scelta dal sistema: mai raggiungibile da altri computer."""
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    return server


def serve(runs_dir: Path, launcher: Launcher, check: Callable[[Path], str | None],
          open_browser: bool = True) -> None:  # fmt: skip
    app = App(runs_dir, launcher, check)
    server = make_server(app)
    url = f"http://127.0.0.1:{server.server_address[1]}/?t={app.token}"
    print(f"pagina: {url}\n(Ctrl+C per fermarla; i run lanciati restano in {app.runs})", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
