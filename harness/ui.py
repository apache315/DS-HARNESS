"""Pagina locale (R5.4): lancia `cli.py run`, ne mostra avanzamento, profilo, rifiuto e report.

Nessuna logica della pipeline qui: il run è un sottoprocesso di `cli.py run` e la pagina legge i
file del run. Difese, ognuna con un test in `tests/test_security.py`: solo 127.0.0.1 e porta
casuale; token nell'indirizzo; intestazione `Host` controllata (DNS rebinding); limite di
dimensione; un run alla volta; solo file sotto `runs/`; CSP senza script né risorse esterne.
Nessun JavaScript: durante il run la pagina si ricarica da sola. Per l'ufficio (C.4) la scena del
run in JSON (`scene.json`) e l'anteprima dei soli file elencati dal run (`file.json`).
"""

import email.message
import hmac
import json
import mmap
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from collections.abc import Callable
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import yaml
from pydantic import ValidationError

from harness import ui_pages
from harness.checks import load_artifact
from harness.ingest import load_ingest
from harness.join import (
    JoinError,
    JoinSpec,
    columns,
    load_join_report,
    plan_join,
    report_path,
    run_join,
    suggest,
)
from harness.office import scene
from harness.orchestrator import AWAITING
from harness.preflight import (
    DEFAULT_BASE_URL,
    PII_KEEP_REMOTE,
    Check,
    data_destination,
    remote_server,
)
from harness.profile import load_profile
from harness.report import privacy, threshold_verdict, understanding
from harness.run import RUN_ID, Run
from harness.run_state import RunReader
from harness.schemas import Brief, DataSpec, Metrics
from harness.text import file_preview

MAX_UPLOAD = 200 * 1024 * 1024  # il CSV caricato
MAX_FIELDS = 64 * 1024  # tutto il resto del modulo
MAX_HEADERS = 4096
CHUNK = 1024 * 1024
CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; form-action 'self'; "
    "frame-ancestors 'none'; base-uri 'none'"
)
OFFICE_CSP = (  # l'ufficio: in più il suo script e le richieste della scena, solo da qui
    "default-src 'none'; script-src 'self'; connect-src 'self'; style-src 'unsafe-inline'; "
    "img-src data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
)
OFFICE_JS = Path(__file__).parent / "static" / "office.js"
TEXT_FIELDS = ("encoding", "delimiter", "decimal", "date_format", "time_column", "group_column")
LIST_FIELDS = ("na_values", "exclude", "pii_mask", "pii_keep")  # separati da virgole nel modulo
JOIN_SLOTS = ("entities", "child1", "child2", "child3")  # tabella delle entità e tre figlie
JOINED_CSV = "tabella.csv"
URL = re.compile(r"https?://[A-Za-z0-9.\[\]:-]+(/[A-Za-z0-9._~/-]*)?")
MODEL_NAME = re.compile(r"[\w.:/@+-]{1,200}")
API_KEY = re.compile(r"[\x21-\x7e]{1,500}")  # stampabile, senza spazi né a capo: una riga di .env
ENV_KEYS = (
    "KDD_PROVIDER",
    "KDD_BASE_URL",
    "KDD_MODEL",
    "KDD_API_KEY",
    "KDD_EXTRA_BODY",
    "KDD_MAX_TOKENS_FIELD",
    "KDD_TEMPERATURE",
)  # quelle che la pagina del modello scrive
_PLAIN = {"KDD_EXTRA_BODY": "{}"}  # le opzioni di default sono per Gemma su Unsloth Studio
# I modelli di ragionamento di OpenAI vogliono max_completion_tokens e la temperatura di default.
_OPENAI = {**_PLAIN, "KDD_MAX_TOKENS_FIELD": "max_completion_tokens", "KDD_TEMPERATURE": "none"}
PROVIDERS: dict[str, tuple[str, str | None, dict[str, str]]] = {  # etichetta, indirizzo, variabili
    "unsloth": ("Unsloth Studio, su questo computer", DEFAULT_BASE_URL, {}),
    "ollama": ("Ollama, su questo computer", "http://127.0.0.1:11434/v1", _PLAIN),
    "lmstudio": ("LM Studio, su questo computer", "http://127.0.0.1:1234/v1", _PLAIN),
    "anthropic": ("Anthropic (Claude)", "https://api.anthropic.com",
                  {"KDD_PROVIDER": "anthropic"}),
    "openai": ("OpenAI", "https://api.openai.com/v1", _OPENAI),
    "google": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", _PLAIN),
    "deepseek": ("DeepSeek", "https://api.deepseek.com", _PLAIN),
    "qwen": ("Qwen (Alibaba Cloud, internazionale)",
             "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", _PLAIN),
    "kimi": ("Kimi (Moonshot AI)", "https://api.moonshot.ai/v1", _PLAIN),
    "glm": ("GLM (Z.ai)", "https://api.z.ai/api/paas/v4", _PLAIN),
    "nvidia": ("NVIDIA", "https://integrate.api.nvidia.com/v1", _PLAIN),
    "other": ("Altro server compatibile OpenAI", None, _PLAIN),
}  # fmt: skip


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


def _cell(value: Any) -> str:
    """Un valore dell'anteprima come nel CSV scritto: 52.23, non 52.230000000000004."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat() if value == value.normalize() else value.isoformat(" ")
    return str(value)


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


def read_multipart(body: Path, boundary: str, dest_dir: Path,
                   file_fields: tuple[str, ...] = ("csv_file",),
                   ) -> tuple[dict[str, str], dict[str, Path]]:  # fmt: skip
    """Campi di testo e file da un corpo multipart su disco, senza caricarlo in memoria.

    Si salvano solo i file dei campi in `file_fields`, con un nome ripulito: `csv_file` in
    `dest_dir`, gli altri in una cartella col nome del campo (due file con lo stesso nome non si
    sovrascrivono). Ogni deviazione dal formato è un errore.
    """
    delim = b"--" + boundary.encode("ascii")
    fields: dict[str, str] = {}
    files: dict[str, Path] = {}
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
                if name in file_fields and filename and end > start:
                    folder = dest_dir if name == "csv_file" else dest_dir / name
                    folder.mkdir(exist_ok=True)
                    files[name] = saved = folder / safe_name(filename)
                    with saved.open("wb") as out:
                        for i in range(start, end, CHUNK):
                            out.write(m[i : min(i + CHUNK, end)])
            elif end - start <= MAX_FIELDS:
                fields[name] = m[start:end].decode("utf-8", "replace")
            else:
                raise FormError("campo troppo lungo")
            pos = end + 2 + len(delim)
    return fields, files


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


def write_env(path: Path, values: dict[str, str | None]) -> None:
    """Riscrive in `.env` le righe delle chiavi date (None = tolta); le altre restano come sono.

    Il file resta leggibile solo dall'utente: può contenere una chiave API.
    """
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    kept = [ln for ln in lines if ln.split("=", 1)[0].strip() not in values]
    kept += [f"{k}={v}" for k, v in values.items() if v]
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")
    os.replace(tmp, path)


def current_provider() -> str:
    """Il fornitore in uso, dedotto dalle variabili KDD_* (un indirizzo sconosciuto = «other»)."""
    if os.environ.get("KDD_PROVIDER", "").lower() == "anthropic":
        return "anthropic"
    url = os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    return next((p for p, (_, u, _) in PROVIDERS.items() if u and u.rstrip("/") == url), "other")


def shown_extra_body(provider: str) -> str:
    """Il valore del campo nella pagina: vuoto se è quello del fornitore o il resto di un altro.

    Mostrato e rimandato con il modulo, il `{}` dei fornitori remoti restava a Gemma (KDD-52).
    """
    extra = os.environ.get("KDD_EXTRA_BODY", "")
    preset = PROVIDERS[provider][2].get("KDD_EXTRA_BODY")
    return "" if extra == preset or (provider == "unsloth" and extra.strip() == "{}") else extra


def settings_from(fields: dict[str, str], current: dict[str, Any]) -> dict[str, str | None]:
    """Fornitore, modello e chiave dal modulo, controllati prima di toccare `.env`.

    `current`: fornitore, indirizzo e chiave in uso. La chiave resta solo se fornitore e indirizzo
    non cambiano: la chiave di un servizio non deve mai arrivare a un altro.
    """
    provider = fields.get("provider", "unsloth")
    if provider not in PROVIDERS:
        raise FormError("fornitore sconosciuto")
    url = PROVIDERS[provider][1] or fields.get("base_url", "").strip()
    if not URL.fullmatch(url):
        raise FormError("indirizzo del server non valido: serve http://… o https://…, es. "
                        f"{DEFAULT_BASE_URL}")  # fmt: skip
    model = fields.get("model", "").strip()
    if model and not MODEL_NAME.fullmatch(model):
        raise FormError("nome del modello non valido")
    if not model and provider != "unsloth":
        raise FormError("scrivi il nome del modello come lo indica il fornitore; se sbagli, la "
                        "verifica elenca quelli disponibili")  # fmt: skip
    key = fields.get("api_key", "")
    same_place = provider == current["provider"] and url == current["base_url"]
    if fields.get("forget_key"):
        key = None
    elif not key:
        key = current["api_key"] if same_place else None
    elif not API_KEY.fullmatch(key):
        raise FormError("chiave non valida: solo caratteri stampabili, senza spazi")
    if not (where := data_destination(url, key)).ok:
        raise FormError(f"{where.detail}: con una chiave serve un indirizzo https")
    extra = fields.get("extra_body", "").strip()
    if extra:
        try:
            parsed = json.loads(extra)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            raise FormError("opzioni extra non valide: serve un oggetto JSON, per esempio {}")
        extra = json.dumps(parsed, ensure_ascii=True, separators=(",", ":"))  # una sola riga
    if provider == "unsloth" and extra == "{}":  # resto di un fornitore remoto (KDD-52)
        extra = ""
    values: dict[str, str | None] = dict.fromkeys(ENV_KEYS)
    values.update(PROVIDERS[provider][2])
    values.update(KDD_BASE_URL=url, KDD_MODEL=model or None, KDD_API_KEY=key)
    if extra:
        values["KDD_EXTRA_BODY"] = extra
    return values


class App:
    """Stato della pagina: dove stanno i run, il token, il run in corso."""

    def __init__(self, runs_dir: Path, launcher: Launcher, check: Callable[[Path], str | None],
                 token: str | None = None, env_file: Path | None = None,
                 default_model: str = "", doctor: Callable[[], list[Check]] | None = None,
                 ) -> None:  # fmt: skip
        self.runs = runs_dir.resolve()
        self.jobs = self.runs / "ui"  # caricamenti, dichiarazioni e log dei run lanciati da qui
        self.launcher, self.check = launcher, check
        self.env_file, self.default_model, self.doctor = env_file, default_model, doctor
        self.token = token or secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        self._current: tuple[str, Handle] | None = None
        self._readers: dict[Path, RunReader] = {}
        self._reading = threading.Lock()

    def read_run(self, run_dir: Path) -> RunReader:
        """Lo stato del run, aggiornato con le sole righe nuove del log: un lettore per run."""
        with self._reading:
            reader = self._readers.setdefault(run_dir, RunReader(run_dir))
            reader.update()
            return reader

    def running(self) -> str | None:
        with self._lock:
            if self._current and self._current[1].poll() is None:
                return self._current[0]
            return None

    def new_job(self, kind: str = "ui") -> tuple[str, Path]:
        """Una cartella in `runs/ui/` per un run lanciato da qui o per un'unione (`kind="join"`)."""
        run_id = f"{kind}-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        job = self.jobs / run_id
        job.mkdir(parents=True)
        return run_id, job

    def join_dir(self, job_id: str) -> Path | None:
        """La cartella di un'unione fatta dalla pagina, o None: mai un percorso fuori."""
        if not RUN_ID.fullmatch(job_id) or not job_id.startswith("join-"):
            return None
        path = (self.jobs / job_id).resolve()
        return path if path.parent == self.jobs.resolve() and path.is_dir() else None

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

    def confirm(self, run_id: str) -> None:
        """Il sì dell'utente al mascheramento: riprende il run fermo prima del modello remoto."""
        args = ["resume", f"--run={self.runs / run_id}", "--confirm-pii"]
        with self._lock:
            if self._current and self._current[1].poll() is None:
                raise RuntimeError(self._current[0])
            self._current = (run_id, self.launcher(args, self.jobs / run_id / "log.txt"))

    def model_info(self) -> dict[str, Any]:
        """Server e modello in uso (mai la chiave: solo se c'è)."""
        url = os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL)
        key = os.environ.get("KDD_API_KEY")
        custom = os.environ.get("KDD_MODEL", "")
        provider = current_provider()
        return {"base_url": url, "model": custom or self.default_model, "custom_model": custom,
                "provider": provider, "provider_label": PROVIDERS[provider][0],
                "providers": [(p, label) for p, (label, _, _) in PROVIDERS.items()],
                "default_model": self.default_model, "has_key": bool(key),
                "extra_body": shown_extra_body(provider),
                "destination": data_destination(url, key),
                "editable": self.env_file is not None}  # fmt: skip

    def save_settings(self, values: dict[str, str | None]) -> None:
        """In `.env` per i prossimi avvii e nell'ambiente di qui per i run lanciati dalla pagina."""
        if self.env_file is None:
            raise FormError("impostazioni non modificabili da questa pagina")
        with self._lock:
            write_env(self.env_file, values)
            for key, value in values.items():
                if value:
                    os.environ[key] = value
                else:
                    os.environ.pop(key, None)

    def run_dir(self, run_id: str) -> Path | None:
        """La cartella di un run sotto `runs/`, o None: mai un percorso fuori."""
        if not RUN_ID.fullmatch(run_id) or run_id == "ui" or run_id.startswith("join-"):
            return None
        path = (self.runs / run_id).resolve()
        started_here = (self.jobs / run_id).is_dir()  # `cli.py` non ha ancora creato il run
        return path if path.parent == self.runs and (path.is_dir() or started_here) else None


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


def _privacy(run_dir: Path) -> str:
    """Le colonne personali trovate all'ingresso, come nel report: mai un valore."""
    try:
        ingest = load_ingest(Run(run_dir))
    except (OSError, ValueError):
        return ""
    return privacy(ingest) if ingest and ingest.rejected is None else ""


def _result(run_dir: Path) -> str:
    """Il numero che decide, in una riga: lo stesso del report e di `cli.py run`."""
    run = Run(run_dir)
    try:
        metrics = load_artifact(run, "metrics.json", Metrics)
        brief = load_artifact(run, "brief.json", Brief)
    except (OSError, ValueError):
        return ""
    if metrics is None:
        return ""
    t = metrics.test
    ci = f" (IC95% {t.ci_low:.3f}-{t.ci_high:.3f})" if t.ci_low is not None else ""
    verdict = f"; {threshold_verdict(t, brief.threshold)}" if brief else ""
    return (f"{metrics.metric} sul test {t.value:.3f}{ci}, baseline {metrics.baseline.test:.3f}"
            f"{verdict}. Modello scelto: {metrics.best_model}.")  # fmt: skip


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
        # Il browser apre connessioni in anticipo che scadono senza richiesta: niente da registrare.
        if getattr(self, "command", None):
            sys.stderr.write(f"{self.command} {urlsplit(self.path).path}\n")  # mai il token

    def _send(self, status: int, body: str, location: str | None = None,
              content_type: str = "text/html; charset=utf-8", csp: str = CSP) -> None:  # fmt: skip
        data = body.encode("utf-8")
        self.send_response(status)
        for key, value in (
            ("Content-Type", content_type), ("Content-Length", str(len(data))),
            ("Content-Security-Policy", csp), ("X-Content-Type-Options", "nosniff"),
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
        self._send(status, ui_pages.error(message))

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
        if path == "/model":
            return self._send(HTTPStatus.OK, ui_pages.model(self.app.token, self.app.model_info()))
        if path == "/join":
            return self._send(HTTPStatus.OK, ui_pages.join_files(self.app.token))
        if path == "/office.js":
            return self._send(HTTPStatus.OK, OFFICE_JS.read_text(encoding="utf-8"),
                              content_type="text/javascript; charset=utf-8")  # fmt: skip
        if (joined := re.fullmatch(r"/join/([^/]+)", path)) and (job := self.app.join_dir(
                joined.group(1))):  # fmt: skip
            return self._join_page(job)
        found = re.fullmatch(r"/run/([^/]+)(/report|/office|/scene\.json|/file\.json)?", path)
        run_dir = self.app.run_dir(found.group(1)) if found else None
        if run_dir is None:
            return self._error(HTTPStatus.NOT_FOUND, "pagina non trovata")
        if found.group(2) == "/report":
            return self._report(run_dir)
        if found.group(2) == "/office":
            return self._send(HTTPStatus.OK, ui_pages.office(run_dir.name, self.app.token),
                              csp=OFFICE_CSP)  # fmt: skip
        if found.group(2) == "/scene.json":
            return self._json(scene(self.app.read_run(run_dir).state, datetime.now(UTC)))
        if found.group(2) == "/file.json":
            return self._file(run_dir)
        return self._progress(run_dir)

    def _json(self, data: dict) -> None:
        self._send(HTTPStatus.OK, json.dumps(data, ensure_ascii=False),
                   content_type="application/json; charset=utf-8")  # fmt: skip

    def _file(self, run_dir: Path) -> None:
        """Anteprima di un file del run: solo i nomi elencati da `artifacts/` e `scripts/`."""
        rel = parse_qs(urlsplit(self.path).query).get("path", [""])[0]
        listed = {name for name, _ in self.app.read_run(run_dir).state.files}
        if rel not in listed:
            return self._error(HTTPStatus.NOT_FOUND, "file non trovato tra quelli del run")
        self._json({"path": rel, "preview": file_preview(run_dir, rel)})

    def do_POST(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        path = urlsplit(self.path).path
        if confirm := re.fullmatch(r"/run/([^/]+)/confirm", path):
            return self._confirm(confirm.group(1))
        joined = re.fullmatch(r"/join/([^/]+)", path)
        job = self.app.join_dir(joined.group(1)) if joined else None
        if path not in ("/start", "/model", "/join") and job is None:
            return self._error(HTTPStatus.NOT_FOUND, "pagina non trovata")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            return self._error(HTTPStatus.LENGTH_REQUIRED, "manca la lunghezza della richiesta")
        if int(length) > (MAX_UPLOAD if path in ("/start", "/join") else 0) + MAX_FIELDS:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "richiesta oltre il limite "
                               "(il file può arrivare a 200 MB)")  # fmt: skip
        boundary = self.headers.get_param("boundary")
        if self.headers.get_content_type() != "multipart/form-data" or not isinstance(
            boundary, str
        ) or not re.fullmatch(r"[0-9A-Za-z'()+_,./:=?-]{1,70}", boundary):  # fmt: skip
            return self._error(HTTPStatus.BAD_REQUEST, "modulo non valido")
        if path == "/model":
            return self._save_model(boundary, int(length))
        if path == "/join":
            return self._join_files(boundary, int(length))
        if job is not None:
            return self._join_columns(job, boundary, int(length))
        if busy := self.app.running():
            return self._error(HTTPStatus.CONFLICT, f"un run è già in corso: {busy}")
        run_id, job = self.app.new_job()
        try:
            fields, files = self._receive(job, boundary, int(length))
            data, goal, spec = self._inputs(fields, files.get("csv_file"))
            self.app.start(run_id, job, data, goal, spec)
        except FormError as e:
            shutil.rmtree(job, ignore_errors=True)
            return self._home(error=str(e), status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as e:
            shutil.rmtree(job, ignore_errors=True)
            return self._error(HTTPStatus.CONFLICT, f"un run è già in corso: {e}")
        self._send(HTTPStatus.SEE_OTHER, "", f"/run/{run_id}?t={self.app.token}")

    def _confirm(self, run_id: str) -> None:
        run_dir = self.app.run_dir(run_id)
        state = _read_json(run_dir / "state.json") if run_dir else {}
        if not (self.app.jobs / run_id).is_dir() or state.get("status") != AWAITING:
            return self._error(HTTPStatus.NOT_FOUND, "nessun run in attesa di conferma")
        try:
            self.app.confirm(run_id)
        except RuntimeError as e:
            return self._error(HTTPStatus.CONFLICT, f"un run è già in corso: {e}")
        self._send(HTTPStatus.SEE_OTHER, "", f"/run/{run_id}?t={self.app.token}")

    def _receive(
        self, folder: Path, boundary: str, length: int, file_fields: tuple[str, ...] = ("csv_file",)
    ) -> tuple[dict[str, str], dict[str, Path]]:
        """Il corpo su disco a blocchi (200 MB non passano dalla memoria), poi i campi."""
        body = folder / "request.body"
        try:
            with body.open("wb") as out:
                while length:
                    chunk = self.rfile.read(min(CHUNK, length))
                    if not chunk:
                        raise FormError("richiesta interrotta")
                    out.write(chunk)
                    length -= len(chunk)
            return read_multipart(body, boundary, folder, file_fields)
        finally:
            body.unlink(missing_ok=True)

    def _save_model(self, boundary: str, length: int) -> None:
        self.app.jobs.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=self.app.jobs, prefix=".modulo-"))
        try:
            fields, _ = self._receive(folder, boundary, length)
            current = {"provider": current_provider(), "api_key": os.environ.get("KDD_API_KEY"),
                       "base_url": os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL)}  # fmt: skip
            self.app.save_settings(settings_from(fields, current))
        except FormError as e:
            page = ui_pages.model(self.app.token, self.app.model_info(), error=str(e))
            return self._send(HTTPStatus.BAD_REQUEST, page)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        checks = self.app.doctor() if self.app.doctor else []
        self._send(
            HTTPStatus.OK, ui_pages.model(self.app.token, self.app.model_info(), checks=checks)
        )

    def _inputs(
        self, fields: dict[str, str], upload: Path | None
    ) -> tuple[Path, str, DataSpec | None]:
        goal = fields.get("goal", "").strip()
        if not goal:
            raise FormError("scrivi l'obiettivo: cosa prevedere, con la colonna")
        origin = fields.get("origin", "").strip()
        joined = fields.get("joined", "").strip()
        if joined:
            job = self.app.join_dir(joined)
            if job is None or not (job / JOINED_CSV).is_file():
                raise FormError("tabella unita non trovata: rifai l'unione")
            data = job / JOINED_CSV
        elif origin:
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
        spec = spec_from(fields)
        if spec and spec.pii_keep and remote_server():
            raise FormError(PII_KEEP_REMOTE)
        return data, goal, spec

    def _join_files(self, boundary: str, length: int) -> None:
        """Passo 1 dell'unione: le tabelle (caricate o dal percorso), poi i nomi delle colonne."""
        _, job = self.app.new_job("join")
        try:
            fields, files = self._receive(job, boundary, length,
                                          tuple(f"{s}_file" for s in JOIN_SLOTS))  # fmt: skip
            tables = {}
            for slot in JOIN_SLOTS:
                path = files.get(f"{slot}_file")
                if path is None and (typed := fields.get(f"{slot}_path", "").strip()):
                    path = Path(typed).expanduser()
                    if (
                        not path.is_absolute()
                        or path.suffix.lower() != ".csv"
                        or not path.is_file()
                    ):
                        raise FormError(f"{typed}: serve il percorso completo di un file .csv")
                if path is not None:
                    columns(path)  # un CSV illeggibile si ferma qui, non al passo dopo
                    tables[slot] = str(path)
            if "entities" not in tables or len(tables) < 2:
                raise FormError("servono la tabella delle entità e almeno una tabella figlia")
        except (FormError, JoinError) as e:
            shutil.rmtree(job, ignore_errors=True)
            return self._send(HTTPStatus.BAD_REQUEST, ui_pages.join_files(self.app.token, str(e)))
        (job / "tables.json").write_text(json.dumps(tables), encoding="utf-8")
        self._send(HTTPStatus.SEE_OTHER, "", f"/join/{job.name}?t={self.app.token}")

    def _join_tables(self, job: Path) -> list[tuple[str, str, list[str]]]:
        tables = _read_json(job / "tables.json")
        return [(slot, Path(tables[slot]).name, columns(Path(tables[slot])))
                for slot in JOIN_SLOTS if slot in tables]  # fmt: skip

    def _join_spec(self, job: Path, chosen: dict[str, str]) -> JoinSpec:
        paths = _read_json(job / "tables.json")
        children = [{"file": paths[s], "key": chosen[f"{s}_key"],
                     "time": chosen.get(f"{s}_time") or None}
                    for s in JOIN_SLOTS if s in paths and s != "entities"]  # fmt: skip
        return JoinSpec(entities=paths["entities"], key=chosen["entities_key"],
                        time=chosen.get("entities_time") or None, children=children)  # fmt: skip

    def _join_suggestion(self, job: Path) -> None:
        """Alla prima apertura del passo 2: la proposta del codice diventa le scelte dei menu.

        Si salvano solo nomi di colonne e motivi, mai dati (U.1, PIANO_UNIONE).
        """
        paths = _read_json(job / "tables.json")
        slots = [s for s in JOIN_SLOTS if s in paths]
        found = suggest(Path(paths["entities"]), [Path(paths[s]) for s in slots[1:]])
        picks = [("entities", found.key, found.time)] + [
            (slot, c.key, c.time) for slot, c in zip(slots[1:], found.children, strict=True)
        ]
        chosen, reasons = {}, {}
        for slot, key, time_ in picks:
            for part, choice in (("key", key), ("time", time_)):
                chosen[f"{slot}_{part}"] = choice.column or ""
                reasons[f"{slot}_{part}"] = (choice.reason, choice.check)
        if not found.time.column:  # senza il momento della previsione le date non filtrano
            chosen.update({f"{s}_time": "" for s in slots[1:]})
        (job / "choices.json").write_text(json.dumps(chosen), encoding="utf-8")
        (job / "reasons.json").write_text(json.dumps(reasons, ensure_ascii=False), "utf-8")

    def _join_preview(self, job: Path, chosen: dict[str, str]) -> ui_pages.JoinPreview | str:
        """L'anteprima delle scelte, o il motivo per cui l'unione non passerebbe."""
        try:
            plan = plan_join(self._join_spec(job, chosen), job)
        except (JoinError, KeyError, ValidationError) as e:
            return str(e) if isinstance(e, JoinError) else "scegli la chiave di ogni tabella"
        rows = plan.rows(5)
        shown = rows.iloc[:, : ui_pages.PREVIEW_COLUMNS]
        values = [[_cell(v) for v in r] for r in shown.itertuples(index=False)]
        more = rows.shape[1] - shown.shape[1]
        return ui_pages.JoinPreview(report=plan.report, columns=list(shown.columns),
                                    rows=values, more_columns=more)  # fmt: skip

    def _join_page(self, job: Path, error: str | None = None,
                   status: int = HTTPStatus.OK) -> None:  # fmt: skip
        try:
            if not (job / "choices.json").is_file():
                self._join_suggestion(job)
            tables = self._join_tables(job)
        except (JoinError, KeyError) as e:
            return self._error(HTTPStatus.GONE, f"le tabelle non si leggono più: {e}")
        report = load_join_report(report_path(job / JOINED_CSV))
        chosen = _read_json(job / "choices.json")
        preview = None
        if report is None:
            outcome = self._join_preview(job, chosen)
            preview, error = (outcome, error) if not isinstance(outcome, str) else (
                None, error or outcome)  # fmt: skip
        page = ui_pages.join_columns(self.app.token, job.name, tables, chosen, report, error,
                                     _read_json(job / "reasons.json"), preview)  # fmt: skip
        self._send(status, page)

    def _join_columns(self, job: Path, boundary: str, length: int) -> None:
        """Passo 2: le colonne scelte; "Aggiorna l'anteprima" o "Usa questa tabella" (U.2)."""
        folder = Path(tempfile.mkdtemp(dir=job, prefix=".modulo-"))
        try:
            fields, _ = self._receive(folder, boundary, length, ())
        except FormError as e:
            return self._join_page(job, str(e), HTTPStatus.BAD_REQUEST)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        chosen: dict[str, str] = {}
        try:
            for slot, name, cols in self._join_tables(job):
                for part in ("key", "time"):
                    value = fields.get(f"{slot}_{part}", "")
                    if value and value not in cols:  # solo colonne che esistono davvero
                        raise FormError(f"{name}: colonna sconosciuta")
                    chosen[f"{slot}_{part}"] = value
            (job / "choices.json").write_text(json.dumps(chosen), encoding="utf-8")
            report_path(job / JOINED_CSV).unlink(missing_ok=True)  # scelte nuove: si riconferma
            (job / JOINED_CSV).unlink(missing_ok=True)
            if fields.get("action") == "use":
                if not all(chosen[f"{s}_key"] for s in JOIN_SLOTS if f"{s}_key" in chosen):
                    raise FormError("scegli la chiave di ogni tabella")
                run_join(self._join_spec(job, chosen), job, job / JOINED_CSV)
        except ValidationError as e:
            return self._join_page(job, "; ".join(str(x["msg"]) for x in e.errors()),
                                   HTTPStatus.BAD_REQUEST)  # fmt: skip
        except (FormError, JoinError) as e:
            report_path(job / JOINED_CSV).unlink(missing_ok=True)
            (job / JOINED_CSV).unlink(missing_ok=True)
            return self._join_page(job, str(e), HTTPStatus.BAD_REQUEST)
        self._send(HTTPStatus.SEE_OTHER, "", f"/join/{job.name}?t={self.app.token}")

    def _home(self, error: str | None = None, status: int = HTTPStatus.OK) -> None:
        page = ui_pages.home(self.app.token, self.app.running(), self.app.model_info(), error)
        self._send(status, page)

    def _progress(self, run_dir: Path) -> None:
        run_id = run_dir.name
        state = _read_json(run_dir / "state.json")
        request = self.app.request_of(run_id) or {}
        has_report = (run_dir / "artifacts" / "report.html").is_file()
        page = ui_pages.progress(
            run_id=run_id, token=self.app.token, goal=request.get("goal", state.get("goal", "")),
            state=state, running=self.app.running() == run_id, has_report=has_report,
            request=request, log_tail=_log_tail(self.app.jobs / run_id),
            profile_html="" if has_report else _privacy(run_dir) + _profile(run_dir),
            run_dir=str(run_dir),
            result=_result(run_dir) if state.get("status") in ("approved", "not_converged") else "",
        )  # fmt: skip
        self._send(HTTPStatus.OK, page)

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
          open_browser: bool = True, **settings: Any) -> None:  # fmt: skip
    """`settings`: env_file, default_model e doctor per la pagina del modello (da `cli.py`)."""
    app = App(runs_dir, launcher, check, **settings)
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
