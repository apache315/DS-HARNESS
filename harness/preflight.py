"""Controlli preliminari: l'ambiente è pronto prima di far partire un run o un benchmark.

Un server senza modello caricato non è un fallimento dell'agente: va fermato il lavoro e detto
chiaramente, altrimenti le statistiche si riempiono di errori che non dipendono dal sistema.
Interfaccia: `check_environment(...) -> list[Check]`, `failed(checks)`, `format_checks(checks)`.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from harness.models import Message, ModelClient, ModelError
from harness.sandbox import sandbox_available

MIN_CONTEXT = 8192  # sotto questa soglia il prompt degli agenti e i risultati dei tool non entrano
DEFAULT_BASE_URL = "http://127.0.0.1:8888/v1"  # Unsloth Studio
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


Fetch = Callable[[str, dict[str, str], float], dict[str, Any]]


def _fetch_json(url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def failed(checks: list[Check]) -> list[Check]:
    return [c for c in checks if not c.ok]


# Cosa fare quando un controllo fallisce: è il primo ostacolo di chi usa lo strumento.
FIX = {
    "sandbox": "serve macOS: il codice scritto dagli agenti gira solo dentro sandbox-exec",
    "dati": "con una chiave usa un indirizzo https in KDD_BASE_URL",
    "server": "avvia il server del modello (es. apri Unsloth Studio e attiva l'API) oppure "
    "imposta KDD_BASE_URL in .env",
    "modello": "carica il modello nel server, oppure imposta KDD_MODEL in .env con il nome esatto",
    "contesto": f"ricarica il modello con un contesto di almeno {MIN_CONTEXT} token",
    "risposta": "il server c'è ma il modello non risponde: ricaricalo e riprova",
}


def format_checks(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f"[{'ok' if c.ok else 'KO'}] {c.name}: {c.detail}")
        if not c.ok and c.name in FIX:
            lines.append(f"     come risolvere: {FIX[c.name]}")
    return "\n".join(lines)


def list_models(
    base_url: str, api_key: str | None = None, *, fetch: Fetch = _fetch_json, timeout: float = 10.0
) -> list[str] | None:
    """I modelli che il server elenca (`GET /models`), in ordine; None se non risponde."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        data = fetch(base_url.rstrip("/") + "/models", headers, timeout)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    entries = data.get("data", []) if isinstance(data, dict) else []
    return sorted(str(m["id"]) for m in entries if isinstance(m, dict) and m.get("id"))


def server_entry(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    fetch: Fetch = _fetch_json,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Voce del modello nell'elenco del server (id, quantizzazione, contesto), se disponibile."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = fetch(base_url.rstrip("/") + "/models", headers, timeout)
    return next((m for m in data.get("data", []) if m.get("id") == model), None)


def is_local(base_url: str) -> bool:
    host = urllib.parse.urlsplit(base_url).hostname or ""
    return host in LOCAL_HOSTS or host.endswith(".localhost")


PII_KEEP_REMOTE = (
    "`pii_keep` tiene dati personali nella tabella: solo con un modello su questo computer. "
    "Con un server remoto toglila e la colonna viene mascherata"
)


def remote_server() -> bool:
    """Il modello configurato (righe `KDD_*`) sta su un altro computer: i dati del run escono."""
    if os.environ.get("KDD_PROVIDER", "").lower() == "anthropic":
        return True
    return not is_local(os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL))


def data_destination(base_url: str, api_key: str | None) -> Check:
    """Dove vanno righe del CSV e output degli script: un server remoto va detto prima."""
    parts = urllib.parse.urlsplit(base_url)
    host = parts.hostname or ""
    if is_local(base_url):
        return Check("dati", True, "server locale: i dati restano sul computer")
    if api_key and parts.scheme != "https":
        return Check("dati", False, f"{host}: la chiave viaggerebbe in chiaro su {parts.scheme}")
    return Check(
        "dati", True,
        f"server remoto {host}: righe del CSV e output degli script escono dal computer",
    )  # fmt: skip


def _sandbox(sandbox_ok: Callable[[], bool]) -> Check:
    ok = sandbox_ok()
    no = "sandbox-exec non disponibile: il codice generato non può girare in sicurezza"
    return Check("sandbox", ok, "sandbox-exec disponibile" if ok else no)


def check_anthropic(
    model: str,
    client: Any | None,
    *,
    api_key: str | None,
    base_url: str = "https://api.anthropic.com",
    min_context: int = MIN_CONTEXT,
    sandbox_ok: Callable[[], bool] = sandbox_available,
) -> list[Check]:
    """Come `check_environment`, per l'API di Anthropic: chiave, modello, contesto, risposta."""
    checks = [_sandbox(sandbox_ok), data_destination(base_url, api_key)]
    if not api_key:
        checks.append(Check("chiave", False, "serve una chiave API Anthropic (KDD_API_KEY)"))
        return checks
    if client is None:
        return checks
    try:
        window = client.context_window(model)
    except ModelError as e:
        checks.append(Check("modello", False, f"{model}: {e}"))
        return checks
    checks.append(Check("modello", True, model))
    checks.append(
        Check("contesto", window >= min_context, f"{window} token (minimo {min_context})")
    )
    try:
        client.complete(model, "", [Message(role="user", text="ok")], [], 16)
        checks.append(Check("risposta", True, "il modello risponde"))
    except ModelError as e:
        checks.append(Check("risposta", False, f"il modello non risponde: {e}"))
    return checks


def reasoning(base_url: str, extra_body: dict[str, Any]) -> Check:
    """Gemma su Unsloth Studio con il ragionamento acceso senza averlo chiesto (KDD-52).

    Con 8.192 token di contesto il ragionamento può riempirlo da solo: in AF.2 il Modeler di IEEE
    si è fermato al primo passo. Conta solo la scelta esplicita di `enable_thinking`.
    """
    kwargs = extra_body.get("chat_template_kwargs")
    chosen = isinstance(kwargs, dict) and "enable_thinking" in kwargs
    if base_url.rstrip("/") != DEFAULT_BASE_URL or chosen:
        on = chosen and bool(kwargs["enable_thinking"])
        return Check("ragionamento", True, "acceso, scelto" if on else "come da impostazioni")
    return Check(
        "ragionamento", False,
        f"KDD_EXTRA_BODY={json.dumps(extra_body)} accende il ragionamento di Gemma senza averlo "
        "chiesto: togli la riga KDD_EXTRA_BODY da .env (torna spento), oppure scrivi "
        '{"chat_template_kwargs": {"enable_thinking": true}} se lo vuoi davvero',
    )  # fmt: skip


def check_environment(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    min_context: int = MIN_CONTEXT,
    client: ModelClient | None = None,
    fetch: Fetch = _fetch_json,
    sandbox_ok: Callable[[], bool] = sandbox_available,
    extra_body: dict[str, Any] | None = None,
) -> list[Check]:
    checks = [_sandbox(sandbox_ok), data_destination(base_url, api_key)]
    if extra_body is not None:
        checks.append(reasoning(base_url, extra_body))
    if not checks[1].ok:
        return checks
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        data = fetch(base_url.rstrip("/") + "/models", headers, 10.0)
    except (urllib.error.URLError, OSError, ValueError) as e:
        checks.append(
            Check("server", False, f"{base_url} non raggiungibile ({type(e).__name__}: {e})")
        )
        return checks
    checks.append(Check("server", True, base_url))

    entries = {m.get("id"): m for m in data.get("data", [])}
    entry = entries.get(model)
    if entry is None:
        available = ", ".join(sorted(str(k) for k in entries)) or "nessuno"
        checks.append(
            Check("modello", False, f"{model} non è tra i modelli del server ({available})")
        )
        return checks
    if entry.get("loaded") is False:
        checks.append(Check("modello", False, f"{model} è nell'elenco ma non è caricato"))
        return checks
    checks.append(
        Check("modello", True, f"{model}" + (f" ({entry['quant']})" if entry.get("quant") else ""))
    )

    context = entry.get("context_length")
    if context is None:
        checks.append(Check("contesto", True, "non dichiarato dal server: non verificabile"))
    else:
        checks.append(
            Check("contesto", context >= min_context, f"{context} token (minimo {min_context})")
        )

    if client is not None:
        try:
            client.complete(model, "", [Message(role="user", text="ok")], [], 1)
            checks.append(Check("risposta", True, "il modello risponde"))
        except ModelError as e:
            checks.append(Check("risposta", False, f"il modello non risponde: {e}"))
    return checks
