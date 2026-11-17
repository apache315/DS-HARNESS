"""Tipi neutri per parlare con un modello e client per server compatibili OpenAI.

L'harness è model agnostic: il loop dipende solo da `ModelClient`. Oggi esiste un'implementazione,
`OpenAICompatClient`, che parla con qualunque server `/v1/chat/completions` (Unsloth Studio,
llama.cpp, Ollama, LM Studio, vLLM, e i servizi compatibili: OpenAI, Google, DeepSeek, Qwen, Kimi,
GLM, NVIDIA); l'API di Anthropic ha la sua classe in `harness/anthropic_client.py`. Un altro
provider richiede solo una nuova classe con lo stesso metodo `complete` e il suo uso in `cli.py`.
Interfaccia: `ModelClient.complete(model, system, messages, tools, max_tokens) -> ModelResponse`.
"""

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel

log = logging.getLogger(__name__)


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any]


class ToolResult(BaseModel):
    call_id: str
    content: str
    is_error: bool = False


class Message(BaseModel):
    role: Literal["user", "assistant"]
    text: str = ""
    tool_calls: list[ToolCall] = []
    tool_results: list[ToolResult] = []


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelResponse(BaseModel):
    message: Message
    usage: Usage
    # "other" = rifiuti e pause del provider: il loop li tratta come errore, non come fine regolare
    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "other"]
    model: str


class ModelClient(Protocol):
    def complete(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
    ) -> ModelResponse: ...


class ModelError(Exception):
    """Chiamata fallita in modo definitivo (errore non ritentabile o retry esauriti)."""


class ServerUnavailableError(ModelError):
    """Retry esauriti su errori del servizio (429, 5xx, rete, timeout): non è colpa dell'agente."""


class RetryPolicy(BaseModel):
    max_retries: int = 5
    base_delay: float = 1.0
    max_delay: float = 30.0
    # 429 senza Retry-After: un servizio sovraccarico ha bisogno di minuti, non di secondi.
    rate_limit_delay: float = 15.0
    max_rate_limit_delay: float = 120.0

    def delay(self, attempt: int, rate_limited: bool = False) -> float:
        if rate_limited:
            return min(self.max_rate_limit_delay, self.rate_limit_delay * 2**attempt)
        return min(self.max_delay, self.base_delay * 2**attempt)


# Chiave con cui il client segnala argomenti di tool non decodificabili: tools.py la trasforma in
# un errore comprensibile per il modello.
INVALID_ARGS_KEY = "_raw_arguments"


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.text or None}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": json.dumps(c.args, ensure_ascii=False),
                        },
                    }
                    for c in m.tool_calls
                ]
            out.append(msg)
        else:
            for r in m.tool_results:
                # Il formato OpenAI non ha is_error: lo segnaliamo nel testo.
                content = f"[errore] {r.content}" if r.is_error else r.content
                out.append({"role": "tool", "tool_call_id": r.call_id, "content": content})
            if m.text:
                out.append({"role": "user", "content": m.text})
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def from_openai_response(data: dict[str, Any]) -> ModelResponse:
    choices = data.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    msg = choice.get("message")  # reasoning_content (se presente) viene ignorato di proposito
    if not isinstance(msg, dict):
        # Un provider remoto risponde con un errore in JSON (es. limite di richieste).
        raise ModelError(f"risposta del server senza messaggio: {json.dumps(data)[:300]}")
    calls: list[ToolCall] = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        raw = tc["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict):
            args = {INVALID_ARGS_KEY: raw}
        calls.append(
            ToolCall(id=tc.get("id") or f"call_{i}", name=tc["function"]["name"], args=args)
        )
    finish = choice.get("finish_reason")
    # Alcuni server rispondono finish_reason="stop" anche con tool_calls: contano le chiamate.
    stop_reason = (
        "tool_use"
        if calls
        else {"stop": "end_turn", "length": "max_tokens"}.get(finish or "", "other")
    )
    usage = data.get("usage") or {}
    return ModelResponse(
        message=Message(role="assistant", text=msg.get("content") or "", tool_calls=calls),
        usage=Usage(
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        ),
        stop_reason=stop_reason,
        model=data.get("model", ""),
    )


Transport = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _urllib_transport(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _within(seconds: float, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Esegue fn con una scadenza totale. Il timeout di urllib vale per ogni lettura dal socket:
    una risposta che arriva a gocce lo rinnova all'infinito (visto con un provider remoto, R3)."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:  # riportata al chiamante, nel suo thread
            box["error"] = e

    worker = threading.Thread(target=target, daemon=True)  # se resta appeso non blocca l'uscita
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TimeoutError(f"nessuna risposta completa entro {seconds:g} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _retry_after(e: urllib.error.HTTPError) -> float:
    """L'attesa chiesta dal server con 429 (secondi), entro un minuto; 0 se non la dice."""
    try:
        return min(60.0, float((e.headers or {}).get("Retry-After") or 0))
    except (TypeError, ValueError):
        return 0.0


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        retry: RetryPolicy | None = None,
        # Un modello locale può impiegare minuti su un prompt lungo.
        timeout: float = 300.0,
        # 0.0: esperimenti confrontabili; il seed (opzionale) fissa il campionamento lato server.
        # None = non inviata: i modelli di ragionamento di OpenAI accettano solo quella di default.
        temperature: float | None = 0.0,
        seed: int | None = None,
        # Campi extra del corpo della richiesta, specifici del server (es. chat_template_kwargs).
        extra_body: dict[str, Any] | None = None,
        # OpenAI chiede max_completion_tokens ai modelli recenti; gli altri server max_tokens.
        max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
        transport: Transport = _urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._retry = retry or RetryPolicy()
        self._timeout = timeout
        self._temperature = temperature
        self._seed = seed
        self._extra_body = extra_body or {}
        self._max_tokens_field = max_tokens_field
        self._transport = transport
        self._sleep = sleep

    def describe(self) -> dict[str, Any]:
        """Parametri di campionamento e server, per il manifest del run."""
        return {
            "base_url": self._url.removesuffix("/chat/completions"),
            "temperature": self._temperature,
            "seed": self._seed,
            "extra_body": self._extra_body,
            "max_tokens_field": self._max_tokens_field,
        }

    def complete(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(system, messages),
            self._max_tokens_field: max_tokens,
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if tools:
            payload["tools"] = to_openai_tools(tools)
        if self._seed is not None:
            payload["seed"] = self._seed
        payload.update(self._extra_body)

        for attempt in range(self._retry.max_retries + 1):
            try:
                data = _within(
                    self._timeout,
                    lambda: self._transport(self._url, payload, self._headers, self._timeout),
                )
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    body = e.read().decode("utf-8", "replace")[:300]
                    raise ModelError(f"HTTP {e.code}: {body}") from e
                err: Exception = e
                asked = _retry_after(e) if e.code == 429 else 0.0
                limited = e.code == 429
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                err, asked, limited = e, 0.0, False
            else:
                return from_openai_response(data)
            if attempt == self._retry.max_retries:
                raise ServerUnavailableError(
                    f"retry esauriti ({type(err).__name__}): {err}"
                ) from err
            delay = asked or self._retry.delay(attempt, rate_limited=limited)
            log.warning("%s, nuovo tentativo tra %.1fs", type(err).__name__, delay)
            self._sleep(delay)
        raise AssertionError("irraggiungibile")
