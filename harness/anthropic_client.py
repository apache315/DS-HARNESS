"""Client per l'API Messages di Anthropic (Claude), con l'SDK ufficiale.

Stesso contratto di `OpenAICompatClient` (`harness/models.py`): tipi neutri in ingresso,
`ModelResponse` in uscita; il loop non cambia. Due scelte non ovvie:
- il ragionamento dei modelli Claude recenti è sempre acceso, ma i suoi blocchi non tornano nella
  storia: il loop compatta i turni vecchi, e un blocco rimandato dopo una modifica della storia è
  rifiutato dall'API. Senza blocchi di ragionamento la richiesta resta valida;
- niente temperatura né seed (l'API non li prevede su questi modelli): le ripetizioni non sono
  identiche come con Gemma a temperatura 0.
"""

from typing import Any

import anthropic

from harness.models import (
    Message,
    ModelError,
    ModelResponse,
    ServerUnavailableError,
    ToolCall,
    ToolSpec,
    Usage,
)

BASE_URL = "https://api.anthropic.com"
STOP = {"end_turn": "end_turn", "stop_sequence": "end_turn", "tool_use": "tool_use",
        "max_tokens": "max_tokens"}  # fmt: skip


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        content: list[dict[str, Any]] = []
        if m.role == "assistant":
            if m.text:
                content.append({"type": "text", "text": m.text})
            content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                        for c in m.tool_calls]  # fmt: skip
        else:
            for r in m.tool_results:
                block = {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content}
                content.append({**block, "is_error": True} if r.is_error else block)
            if m.text:
                content.append({"type": "text", "text": m.text})
        out.append({"role": m.role, "content": content or [{"type": "text", "text": "(vuoto)"}]})
    return out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools]  # fmt: skip


def from_anthropic_response(resp: Any) -> ModelResponse:
    """Testo e chiamate ai tool; i blocchi di ragionamento restano fuori (vedi sopra)."""
    texts, calls = [], []
    for block in resp.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input or {})))
    u = resp.usage
    # Il budget conta tutto l'input, anche quello letto dalla cache o scritto nella cache.
    read = getattr(u, "cache_read_input_tokens", None) or 0
    written = getattr(u, "cache_creation_input_tokens", None) or 0
    return ModelResponse(
        message=Message(role="assistant", text="\n".join(texts), tool_calls=calls),
        usage=Usage(input_tokens=u.input_tokens + read + written, output_tokens=u.output_tokens),
        stop_reason="tool_use" if calls else STOP.get(resp.stop_reason or "", "other"),
        model=resp.model,
    )


class AnthropicClient:
    def __init__(self, api_key: str | None, extra_body: dict[str, Any] | None = None,
                 timeout: float = 300.0, max_retries: int = 5,
                 sdk: Any | None = None) -> None:  # fmt: skip
        self._api_key, self._timeout, self._max_retries = api_key, timeout, max_retries
        self._sdk = sdk
        self._extra_body = extra_body or {}

    def _client(self) -> Any:
        """L'SDK, creato alla prima chiamata: senza chiave lo dice il controllo preliminare."""
        if self._sdk is None:
            if not self._api_key:
                raise ModelError("serve una chiave API Anthropic (KDD_API_KEY)")
            # Chiave sempre esplicita (mai ANTHROPIC_API_KEY dall'ambiente). L'SDK ritenta da
            # solo connessione, 429 e 5xx con attese crescenti.
            self._sdk = anthropic.Anthropic(api_key=self._api_key, timeout=self._timeout,
                                            max_retries=self._max_retries)  # fmt: skip
        return self._sdk

    def describe(self) -> dict[str, Any]:
        return {"provider": "anthropic", "base_url": BASE_URL, "extra_body": self._extra_body}

    def complete(self, model: str, system: str, messages: list[Message], tools: list[ToolSpec],
                 max_tokens: int) -> ModelResponse:  # fmt: skip
        kwargs: dict[str, Any] = {
            "model": model, "max_tokens": max_tokens,
            "messages": to_anthropic_messages(messages),
            "cache_control": {"type": "ephemeral"},  # system, tool e storia ripetuti: in cache
        }  # fmt: skip
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)
        if self._extra_body:
            kwargs["extra_body"] = self._extra_body
        try:
            return from_anthropic_response(self._client().messages.create(**kwargs))
        except (anthropic.APIConnectionError, anthropic.RateLimitError,
                anthropic.InternalServerError) as e:  # fmt: skip
            raise ServerUnavailableError(f"retry esauriti ({type(e).__name__}): {e}") from e
        except anthropic.APIStatusError as e:
            raise ModelError(f"HTTP {e.status_code}: {e.message}"[:400]) from e

    def context_window(self, model: str) -> int:
        """Finestra di contesto dichiarata dall'API; modello o chiave sbagliati falliscono qui."""
        try:
            return int(self._client().models.retrieve(model).max_input_tokens)
        except anthropic.APIStatusError as e:
            raise ModelError(f"HTTP {e.status_code}: {e.message}"[:400]) from e
        except anthropic.APIConnectionError as e:
            raise ServerUnavailableError(f"{type(e).__name__}: {e}") from e
