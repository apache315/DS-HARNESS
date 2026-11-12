"""Modello finto con risposte registrate: le restituisce in ordine e traccia le chiamate."""

import json
from dataclasses import dataclass
from pathlib import Path

from harness.models import Message, ModelResponse, ToolCall, ToolSpec, Usage


@dataclass
class RecordedCall:
    model: str
    system: str
    messages: list[Message]
    tools: list[ToolSpec]
    max_tokens: int


class ReplayClient:
    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[RecordedCall] = []

    @classmethod
    def from_file(cls, path: Path) -> "ReplayClient":
        return cls([ModelResponse.model_validate(r) for r in json.loads(path.read_text())])

    def complete(self, model, system, messages, tools, max_tokens):
        self.calls.append(RecordedCall(model, system, list(messages), tools, max_tokens))
        assert self._responses, "ReplayClient: risposte registrate esaurite"
        return self._responses.pop(0)


def tool_call(name: str, call_id: str = "c1", **args) -> ToolCall:
    return ToolCall(id=call_id, name=name, args=args)


def reply(
    text: str = "",
    calls: tuple[ToolCall, ...] = (),
    stop: str | None = None,
    in_tokens: int = 100,
    out_tokens: int = 20,
) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", text=text, tool_calls=list(calls)),
        usage=Usage(input_tokens=in_tokens, output_tokens=out_tokens),
        stop_reason=stop or ("tool_use" if calls else "end_turn"),
        model="recorded-model-1",
    )
