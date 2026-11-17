"""Client Anthropic con un SDK finto: conversione dei tipi, errori, controlli. Nessuna rete."""

from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from harness.anthropic_client import AnthropicClient, to_anthropic_messages
from harness.models import (
    Message,
    ModelError,
    ServerUnavailableError,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from harness.preflight import check_anthropic


class FakeSDK:
    def __init__(self, response=None, error=None, window=200_000):
        self.sent, self.response, self.error, self.window = [], response, error, window
        self.messages = NS(create=self.create)
        self.models = NS(retrieve=lambda model: NS(max_input_tokens=self.window))

    def create(self, **kwargs):
        self.sent.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def reply(*blocks, stop="tool_use"):
    usage = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=100,
               cache_creation_input_tokens=1)  # fmt: skip
    return NS(content=list(blocks), stop_reason=stop, usage=usage, model="claude-x")


def status_error(cls, code):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("errore", response=httpx2.Response(code, request=request), body=None)


def test_neutral_history_becomes_anthropic_blocks_without_thinking():
    history = [
        Message(role="user", text="analizza"),
        Message(role="assistant", text="leggo", tool_calls=[ToolCall(id="t1", name="read_file",
                                                                     args={"path": "a"})]),
        Message(role="user", tool_results=[ToolResult(call_id="t1", content="no", is_error=True)]),
    ]  # fmt: skip
    out = to_anthropic_messages(history)
    assert out[1]["content"] == [{"type": "text", "text": "leggo"},
                                 {"type": "tool_use", "id": "t1", "name": "read_file",
                                  "input": {"path": "a"}}]  # fmt: skip
    assert out[2]["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": "no",
                                  "is_error": True}]  # fmt: skip


def test_response_keeps_text_and_tool_calls_and_counts_cached_input():
    call = NS(type="tool_use", id="t2", name="run_python", input={"path": "s.py"})
    sdk = FakeSDK(reply(NS(type="thinking", thinking="..."), NS(type="text", text="ok"), call))
    client = AnthropicClient("k", sdk=sdk, extra_body={"output_config": {"effort": "low"}})
    tools = [ToolSpec(name="run_python", description="d", input_schema={"type": "object"})]
    r = client.complete("claude-x", "sistema", [Message(role="user", text="vai")], tools, 8192)
    assert r.message.text == "ok" and r.message.tool_calls[0].args == {"path": "s.py"}
    assert (
        r.stop_reason == "tool_use" and r.usage.input_tokens == 111 and r.usage.output_tokens == 5
    )
    sent = sdk.sent[0]
    assert sent["system"] == "sistema" and sent["tools"][0]["input_schema"] == {"type": "object"}
    assert sent["cache_control"] == {"type": "ephemeral"} and "temperature" not in sent
    assert sent["extra_body"] == {"output_config": {"effort": "low"}}


STOPS = [("end_turn", "end_turn"), ("max_tokens", "max_tokens"), ("refusal", "other"),
         ("pause_turn", "other")]  # fmt: skip


@pytest.mark.parametrize("stop,expected", STOPS)
def test_stop_reasons_map_to_the_loop_vocabulary(stop, expected):
    sdk = FakeSDK(reply(NS(type="text", text="x"), stop=stop))
    r = AnthropicClient("k", sdk=sdk).complete("m", "", [Message(role="user", text="x")], [], 10)
    assert r.stop_reason == expected


def test_service_errors_are_infrastructure_and_request_errors_are_not():
    busy = AnthropicClient("k", sdk=FakeSDK(error=status_error(anthropic.RateLimitError, 429)))
    with pytest.raises(ServerUnavailableError):
        busy.complete("m", "", [Message(role="user", text="x")], [], 10)
    bad = AnthropicClient("k", sdk=FakeSDK(error=status_error(anthropic.BadRequestError, 400)))
    with pytest.raises(ModelError, match="HTTP 400") as e:
        bad.complete("m", "", [Message(role="user", text="x")], [], 10)
    assert not isinstance(e.value, ServerUnavailableError)


def test_without_a_key_nothing_is_sent_and_the_check_says_why():
    with pytest.raises(ModelError, match="chiave"):
        AnthropicClient(None).complete("m", "", [Message(role="user", text="x")], [], 10)
    checks = check_anthropic("m", AnthropicClient(None), api_key=None, sandbox_ok=lambda: True)
    assert [(c.name, c.ok) for c in checks] == [
        ("sandbox", True),
        ("dati", True),
        ("chiave", False),
    ]
    assert "escono dal computer" in checks[1].detail


def test_anthropic_check_reads_context_and_asks_for_a_reply():
    client = AnthropicClient("k", sdk=FakeSDK(reply(NS(type="text", text="ok"), stop="end_turn")))
    checks = check_anthropic("claude-x", client, api_key="k", sandbox_ok=lambda: True)
    assert [c.name for c in checks if c.ok] == [
        "sandbox",
        "dati",
        "modello",
        "contesto",
        "risposta",
    ]
    small = AnthropicClient("k", sdk=FakeSDK(reply(NS(type="text", text="ok")), window=4096))
    assert not check_anthropic("m", small, api_key="k", sandbox_ok=lambda: True)[3].ok
