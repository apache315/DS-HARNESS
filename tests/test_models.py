import io
import json
import urllib.error

import pytest

from harness.models import (
    INVALID_ARGS_KEY,
    Message,
    ModelError,
    OpenAICompatClient,
    RetryPolicy,
    ToolCall,
    ToolResult,
    ToolSpec,
    from_openai_response,
    to_openai_messages,
    to_openai_tools,
)
from harness.run import Run
from harness.tools import default_registry


def ok_response(content="ciao", tool_calls=None, finish="stop", model="gemma"):
    msg = {"role": "assistant", "content": content, "reasoning_content": "penso..."}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"finish_reason": finish, "message": msg}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        "model": model,
    }


def tc(name="read_file", args='{"path": "input/a.csv"}', call_id="id1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


def http_error(code, body=b"boom"):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(body))


class FakeTransport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, url, payload, headers, timeout):
        self.calls.append((url, payload, headers, timeout))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def client(outcomes, **kw):
    t = FakeTransport(outcomes)
    sleeps = []
    c = OpenAICompatClient("http://host:1/v1/", transport=t, sleep=sleeps.append, **kw)
    return c, t, sleeps


def complete(c, tools=()):
    return c.complete("m", "sys", [Message(role="user", text="x")], list(tools), 50)


def test_messages_conversion():
    msgs = [
        Message(role="user", text="task"),
        Message(role="assistant", tool_calls=[ToolCall(id="1", name="t", args={"p": "è"})]),
        Message(
            role="user",
            text="nota",
            tool_results=[
                ToolResult(call_id="1", content="out"),
                ToolResult(call_id="2", content="male", is_error=True),
            ],
        ),
        Message(role="assistant", text="fine"),
    ]
    out = to_openai_messages("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[1] == {"role": "user", "content": "task"}
    assert out[2]["content"] is None
    call = out[2]["tool_calls"][0]
    assert call["function"]["arguments"] == '{"p": "è"}' and call["type"] == "function"
    assert out[3] == {"role": "tool", "tool_call_id": "1", "content": "out"}
    assert out[4] == {"role": "tool", "tool_call_id": "2", "content": "[errore] male"}
    assert out[5] == {"role": "user", "content": "nota"}
    assert out[6] == {"role": "assistant", "content": "fine"}


def test_tools_conversion():
    t = ToolSpec(name="t", description="d", input_schema={"type": "object"})
    assert to_openai_tools([t]) == [
        {
            "type": "function",
            "function": {"name": "t", "description": "d", "parameters": {"type": "object"}},
        }
    ]


def test_response_with_tool_call_ignores_reasoning():
    r = from_openai_response(ok_response(content=None, tool_calls=[tc()], finish="tool_calls"))
    assert r.stop_reason == "tool_use" and r.message.text == ""
    assert r.message.tool_calls[0].args == {"path": "input/a.csv"}
    assert (r.usage.input_tokens, r.usage.output_tokens, r.model) == (12, 4, "gemma")


def test_tool_calls_win_over_finish_reason_stop():
    r = from_openai_response(ok_response(tool_calls=[tc()], finish="stop"))
    assert r.stop_reason == "tool_use"


@pytest.mark.parametrize(
    ("finish", "expected"),
    [("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "other")],
)
def test_finish_reason_mapping(finish, expected):
    assert from_openai_response(ok_response(finish=finish)).stop_reason == expected


def test_missing_id_is_generated_and_bad_arguments_are_flagged():
    bad = tc(args="{non json", call_id=None)
    not_obj = tc(args="[1, 2]", call_id="b")
    r = from_openai_response(ok_response(tool_calls=[bad, not_obj]))
    assert r.message.tool_calls[0].id == "call_0"
    assert r.message.tool_calls[0].args == {INVALID_ARGS_KEY: "{non json"}
    assert r.message.tool_calls[1].args == {INVALID_ARGS_KEY: "[1, 2]"}


def test_invalid_arguments_become_a_clear_tool_error(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("a\n1\n")
    run = Run.create(data, base=tmp_path / "runs", run_id="r")
    out = default_registry().execute("read_file", {INVALID_ARGS_KEY: "{non json"}, run)
    assert out.is_error and "JSON valido" in out.content and "{non json" in out.content


def test_request_shape_url_headers_and_optional_fields():
    c, t, _ = client([ok_response()], api_key="k", seed=7, timeout=12.0)
    spec = ToolSpec(name="t", description="d", input_schema={})
    assert complete(c, [spec]).message.text == "ciao"
    url, payload, headers, timeout = t.calls[0]
    assert url == "http://host:1/v1/chat/completions" and timeout == 12.0
    assert headers["Authorization"] == "Bearer k"
    assert payload["model"] == "m" and payload["max_tokens"] == 50
    assert payload["temperature"] == 0.0 and payload["seed"] == 7
    assert payload["tools"][0]["function"]["name"] == "t"
    assert payload["messages"][0] == {"role": "system", "content": "sys"}


def test_extra_body_is_merged_into_the_request():
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    c, t, _ = client([ok_response()], extra_body=extra)
    complete(c)
    assert t.calls[0][1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_request_omits_tools_seed_and_auth_by_default():
    c, t, _ = client([ok_response()])
    complete(c)
    _, payload, headers, _ = t.calls[0]
    assert "tools" not in payload and "seed" not in payload and "Authorization" not in headers


def test_retries_server_errors_and_connection_errors():
    c, t, sleeps = client(
        [http_error(503), urllib.error.URLError("rifiutata"), http_error(502), ok_response()]
    )
    complete(c)
    assert len(t.calls) == 4 and sleeps == [1.0, 2.0, 4.0]


def test_too_many_requests_without_a_hint_waits_much_longer():
    # Un servizio gratuito sovraccarico (NVIDIA, R3) non dice quanto aspettare: ~6 minuti in tutto.
    c, t, sleeps = client([http_error(429)] * 5 + [ok_response()])
    complete(c)
    assert sleeps == [15.0, 30.0, 60.0, 120.0, 120.0]


def test_timeout_is_retried():
    c, t, sleeps = client([TimeoutError("lento"), ok_response()])
    complete(c)
    assert len(t.calls) == 2 and sleeps == [1.0]


def test_gives_up_after_max_retries():
    c, t, sleeps = client([http_error(500)] * 3, retry=RetryPolicy(max_retries=2))
    with pytest.raises(ModelError, match="retry esauriti"):
        complete(c)
    assert len(t.calls) == 3 and len(sleeps) == 2


def test_client_errors_are_not_retried_and_show_the_body():
    body = json.dumps({"error": "context length exceeded"}).encode()
    c, t, sleeps = client([http_error(400, body)])
    with pytest.raises(ModelError, match="HTTP 400.*context length exceeded"):
        complete(c)
    assert len(t.calls) == 1 and sleeps == []


def test_backoff_is_exponential_and_capped():
    p = RetryPolicy(base_delay=1.0, max_delay=5.0)
    assert [p.delay(i) for i in range(5)] == [1.0, 2.0, 4.0, 5.0, 5.0]


@pytest.mark.parametrize(
    "body", [{"error": {"message": "rate limit"}}, {"choices": []}, {"choices": [{}]}]
)
def test_a_response_without_a_message_is_a_model_error_not_a_crash(body):
    c, _, _ = client([body])
    with pytest.raises(ModelError, match="risposta del server senza messaggio"):
        complete(c)


def test_a_call_that_never_ends_is_cut_at_the_total_deadline_and_retried():
    import threading
    import time

    release = threading.Event()
    calls = []

    def stuck_then_ok(url, payload, headers, timeout):
        calls.append(time.monotonic())
        if len(calls) == 1:
            release.wait(5)  # una risposta che arriva a gocce: il timeout del socket non scatta
        return ok_response()

    c = OpenAICompatClient(
        "http://h/v1", timeout=0.2, transport=stuck_then_ok, sleep=lambda s: None,
        retry=RetryPolicy(max_retries=1),
    )  # fmt: skip
    started = time.monotonic()
    assert complete(c).message.text == "ciao"
    assert time.monotonic() - started < 2 and len(calls) == 2
    release.set()


def test_exhausted_retries_mean_the_server_is_unavailable_a_bad_request_does_not():
    from harness.models import ServerUnavailableError

    c, _, _ = client([http_error(429)] * 2, retry=RetryPolicy(max_retries=1))
    with pytest.raises(ServerUnavailableError):
        complete(c)
    c, _, _ = client([http_error(400)])
    with pytest.raises(ModelError) as err:
        complete(c)
    assert not isinstance(err.value, ServerUnavailableError)


def test_too_many_requests_waits_as_long_as_the_server_asks():
    e = http_error(429)
    e.headers = {"Retry-After": "7"}
    c, _, sleeps = client([e, ok_response()])
    complete(c)
    assert sleeps == [7.0]
