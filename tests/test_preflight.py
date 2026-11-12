import urllib.error

from harness.models import Message, ModelError, ModelResponse, Usage
from harness.preflight import check_environment, failed, format_checks, server_entry

MODEL = "m-locale"


def fetch_of(models):
    return lambda url, headers, timeout: {"data": models}


def names(checks):
    return {c.name: c.ok for c in checks}


def test_all_good_with_probe():
    class Client:
        def complete(self, model, system, messages, tools, max_tokens):
            assert max_tokens == 1 and messages == [Message(role="user", text="ok")]
            return ModelResponse(
                message=Message(role="assistant", text="o"),
                usage=Usage(),
                stop_reason="end_turn",
                model=model,
            )

    entry = {"id": MODEL, "loaded": True, "quant": "Q4", "context_length": 8192}
    checks = check_environment(
        "http://h/v1", MODEL, client=Client(), fetch=fetch_of([entry]), sandbox_ok=lambda: True
    )
    assert failed(checks) == []
    assert names(checks) == {
        "sandbox": True,
        "server": True,
        "modello": True,
        "contesto": True,
        "risposta": True,
    }
    assert "Q4" in format_checks(checks)


def test_unreachable_server_stops_the_checks_there():
    def down(url, headers, timeout):
        raise urllib.error.URLError("rifiutata")

    checks = check_environment("http://h/v1", MODEL, fetch=down, sandbox_ok=lambda: True)
    assert names(checks) == {"sandbox": True, "server": False}
    assert "non raggiungibile" in failed(checks)[0].detail


def test_model_missing_or_unloaded():
    other = check_environment(
        "http://h/v1", MODEL, fetch=fetch_of([{"id": "altro"}]), sandbox_ok=lambda: True
    )
    assert failed(other)[0].name == "modello" and "altro" in failed(other)[0].detail
    unloaded = check_environment(
        "http://h/v1",
        MODEL,
        fetch=fetch_of([{"id": MODEL, "loaded": False}]),
        sandbox_ok=lambda: True,
    )
    assert "non è caricato" in failed(unloaded)[0].detail


def test_context_too_small_and_undeclared():
    small = check_environment(
        "http://h/v1",
        MODEL,
        fetch=fetch_of([{"id": MODEL, "context_length": 4096}]),
        sandbox_ok=lambda: True,
    )
    assert failed(small)[0].name == "contesto" and "4096" in failed(small)[0].detail
    undeclared = check_environment(
        "http://h/v1", MODEL, fetch=fetch_of([{"id": MODEL}]), sandbox_ok=lambda: True
    )
    assert failed(undeclared) == [] and "non dichiarato" in format_checks(undeclared)


def test_probe_failure_and_missing_sandbox_are_reported():
    class Dead:
        def complete(self, *a, **kw):
            raise ModelError("HTTP 400: No model loaded")

    checks = check_environment(
        "http://h/v1",
        MODEL,
        client=Dead(),
        fetch=fetch_of([{"id": MODEL}]),
        sandbox_ok=lambda: False,
    )
    assert {c.name for c in failed(checks)} == {"sandbox", "risposta"}
    assert "No model loaded" in [c for c in checks if c.name == "risposta"][0].detail


def test_api_key_is_sent_as_bearer_header():
    seen = {}

    def fetch(url, headers, timeout):
        seen.update(url=url, headers=headers)
        return {"data": [{"id": MODEL}]}

    assert server_entry("http://h/v1/", MODEL, api_key="k", fetch=fetch) == {"id": MODEL}
    assert seen == {"url": "http://h/v1/models", "headers": {"Authorization": "Bearer k"}}
    assert server_entry("http://h/v1", "assente", fetch=fetch) is None
