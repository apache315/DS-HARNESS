from pathlib import Path

import pytest

from cli import main
from harness.events import read_events
from tests.replay import ReplayClient

FIXTURES = Path(__file__).parent / "fixtures"


def test_run_agent_end_to_end_with_recorded_model(tmp_path, capsys):
    client = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")
    code = main(
        ["run-agent", "--data", str(FIXTURES / "sample.csv"), "--runs-dir", str(tmp_path)],
        client=client,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "stato: completed" in out and "step: 4" in out and "n/d" in out
    (run_dir,) = tmp_path.iterdir()
    assert (run_dir / "artifacts" / "quality_report.json").is_file()
    assert read_events(run_dir / "events.jsonl")[-1]["kind"] == "agent_end"


def test_missing_data_file_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["run-agent", "--data", str(tmp_path / "nope.csv")], client=ReplayClient([]))
    assert e.value.code == 2


ENV_KEYS = ("KDD_MODEL", "KDD_BASE_URL", "KDD_API_KEY", "KDD_EXTRA_BODY")


def run_cli(tmp_path, monkeypatch, env, client=None):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    args = ["run-agent", "--data", str(FIXTURES / "sample.csv"), "--runs-dir", str(tmp_path)]
    return main(args, client=client)


def fake_local_client(monkeypatch):
    built = {}
    replay = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")

    def factory(base_url, api_key=None, extra_body=None):
        built.update(base_url=base_url, api_key=api_key, extra_body=extra_body)
        return replay

    monkeypatch.setattr("cli.OpenAICompatClient", factory)
    return built, replay


def test_default_is_local_gemma_with_thinking_off(tmp_path, monkeypatch):
    built, replay = fake_local_client(monkeypatch)
    assert run_cli(tmp_path, monkeypatch, {}) == 0
    assert built == {
        "base_url": "http://127.0.0.1:8888/v1",
        "api_key": None,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "gemma" in replay.calls[0].model


def test_server_and_model_can_be_swapped_by_environment(tmp_path, monkeypatch):
    built, replay = fake_local_client(monkeypatch)
    env = {
        "KDD_MODEL": "altro-modello",
        "KDD_BASE_URL": "http://h:1/v1",
        "KDD_API_KEY": "k",
        "KDD_EXTRA_BODY": "{}",
    }
    assert run_cli(tmp_path, monkeypatch, env) == 0
    assert built == {"base_url": "http://h:1/v1", "api_key": "k", "extra_body": {}}
    assert replay.calls[0].model == "altro-modello"


def test_invalid_extra_body_is_a_usage_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as e:
        run_cli(tmp_path, monkeypatch, {"KDD_EXTRA_BODY": "{non json"})
    assert e.value.code == 2
