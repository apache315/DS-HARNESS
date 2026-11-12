import json

from harness.events import EventLog, ModelPrice, cost_usd, load_prices, read_events, summarize
from harness.models import Usage


def test_log_writes_one_json_line_per_event(tmp_path):
    log = EventLog(tmp_path / "events.jsonl", clock=lambda: 0.0)
    log.log("agent_start", agent="a", path=tmp_path)
    log.log("agent_end", agent="a", status="completed")
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    first, second = (json.loads(line) for line in lines)
    assert first["kind"] == "agent_start" and first["ts"].startswith("1970-01-01T00:00:00")
    assert first["path"] == str(tmp_path)
    assert second["status"] == "completed"


def test_log_appends_across_instances(tmp_path):
    p = tmp_path / "events.jsonl"
    EventLog(p).log("a")
    EventLog(p).log("b")
    assert [e["kind"] for e in read_events(p)] == ["a", "b"]


def test_cost_usd_known_and_unknown_model():
    prices = {"m": ModelPrice(input_per_mtok=3.0, output_per_mtok=15.0)}
    usage = Usage(input_tokens=1_000_000, output_tokens=500_000)
    assert cost_usd("m", usage, prices) == 10.5
    assert cost_usd("altro", usage, prices) is None


def test_load_prices(tmp_path):
    assert load_prices(tmp_path / "missing.toml") == {}
    p = tmp_path / "prices.toml"
    p.write_text('[models."m"]\ninput_per_mtok = 1.5\noutput_per_mtok = 7.5\n')
    assert load_prices(p)["m"].output_per_mtok == 7.5


def test_summarize_aggregates_per_agent(tmp_path):
    log = EventLog(tmp_path / "events.jsonl")
    log.log("model_call", agent="a", input_tokens=10, output_tokens=5, cost_usd=0.5)
    log.log("model_call", agent="a", input_tokens=20, output_tokens=5, cost_usd=0.25)
    log.log("model_call", agent="b", input_tokens=1, output_tokens=1, cost_usd=None)
    log.log("tool_call", agent="a", tool="read_file")
    log.log("agent_end", agent="a", duration_s=2.0)
    log.log("run_start")
    s = summarize(tmp_path / "events.jsonl")
    assert s["a"].steps == 2 and s["a"].input_tokens == 30 and s["a"].output_tokens == 10
    assert s["a"].cost_usd == 0.75 and s["a"].duration_s == 2.0
    assert s["b"].cost_usd is None
