import json
from pathlib import Path

import pytest

from harness.events import ModelPrice, read_events, summarize
from harness.loop import OUTPUT_TOKEN_CAP, run_agent
from harness.models import Message, ModelError, ToolResult
from harness.run import Run
from harness.schemas import AgentSpec
from harness.tools import UnknownToolError, default_registry
from tests.replay import ReplayClient, reply, tool_call

FIXTURES = Path(__file__).parent / "fixtures"
# Uscita generica dei test del loop: un artefatto che il modello scrive con write_file. Il rapporto
# di qualità no: lo scrivono solo gli script (vedi test_agent_writes_the_report_with_a_script).
REPORT = {
    "question": "Chi non ripaga il prestito?",
    "task_type": "classification",
    "target": "default",
    "positive_class": "1",
    "success_metric": "roc_auc",
    "threshold": 0.75,
}
WRITE_REPORT = tool_call("write_file", "w", path="artifacts/brief.json", content=json.dumps(REPORT))


def make_spec(**kw):
    base = {
        "name": "data_engineer",
        "model": "m",
        "tools": ["read_file", "write_file", "list_files"],
        "inputs": ["dataset"],
        "outputs": ["brief.json"],
        "max_steps": 10,
        "max_tokens": 100_000,
        "system_prompt": "SYSTEM",
    }
    return AgentSpec(**{**base, **kw})


@pytest.fixture
def run(tmp_path):
    return Run.create(FIXTURES / "sample.csv", base=tmp_path / "runs", run_id="r")


def go(run, client, **spec_kw):
    return run_agent(make_spec(**spec_kw), "TASK", run, client, default_registry())


def kinds(run):
    return [e["kind"] for e in read_events(run.root / "events.jsonl")]


def test_happy_path_from_recorded_responses(run):
    client = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")
    prices = {"m": ModelPrice(input_per_mtok=3.0, output_per_mtok=15.0)}
    spec = make_spec(
        tools=["read_file", "write_file", "list_files", "run_python"],
        outputs=["quality_report.json"],
    )
    result = run_agent(spec, "Analizza i dati.", run, client, default_registry(), prices)

    # Lo script scrive il rapporto valido al passo 3: l'agente si ferma senza il passo di chiusura.
    assert result.status == "completed" and result.errors == []
    assert result.steps == 3 and result.usage.input_tokens == 200 + 320 + 900
    assert result.usage.output_tokens == 40 + 40 + 150
    assert result.cost_usd == pytest.approx((1420 * 3.0 + 230 * 15.0) / 1_000_000)
    report = json.loads((run.artifacts_dir / "quality_report.json").read_text())
    assert report["rows_in"] == 8 and report["missing_by_column"] == {"income": 2}

    expected = ["run_start", "agent_start"] + ["model_call", "tool_call"] * 2
    expected += ["model_call", "script_start", "script_run", "tool_call", "outputs_complete",
                 "agent_end"]  # fmt: skip
    assert kinds(run) == expected
    stats = summarize(run.root / "events.jsonl")["data_engineer"]
    assert (
        stats.steps == 3
        and stats.input_tokens == 1420
        and stats.cost_usd == pytest.approx(result.cost_usd)
    )
    end = read_events(run.root / "events.jsonl")[-1]
    assert end["status"] == "completed" and end["errors"] == []


def test_model_sees_clean_context_tools_and_paths(run):
    listing = tool_call("list_files", "w", path="input")
    client = ReplayClient([reply(calls=(listing,)), reply(calls=(WRITE_REPORT,))])
    go(run, client)
    first, second = client.calls
    assert len(first.messages) == 1 and first.system == "SYSTEM" and first.model == "m"
    text = first.messages[0].text
    assert text.startswith("TASK") and "input/sample.csv" in text and "artifacts/brief.json" in text
    assert {t.name for t in first.tools} == {"read_file", "write_file", "list_files"}
    assert first.max_tokens == min(OUTPUT_TOKEN_CAP, 8192 - 64)  # finestra meno un margine
    assert [m.role for m in second.messages] == ["user", "assistant", "user"]
    assert second.messages[2].tool_results[0].call_id == "w"


def test_tool_call_events_are_logged_with_preview(run):
    big = tool_call("write_file", "w", path="artifacts/x.txt", content="z" * 1000)
    go(run, ReplayClient([reply(calls=(big,)), reply("fine"), reply("fine ancora")]))
    ev = next(e for e in read_events(run.root / "events.jsonl") if e["kind"] == "tool_call")
    assert ev["tool"] == "write_file" and ev["ok"] is True and ev["call_id"] == "w"
    assert len(ev["args"]["content"]) < 400 and "(+700 caratteri)" in ev["args"]["content"]


def test_max_steps(run):
    client = ReplayClient([reply(calls=(tool_call("list_files", path="input"),))] * 3)
    result = go(run, client, max_steps=3)
    assert result.status == "max_steps" and result.steps == 3 and len(client.calls) == 3
    assert kinds(run)[-1] == "agent_end"


def test_budget_exceeded_checked_before_each_call(run):
    step = reply(calls=(tool_call("list_files", path="input"),), in_tokens=500, out_tokens=100)
    client = ReplayClient([step] * 5)
    result = go(run, client, max_tokens=1000)
    assert result.status == "budget_exceeded" and result.steps == 2 and len(client.calls) == 2
    assert client.calls[1].max_tokens == 400  # budget residuo, sotto il tetto per chiamata
    assert result.usage.total == 1200


def test_tool_error_is_returned_to_model_which_recovers(run):
    before = (run.input_dir / "sample.csv").read_text()
    bad = tool_call("write_file", "bad", path="input/sample.csv", content="boom")
    client = ReplayClient([reply(calls=(bad,)), reply(calls=(WRITE_REPORT,)), reply("ok")])
    result = go(run, client)
    assert result.status == "completed"
    seen = client.calls[1].messages[-1].tool_results[0]
    assert seen.is_error and "PathError" in seen.content
    assert (run.input_dir / "sample.csv").read_text() == before
    tool_events = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "tool_call"]
    assert [e["ok"] for e in tool_events] == [False, True]


def test_tool_outside_spec_is_not_executed(run):
    spec_kw = {"tools": ["list_files", "write_file"]}
    sneaky = tool_call("read_file", "s", path="input/sample.csv")
    client = ReplayClient([reply(calls=(sneaky,)), reply(calls=(WRITE_REPORT,)), reply("ok")])
    result = go(run, client, **spec_kw)
    assert result.status == "completed"
    assert {t.name for t in client.calls[0].tools} == {"list_files", "write_file"}
    seen = client.calls[1].messages[-1].tool_results[0]
    assert seen.is_error and "tool sconosciuto: read_file" in seen.content


def test_invalid_output_stops_the_step(run):
    bad = tool_call(
        "write_file",
        "w",
        path="artifacts/brief.json",
        content=json.dumps({**REPORT, "task_type": "x"}),
    )
    result = go(run, ReplayClient([reply(calls=(bad,)), reply("fatto"), reply("ancora no")]))
    assert result.status == "invalid_output" and "task_type" in result.errors[0]
    assert read_events(run.root / "events.jsonl")[-1]["status"] == "invalid_output"


def test_missing_output_is_invalid(run):
    result = go(
        run, ReplayClient([reply("ho finito senza scrivere nulla"), reply("di nuovo niente")])
    )
    assert result.status == "invalid_output" and "file mancante" in result.errors[0]


class FailingClient:
    def complete(self, *a, **kw):
        raise ModelError("retry esauriti")


def test_model_error_becomes_error_status(run):
    result = go(run, FailingClient())
    assert result.status == "error" and result.steps == 0 and "retry esauriti" in result.errors[0]
    assert kinds(run)[-2:] == ["error", "agent_end"]


@pytest.mark.parametrize("stop", ["max_tokens", "other"])
def test_unexpected_stop_reason_is_error(run, stop):
    result = go(run, ReplayClient([reply("tagliato", stop=stop)]))
    assert result.status == "error" and stop in result.errors[0]


def test_missing_input_artifact_fails_without_calling_model(run):
    client = ReplayClient([])
    result = go(run, client, inputs=["dataset", "quality_report.json"])
    assert result.status == "error" and "artifacts/quality_report.json" in result.errors[0]
    assert client.calls == []
    assert kinds(run) == ["run_start", "agent_start", "error", "agent_end"]


def test_spec_with_tool_missing_from_registry_raises(run):
    with pytest.raises(UnknownToolError):
        go(run, ReplayClient([]), tools=["read_file", "web_search"])


def test_cost_is_none_without_prices(run):
    result = go(run, ReplayClient([reply(calls=(WRITE_REPORT,)), reply("ok")]))
    assert result.cost_usd is None
    assert summarize(run.root / "events.jsonl")["data_engineer"].cost_usd is None


PROFILE_SCRIPT = """\
import json
import pandas as pd

df = pd.read_csv("input/sample.csv")
missing = {c: int(n) for c, n in df.isna().sum().items() if n}
report = {"rows_in": len(df), "rows_out": len(df), "missing_by_column": missing,
          "duplicates_found": 0, "duplicates_removed": 0, "transformations": [],
          "leakage_checks": []}
json.dump(report, open("artifacts/quality_report.json", "w"))
print(json.dumps({"rows": len(df), "missing": missing}))
"""


def test_agent_writes_the_report_with_a_script_and_cannot_write_it_by_hand(run):
    by_hand = {
        "rows_in": 999, "rows_out": 999, "missing_by_column": {}, "duplicates_found": 0,
        "duplicates_removed": 0, "transformations": [], "leakage_checks": [],
    }  # fmt: skip
    script = tool_call("write_file", "a", path="scripts/profilo.py", content=PROFILE_SCRIPT)
    hand = tool_call(
        "write_file", "d", path="artifacts/quality_report.json", content=json.dumps(by_hand)
    )
    client = ReplayClient(
        [
            reply(calls=(script,)),
            reply(calls=(tool_call("query_duckdb", "c", sql="SELECT count(*) FROM sample"),)),
            reply(calls=(hand,)),
            reply(calls=(tool_call("run_python", "b", path="scripts/profilo.py"),)),
            reply("non dovrebbe essere chiamato"),
        ]
    )
    spec = make_spec(
        tools=["read_file", "write_file", "list_files", "run_python", "query_duckdb"],
        outputs=["quality_report.json"],
    )
    result = run_agent(spec, "TASK", run, client, default_registry())

    assert result.status == "completed" and result.steps == 4  # fermo appena lo script scrive
    assert client.calls[2].messages[-1].tool_results[0].content.endswith("8")
    refused = client.calls[3].messages[-1].tool_results[0]
    assert refused.is_error and "lo scrive solo uno script" in refused.content
    report = json.loads((run.artifacts_dir / "quality_report.json").read_text())
    assert report["rows_in"] == 8  # il numero dello script, non quello scritto a mano
    assert report["missing_by_column"] == {"income": 2}
    events = read_events(run.root / "events.jsonl")
    assert [e["kind"] for e in events].count("script_run") == 1


def test_invalid_output_gets_one_retry_with_the_schema_error(run):
    bad = tool_call("write_file", "w1", path="artifacts/brief.json", content="{}")
    fixed = tool_call("write_file", "w2", path="artifacts/brief.json", content=json.dumps(REPORT))
    client = ReplayClient(
        [reply(calls=(bad,)), reply("fatto"), reply(calls=(fixed,)), reply("mai chiamato")]
    )
    result = go(run, client)
    assert result.status == "completed" and result.steps == 3 and result.errors == []
    feedback = client.calls[2].messages[-1]
    assert (
        feedback.role == "user"
        and "Output non valido" in feedback.text
        and "question" in feedback.text
    )
    retries = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "output_retry"]
    assert len(retries) == 1 and retries[0]["step"] == 2


def test_only_one_retry_is_allowed(run):
    client = ReplayClient([reply("niente"), reply("niente"), reply("non dovrebbe essere chiamato")])
    result = go(run, client)
    assert result.status == "invalid_output" and len(client.calls) == 2


def test_model_error_flag_distinguishes_client_failures(run):
    assert go(run, FailingClient()).model_error is True
    assert go(run, ReplayClient([reply("x"), reply("y")])).model_error is False


# --- budget di contesto ---------------------------------------------------------------------


def long_turns(n_results=4, size=1200):

    msgs = [Message(role="user", text="task")]
    for i in range(n_results):
        call = tool_call("write_file", f"c{i}", path=f"scripts/s{i}.py", content="x" * size)
        msgs.append(Message(role="assistant", tool_calls=[call]))
        msgs.append(
            Message(role="user", tool_results=[ToolResult(call_id=f"c{i}", content="y" * size)])
        )
    return msgs


def test_compact_messages_shortens_old_turns_and_protects_the_recent_ones():
    from harness.loop import COMPACT_MARK, compact_messages

    msgs = long_turns(4)
    saved = compact_messages(msgs, keep_recent=2)
    results = [m.tool_results[0].content for m in msgs if m.tool_results]
    assert all(r.startswith(COMPACT_MARK) for r in results[:2]) and results[2:] == ["y" * 1200] * 2
    args = [m.tool_calls[0].args["content"] for m in msgs if m.tool_calls]
    assert args[0].startswith(COMPACT_MARK) and args[-1] == "x" * 1200  # l'ultimo turno è intatto
    assert saved > 2000
    assert compact_messages(msgs, keep_recent=2) == 0  # idempotente


def test_compact_messages_leaves_short_content_alone():
    from harness.loop import compact_messages

    msgs = long_turns(4, size=50)
    assert compact_messages(msgs) == 0


def test_loop_compacts_when_the_window_is_nearly_full_and_shrinks_the_output_room(run):
    big = tool_call("write_file", "a", path="artifacts/big.txt", content="z" * 1500)
    read = tool_call("read_file", "b", path="artifacts/big.txt")
    ls = tool_call("list_files", "c", path="input")
    replies = [
        reply(calls=(big,), in_tokens=800),
        reply(calls=(read,), in_tokens=800),
        reply(calls=(ls,), in_tokens=800),
        reply(calls=(ls,), in_tokens=800),
        reply(calls=(WRITE_REPORT,), in_tokens=800),
        reply("fatto", in_tokens=800),
    ]
    client = ReplayClient(replies)
    result = go(run, client, max_context=1000)
    assert result.status == "completed"

    events = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "context_compacted"]
    assert events and events[0]["saved_chars"] > 1000 and events[0]["input_tokens"] == 800
    last = client.calls[-1]
    old_read = next(m for m in last.messages if m.tool_results and m.tool_results[0].call_id == "b")
    assert old_read.tool_results[0].content.startswith("[abbreviato]")
    old_write = next(m for m in last.messages if m.tool_calls and m.tool_calls[0].id == "a")
    assert old_write.tool_calls[0].args["content"].startswith("[abbreviato]")
    # finestra 1000, input 800: restano 136 token, ma non meno di 256
    assert client.calls[1].max_tokens == 256 and client.calls[0].max_tokens == 1000 - 64


def test_loop_never_compacts_when_there_is_room(run):
    ls = tool_call("list_files", "c", path="input")
    client = ReplayClient(
        [reply(calls=(ls,), in_tokens=100)] * 4 + [reply(calls=(WRITE_REPORT,)), reply("ok")]
    )
    go(run, client)
    assert not [
        e for e in read_events(run.root / "events.jsonl") if e["kind"] == "context_compacted"
    ]


def test_an_agent_over_its_time_limit_stops_before_the_next_model_call(run, monkeypatch):
    clock = iter(range(0, 10_000, 100))  # ogni lettura dell'orologio: 100 secondi dopo
    monkeypatch.setattr("harness.loop.time.monotonic", lambda: next(clock))
    ls = tool_call("list_files", "l", path="input")
    client = ReplayClient([reply(calls=(ls,))] * 10)
    result = go(run, client, max_seconds=250)
    assert result.status == "time_exceeded" and "250 s" in result.errors[0]
    assert 0 < len(client.calls) < 10  # fermato prima di esaurire passi o risposte
    end = read_events(run.root / "events.jsonl")[-1]
    assert end["kind"] == "agent_end" and end["status"] == "time_exceeded"


def test_every_agent_declares_a_time_limit():
    from harness.schemas import load_spec

    for path in sorted((Path(__file__).parent.parent / "agents").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert "\nmax_seconds:" in text.split("---")[1], path.name
        spec = load_spec(path, default_registry().names())
        assert 0 < spec.max_seconds <= 900


def test_compacted_scripts_carry_no_code_to_copy_and_cannot_be_written_back(run):
    from harness.loop import COMPACT_MARK, compact_messages
    from harness.tools import default_registry

    msgs = long_turns(4)
    compact_messages(msgs, keep_recent=2)
    old = msgs[1].tool_calls[0].args["content"]
    assert old.startswith(COMPACT_MARK) and "x" not in old and "non va riscritto" in old
    out = default_registry().execute("write_file", {"path": "scripts/s0.py", "content": old}, run)
    assert out.is_error and "nota di contesto" in out.content


def test_the_agent_stops_as_soon_as_its_outputs_are_written_and_valid(run):
    client = ReplayClient([reply(calls=(WRITE_REPORT,)), reply("non dovrebbe essere chiamato")])
    result = go(run, client)
    assert result.status == "completed" and result.steps == 1 and len(client.calls) == 1
    done = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "outputs_complete"]
    assert done == [{**done[0], "agent": "data_engineer", "step": 1, "outputs": ["brief.json"]}]


def test_an_output_left_by_a_previous_round_must_be_rewritten_before_stopping(run):
    """Al ritorno dell'orchestratore l'uscita vecchia è valida ma non basta: va riscritta."""
    old = run.artifacts_dir / "brief.json"
    old.write_text(json.dumps({**REPORT, "threshold": 0.7}))  # scritto in un giro precedente
    listing = tool_call("list_files", "l", path="artifacts")
    client = ReplayClient([reply(calls=(listing,)), reply(calls=(WRITE_REPORT,)), reply("mai")])
    result = go(run, client)
    assert result.status == "completed" and result.steps == 2


def test_no_stop_when_a_tool_of_the_same_step_failed(run):
    broken = tool_call("read_file", "r", path="input/non_esiste.csv")
    client = ReplayClient([reply(calls=(WRITE_REPORT, broken)), reply("ho finito")])
    result = go(run, client)
    assert result.status == "completed" and result.steps == 2  # chiude l'agente, non il loop


def test_a_large_tool_result_is_compacted_before_it_overflows_the_window(run):
    """R5.6, run IEEE: la richiesta era al 72% e un risultato di 4.344 caratteri la portò oltre."""
    (run.artifacts_dir / "big.json").write_text("\n".join(f'"V{i}": 68565,' for i in range(400)))
    reads = [tool_call("read_file", f"r{i}", path="artifacts/big.json", offset=100 * i)
             for i in range(3)]  # fmt: skip
    replies = [
        reply(calls=(reads[0],), in_tokens=2500),
        reply(calls=(reads[1],), in_tokens=4000),
        reply(calls=(reads[2],), in_tokens=5800),  # sotto il 75% di 8.192: prima non si compattava
        reply(calls=(WRITE_REPORT,), in_tokens=6000),
        reply("fatto", in_tokens=6000),
    ]
    client = ReplayClient(replies)
    go(run, client, max_context=8192)
    events = [e for e in read_events(run.root / "events.jsonl") if e["kind"] == "context_compacted"]
    assert events and events[0]["step"] == 4 and events[0]["input_tokens"] == 5800
    assert events[0]["estimated_tokens"] < 0.9 * 8192
    first = next(m for m in client.calls[3].messages if m.tool_results and
                 m.tool_results[0].call_id == "r0")  # fmt: skip
    assert first.tool_results[0].content.startswith("[abbreviato]")
