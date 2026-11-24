"""Il run dentro l'app (docs/PIANO_APP.md, A.3): storico, riga viva, scheda del risultato."""

import json
from datetime import UTC, datetime

from harness.app.transcript import lines, live_line, result_card
from harness.run_state import RunReader, RunState, ScriptView, StageView, ToolView
from tests.test_run_state import lines_of, recorded  # noqa: F401  fixture del run registrato

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def replay(recorded, tmp_path):  # noqa: F811
    """Il run registrato riletto evento per evento: le righe dello storico, in ordine."""
    copy = tmp_path / "run"
    copy.mkdir()
    reader, out = RunReader(copy), []
    for line in lines_of(recorded):
        with (copy / "events.jsonl").open("ab") as f:
            f.write(line)
        state = reader.update()
        for event in reader.last_events:
            out += [text for text, _ in lines(event, state)]
    return out


def test_every_stage_tool_and_script_appears_once_in_order(recorded, tmp_path):  # noqa: F811
    """Criterio 5: lo storico dice il vero."""
    out = replay(recorded, tmp_path)
    events = [json.loads(x) for x in lines_of(recorded)]
    starts = [e["stage"] for e in events if e["kind"] == "stage_start"]
    shown = [x.split(" · ")[0].split()[-1] for x in out if x.startswith(("▶ ", "↺ "))]
    assert shown == [s.upper() for s in starts]
    tools = [e for e in events if e["kind"] == "tool_call"]
    assert sum(1 for x in out if x.lstrip().startswith("⏺ ") and "sandbox" not in x) == len(tools)
    scripts = [e["script"] for e in events if e["kind"] == "script_run"]
    assert [x for x in out if "⏺ sandbox · " in x] == [x for x in out if any(
        f"sandbox · {s}" in x for s in scripts)]  # fmt: skip
    assert len([x for x in out if "⏺ sandbox · " in x]) == len(scripts)
    ends = [x for x in out if x.startswith(("✓ ", "✗ "))]
    assert len(ends) == sum(1 for e in events if e["kind"] == "stage_end")


def test_the_result_card_matches_metrics_json(recorded):  # noqa: F811
    state = RunReader(recorded).update()
    card = "\n".join(text for text, _ in result_card(recorded, state))
    metrics = json.loads((recorded / "artifacts" / "metrics.json").read_text())
    value = f"{metrics['test']['value']:.3f}".replace(".", ",")
    low = f"{metrics['test']['ci_low']:.3f}".replace(".", ",")
    assert "Approvato" in card and value in card and low in card
    assert metrics["best_model"] in card and "baseline" in card


def test_live_line_says_who_thinks_or_what_runs(tmp_path):
    later = datetime(2026, 11, 24, 12, 0, 12, tzinfo=UTC)
    stage = StageView(name="prepare", status="running", agent="data_engineer", started=NOW,
                      input_tokens=16000, output_tokens=640)  # fmt: skip
    state = RunState(root=tmp_path, agent="data_engineer", stage="prepare", step=3, max_steps=25,
                     started=NOW, last_event=NOW, stages={"prepare": stage})  # fmt: skip
    assert live_line(state, later) == "✻ Data Engineer pensa… 12 s · step 3 di 25 · 16.640 token"
    state.script = ScriptView(script="scripts/prepara.py", started=NOW, timeout_s=62)
    assert live_line(state, later).startswith("▶ sandbox · scripts/prepara.py 12 s di max 62")


def test_text_from_the_run_is_cleaned(tmp_path):
    evil = "\x1b]0;titolo\x07x"
    state = RunState(root=tmp_path, agent="planner", stage="plan",
                     tools=[ToolView(tool="write_file", target=evil, ok=True, duration_s=0.1,
                                     preview="", seq=1)])  # fmt: skip
    event = {"kind": "tool_call", "tool": "write_file", "args": {"path": evil}, "ok": True,
             "duration_s": 0.1}  # fmt: skip
    text = " ".join(t for t, _ in lines(event, state))
    assert "\x1b" not in text and "\x07" not in text and "titolo" in text
