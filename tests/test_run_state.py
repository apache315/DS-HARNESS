"""Stato del run da events.jsonl (CLI dal vivo, C.1): criteri 1-3 di docs/PIANO_CLI.md."""

import hashlib
import json
import shutil

import pytest

from harness.orchestrator import PIPELINE, run_pipeline
from harness.run import Run
from harness.run_state import RunReader
from harness.tools import default_registry
from tests.test_pipeline_e2e import PolicyClient, make_dataset, specs


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Un run vero della pipeline (modello registrato, sandbox, verifiche): dati sintetici."""
    data = make_dataset(tmp_path_factory)
    run = Run.create(data, base=tmp_path_factory.mktemp("runs"), run_id="rec")
    result = run_pipeline(run, "Prevedi i cattivi pagatori", PolicyClient(), specs(),
                          default_registry(), stages=PIPELINE)  # fmt: skip
    assert result.status == "approved"
    return run.root


def test_the_final_state_matches_state_json_and_metrics_json(recorded):
    view = RunReader(recorded).update()
    state = json.loads((recorded / "state.json").read_text())
    metrics = json.loads((recorded / "artifacts" / "metrics.json").read_text())
    assert view.status == state["status"] == "approved" and view.finished
    assert list(view.stages) == state["stage_names"]
    for name, record in state["stages"].items():
        st = view.stages[name]
        assert (st.status, st.steps, st.attempts) == (record["status"], record["steps"],
                                                      record["attempts"])  # fmt: skip
        assert st.tokens == record["input_tokens"] + record["output_tokens"]
        assert st.checks_total == len(record["checks"])
    assert view.result["value"] == metrics["test"]["value"]
    assert view.result["model"] == metrics["best_model"]
    assert ("artifacts/metrics.json", (recorded / "artifacts/metrics.json").stat().st_size) in (
        view.files)  # fmt: skip


def lines_of(root):
    return (root / "events.jsonl").read_bytes().splitlines(keepends=True)


def test_a_script_is_seen_while_it_runs(recorded, tmp_path):
    """Riletto evento per evento: tra script_start e script_run lo script è in corso."""
    copy = tmp_path / "run"
    copy.mkdir()
    log = copy / "events.jsonl"
    reader, seen = RunReader(copy), []
    for line in lines_of(recorded):
        with log.open("ab") as f:
            f.write(line)
        state = reader.update()
        if json.loads(line)["kind"] == "script_start":
            seen.append((state.script.script, state.script.finished, state.stage))
    assert ("scripts/modello.py", False, "model") in seen
    assert state.script is None or state.script.finished


def test_a_new_stage_starts_without_the_tools_of_the_previous_one(recorded, tmp_path):
    copy = tmp_path / "run"
    copy.mkdir()
    data = b"".join(lines_of(recorded))
    cut = data.index(b'"kind": "stage_start"', data.index(b'"kind": "stage_end"'))
    (copy / "events.jsonl").write_bytes(data[: data.index(b"\n", cut) + 1])
    state = RunReader(copy).update()
    assert state.stage == "prepare" and state.tools == []


def test_a_half_written_line_waits_for_the_next_round(recorded, tmp_path):
    copy = tmp_path / "run"
    copy.mkdir()
    data = b"".join(lines_of(recorded))
    cut = data.index(b'"kind": "model_call"') + 5  # a metà della prima chiamata al modello
    (copy / "events.jsonl").write_bytes(data[:cut])
    reader = RunReader(copy)
    first = reader.update()
    assert sum(s.steps for s in first.stages.values()) == 0
    with (copy / "events.jsonl").open("ab") as f:
        f.write(data[cut:])
    final = reader.update()
    assert final.events == len(lines_of(recorded))  # ogni evento letto una volta sola
    assert final.status == "approved"
    assert reader.update().events == final.events  # nessuna riga nuova, niente di riletto


def test_a_multibyte_character_split_between_two_reads_is_not_lost(tmp_path):
    event = {"kind": "pipeline_start", "goal": "Prevedi l'età", "ts": "2026-11-24T10:00:00+00:00"}
    line = json.dumps(event, ensure_ascii=False).encode() + b"\n"
    cut = line.index("à".encode()) + 1
    (tmp_path / "events.jsonl").write_bytes(line[:cut])
    reader = RunReader(tmp_path)
    reader.update()
    with (tmp_path / "events.jsonl").open("ab") as f:
        f.write(line[cut:])
    assert reader.update().goal == "Prevedi l'età"


def digest(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }  # fmt: skip


def test_the_reader_never_writes_in_the_run(recorded, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(recorded, copy)
    before = digest(copy)
    reader = RunReader(copy)
    for _ in range(3):
        reader.update()
    assert digest(copy) == before
    assert sorted(p.name for p in copy.iterdir()) == sorted(p.name for p in recorded.iterdir())


def test_an_empty_or_missing_run_gives_an_empty_state(tmp_path):
    state = RunReader(tmp_path / "nessuno").update()
    assert state.events == 0 and state.status == "running" and not state.stages
