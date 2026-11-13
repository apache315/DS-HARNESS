import json

import pytest

from harness.run import Run
from harness.tools import MAX_READ_CHARS, UnknownToolError, default_registry

CSV_LINES = ["col_a,col_b"] + [f"{i},{i * 2}" for i in range(1, 11)]


@pytest.fixture
def run(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("\n".join(CSV_LINES) + "\n")
    return Run.create(data, base=tmp_path / "runs", run_id="r")


@pytest.fixture
def reg():
    return default_registry()


def test_default_registry_names(reg):
    assert reg.names() == {
        "read_file",
        "write_file",
        "list_files",
        "run_python",
        "query_duckdb",
    }
    for spec in reg.specs():
        assert spec.input_schema["type"] == "object" and "properties" in spec.input_schema


def test_subset_and_unknown(reg):
    assert reg.subset(["read_file"]).names() == {"read_file"}
    with pytest.raises(UnknownToolError, match="rm_rf"):
        reg.subset(["read_file", "rm_rf"])


def test_list_files(reg, run):
    out = reg.execute("list_files", {}, run, call_id="c")
    assert not out.is_error and out.call_id == "c"
    assert "input/" in out.content and "artifacts/" in out.content
    out = reg.execute("list_files", {"path": "input"}, run)
    assert out.content.startswith("data.csv (")
    assert reg.execute("list_files", {"path": "artifacts"}, run).content == "(cartella vuota)"
    assert reg.execute("list_files", {"path": "input/data.csv"}, run).is_error


def test_read_file_whole_and_header(reg, run):
    out = reg.execute("read_file", {"path": "input/data.csv"}, run)
    header, body = out.content.split("\n", 1)
    assert header == "[input/data.csv: righe 0-10 di 11]"
    assert body.splitlines() == CSV_LINES


def test_read_file_pagination_tells_how_to_continue(reg, run):
    out = reg.execute("read_file", {"path": "input/data.csv", "limit": 4}, run)
    assert out.content.startswith(
        "[input/data.csv: righe 0-3 di 11; ne restano 7, richiama con offset=4]"
    )
    out = reg.execute("read_file", {"path": "input/data.csv", "offset": 8, "limit": 4}, run)
    assert out.content.splitlines()[1:] == CSV_LINES[8:]
    assert reg.execute("read_file", {"path": "input/data.csv", "offset": 11}, run).is_error


def test_read_file_char_cap_declares_truncation(reg, run):
    big = run.artifacts_dir / "big.txt"
    big.write_text("\n".join("x" * 1000 for _ in range(100)))
    out = reg.execute("read_file", {"path": "artifacts/big.txt", "limit": 2000}, run)
    header, body = out.content.split("\n", 1)
    assert len(body) <= MAX_READ_CHARS and "ne restano" in header
    one_line = run.artifacts_dir / "line.txt"
    one_line.write_text("y" * (MAX_READ_CHARS * 2))
    out = reg.execute("read_file", {"path": "artifacts/line.txt"}, run)
    assert "riga troncata" in out.content.split("\n", 1)[0]


def test_read_file_errors(reg, run):
    assert reg.execute("read_file", {"path": "input/manca.csv"}, run).is_error
    (run.artifacts_dir / "bin.dat").write_bytes(b"\xff\xfe\x00\x80")
    assert (
        "UnicodeDecodeError" in reg.execute("read_file", {"path": "artifacts/bin.dat"}, run).content
    )
    assert reg.execute("read_file", {"path": "../fuori"}, run).is_error
    assert reg.execute("read_file", {"path": "input/data.csv", "limit": 0}, run).is_error


def test_write_file_ok_creates_dirs_and_overwrites(reg, run):
    out = reg.execute("write_file", {"path": "artifacts/sub/q.json", "content": "{}"}, run)
    assert not out.is_error and (run.artifacts_dir / "sub" / "q.json").read_text() == "{}"
    reg.execute("write_file", {"path": "artifacts/sub/q.json", "content": "[1]"}, run)
    assert (run.artifacts_dir / "sub" / "q.json").read_text() == "[1]"


def test_writing_the_same_content_again_is_reported_as_no_change(reg, run):
    args = {"path": "scripts/v.py", "content": "print(1)"}
    first = reg.execute("write_file", args, run)
    again = reg.execute("write_file", args, run)
    assert not first.is_error and first.content.startswith("scritti")
    assert not again.is_error and again.content.startswith("nessuna modifica")
    other = reg.execute("write_file", {**args, "content": "print(2)"}, run)
    assert other.content.startswith("scritti")
    assert (run.scripts_dir / "v.py").read_text() == "print(2)"


@pytest.mark.parametrize("name", ["quality_report.json", "metrics.json", "clean.parquet"])
def test_numeric_artifacts_cannot_be_written_by_hand(reg, run, name):
    out = reg.execute("write_file", {"path": f"artifacts/{name}", "content": "{}"}, run)
    assert out.is_error and "lo scrive solo uno script" in out.content
    assert not (run.artifacts_dir / name).exists()


@pytest.mark.parametrize(
    "path", ["input/data.csv", "input/nuovo.csv", "events.jsonl", "../x", "/tmp/x"]
)
def test_write_file_blocked_paths(reg, run, path):
    before = (run.input_dir / "data.csv").read_text()
    out = reg.execute("write_file", {"path": path, "content": "boom"}, run)
    assert out.is_error and "PathError" in out.content
    assert (run.input_dir / "data.csv").read_text() == before
    assert not (run.input_dir / "nuovo.csv").exists()


def test_unknown_tool_and_bad_args_are_error_results(reg, run):
    out = reg.execute("rm_rf", {}, run, call_id="z")
    assert out.is_error and out.call_id == "z" and "read_file" in out.content
    out = reg.execute("write_file", {"path": "artifacts/x"}, run)
    assert out.is_error and "content" in out.content
    out = reg.execute("read_file", {"path": "input/data.csv", "offset": "abc"}, run)
    assert out.is_error and "offset" in out.content


def test_events_untouched_by_tools(reg, run):
    reg.execute("list_files", {}, run)
    assert [
        json.loads(line)["kind"] for line in (run.root / "events.jsonl").read_text().splitlines()
    ] == ["run_start"]
