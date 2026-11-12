import hashlib
import json
import os
import stat

import pytest

from harness.events import read_events
from harness.run import PathError, Run

CSV = "a,b\n1,2\n3,4\n"


@pytest.fixture
def run(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text(CSV)
    return Run.create(data, base=tmp_path / "runs", run_id="r1")


def test_create_layout_and_readonly_copy(run, tmp_path):
    assert run.id == "r1"
    for d in ("input", "artifacts", "scripts"):
        assert (run.root / d).is_dir()
    copy = run.input_dir / "data.csv"
    assert copy.read_text() == CSV
    assert not copy.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_create_logs_run_start_with_input_hash(run):
    (ev,) = read_events(run.root / "events.jsonl")
    assert ev["kind"] == "run_start" and ev["run_id"] == "r1"
    assert ev["input_sha256"] == hashlib.sha256(CSV.encode()).hexdigest()


def test_create_refuses_existing_run_id(run, tmp_path):
    with pytest.raises(FileExistsError):
        Run.create(tmp_path / "data.csv", base=tmp_path / "runs", run_id="r1")


def test_default_run_id_is_unique(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text(CSV)
    a = Run.create(data, base=tmp_path / "runs")
    b = Run.create(data, base=tmp_path / "runs")
    assert a.id != b.id


@pytest.mark.parametrize(
    ("rel", "write"),
    [
        ("input/data.csv", False),
        ("artifacts", False),
        (".", False),
        ("events.jsonl", False),
        ("artifacts/x.json", True),
        ("scripts/sub/dir/s.py", True),
    ],
)
def test_resolve_allows(run, rel, write):
    assert run.resolve(rel, write=write).is_relative_to(run.root.resolve())


@pytest.mark.parametrize(
    ("rel", "write"),
    [
        ("../fuori.txt", False),
        ("artifacts/../../fuori.txt", True),
        ("/etc/passwd", False),
        ("input/data.csv", True),
        ("artifacts/../input/data.csv", True),
        ("events.jsonl", True),
        ("artifacts", True),
        ("nuova_cartella/x", True),
    ],
)
def test_resolve_blocks(run, rel, write):
    with pytest.raises(PathError):
        run.resolve(rel, write=write)


def test_resolve_blocks_symlink_escape(run, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, run.artifacts_dir / "link")
    with pytest.raises(PathError):
        run.resolve("artifacts/link/x.txt", write=True)
    with pytest.raises(PathError):
        run.resolve("artifacts/link", write=False)


def valid_report():
    return {
        "rows_in": 2,
        "rows_out": 2,
        "missing_by_column": {},
        "duplicates_found": 0,
        "duplicates_removed": 0,
        "transformations": [],
        "leakage_checks": [],
    }


def test_validate_ok_missing_and_invalid(run):
    assert run.validate(["quality_report.json"]) == [
        "quality_report.json: file mancante in artifacts/"
    ]

    path = run.artifacts_dir / "quality_report.json"
    path.write_text(json.dumps(valid_report()))
    assert run.validate(["quality_report.json"]) == []

    path.write_text(json.dumps({**valid_report(), "rows_in": "molte"}))
    (err,) = run.validate(["quality_report.json"])
    assert "non conforme" in err and "rows_in" in err

    path.write_text("{non json")
    (err,) = run.validate(["quality_report.json"])
    assert "non conforme" in err


def test_missing_inputs(run):
    assert run.missing_inputs(["dataset"]) == []
    assert run.missing_inputs(["dataset", "quality_report.json"]) == [
        "artifacts/quality_report.json"
    ]


def test_manifest_is_written_at_creation_and_merged_recursively(run):
    m = json.loads((run.root / "run.json").read_text())
    assert m["run_id"] == "r1" and m["input"]["file"] == "data.csv"
    assert m["input"]["sha256"] == hashlib.sha256(CSV.encode()).hexdigest()
    run.update_manifest(agents={"a": {"model": "m1"}}, server={"context_length": 8192})
    run.update_manifest(agents={"b": {"model": "m2"}})
    m = json.loads((run.root / "run.json").read_text())
    assert set(m["agents"]) == {"a", "b"} and m["server"]["context_length"] == 8192
    assert m["input"]["file"] == "data.csv"  # le chiavi esistenti non si perdono


def test_git_state_reports_commit_and_dirty_flag_or_none(tmp_path):
    from pathlib import Path

    from harness.run import git_state

    state = git_state(Path(__file__).resolve().parent.parent)
    assert state is None or (len(state["commit"]) == 40 and isinstance(state["dirty"], bool))
    assert git_state(tmp_path) is None
