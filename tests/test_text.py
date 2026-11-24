"""Testo per lo schermo (harness/text.py) e lettura veloce del log: app, pagina e ufficio."""

import json
import time
from datetime import UTC, datetime

from harness.run_state import RunReader
from harness.text import file_preview, printable

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def test_control_characters_never_reach_the_screen():
    """Testo da agenti e dati: niente titolo della finestra né testo nascosto."""
    evil = "\x1b]0;titolo\x07\x1b[8mnascosto\ta capo\n"
    clean = printable(evil)
    assert "\x1b" not in clean and "\x07" not in clean and "nascosto\ta capo\n" in clean


def test_data_files_are_never_opened_for_the_preview(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "clean.parquet").write_bytes(b"PAR1 dati veri")
    assert file_preview(tmp_path, "artifacts/clean.parquet").startswith("dati: si mostrano solo")
    big = tmp_path / "artifacts" / "big.json"
    big.write_text("x" * 10_000)
    assert len(file_preview(tmp_path, "artifacts/big.json")) < 2100  # tetto di 2 KB


def test_reading_a_long_log_costs_only_the_new_lines(tmp_path):
    """A ogni giro si leggono solo le righe nuove (criterio 9 di docs/PIANO_APP.md)."""
    line = {"kind": "tool_call", "tool": "query_duckdb", "args": {"sql": "SELECT 1"}, "ok": True,
            "duration_s": 0.1, "result_preview": "x" * 400, "ts": NOW.isoformat()}  # fmt: skip
    (tmp_path / "events.jsonl").write_text((json.dumps(line) + "\n") * 20_000)
    reader = RunReader(tmp_path)
    reader.update()
    started = time.perf_counter()
    for _ in range(20):
        reader.update()
    assert (time.perf_counter() - started) / 20 < 0.01  # un giro a vuoto: millisecondi
    assert reader.state.events == 20_000
