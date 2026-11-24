"""L'ufficio (C.4, O.1): la scena che la pagina anima, criteri 1, 3 e 4 di docs/PIANO_UFFICIO.md."""

import json
from datetime import UTC, datetime
from pathlib import Path

from harness.office import AGENTS, WORKING, scene
from harness.run_state import RunReader, RunState, ScriptView, StageView, ToolView
from harness.text import file_preview
from tests.test_run_state import digest, lines_of, recorded  # noqa: F401  run registrato
from tests.test_ui import TOKEN, Launcher, page, request  # noqa: F401  la pagina locale

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
AGENT_OF = {stage: agent for agent, stage in AGENTS}


def by_id(view: dict) -> dict:
    return {a["id"]: a for a in view["agents"]}


def test_every_agent_of_the_pipeline_has_a_place():
    view = scene(RunState(root=Path("nessuno")), NOW)
    assert [a["id"] for a in view["agents"]] == [a for a, _ in AGENTS]
    assert all(a["place"] == "coffee" and a["action"] == "idle" for a in view["agents"])


def test_replayed_event_by_event_the_scene_follows_the_log(recorded, tmp_path):  # noqa: F811
    """Criterio 1: per ogni evento la scena dice la cosa giusta, e nessuno lavora fuori fase."""
    copy = tmp_path / "run"
    copy.mkdir()
    log = copy / "events.jsonl"
    reader, seen = RunReader(copy), set()
    for line in lines_of(recorded):
        with log.open("ab") as f:
            f.write(line)
        state = reader.update()
        event = json.loads(line)
        view = scene(state, state.last_event or NOW)
        agents = by_id(view)
        working = [a for a in view["agents"] if a["action"] in WORKING]
        if state.finished:
            assert not working
            continue
        assert len(working) <= 1
        if working:
            assert working[0]["id"] == state.agent  # solo l'agente della fase in corso
        for st in state.stages.values():
            if st.status == "waiting":
                assert agents[AGENT_OF[st.name]]["place"] == "coffee"
        kind = event["kind"]
        if kind == "stage_start":
            me = agents[event["agent"]]
            assert (me["place"], me["action"]) == ("desk", "think")
            assert view["board"]["stage"] == event["stage"]
            seen.add("stage_start")
        elif kind == "script_start":
            me = agents[state.agent]
            assert (me["place"], me["action"]) == ("sandbox", "script")
            assert view["sandbox"]["script"] == event["script"]
            assert view["sandbox"]["light"] == "running"
            seen.add("script_start")
        elif kind == "script_run":
            assert view["sandbox"]["light"] == ("ok" if event["exit_code"] == 0 else "failed")
            assert agents[state.agent]["place"] == "desk"
            seen.add("script_run")
        elif kind == "tool_call":
            assert view["last_tool"]["tool"] == event["tool"]
            assert view["last_tool"]["agent"] == state.agent
            assert view["last_tool"]["seq"] == state.events
            seen.add(event["tool"])
    assert {"stage_start", "script_start", "script_run", "write_file"} <= seen


def test_a_finished_run_shows_the_outcome_and_the_party(recorded):  # noqa: F811
    state = RunReader(recorded).update()
    view = scene(state, NOW)
    agents = by_id(view)
    assert view["status"] == "approved" and view["outcome"] == "approvato"
    assert all(a["action"] == "cheer" for a in agents.values())  # il run dei test ha l'Evaluator
    metrics = json.loads((recorded / "artifacts" / "metrics.json").read_text())
    assert view["board"]["result"]["value"] == metrics["test"]["value"]
    assert view["report"] is True
    assert {f["path"] for f in view["files"]} >= {"artifacts/metrics.json", "scripts/modello.py"}
    assert view["manager"]["checks"].endswith(f"su {view['manager']['total']}")


def test_without_the_evaluator_its_desk_is_off(tmp_path):
    state = RunState(root=tmp_path, stages={n: StageView(name=n) for n in
                                            ("plan", "prepare", "model", "report")})  # fmt: skip
    agents = by_id(scene(state, NOW))
    assert agents["evaluator"]["place"] == "off" and agents["reporter"]["place"] == "coffee"


def test_while_the_model_thinks_the_bubble_counts_the_seconds(tmp_path):
    later = datetime(2026, 11, 24, 12, 0, 12, tzinfo=UTC)
    state = RunState(root=tmp_path, agent="planner", stage="plan", step=0, max_steps=10,
                     started=NOW, last_event=NOW,
                     stages={"plan": StageView(name="plan", status="running", agent="planner",
                                               started=NOW)})  # fmt: skip
    me = by_id(scene(state, later))["planner"]
    assert (me["place"], me["action"], me["bubble"]) == ("desk", "think", "… 12 s")
    assert me["step"] == 1 and me["max_steps"] == 10


def test_a_running_script_shows_seconds_and_cap(tmp_path):
    later = datetime(2026, 11, 24, 12, 0, 3, tzinfo=UTC)
    state = RunState(
        root=tmp_path,
        agent="modeler",
        stage="model",
        started=NOW,
        last_event=NOW,
        stages={"model": StageView(name="model", status="running", agent="modeler")},
        script=ScriptView(script="scripts/modello.py", started=NOW, timeout_s=62),
    )
    view = scene(state, later)
    assert view["sandbox"] == {"script": "scripts/modello.py", "seconds": 3, "max": 62,
                               "light": "running"}  # fmt: skip
    assert by_id(view)["modeler"]["bubble"] == "scripts/modello.py 3/62 s"


def test_a_stage_sent_back_is_said_by_the_manager(tmp_path):
    state = RunState(root=tmp_path, agent="data_engineer", stage="prepare", started=NOW,
                     last_event=NOW,
                     stages={"plan": StageView(name="plan", status="done", checks_ok=3,
                                               checks_total=3),
                             "prepare": StageView(name="prepare", status="running",
                                                  agent="data_engineer", attempts=2)})  # fmt: skip
    manager = scene(state, NOW)["manager"]
    assert manager["sent_back_to"] == "data_engineer"
    assert (manager["stamp"], manager["checks"]) == ("ok", "3 su 3")


def test_text_from_agents_and_data_is_cleaned(tmp_path):
    """Criterio 3, lato server: nessun carattere di controllo nella scena."""
    evil = "\x1b]0;titolo\x07\x1b[8mnascosto"
    state = RunState(root=tmp_path, data=evil, agent="planner", stage="plan", started=NOW,
                     last_event=NOW,
                     stages={"plan": StageView(name="plan", status="running", agent="planner")},
                     tools=[ToolView(tool="write_file", target=evil, ok=True, duration_s=0.1,
                                     preview=evil, seq=4)],
                     files=[(f"artifacts/{evil}.json", 10)])  # fmt: skip
    text = json.dumps(scene(state, NOW), ensure_ascii=False)
    assert "\x1b" not in text and "\x07" not in text and "nascosto" in text


def served_run(recorded, tmp_path):  # noqa: F811
    """Una copia del run registrato sotto `runs/`, come la vede la pagina."""
    import shutil

    runs = tmp_path / "runs"
    shutil.copytree(recorded, runs / "rec")
    return runs


def test_the_page_serves_the_scene_as_json(recorded, tmp_path, page):  # noqa: F811
    runs = served_run(recorded, tmp_path)
    _, server = page(Launcher(), runs)
    before = digest(runs / "rec")
    status, headers, body = request(server, "GET", f"/run/rec/scene.json?t={TOKEN}")
    assert status == 200 and headers["Content-Type"].startswith("application/json")
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    view = json.loads(body)
    assert view["status"] == "approved" and view["report"] is True
    assert request(server, "GET", "/run/rec/scene.json?t=sbagliato")[0] == 403
    assert digest(runs / "rec") == before  # criterio 4: la pagina non scrive nel run


def test_file_previews_only_for_the_files_of_the_run(recorded, tmp_path, page):  # noqa: F811
    runs = served_run(recorded, tmp_path)
    (tmp_path / "segreto.json").write_text('{"chiave": "x"}')
    _, server = page(Launcher(), runs)

    def preview(rel):
        status, _, body = request(server, "GET", f"/run/rec/file.json?t={TOKEN}&path={rel}")
        return status, (json.loads(body) if status == 200 else body)

    status, got = preview("artifacts/brief.json")
    assert status == 200 and got["path"] == "artifacts/brief.json"
    assert got["preview"] == file_preview(runs / "rec", "artifacts/brief.json")
    assert preview("artifacts/clean.parquet")[1]["preview"].startswith("dati: si mostrano solo")
    for bad in ("../../segreto.json", "%2e%2e/%2e%2e/segreto.json", "input/x.csv", "state.json",
                "/etc/passwd"):  # fmt: skip
        assert preview(bad)[0] == 404


OFFICE_JS = Path(__file__).parent.parent / "harness" / "static" / "office.js"


def test_the_office_page_loads_only_its_own_script(recorded, tmp_path, page):  # noqa: F811
    """Criterio 2: nessuna risorsa esterna; script solo dal server, mai in linea."""
    runs = served_run(recorded, tmp_path)
    _, server = page(Launcher(), runs)
    status, headers, body = request(server, "GET", f"/run/rec/office?t={TOKEN}")
    assert status == 200
    csp = headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "connect-src 'self'" in csp
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert f"<script src='/office.js?t={TOKEN}'></script>" in body
    assert "<script>" not in body and " onclick=" not in body
    status, headers, js = request(server, "GET", f"/office.js?t={TOKEN}")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert request(server, "GET", "/office.js")[0] == 403  # anche lo script vuole il token
    for text in (body, js):
        assert "http://" not in text and "https://" not in text


def test_the_script_writes_text_only_as_text():
    """Criterio 3, nel browser: niente HTML costruito con il testo del run, niente eval."""
    js = OFFICE_JS.read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                   "new Function", "setTimeout(\"", "localStorage"):  # fmt: skip
        assert banned not in js, banned
    assert "textContent" in js


def test_the_script_is_valid_javascript():
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node non installato: il controllo della sintassi si fa nel browser")
    subprocess.run([node, "--check", str(OFFICE_JS)], check=True)


def test_the_progress_page_links_to_the_office(recorded, tmp_path, page):  # noqa: F811
    runs = served_run(recorded, tmp_path)
    _, server = page(Launcher(), runs)
    body = request(server, "GET", f"/run/rec?t={TOKEN}")[2]
    assert f"/run/rec/office?t={TOKEN}" in body
