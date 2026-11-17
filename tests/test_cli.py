import json
from pathlib import Path

import pytest

from cli import main
from harness.events import read_events
from harness.preflight import Check
from tests.replay import ReplayClient

FIXTURES = Path(__file__).parent / "fixtures"
ENV_KEYS = ("KDD_MODEL", "KDD_BASE_URL", "KDD_API_KEY", "KDD_EXTRA_BODY", "KDD_SEED")
OK = [Check("server", True, "ok")]


def run_cli(tmp_path, monkeypatch, env=None, client=None, command="run-agent"):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    if command == "doctor":
        return main(["doctor"], client=client)
    args = ["run-agent", "--data", str(FIXTURES / "sample.csv"), "--runs-dir", str(tmp_path)]
    return main(args, client=client)


def fake_local_client(monkeypatch, checks=None):
    built = {}
    replay = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")

    def factory(base_url, api_key=None, seed=None, extra_body=None, temperature=0.0,
                max_tokens_field="max_tokens"):  # fmt: skip
        built.update(base_url=base_url, api_key=api_key, seed=seed, extra_body=extra_body)
        if temperature != 0.0 or max_tokens_field != "max_tokens":
            built.update(temperature=temperature, max_tokens_field=max_tokens_field)
        return replay

    monkeypatch.setattr("cli.OpenAICompatClient", factory)
    monkeypatch.setattr("cli.run_preflight", lambda model, client=None: checks or OK)
    monkeypatch.setattr("cli.describe_server", lambda model: {"id": model, "context_length": 8192})
    return built, replay


def test_run_agent_end_to_end_with_recorded_model(tmp_path, capsys):
    client = ReplayClient.from_file(FIXTURES / "data_engineer_happy.json")
    code = main(
        ["run-agent", "--data", str(FIXTURES / "sample.csv"), "--runs-dir", str(tmp_path)],
        client=client,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "stato: completed" in out and "step: 3" in out and "n/d" in out
    (run_dir,) = tmp_path.iterdir()
    assert (run_dir / "artifacts" / "quality_report.json").is_file()
    assert read_events(run_dir / "events.jsonl")[-1]["kind"] == "agent_end"


def test_missing_data_file_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["run-agent", "--data", str(tmp_path / "nope.csv")], client=ReplayClient([]))
    assert e.value.code == 2


def test_default_is_local_gemma_with_thinking_off_and_fixed_seed(tmp_path, monkeypatch):
    built, replay = fake_local_client(monkeypatch)
    assert run_cli(tmp_path, monkeypatch) == 0
    assert built == {
        "base_url": "http://127.0.0.1:8888/v1",
        "api_key": None,
        "seed": 42,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "gemma" in replay.calls[0].model


def test_server_model_and_seed_can_be_swapped_by_environment(tmp_path, monkeypatch):
    built, replay = fake_local_client(monkeypatch)
    env = {
        "KDD_MODEL": "altro-modello",
        "KDD_BASE_URL": "http://h:1/v1",
        "KDD_API_KEY": "k",
        "KDD_EXTRA_BODY": "{}",
        "KDD_SEED": "7",
    }
    assert run_cli(tmp_path, monkeypatch, env) == 0
    assert built == {"base_url": "http://h:1/v1", "api_key": "k", "seed": 7, "extra_body": {}}
    assert replay.calls[0].model == "altro-modello"


def test_invalid_extra_body_is_a_usage_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as e:
        run_cli(tmp_path, monkeypatch, {"KDD_EXTRA_BODY": "{non json"})
    assert e.value.code == 2


def test_failed_preflight_stops_before_creating_a_run(tmp_path, monkeypatch, capsys):
    fake_local_client(monkeypatch, checks=[Check("modello", False, "non è caricato")])
    assert run_cli(tmp_path, monkeypatch) == 2
    err = capsys.readouterr().err
    assert "[KO] modello" in err and "nessun run creato" in err
    assert list(tmp_path.iterdir()) == []


def test_run_manifest_records_code_input_agent_server_and_sampling(tmp_path, monkeypatch):
    fake_local_client(monkeypatch)
    assert run_cli(tmp_path, monkeypatch) == 0
    (run_dir,) = tmp_path.iterdir()
    m = json.loads((run_dir / "run.json").read_text())
    assert m["input"]["file"] == "sample.csv" and len(m["input"]["sha256"]) == 64
    assert m["server"]["context_length"] == 8192
    assert len(m["agents"]["data_engineer"]["spec_sha256"]) == 64
    assert "gemma" in m["agents"]["data_engineer"]["model"]
    assert m["code"] is None or {"commit", "dirty"} <= set(m["code"])
    assert m["python"].startswith("3.12")


def test_doctor_reports_checks_and_exit_code(monkeypatch, capsys):
    monkeypatch.setattr("cli.run_preflight", lambda model, client=None: OK)
    assert run_cli(None, monkeypatch, command="doctor") == 0
    assert "[ok] server" in capsys.readouterr().out
    monkeypatch.setattr(
        "cli.run_preflight", lambda model, client=None: [Check("server", False, "giù")]
    )
    assert run_cli(None, monkeypatch, command="doctor") == 1
    assert "[KO] server: giù" in capsys.readouterr().out


# --- pipeline: run e resume -----------------------------------------------------------------


CSV40 = Path(__file__).parent / "fixtures" / "sample_40.csv"  # sopra il minimo di righe di `run`


def fake_pipeline(monkeypatch, status="approved", stopped_at=None, history=None, report=True):
    from harness.orchestrator import PipelineResult, StageRecord

    seen = {}

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        seen.update(run=run, goal=goal, specs=specs, data_spec=kw.get("data_spec"))
        seen["stages"] = [s.name for s in kw.get("stages") or []]
        if report:
            (run.artifacts_dir / "report.html").write_text("<p>x</p>")
        rec = StageRecord("done", "completed", None, 1.5, 3, 100, 20, [])
        failed = StageRecord("failed", "error", "agente: error", 0.5, 1, 10, 0, [], attempts=2)
        stages = {"plan": rec, **({stopped_at: failed} if stopped_at else {})}
        return PipelineResult(status, stopped_at, stages, len(history or []), history or [])

    monkeypatch.setattr("cli.run_pipeline", fake)
    return seen


def test_run_command_creates_the_run_and_passes_goal_and_all_specs(tmp_path, monkeypatch, capsys):
    seen = fake_pipeline(monkeypatch)
    code = main(
        [
            "run",
            "--data",
            str(CSV40),
            "--goal",
            "Prevedi X",
            "--runs-dir",
            str(tmp_path),
        ],
        client=ReplayClient([]),
    )
    assert code == 0 and seen["goal"] == "Prevedi X"
    assert set(seen["specs"]) == {"planner", "data_engineer", "modeler", "evaluator", "reporter"}
    out = capsys.readouterr().out
    assert "esito: approvato" in out and "report:" in out and "plan" in out
    assert (seen["run"].root / "run.json").is_file()


def test_failed_pipeline_exits_1_and_tells_how_to_resume(tmp_path, monkeypatch, capsys):
    fake_pipeline(monkeypatch, status="failed", stopped_at="model", report=False)
    code = main(
        ["run", "--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path)],
        client=ReplayClient([]),
    )
    out = capsys.readouterr().out
    assert code == 1 and "interrotto alla fase model" in out and "cli.py resume --run" in out


def test_resume_reopens_the_run_with_its_original_goal(tmp_path, monkeypatch):
    from harness.orchestrator import PIPELINE
    from harness.run import Run

    run = Run.create(FIXTURES / "sample.csv", base=tmp_path, run_id="vecchio")
    (run.root / "state.json").write_text(json.dumps({"goal": "obiettivo originale", "stages": {}}))
    seen = fake_pipeline(monkeypatch)
    assert main(["resume", "--run", str(run.root)], client=ReplayClient([])) == 0
    assert seen["goal"] == "obiettivo originale" and seen["run"].root == run.root
    assert len(PIPELINE) == 5


def test_resume_of_something_that_is_not_a_run_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["resume", "--run", str(tmp_path / "niente")], client=ReplayClient([]))
    assert e.value.code == 2


def test_not_converged_run_prints_the_iterations_and_exits_1_without_a_resume_hint(
    tmp_path, monkeypatch, capsys
):
    issue = {
        "severity": "blocker",
        "category": "leakage",
        "evidence": "colonna repaid con AUC 0.96",
    }
    history = [
        {
            "iteration": 1,
            "source": "checks",
            "stage": "prepare",
            "sent_back_to": "data_engineer",
            "issues": [issue],
        }
    ]
    fake_pipeline(monkeypatch, status="not_converged", history=history)
    code = main(
        ["run", "--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path)],
        client=ReplayClient([]),
    )
    out = capsys.readouterr().out
    assert code == 1 and "esito: non convergente" in out and "report:" in out
    assert (
        "iterazione 1 (checks, fase prepare)" in out and "[blocker/leakage] colonna repaid" in out
    )
    assert "per riprendere" not in out


def test_the_evaluator_is_off_by_default_and_on_with_with_evaluator(tmp_path, monkeypatch):
    args = ["--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path)]
    seen = fake_pipeline(monkeypatch)
    main(["run", *args], client=ReplayClient([]))
    assert seen["stages"] == ["plan", "prepare", "model", "report"]
    main(["run", *args, "--with-evaluator"], client=ReplayClient([]))
    assert seen["stages"] == ["plan", "prepare", "model", "evaluate", "report"]


def test_resume_keeps_the_stages_chosen_when_the_run_started(tmp_path, monkeypatch):
    from harness.run import Run

    run = Run.create(FIXTURES / "sample.csv", base=tmp_path, run_id="con-evaluator")
    names = ["plan", "prepare", "model", "evaluate", "report"]
    (run.root / "state.json").write_text(json.dumps({"goal": "g", "stage_names": names}))
    seen = fake_pipeline(monkeypatch)
    main(["resume", "--run", str(run.root)], client=ReplayClient([]))
    assert seen["stages"] == names


# --- usabilità (M8) --------------------------------------------------------------------------


def test_check_csv_explains_what_is_wrong_with_the_file(tmp_path):
    from cli import check_csv

    assert check_csv(CSV40) is None
    assert "non trovato" in check_csv(tmp_path / "manca.csv")
    xlsx = tmp_path / "dati.xlsx"
    xlsx.write_bytes(b"PK")
    assert "Salva come > CSV" in check_csv(xlsx)
    semicolon = tmp_path / "punto_e_virgola.csv"
    semicolon.write_text("a;b;c\n" + "1;2;3\n" * 40)
    assert check_csv(semicolon) is None  # il separatore lo gestisce l'ingresso del run
    short = tmp_path / "corto.csv"
    short.write_text("a,b\n" + "1,2\n" * 5)
    assert "almeno 30" in check_csv(short)


def test_a_bad_csv_stops_the_run_before_any_model_call(tmp_path, monkeypatch, capsys):
    seen = fake_pipeline(monkeypatch)
    short = tmp_path / "corto.csv"
    short.write_text("a,b\n" + "1,2\n" * 5)
    with pytest.raises(SystemExit) as e:
        main(["run", "--data", str(short), "--goal", "g", "--runs-dir", str(tmp_path)],
             client=ReplayClient([]))  # fmt: skip
    assert e.value.code == 2 and "almeno 30" in capsys.readouterr().err and "run" not in seen


def summary_for(tmp_path, status="approved", test=0.79, ci=(0.74, 0.84), threshold=0.75):
    from cli import summarize_result
    from harness.orchestrator import PipelineResult
    from harness.run import Run
    from tests.test_checks import BRIEF, metrics

    run = Run.create(CSV40, base=tmp_path, run_id=f"r-{status}-{test}")
    (run.artifacts_dir / "brief.json").write_text(json.dumps({**BRIEF, "threshold": threshold}))
    m = metrics(test=test)
    m["test"]["ci_low"], m["test"]["ci_high"] = ci
    (run.artifacts_dir / "metrics.json").write_text(json.dumps(m))
    return summarize_result(run, PipelineResult(status, None, {}, 0, []))


def test_the_summary_says_in_words_what_came_out_and_where_to_look(tmp_path):
    text = summary_for(tmp_path)
    assert "esito: approvato" in text and "domanda: Chi non paga?" in text
    assert "roc_auc sul test: 0.790 (IC95% 0.740-0.840), baseline 0.500" in text
    assert "soglia 0.75: non conclusivo" in text  # l'intervallo contiene la soglia
    assert "modello scelto: logistic" in text and "file del run" in text


def test_the_summary_judges_the_threshold_against_the_interval(tmp_path):
    assert "soglia 0.75: raggiunta" in summary_for(tmp_path, test=0.85, ci=(0.80, 0.90))
    assert "soglia 0.75: non raggiunta" in summary_for(tmp_path, test=0.65, ci=(0.60, 0.70))


def test_a_failed_check_says_how_to_fix_it():
    from harness.preflight import format_checks

    text = format_checks([Check("server", False, "giù"), Check("sandbox", True, "ok")])
    assert "[KO] server: giù" in text and "come risolvere: avvia il server" in text
    assert text.count("come risolvere") == 1  # solo per ciò che è fallito


def test_load_env_reads_dotenv_without_overriding_the_shell(tmp_path, monkeypatch):
    from cli import load_env

    env = tmp_path / ".env"
    env.write_text(
        '# commento\n\nKDD_TEST_URL=http://altro:9999/v1\nKDD_TEST_JSON={"a": 1}\n'
        "KDD_TEST_QUOTED='con spazi'\nKDD_TEST_SHELL=da-file\nriga senza uguale\n"
        "ALTRO_FORNITORE_API_KEY=non-serve-qui\n"
    )
    monkeypatch.delenv("ALTRO_FORNITORE_API_KEY", raising=False)
    monkeypatch.setenv("KDD_TEST_SHELL", "da-shell")
    for k in ("KDD_TEST_URL", "KDD_TEST_JSON", "KDD_TEST_QUOTED"):
        monkeypatch.delenv(k, raising=False)
    loaded = load_env(env)
    import os

    assert sorted(loaded) == ["KDD_TEST_JSON", "KDD_TEST_QUOTED", "KDD_TEST_URL"]
    assert os.environ["KDD_TEST_URL"] == "http://altro:9999/v1"
    assert (
        os.environ["KDD_TEST_JSON"] == '{"a": 1}' and os.environ["KDD_TEST_QUOTED"] == "con spazi"
    )
    assert os.environ["KDD_TEST_SHELL"] == "da-shell"  # l'ambiente vince sul file
    assert "ALTRO_FORNITORE_API_KEY" not in os.environ  # solo le variabili KDD_*
    for k in loaded:
        monkeypatch.delenv(k)
    assert load_env(tmp_path / "manca") == []


def test_rejected_data_explain_what_to_declare(tmp_path, capsys):
    bad = tmp_path / "dati.csv"
    bad.write_bytes(("x,città\n" + "\n".join(f"{i},Forlì" for i in range(40))).encode("cp1252"))
    code = main(["run", "--data", str(bad), "--goal", "g", "--runs-dir", str(tmp_path / "r")],
                client=ReplayClient([]))  # fmt: skip
    out = capsys.readouterr().out
    assert code == 1 and "dati non accettati" in out and "encoding: cp1252" in out


def test_the_spec_file_is_read_and_checked(tmp_path, monkeypatch, capsys):
    seen = fake_pipeline(monkeypatch)
    spec = tmp_path / "spec.yaml"
    spec.write_text("encoding: cp1252\nexclude: [id]\n")
    args = ["run", "--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path / "r")]
    assert main([*args, "--spec", str(spec)], client=ReplayClient([])) == 0
    assert seen["data_spec"].encoding == "cp1252" and seen["data_spec"].exclude == ["id"]
    spec.write_text("encodign: cp1252\n")
    with pytest.raises(SystemExit) as e:
        main([*args, "--spec", str(spec)], client=ReplayClient([]))
    assert e.value.code == 2 and "encodign" in capsys.readouterr().err


def test_run_id_names_the_run_folder_and_open_shows_the_report(tmp_path, monkeypatch, capsys):
    seen, opened = fake_pipeline(monkeypatch), []
    monkeypatch.setattr("cli.webbrowser.open", opened.append)
    args = ["run", "--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path / "r")]
    assert main([*args, "--run-id", "ui-1", "--open"], client=ReplayClient([])) == 0
    assert seen["run"].root == tmp_path / "r" / "ui-1"
    assert opened == [(tmp_path / "r" / "ui-1" / "artifacts" / "report.html").resolve().as_uri()]
    assert main([*args, "--run-id", "ui-2"], client=ReplayClient([])) == 0 and len(opened) == 1
    for bad in ("../fuori", "a/b", "-x", "ui-1"):  # un nome, mai un percorso; mai uno già usato
        with pytest.raises(SystemExit) as e:
            main([*args, f"--run-id={bad}"], client=ReplayClient([]))
        assert e.value.code == 2


def test_openai_reasoning_models_get_their_parameters_from_the_environment(tmp_path, monkeypatch):
    built, _ = fake_local_client(monkeypatch)
    env = {"KDD_BASE_URL": "https://api.openai.com/v1", "KDD_MODEL": "m", "KDD_API_KEY": "k",
           "KDD_EXTRA_BODY": "{}", "KDD_TEMPERATURE": "none",
           "KDD_MAX_TOKENS_FIELD": "max_completion_tokens"}  # fmt: skip
    assert run_cli(tmp_path, monkeypatch, env) == 0
    assert built["temperature"] is None and built["max_tokens_field"] == "max_completion_tokens"


def test_anthropic_provider_builds_the_anthropic_client(monkeypatch):
    from cli import build_client, server_settings
    from harness.anthropic_client import AnthropicClient

    for key, value in {"KDD_PROVIDER": "anthropic", "KDD_API_KEY": "k"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("KDD_BASE_URL", raising=False)
    monkeypatch.delenv("KDD_EXTRA_BODY", raising=False)
    client = build_client()
    assert isinstance(client, AnthropicClient) and client.describe()["extra_body"] == {}
    assert server_settings() == ("https://api.anthropic.com", "k")
