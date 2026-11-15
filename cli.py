"""Entry point a riga di comando.

Comandi: `run` (pipeline completa su un CSV), `resume` (riprende un run interrotto), `run-agent`
(un solo agente), `doctor` (controlla che sandbox, server e modello siano pronti).
Uso: uv run python cli.py run --data dati.csv --goal "Prevedi ..."
"""

import argparse
import json
import os
import sys
from pathlib import Path

from harness.events import load_prices, summarize
from harness.loop import run_agent
from harness.memory import LessonStore
from harness.models import ModelClient, OpenAICompatClient
from harness.orchestrator import (
    PIPELINE,
    PipelineResult,
    pipeline_stages,
    resume_goal,
    resume_stages,
    run_pipeline,
)
from harness.preflight import Check, check_environment, failed, format_checks, server_entry
from harness.run import Run
from harness.schemas import AgentSpec, load_spec
from harness.tools import ToolRegistry, default_registry

ROOT = Path(__file__).parent
DEFAULT_TASK = "Analizza il dataset in input e scrivi il rapporto richiesto."
DEFAULT_BASE_URL = "http://127.0.0.1:8888/v1"  # Unsloth Studio
# Gemma con ragionamento spento: con un contesto di 8192 token il ragionamento lo satura.
DEFAULT_SEED = 42
DEFAULT_EXTRA_BODY = '{"chat_template_kwargs": {"enable_thinking": false}}'


def server_settings() -> tuple[str, str | None]:
    return os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL), os.environ.get("KDD_API_KEY")


def build_client() -> ModelClient:
    """Client del server locale, configurato dalle variabili KDD_* (vedi .env.example)."""
    base_url, api_key = server_settings()
    return OpenAICompatClient(
        base_url,
        api_key=api_key,
        # Seed fisso anche lato server: stessi input, stesse scelte di campionamento.
        seed=int(os.environ.get("KDD_SEED", DEFAULT_SEED)),
        extra_body=json.loads(os.environ.get("KDD_EXTRA_BODY", DEFAULT_EXTRA_BODY)),
    )


def load_agent(name: str, registry: ToolRegistry) -> AgentSpec:
    """Spec di un agente; KDD_MODEL sostituisce il modello dichiarato (registrato nel manifest)."""
    spec = load_spec(ROOT / "agents" / f"{name}.md", registry.names())
    if override := os.environ.get("KDD_MODEL"):
        spec = spec.model_copy(update={"model": override})
    return spec


def run_preflight(model: str, client: ModelClient | None = None) -> list[Check]:
    """Controlli preliminari; con `client` verifica anche che il modello risponda."""
    base_url, api_key = server_settings()
    return check_environment(base_url, model, api_key=api_key, client=client)


def describe_server(model: str) -> dict | None:
    """Voce del modello nell'elenco del server (quantizzazione, contesto), per il manifest."""
    base_url, api_key = server_settings()
    try:
        return server_entry(base_url, model, api_key=api_key)
    except (OSError, ValueError):
        return None


def format_pipeline(result: PipelineResult) -> str:
    lines = [f"{'fase':<9}{'esito':<8}{'tent.':>6}{'step':>5}{'token':>9}{'s':>7}  note"]
    for name, rec in result.stages.items():
        tokens = rec.input_tokens + rec.output_tokens
        note = rec.reason or ""
        lines.append(
            f"{name:<9}{rec.status:<8}{rec.attempts:>6}{rec.steps:>5}{tokens:>9}"
            f"{rec.duration_s:>7}  {note}"
        )
    for h in result.history:
        first = h["issues"][0]
        lines.append(
            f"iterazione {h['iteration']} ({h['source']}, fase {h['stage']}): "
            f"{len(h['issues'])} issue, rimandato a {h['sent_back_to']}: "
            f"[{first['severity']}/{first['category']}] {first['evidence'][:90]}"
        )
    return "\n".join(lines)


def _pipeline_command(args, parser, registry: ToolRegistry, client: ModelClient | None) -> int:
    if args.command == "run" and not args.data.is_file():
        parser.error(f"file non trovato: {args.data}")
    if args.command == "resume":
        try:
            run, goal = Run.open(args.run), resume_goal(args.run)
        except FileNotFoundError as e:
            parser.error(str(e))
        stages = resume_stages(args.run)
    else:
        stages = pipeline_stages(args.with_evaluator)
    specs = {s.agent: load_agent(s.agent, registry) for s in PIPELINE}
    server = None
    if client is None:
        try:
            client = build_client()
        except json.JSONDecodeError as e:
            parser.error(f"KDD_EXTRA_BODY non è JSON valido: {e}")
        checks = [
            c for m in sorted({s.model for s in specs.values()}) for c in run_preflight(m, client)
        ]
        if failed(checks):
            print(format_checks(checks), file=sys.stderr)
            print("ambiente non pronto: nessun run avviato", file=sys.stderr)
            return 2
        server = describe_server(next(iter(specs.values())).model)
    if args.command == "run":
        run, goal = Run.create(args.data, base=args.runs_dir), args.goal
    describe = getattr(client, "describe", None)
    run.update_manifest(server=server, sampling=describe() if describe else None)
    print(f"run: {run.root}")
    store = None if args.no_lessons else LessonStore(ROOT / "memory" / "lessons.md")
    prices = load_prices(ROOT / "prices.toml")
    result = run_pipeline(run, goal, client, specs, registry, prices, stages=stages, lessons=store)
    print(format_pipeline(result))
    print(
        f"\nesito: {result.status}"
        + (f" (fermo alla fase {result.stopped_at})" if result.stopped_at else "")
    )
    if (run.artifacts_dir / "report.html").is_file():
        print(f"report: {run.artifacts_dir / 'report.html'}")
    if result.status == "failed":
        print(f"per riprendere: python cli.py resume --run {run.root}")
    return 0 if result.status == "approved" else 1


def main(argv: list[str] | None = None, client: ModelClient | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kdd")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run-agent", help="esegue un singolo agente su un CSV")
    p.add_argument("--agent", default="data_engineer")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    r = sub.add_parser("run", help="esegue la pipeline completa su un CSV")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument(
        "--goal", required=True, help="domanda dell'utente, con metrica e soglia se le sai"
    )
    r.add_argument("--runs-dir", type=Path, default=Path("runs"))
    r.add_argument(
        "--no-lessons", action="store_true", help="non legge né scrive memory/lessons.md"
    )
    r.add_argument(
        "--with-evaluator",
        action="store_true",
        help="aggiunge la revisione dell'Evaluator (spenta di default: vedi docs/decisions.md)",
    )
    rs = sub.add_parser("resume", help="riprende un run interrotto dall'ultima fase completata")
    rs.add_argument("--run", type=Path, required=True, help="cartella del run, es. runs/<id>")
    rs.add_argument("--no-lessons", action="store_true", help="non legge né scrive le lezioni")
    d = sub.add_parser("doctor", help="controlla che sandbox, server e modello siano pronti")
    d.add_argument("--agent", default="data_engineer")
    args = parser.parse_args(argv)

    registry = default_registry()
    if args.command == "doctor":
        try:
            checks = run_preflight(load_agent(args.agent, registry).model, build_client())
        except json.JSONDecodeError as e:
            parser.error(f"KDD_EXTRA_BODY non è JSON valido: {e}")
        print(format_checks(checks))
        return 1 if failed(checks) else 0

    if args.command in ("run", "resume"):
        return _pipeline_command(args, parser, registry, client)

    if not args.data.is_file():
        parser.error(f"file non trovato: {args.data}")
    spec = load_agent(args.agent, registry)
    server = None
    if client is None:
        try:
            client = build_client()
        except json.JSONDecodeError as e:
            parser.error(f"KDD_EXTRA_BODY non è JSON valido: {e}")
        checks = run_preflight(spec.model, client)
        if failed(checks):
            print(format_checks(checks), file=sys.stderr)
            print("ambiente non pronto: nessun run creato", file=sys.stderr)
            return 2
        server = describe_server(spec.model)

    run = Run.create(args.data, base=args.runs_dir)
    describe = getattr(client, "describe", None)
    run.update_manifest(server=server, sampling=describe() if describe else None)
    result = run_agent(spec, args.task, run, client, registry, load_prices(ROOT / "prices.toml"))

    stats = summarize(run.root / "events.jsonl")[spec.name]
    cost = f"{result.cost_usd:.4f} USD" if result.cost_usd is not None else "n/d (vedi prices.toml)"
    print(f"run: {run.root}")
    print(f"stato: {result.status} | modello: {spec.model} | step: {result.steps}")
    print(f"token: {stats.input_tokens} in / {stats.output_tokens} out | costo: {cost}")
    print(f"durata: {result.duration_s:.1f}s | eventi: {run.root / 'events.jsonl'}")
    for e in result.errors:
        print(f"errore: {e}", file=sys.stderr)
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
