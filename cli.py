"""Entry point a riga di comando.

Comandi: `run-agent` (esegue un agente su un CSV e stampa il riepilogo) e `doctor` (controlla
che sandbox, server e modello siano pronti). Il comando `kdd run` della pipeline arriva in M3.
Uso: uv run python cli.py run-agent --data dati.csv
"""

import argparse
import json
import os
import sys
from pathlib import Path

from harness.events import load_prices, summarize
from harness.loop import run_agent
from harness.models import ModelClient, OpenAICompatClient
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


def main(argv: list[str] | None = None, client: ModelClient | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kdd")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run-agent", help="esegue un singolo agente su un CSV")
    p.add_argument("--agent", default="data_engineer")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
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
