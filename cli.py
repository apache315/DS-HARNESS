"""Entry point a riga di comando.

M1: un solo comando, `run-agent`, che esegue un agente su un CSV e stampa il riepilogo del run.
Il comando `kdd run` della pipeline completa arriva in M3.
Uso: uv run --env-file .env python cli.py run-agent --data dati.csv
"""

import argparse
import json
import os
import sys
from pathlib import Path

from harness.events import load_prices, summarize
from harness.loop import run_agent
from harness.models import ModelClient, OpenAICompatClient
from harness.run import Run
from harness.schemas import load_spec
from harness.tools import default_registry

ROOT = Path(__file__).parent
DEFAULT_TASK = "Analizza il dataset in input e scrivi il rapporto richiesto."
DEFAULT_BASE_URL = "http://127.0.0.1:8888/v1"  # Unsloth Studio
# Gemma con ragionamento spento: con un contesto di 8192 token il ragionamento lo satura.
DEFAULT_EXTRA_BODY = '{"chat_template_kwargs": {"enable_thinking": false}}'


def build_client() -> ModelClient:
    """Client del server locale, configurato dalle variabili KDD_* (vedi .env.example)."""
    return OpenAICompatClient(
        os.environ.get("KDD_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.environ.get("KDD_API_KEY"),
        extra_body=json.loads(os.environ.get("KDD_EXTRA_BODY", DEFAULT_EXTRA_BODY)),
    )


def main(argv: list[str] | None = None, client: ModelClient | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kdd")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run-agent", help="esegue un singolo agente su un CSV")
    p.add_argument("--agent", default="data_engineer")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    if not args.data.is_file():
        parser.error(f"file non trovato: {args.data}")
    if client is None:
        try:
            client = build_client()
        except json.JSONDecodeError as e:
            parser.error(f"KDD_EXTRA_BODY non è JSON valido: {e}")

    registry = default_registry()
    spec = load_spec(ROOT / "agents" / f"{args.agent}.md", registry.names())
    if override := os.environ.get("KDD_MODEL"):
        spec = spec.model_copy(update={"model": override})

    run = Run.create(args.data, base=args.runs_dir)
    result = run_agent(
        spec,
        args.task,
        run,
        client,
        registry,
        load_prices(ROOT / "prices.toml"),
    )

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
