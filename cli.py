"""Entry point a riga di comando.

Comandi: `run` (pipeline completa su un CSV), `resume` (riprende un run interrotto), `run-agent`
(un solo agente), `doctor` (controlla che sandbox, server e modello siano pronti).
Uso: uv run python cli.py run --data dati.csv --goal "Prevedi ..."; `run` senza argomenti, in un
terminale, li chiede uno alla volta (avvio guidato).
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

from pydantic import ValidationError

from harness.checks import load_artifact
from harness.events import load_prices, summarize
from harness.guided import ask_run
from harness.ingest import load_ingest
from harness.join import (
    JOIN_FILE,
    Choice,
    JoinError,
    JoinPlan,
    Suggestion,
    count_it,
    load_join_spec,
    plan_join,
    report_path,
    run_join,
    suggest,
)
from harness.live import follow, printable
from harness.loop import run_agent
from harness.models import ModelClient, OpenAICompatClient
from harness.orchestrator import (
    AWAITING,
    PIPELINE,
    PipelineResult,
    load_state,
    pipeline_stages,
    profile_block,
    profile_script,
    resume_goal,
    resume_stages,
    run_pipeline,
)
from harness.preflight import (
    DEFAULT_BASE_URL,
    PII_KEEP_REMOTE,
    Check,
    check_anthropic,
    check_environment,
    failed,
    format_checks,
    remote_server,
    server_entry,
)
from harness.report import privacy_lines, threshold_verdict
from harness.run import RUN_ID, Run
from harness.schemas import AgentSpec, Brief, DataSpec, Metrics, Rejection, load_spec
from harness.tools import ToolRegistry, default_registry

ROOT = Path(__file__).parent
MIN_ROWS = 30  # sotto, CV e intervallo sul test non dicono nulla
DEFAULT_TASK = "Analizza il dataset in input e scrivi il rapporto richiesto."
# Gemma con ragionamento spento: con un contesto di 8192 token il ragionamento lo satura.
ANTHROPIC_URL = "https://api.anthropic.com"
DEFAULT_SEED = 42
NO_LIVE_HELP = "senza la vista dal vivo: solo il riepilogo finale, come in uno script"
CONFIRM_HELP = ("con un modello remoto: conferma il mascheramento dei dati personali senza "
                "fermarsi dopo l'ingresso")  # fmt: skip
WAITING_EXIT = 3  # in attesa di conferma: né approvato né fallito
DEFAULT_EXTRA_BODY = '{"chat_template_kwargs": {"enable_thinking": false}}'


def load_env(path: Path) -> list[str]:
    """Legge le righe KDD_*=VALORE da .env senza sovrascrivere l'ambiente; restituisce i nomi.

    Le altre chiavi del file (di altri strumenti o fornitori) non entrano nel processo. Le
    variabili restano nel processo dell'harness: la sandbox costruisce un ambiente pulito e
    vieta la lettura di .env, quindi gli script degli agenti non le vedono.
    """
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key.startswith("KDD_") and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def anthropic_provider() -> bool:
    return os.environ.get("KDD_PROVIDER", "").lower() == "anthropic"


def server_settings() -> tuple[str, str | None]:
    default = ANTHROPIC_URL if anthropic_provider() else DEFAULT_BASE_URL
    return os.environ.get("KDD_BASE_URL", default), os.environ.get("KDD_API_KEY")


def build_client() -> ModelClient:
    """Client del modello, configurato dalle variabili KDD_* (vedi .env.example)."""
    base_url, api_key = server_settings()
    if anthropic_provider():
        from harness.anthropic_client import AnthropicClient

        extra = os.environ.get("KDD_EXTRA_BODY")  # il default è per Gemma: qui non vale
        return AnthropicClient(api_key, extra_body=json.loads(extra) if extra else None)
    temperature = os.environ.get("KDD_TEMPERATURE", "0").strip().lower()
    field = os.environ.get("KDD_MAX_TOKENS_FIELD", "max_tokens")
    return OpenAICompatClient(
        base_url,
        api_key=api_key,
        temperature=None if temperature in ("", "none") else float(temperature),
        # Seed fisso anche lato server: stessi input, stesse scelte di campionamento.
        seed=int(os.environ.get("KDD_SEED", DEFAULT_SEED)),
        extra_body=json.loads(os.environ.get("KDD_EXTRA_BODY", DEFAULT_EXTRA_BODY)),
        max_tokens_field="max_completion_tokens"
        if field == "max_completion_tokens"
        else "max_tokens",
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
    if anthropic_provider():
        return check_anthropic(model, client, api_key=api_key, base_url=base_url)
    extra = json.loads(os.environ.get("KDD_EXTRA_BODY", DEFAULT_EXTRA_BODY))
    return check_environment(base_url, model, api_key=api_key, client=client, extra_body=extra)


def model_checks(registry: ToolRegistry) -> list[Check]:
    """I controlli per app e pagina: leggono l'ambiente al momento (server appena salvato)."""
    try:
        return run_preflight(load_agent("data_engineer", registry).model, build_client())
    except ValueError as e:  # anche JSON non valido in KDD_EXTRA_BODY
        return [Check("server", False, f"impostazioni KDD_* non valide: {e}")]


def describe_server(model: str) -> dict | None:
    """Voce del modello nell'elenco del server (quantizzazione, contesto), per il manifest."""
    if anthropic_provider():
        return {"id": model, "provider": "anthropic"}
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


def load_data_spec(path: Path) -> DataSpec:
    """Il file di dichiarazioni dell'utente: chiavi sconosciute o valori sbagliati = errore."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return DataSpec.model_validate(data)
    except ValidationError as e:
        errors = (f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        raise ValueError("; ".join(errors)) from None


def _run_id(value: str) -> str:
    if not RUN_ID.fullmatch(value):
        raise argparse.ArgumentTypeError("solo lettere, cifre, '-' e '_' (al più 80)")
    return value


def check_csv(path: Path) -> str | None:
    """Un problema del file spiegato subito; formato, codifica e valori li controlla l'ingresso."""
    if path.is_dir():
        return (f"{path} è una cartella: serve un solo CSV con una riga per entità da prevedere; "
                "se hai più tabelle uniscile prima con `cli.py join` (vedi README)")  # fmt: skip
    if not path.is_file():
        return f"file non trovato: {path}"
    if path.suffix.lower() != ".csv":
        return f"{path.name}: serve un file CSV (.csv); da Excel: File > Salva come > CSV"
    with path.open("rb") as f:
        rows = sum(1 for line in f if line.strip()) - 1
    if rows < MIN_ROWS:
        return f"{path.name} ha {rows} righe: ne servono almeno {MIN_ROWS}"
    return None


def join_command(spec_path: Path, out: Path) -> int:
    """Unione dichiarata, senza modello: verifica, aggrega, scrive il CSV e il suo rapporto."""
    try:
        if not spec_path.is_file():
            raise JoinError(f"file non trovato: {spec_path}")
        report = run_join(load_join_spec(spec_path), spec_path.parent, out)
    except JoinError as e:
        print(f"unione fermata: {e}", file=sys.stderr)
        return 2
    print(f"tabella: {out} ({report.rows} righe, una per entità di {report.entities})")
    for c in report.children:
        when = "solo righe precedenti al momento della previsione" if c.time_filtered else (
            "tutte le righe")  # fmt: skip
        print(f"  {c.file}: {c.rows} righe, {c.used} negli aggregati ({when}), "
              f"{c.orphans} senza entità, {len(c.columns)} colonne aggiunte")  # fmt: skip
    for note in report.notes:
        print(f"  attenzione: {note}")
    print(f'rapporto: {report_path(out)}\npoi: uv run python cli.py run --data {out} --goal "..."')
    return 0


def _yaml_value(choice: Choice) -> str:
    """Valore e motivo per `unione.yaml`; senza proposta il campo resta da scegliere."""
    if choice.column is None:
        return f"   # DA SCEGLIERE: {choice.reason}"
    return f"{json.dumps(choice.column, ensure_ascii=False)}   # {choice.reason}"


def proposal_yaml(s: Suggestion) -> str:
    lines = ["# Proposta di `cli.py join`: controlla i motivi e cambia quello che serve.",
             f"entities: {json.dumps(s.entities, ensure_ascii=False)}",
             f"key: {_yaml_value(s.key)}"]  # fmt: skip
    lines += [f"time: {_yaml_value(s.time)}"] if s.time.column else [f"# time:   # {s.time.reason}"]
    lines.append("children:")
    for c in s.children:
        lines += [f"  - file: {json.dumps(c.file, ensure_ascii=False)}",
                  f"    key: {_yaml_value(c.key)}"]  # fmt: skip
        if c.time.column and s.time.column:
            lines.append(f"    time: {_yaml_value(c.time)}")
        else:
            lines.append(f"    # time:   # {c.time.reason if not c.time.column else s.time.reason}")
    lines += [f"# attenzione: {n}" for n in s.notes]
    return "\n".join(lines) + "\n"


PREVIEW_ROWS = 5
PREVIEW_COLUMNS = 8  # nel terminale: le prime colonne, le altre si contano


def preview_text(plan: JoinPlan) -> str:
    """Cosa farebbe l'unione, prima di scrivere: righe, esclusioni, colonne nuove, 5 righe."""
    r, n = plan.report, count_it
    lines = [f"Anteprima (nessun file di dati scritto): {n(r.rows)} righe, una per entità di "
             f"{r.entities}"]  # fmt: skip
    for c in r.children:
        how = "unione 1 a 1" if c.one_to_one else "aggregati"
        late = (f", {n(c.after_time)} successive al momento della previsione, escluse"
                if c.time_filtered else "")  # fmt: skip
        new = ", ".join(c.columns[:6]) + (" …" if len(c.columns) > 6 else "")
        lines.append(f"  {c.file}: {n(c.rows)} righe, {n(c.orphans)} senza entità{late}; {how}, "
                     f"{len(c.columns)} colonne nuove: {new}")  # fmt: skip
    lines += [f"  attenzione: {note}" for note in r.notes]
    table = plan.rows(PREVIEW_ROWS)
    shown = table.iloc[:, :PREVIEW_COLUMNS].map(
        lambda v: clean_text(v) if isinstance(v, str) else v
    )
    shown.columns = [clean_text(str(c)) for c in shown.columns]
    lines.append(clean_text(shown.to_string(index=False, max_colwidth=14)))
    if table.shape[1] > PREVIEW_COLUMNS:
        extra = table.shape[1] - PREVIEW_COLUMNS
        lines.append("  … e un'altra colonna" if extra == 1 else f"  … e altre {extra} colonne")
    return "\n".join(lines)


clean_text = printable  # testo che viene dai dati: via le sequenze del terminale


def preview_command(spec_path: Path) -> int:
    try:
        if not spec_path.is_file():
            raise JoinError(f"file non trovato: {spec_path}")
        print(preview_text(plan_join(load_join_spec(spec_path), spec_path.parent)))
    except JoinError as e:
        print(f"unione fermata: {e}", file=sys.stderr)
        return 2
    return 0


def propose_command(files: list[Path]) -> int:
    """Unione semplice (U.1): propone chiavi e date e scrive solo `unione.yaml`, mai dati."""
    folder = files[0].parent
    target = folder / "unione.yaml"
    try:
        if any(f.parent.resolve() != folder.resolve() for f in files):
            raise JoinError("metti i CSV nella stessa cartella: unione.yaml li cita per nome")
        if target.exists():
            raise JoinError(f"{target} esiste già: rinominalo o usalo con --spec")
        proposal = suggest(files[0], files[1:])
    except JoinError as e:
        print(f"proposta fermata: {e}", file=sys.stderr)
        return 2
    text = proposal_yaml(proposal)
    target.write_text(text, encoding="utf-8")
    print(text, end="")
    if (spec := proposal.spec()) is not None:
        try:
            print("\n" + preview_text(plan_join(spec, folder)))
        except JoinError as e:  # la proposta non passa le verifiche: lo si dice prima di unire
            print(f"\nla proposta non passa le verifiche: {e}")
    if spec is None:
        print(f"\nmanca una chiave: completa le righe DA SCEGLIERE in {target}, poi unisci con:")
    else:
        print(f"\nscritto {target}. Controllalo, poi unisci con:")
    print(f"  uv run python cli.py join --spec {target} --out {folder / 'tabella.csv'}")
    return 0


def confirmation_text(run: Run) -> str:
    """Prima del modello remoto: cosa esce dal computer, e come proseguire."""
    ingest = load_ingest(run)
    lines = ["", "Modello remoto: prima di inviare i dati, controlla il mascheramento.", ""]
    lines += [f"  - {line}" for line in (privacy_lines(ingest) if ingest else [])]
    lines += ["", "Se va bene, prosegui con:",
              f"  uv run python cli.py resume --run {run.root} --confirm-pii",
              "Altrimenti dichiara in --spec `pii_mask` le colonne da togliere."]  # fmt: skip
    return "\n".join(lines)


def summarize_result(run: Run, result: PipelineResult) -> str:
    """L'esito in parole: cosa è uscito, quanto è buono, dove guardare."""
    brief = load_artifact(run, "brief.json", Brief)
    metrics = load_artifact(run, "metrics.json", Metrics)
    lines = ["", "Risultato"]
    if result.status == "rejected":
        raw = (load_state(run) or {}).get("rejected")
        stop = Rejection.model_validate(raw) if raw else None
        where = (
            "dati non adatti all'obiettivo, fermato dopo il brief" if result.stopped_at == "plan"
            else "dati non accettati, nessun agente avviato"
        )  # fmt: skip
        lines.append(f"  esito: {where} ({stop.reason if stop else ''})")
        lines += [f"  {d}" for d in (stop.details if stop else [])]
        if stop:
            again = "" if result.stopped_at == "plan" else "; poi rilancia `run` con --spec"
            lines.append(f"  cosa fare: {stop.remedy}{again}")
        lines.append(f"  file del run: {run.root}")
        return "\n".join(lines)
    if result.status == "approved":
        lines.append("  esito: approvato, il modello supera la baseline e le verifiche automatiche")
    elif result.status == "not_converged":
        last = result.history[-1]["issues"][0]["evidence"] if result.history else ""
        lines.append(f"  esito: non convergente, nessun modello utile ({last[:120]})")
    else:
        rec = result.stages.get(result.stopped_at or "")
        why = rec.reason if rec else ""
        lines.append(f"  esito: interrotto alla fase {result.stopped_at} ({why})")
    if brief:
        lines.append(f"  domanda: {brief.question}")
    if metrics:
        t = metrics.test
        ci = f" (IC95% {t.ci_low:.3f}-{t.ci_high:.3f})" if t.ci_low is not None else ""
        line = (
            f"  {metrics.metric} sul test: {t.value:.3f}{ci}, baseline {metrics.baseline.test:.3f}"
        )
        if brief and brief.threshold is not None:
            line += f", {threshold_verdict(t, brief.threshold)}"
        lines += [line, f"  modello scelto: {metrics.best_model}"]
    if (run.artifacts_dir / "report.html").is_file():
        lines.append(f"  report: {run.artifacts_dir / 'report.html'}")
    lines.append(f"  file del run (script, dati preparati, metriche): {run.root}")
    if result.status == "failed":
        lines.append(f"  per riprendere: uv run python cli.py resume --run {run.root}")
    return "\n".join(lines)


def _pipeline_command(args, parser, registry: ToolRegistry, client: ModelClient | None) -> int:
    if args.command == "run" and (problem := check_csv(args.data)):
        parser.error(problem)
    data_spec = None
    if args.command == "run" and args.spec:
        try:
            data_spec = load_data_spec(args.spec)
        except (OSError, ValueError) as e:
            parser.error(f"file --spec non valido: {e}")
    if args.command == "resume":
        try:
            run, goal = Run.open(args.run), resume_goal(args.run)
        except FileNotFoundError as e:
            parser.error(str(e))
        stages = resume_stages(args.run)
        done = load_ingest(run)
        keep = done.spec.pii_keep if done else []
    else:
        stages = pipeline_stages(args.with_evaluator)
        keep = data_spec.pii_keep if data_spec else []
    if keep and remote_server():
        parser.error(PII_KEEP_REMOTE)
    specs = {s.agent: load_agent(s.agent, registry) for s in PIPELINE}
    server = None
    if client is None:
        try:
            client = build_client()
        except ValueError as e:  # anche JSON non valido in KDD_EXTRA_BODY
            parser.error(f"impostazioni KDD_* non valide: {e}")
        checks = [
            c for m in sorted({s.model for s in specs.values()}) for c in run_preflight(m, client)
        ]
        if failed(checks):
            print(format_checks(checks), file=sys.stderr)
            print("ambiente non pronto: nessun run avviato", file=sys.stderr)
            return 2
        server = describe_server(next(iter(specs.values())).model)
    if args.command == "run":
        try:
            run = Run.create(args.data, base=args.runs_dir, run_id=args.run_id)
        except FileExistsError:
            parser.error(f"il run {args.run_id} esiste già")
        goal = args.goal
        if (joined := report_path(args.data)).is_file():  # tabella da `join`: il report lo dice
            shutil.copy2(joined, run.root / JOIN_FILE)
    describe = getattr(client, "describe", None)
    run.update_manifest(server=server, sampling=describe() if describe else None)
    print(f"run: {run.root}")
    prices = load_prices(ROOT / "prices.toml")
    pause = remote_server() and not args.confirm_pii
    result = run_pipeline(
        run, goal, client, specs, registry, prices, stages=stages, data_spec=data_spec,
        pause_after_ingest=pause,
    )  # fmt: skip
    if result.status == AWAITING:
        print(confirmation_text(run))
        return WAITING_EXIT
    print("\nDettaglio per fase")
    print(format_pipeline(result))
    print(summarize_result(run, result))
    report = run.artifacts_dir / "report.html"
    if getattr(args, "open", False) and report.is_file():
        webbrowser.open(report.resolve().as_uri())
    return 0 if result.status == "approved" else 1


def live_mode(args: argparse.Namespace, client: ModelClient | None) -> bool:
    """La vista dal vivo solo in un terminale vero: benchmark, script e pipe restano come prima."""
    return (
        args.command in ("run", "resume")
        and not args.no_live
        and client is None
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    )


def live_command(args: argparse.Namespace, argv: list[str]) -> int:
    """Il run in un processo a sé (chiudere la vista non lo ferma) e la vista che lo segue."""
    child = [*argv, "--no-live"]
    if args.command == "run":
        run_id = args.run_id or Run.new_id()
        root = args.runs_dir / run_id
        child += [] if args.run_id else ["--run-id", run_id]
        args.run_id = run_id
    else:
        root = args.run
    with tempfile.NamedTemporaryFile(prefix="kdd-run-", suffix=".log", delete=False) as log:
        proc = subprocess.Popen(  # noqa: S603  il nostro cli.py, senza shell
            [sys.executable, str(ROOT / "cli.py"), *child], stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip
    output = Path(log.name)
    events = root / "events.jsonl"
    while proc.poll() is None and not events.is_file():  # controlli preliminari, creazione
        time.sleep(0.2)
    how = follow(root, proc) if events.is_file() else "finished"
    if how == "left":
        print(f"\nVista chiusa: il run continua (processo {proc.pid}). Per riaprirla:\n"
              f"  uv run python cli.py watch {root}\nUscita del run: {output}")  # fmt: skip
        return 0
    code = proc.wait()
    print(printable(output.read_text(encoding="utf-8", errors="replace")), end="")
    output.unlink(missing_ok=True)
    return code if how == "finished" else 130


def guided_command(
    args: argparse.Namespace,
    argv: list[str],
    parser,
    registry: ToolRegistry,
    client: ModelClient | None,
) -> int:
    """`run` senza --data o --goal: li chiede, poi è lo stesso `run` con quegli argomenti."""
    try:
        got = ask_run(args.data, args.goal, args.spec is None, check_csv)
    except (EOFError, KeyboardInterrupt):
        print("\navvio annullato: nessun run creato")
        return 130
    argv = list(argv)
    argv += [] if args.data else ["--data", str(got.data)]
    argv += [] if args.goal else ["--goal", got.goal]
    args.data, args.goal = got.data, got.goal
    command = "uv run python cli.py " + shlex.join(argv)
    if args.run_id is None:  # serve a riprendere dopo la conferma del mascheramento
        args.run_id = Run.new_id()
        argv += ["--run-id", args.run_id]
    spec_file = None
    if got.spec is not None:
        import yaml

        fd, name = tempfile.mkstemp(prefix="kdd-spec-", suffix=".yaml")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(got.spec.model_dump(exclude_defaults=True), f, allow_unicode=True)
        spec_file = args.spec = Path(name)
        argv += ["--spec", name]
    print(f"\nLo stesso run da riga di comando:\n  {command}")
    if spec_file:
        print("  (le dichiarazioni restano nel run, in ingest.json; per ripeterle: --spec, README)")
    try:
        live = live_mode(args, client)
        code = (live_command(args, argv) if live
                else _pipeline_command(args, parser, registry, client))  # fmt: skip
    finally:
        if spec_file:
            spec_file.unlink(missing_ok=True)  # letto dal run prima di crearlo
    if code != WAITING_EXIT:
        return code
    answer = input("\nConfermi il mascheramento e prosegui con il modello remoto? [s/N] ")
    if answer.strip().lower() not in ("s", "si", "sì"):
        return code
    again = ["resume", "--run", str(args.runs_dir / args.run_id), "--confirm-pii"]
    return main(again + ([] if live else ["--no-live"]), client)


def main(argv: list[str] | None = None, client: ModelClient | None = None) -> int:
    load_env(ROOT / ".env")
    parser = argparse.ArgumentParser(prog="kdd")
    sub = parser.add_subparsers(dest="command")  # senza: l'app nel terminale
    p = sub.add_parser("run-agent", help="(sviluppo) esegue un singolo agente su un CSV")
    p.add_argument("--agent", default="data_engineer")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--target", help="colonna target: mette nel task profilo.py già compilato")
    p.add_argument("--positive", help="classe di interesse (classificazione binaria)")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    r = sub.add_parser("run", help="esegue la pipeline completa su un CSV")
    r.add_argument(
        "--data",
        type=Path,
        help="CSV: una riga per osservazione, una colonna per variabile (e quella da prevedere)",
    )
    r.add_argument(
        "--goal",
        help='cosa prevedere e quale colonna, es. "Prevedi se un cliente abbandona (colonna '
        'churn = yes). Risultato minimo ROC-AUC 0.75." Facoltativi: il risultato minimo e come '
        "scegliere a chi dare l'allarme (massimo F1, o i costi di un falso allarme e di un caso "
        "mancato); i numeri non scritti qui il Planner non li usa",
    )
    r.add_argument("--runs-dir", type=Path, default=Path("runs"))
    r.add_argument(
        "--spec",
        type=Path,
        help="file YAML con ciò che il codice non può sapere: encoding, delimiter, decimal, "
        "na_values, exclude, date_format (vedi README)",
    )
    r.add_argument(
        "--run-id", type=_run_id, help="nome della cartella del run (di solito automatico)"
    )
    r.add_argument("--open", action="store_true", help="apre il report nel browser a fine run")
    r.add_argument("--no-live", action="store_true", help=NO_LIVE_HELP)
    r.add_argument("--confirm-pii", action="store_true", help=CONFIRM_HELP)
    r.add_argument(
        "--with-evaluator",
        action="store_true",
        help="aggiunge la revisione dell'Evaluator (spenta di default: vedi docs/decisions.md)",
    )
    j = sub.add_parser("join", help="unisce più CSV con chiavi dichiarate (una riga per entità)")
    j.add_argument("files", type=Path, nargs="*", help="senza --spec: la tabella con una riga per "
                   "entità, poi le collegate; propone unione.yaml accanto")  # fmt: skip
    j.add_argument("--spec", type=Path, help="file YAML: entità, chiave, tabelle figlie (README)")
    j.add_argument("--out", type=Path, help="con --spec: il CSV da scrivere, poi da usare con run")
    j.add_argument("--preview", action="store_true", help="con --spec: mostra cosa farebbe "
                   "l'unione, senza scrivere niente")  # fmt: skip
    rs = sub.add_parser("resume", help="riprende un run interrotto dall'ultima fase completata")
    rs.add_argument("--run", type=Path, required=True, help="cartella del run, es. runs/<id>")
    rs.add_argument("--confirm-pii", action="store_true", help=CONFIRM_HELP)
    rs.add_argument("--no-live", action="store_true", help=NO_LIVE_HELP)
    w = sub.add_parser("watch", help="segue dal vivo un run in corso, o rivede uno finito")
    w.add_argument("run", type=Path, help="cartella del run, es. runs/<id>")
    u = sub.add_parser("ui", help="pagina locale per lanciare e seguire un run (solo 127.0.0.1)")
    u.add_argument("--runs-dir", type=Path, default=Path("runs"))
    u.add_argument("--no-browser", action="store_true", help="stampa l'indirizzo senza aprirlo")
    d = sub.add_parser("doctor", help="controlla che sandbox, server e modello siano pronti")
    d.add_argument("--agent", default="data_engineer")
    args = parser.parse_args(argv)

    registry = default_registry()
    if args.command is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.print_help()
            return 0
        from harness.app.app import KddApp  # solo qui: i comandi di sempre non caricano Textual

        default_model = load_spec(ROOT / "agents" / "data_engineer.md", registry.names()).model
        app = KddApp(Path("runs"), lambda: model_checks(registry), env_file=ROOT / ".env",
                     default_model=default_model, check=check_csv)  # fmt: skip
        chosen = app.run()  # gli argomenti di `run` scelti con "Nuova analisi", o None
        if not chosen:
            return 0
        try:
            return main(chosen)  # lo stesso percorso di `cli.py run …` scritto a mano
        finally:
            if (spec := getattr(app, "spec_file", None)) is not None:
                spec.unlink(missing_ok=True)  # il run l'ha letto prima di partire

    if args.command == "doctor":
        try:
            checks = run_preflight(load_agent(args.agent, registry).model, build_client())
        except ValueError as e:  # anche JSON non valido in KDD_EXTRA_BODY
            parser.error(f"impostazioni KDD_* non valide: {e}")
        print(format_checks(checks))
        return 1 if failed(checks) else 0

    if args.command == "join":
        if args.spec is None:
            if len(args.files) < 2 or args.out:
                parser.error("join: due o più CSV per la proposta, oppure --spec e --out")
            return propose_command(args.files)
        if args.files or (args.out is None) != args.preview:
            parser.error("join --spec: serve --out per unire, oppure --preview per l'anteprima")
        return preview_command(args.spec) if args.preview else join_command(args.spec, args.out)

    if args.command == "ui":
        from harness.ui import serve, subprocess_launcher

        default_model = load_spec(ROOT / "agents" / "data_engineer.md", registry.names()).model
        serve(args.runs_dir, subprocess_launcher(ROOT / "cli.py"), check_csv, not args.no_browser,
              env_file=ROOT / ".env", default_model=default_model,
              doctor=lambda: model_checks(registry))  # fmt: skip
        return 0

    if args.command == "watch":
        if not (args.run / "events.jsonl").is_file():
            parser.error(f"nessun run in {args.run}")
        follow(args.run, stay=True)
        return 0

    given = sys.argv[1:] if argv is None else argv
    if args.command == "run" and (args.data is None or args.goal is None):
        if not sys.stdin.isatty():
            parser.error("servono --data e --goal; in un terminale `run` senza argomenti li chiede")
        return guided_command(args, given, parser, registry, client)

    if live_mode(args, client):
        return live_command(args, given)

    if args.command in ("run", "resume"):
        return _pipeline_command(args, parser, registry, client)

    if not args.data.is_file():
        parser.error(f"file non trovato: {args.data}")
    spec = load_agent(args.agent, registry)
    server = None
    if client is None:
        try:
            client = build_client()
        except ValueError as e:  # anche JSON non valido in KDD_EXTRA_BODY
            parser.error(f"impostazioni KDD_* non valide: {e}")
        checks = run_preflight(spec.model, client)
        if failed(checks):
            print(format_checks(checks), file=sys.stderr)
            print("ambiente non pronto: nessun run creato", file=sys.stderr)
            return 2
        server = describe_server(spec.model)

    run = Run.create(args.data, base=args.runs_dir)
    describe = getattr(client, "describe", None)
    run.update_manifest(server=server, sampling=describe() if describe else None)
    task = args.task
    if args.target:
        task += profile_block(profile_script(args.data.name, args.target, args.positive,
                                             "classification"))  # fmt: skip
    result = run_agent(spec, task, run, client, registry, load_prices(ROOT / "prices.toml"))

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
