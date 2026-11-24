"""Registro dei tool (nome, descrizione, schema degli argomenti, funzione) e dispatcher.

Interfaccia: `registry.subset(names)`, `registry.execute(name, args, run)`.
Tool: read_file, write_file, list_files, run_python (in sandbox), query_duckdb (sola lettura).
"""

import ast
import re
import stat
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import duckdb
from pydantic import BaseModel, Field, ValidationError

from harness.ingest import csv_view_sql, load_ingest
from harness.models import INVALID_ARGS_KEY, ToolResult, ToolSpec
from harness.profile import load_profile
from harness.run import MAX_RUN_BYTES, Run
from harness.sandbox import MAX_MEMORY_MB
from harness.sandbox import run_python as sandbox_run_python

# Tetto di ogni risultato di un tool: ~2.000 token, un quarto del contesto di 8.192. Nei run normali
# nessun risultato lo supera; 5 righe di un CSV da 150 colonne ne facevano 12.000 (R1).
MAX_RESULT_CHARS = 6_000
MAX_READ_CHARS = MAX_RESULT_CHARS
MAX_READ_FILE_BYTES = 50 * 1024 * 1024  # oltre, read_file rifiuta: servono query o script
MAX_WRITE_CHARS = 1_000_000
MAX_QUERY_CHARS = MAX_RESULT_CHARS
# Artefatti numerici o binari: li produce uno script eseguito, mai il modello con write_file.
SCRIPT_ONLY_ARTIFACTS = {"metrics.json", "clean.parquet", "quality_report.json"}
# Scritto solo dall'harness: decide se una fase è superata.
HARNESS_ARTIFACTS = {"checks.json", "importance.json", "decision.json"}
QUERY_TIMEOUT_S = 20.0
COMPACT_MARK = "[abbreviato] "  # marca del contesto compattato dal loop (loop.py)
MAX_SCRIPT_S = 300
ROWS_PER_EXTRA_SECOND = 500  # misurato in R5: foresta in CV ~1,5 s ogni 1.000 righe di train
CELLS_PER_EXTRA_SECOND = 50_000  # R5.6: 20.000 × 500 colonne, foresta in CV in 145 s


def script_seconds(run: Run, requested: int) -> int:
    """Il tempo di uno script lo decide il codice in base ai dati, non solo l'agente."""
    profile = load_profile(run)
    if profile is not None:
        rows, columns = profile.rows, profile.columns
    elif (ingest := load_ingest(run)) is not None and ingest.rows:
        # Profilo fallito (in R5.6 per memoria): non si scende ai 60 s chiesti su 120.000 righe.
        rows, columns = ingest.rows, 1
    else:
        return requested
    by_rows = rows // ROWS_PER_EXTRA_SECOND
    by_cells = rows * columns // CELLS_PER_EXTRA_SECOND  # le tabelle larghe
    return min(MAX_SCRIPT_S, max(requested, 60 + max(by_rows, by_cells)))


def agent_seconds(run: Run, spec_seconds: int) -> int:
    """Il tempo di un agente: almeno due esecuzioni dello script più lungo e i suoi step (R5.6)."""
    return max(spec_seconds, 2 * script_seconds(run, 0) + 120)


class ReadFileArgs(BaseModel):
    path: str = Field(description="Percorso relativo alla radice del run, es. input/dati.csv")
    offset: int = Field(0, ge=0, description="Indice della prima riga da leggere (0 = inizio)")
    limit: int = Field(200, gt=0, le=2000, description="Numero massimo di righe da leggere")


class WriteFileArgs(BaseModel):
    path: str = Field(description="Percorso relativo, deve stare in artifacts/ o scripts/")
    content: str = Field(
        max_length=MAX_WRITE_CHARS, description="Contenuto testuale completo del file (sovrascrive)"
    )


class ListFilesArgs(BaseModel):
    path: str = Field(".", description="Cartella da elencare, relativa alla radice del run")


class RunPythonArgs(BaseModel):
    path: str = Field(
        description="Script da eseguire, deve stare in scripts/, es. scripts/profilo.py"
    )
    timeout_s: int = Field(60, gt=0, le=300, description="Tempo massimo in secondi")


class QueryDuckdbArgs(BaseModel):
    sql: str = Field(description="Una sola istruzione SELECT (anche WITH, SUMMARIZE, DESCRIBE)")
    max_rows: int = Field(50, gt=0, le=500, description="Righe massime restituite")


class ToolError(Exception):
    """Fallimento atteso di un tool: il messaggio torna al modello e il tool risulta in errore."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Run, BaseModel], str]

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.args_model.model_json_schema(),
        )


class UnknownToolError(KeyError):
    pass


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool già registrato: {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> set[str]:
        return set(self._tools)

    def subset(self, names: list[str]) -> "ToolRegistry":
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise UnknownToolError(f"tool sconosciuti: {', '.join(missing)}")
        return ToolRegistry(self._tools[n] for n in names)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def execute(self, name: str, args: dict, run: Run, call_id: str = "") -> ToolResult:
        def error(msg: str) -> ToolResult:
            return ToolResult(call_id=call_id, content=msg, is_error=True)

        tool = self._tools.get(name)
        if tool is None:
            return error(f"tool sconosciuto: {name}. Disponibili: {', '.join(sorted(self._tools))}")
        if INVALID_ARGS_KEY in args:
            raw = str(args[INVALID_ARGS_KEY])[:200]
            return error(f"gli argomenti di {name} non sono un oggetto JSON valido: {raw}")
        try:
            parsed = tool.args_model.model_validate(args)
        except ValidationError as e:
            detail = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            return error(f"argomenti non validi per {name}: {detail}")
        try:
            return ToolResult(call_id=call_id, content=tool.fn(run, parsed))
        except ToolError as e:
            return error(str(e))
        except Exception as e:  # confine tool/modello: ogni errore torna al modello come risultato
            return error(f"{type(e).__name__}: {e}")


def _regular_file(run: Run, rel: str):
    """Percorso risolto di un file regolare: una FIFO o un device bloccherebbero l'harness."""
    target = run.resolve(rel, write=False)
    if not stat.S_ISREG(target.stat().st_mode):
        raise ToolError(f"{rel} non è un file regolare")
    return target


def _read_file(run: Run, a: ReadFileArgs) -> str:
    target = _regular_file(run, a.path)
    size = target.stat().st_size
    if size > MAX_READ_FILE_BYTES:
        raise ToolError(
            f"{a.path} è troppo grande per read_file ({size} byte): usa query_duckdb o uno script"
        )
    out: list[str] = []
    chars, total, truncated = 0, 0, False
    # Riga per riga: in memoria solo le righe chieste, non il file intero.
    with target.open(encoding="utf-8", newline="") as f:
        for i, raw in enumerate(f):
            total = i + 1
            if i < a.offset or len(out) >= a.limit or truncated:
                continue
            line = raw.rstrip("\r\n")
            if out and chars + len(line) + 1 > MAX_READ_CHARS:
                truncated = True
                continue
            out.append(line)
            chars += len(line) + 1
    if total == 0:
        return f"[{a.path}: file vuoto]"
    if a.offset >= total:
        raise ValueError(f"offset {a.offset} oltre la fine del file ({total} righe)")
    end = a.offset + len(out)
    header = f"[{a.path}: righe {a.offset}-{end - 1} di {total}"
    if end < total:
        header += f"; ne restano {total - end}, richiama con offset={end}"
    # Una singola riga più lunga del tetto viene troncata, dichiarandolo.
    body = "\n".join(out)
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS]
        header += "; riga troncata"
    return header + "]\n" + body


def _write_file(run: Run, a: WriteFileArgs) -> str:
    target = run.resolve(a.path, write=True)
    if target.parent == run.artifacts_dir.resolve():
        if target.name in SCRIPT_ONLY_ARTIFACTS:
            raise ToolError(
                f"{target.name} lo scrive solo uno script eseguito con run_python: i numeri "
                "devono venire dal codice, non da te"
            )
        if target.name in HARNESS_ARTIFACTS:
            raise ToolError(f"{target.name} è scritto solo dall'harness")
    if target.exists() and not target.is_file():
        raise ToolError(f"{a.path} esiste e non è un file regolare")
    if a.content.startswith(COMPACT_MARK):
        raise ToolError(
            "il contenuto è una nota di contesto abbreviato, non un file: se lo hai già scritto ed "
            "eseguito vai avanti con il passo successivo, altrimenti scrivi il contenuto completo"
        )
    # Un modello piccolo che ha perso il contesto riscrive lo stesso file in ciclo: glielo si dice.
    if target.is_file() and target.read_text(encoding="utf-8", errors="replace") == a.content:
        return (
            f"nessuna modifica: {a.path} ha già esattamente questo contenuto. Se lo hai già "
            "eseguito, il risultato non cambia: usa quello e vai avanti."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(a.content, encoding="utf-8")
    return f"scritti {len(a.content)} caratteri in {a.path}"


def _list_files(run: Run, a: ListFilesArgs) -> str:
    target = run.resolve(a.path, write=False)
    if not target.is_dir():
        raise NotADirectoryError(f"{a.path} non è una cartella")
    entries = [
        f"{p.name}/" if p.is_dir() else f"{p.name} ({p.lstat().st_size} byte)"
        for p in sorted(target.iterdir())
    ]
    return "\n".join(entries) or "(cartella vuota)"


def swallowed_exceptions(source: str) -> list[int]:
    """Righe degli `except` il cui corpo non fa nulla (solo pass, continue o costanti)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # l'errore di sintassi emergerà all'esecuzione, con il suo messaggio

    def does_nothing(stmt: ast.stmt) -> bool:
        is_const = isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        return isinstance(stmt, ast.Pass | ast.Continue) or is_const

    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.ExceptHandler) and all(does_nothing(s) for s in n.body)
    ]


def _run_python(run: Run, a: RunPythonArgs) -> str:
    script = run.resolve(a.path, write=False)
    if not script.is_relative_to(run.scripts_dir.resolve()):
        raise ToolError("lo script deve stare in scripts/ (scrivilo prima con write_file)")
    if not script.is_file():
        raise ToolError(f"script non trovato: {a.path}")
    # Un errore inghiottito rende falso un controllo: lo si vieta nel codice, non solo nel prompt.
    lines = swallowed_exceptions(script.read_text(encoding="utf-8"))
    if lines:
        raise ToolError(
            f"script rifiutato, non eseguito: alle righe {lines} un `except` nasconde l'errore "
            "(solo pass/continue). Stampa l'errore o lascialo propagare, poi riprova."
        )
    if run.disk_usage() > MAX_RUN_BYTES:
        raise ToolError("spazio del run esaurito: nessuno script può più essere eseguito")
    # stdout e stderr insieme restano sotto il tetto: metà ciascuno.
    seconds = script_seconds(run, a.timeout_s)
    run.log("script_start", script=a.path, timeout_s=seconds)  # la vista dal vivo (PIANO_CLI)
    res = sandbox_run_python(script, run.root, seconds, max_output_chars=MAX_RESULT_CHARS // 2)
    run.log(
        "script_run",
        script=a.path,
        exit_code=res.exit_code,
        timed_out=res.timed_out,
        timeout_s=seconds,
        duration_s=round(res.duration_s, 3),
        peak_memory_mb=res.peak_memory_mb,
        memory_exceeded=res.memory_exceeded,
    )
    if res.memory_exceeded:
        head = (f"[MEMORIA oltre {MAX_MEMORY_MB} MB: processo terminato] Leggi meno colonne "
                "o meno righe alla volta.")  # fmt: skip
    elif res.timed_out:
        head = f"[TIMEOUT dopo {seconds}s: processo terminato]"
    else:
        head = f"[exit_code={res.exit_code}, durata {res.duration_s:.1f}s]"
    parts = [head, "--- stdout ---", res.stdout]
    if res.stderr:
        parts += ["--- stderr ---", res.stderr]
    text = "\n".join(parts)
    if res.timed_out or res.memory_exceeded or res.exit_code != 0:
        raise ToolError(text)
    if run.disk_usage() > MAX_RUN_BYTES:
        raise ToolError(f"{text}\n[limite di spazio del run superato da questo script]")
    return text


def _view_name(path: Path) -> str:
    name = re.sub(r"\W", "_", path.stem)
    return name if not name[0].isdigit() else f"t_{name}"


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _query_duckdb(run: Run, a: QueryDuckdbArgs) -> str:
    con = duckdb.connect(":memory:")
    try:
        views: list[str] = []
        readers = {
            ".csv": csv_view_sql,
            ".parquet": lambda f: f"read_parquet({_sql_quote(str(f))})",
        }
        for folder in (run.input_dir, run.artifacts_dir):  # input/ vince in caso di nomi uguali
            for f in sorted(folder.iterdir()):
                name = _view_name(f)
                is_plain = f.is_file() and not f.is_symlink()  # niente FIFO né symlink
                if is_plain and f.suffix in readers and name not in views:
                    source = readers[f.suffix](f)  # CSV letti come pandas: stessi tipi e mancanti
                    con.execute(f'CREATE VIEW "{name}" AS SELECT * FROM {source}')
                    views.append(name)
        # Create le viste, si chiude l'accesso esterno: la query vede solo input/ e artifacts/,
        # non può scrivere né cambiare queste impostazioni.
        allowed = ", ".join(
            _sql_quote(str(d.resolve())) for d in (run.input_dir, run.artifacts_dir)
        )
        con.execute("SET memory_limit='1GB'")
        con.execute(f"SET allowed_directories=[{allowed}]")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        statements = con.extract_statements(a.sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ToolError(
                "è ammessa una sola istruzione di sola lettura (SELECT, WITH, SUMMARIZE)"
            )
        timer = threading.Timer(QUERY_TIMEOUT_S, con.interrupt)
        timer.start()
        try:
            cur = con.execute(a.sql)
            columns = [d[0] for d in cur.description]
            rows = cur.fetchmany(a.max_rows + 1)
        finally:
            timer.cancel()
    except duckdb.InterruptException as e:
        raise ToolError(f"query interrotta: oltre {QUERY_TIMEOUT_S:g} secondi") from e
    except duckdb.Error as e:
        raise ToolError(f"{type(e).__name__}: {e}") from e
    finally:
        con.close()
    shown = rows[: a.max_rows]
    header = f"[viste disponibili: {', '.join(views) or 'nessuna'}; righe mostrate: {len(shown)}"
    header += f", altre omesse (max_rows={a.max_rows})]" if len(rows) > a.max_rows else "]"
    body = "\n".join(["\t".join(columns)] + ["\t".join(str(v) for v in r) for r in shown])
    if len(body) > MAX_QUERY_CHARS:
        body = body[:MAX_QUERY_CHARS] + "\n...[output troncato]"
    return header + "\n" + body


def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            Tool(
                "read_file",
                "Legge righe di un file di testo. Restituisce un'intestazione con l'intervallo "
                "letto e il numero totale di righe: se il file è più lungo, richiama con offset.",
                ReadFileArgs,
                _read_file,
            ),
            Tool(
                "write_file",
                "Scrive (sovrascrivendo) un file di testo. Solo in artifacts/ e scripts/.",
                WriteFileArgs,
                _write_file,
            ),
            Tool(
                "run_python",
                "Esegue in sandbox uno script Python già scritto in scripts/ (cartella di lavoro = "
                "radice del run, senza rete, scrittura solo in artifacts/ e scripts/). Usa print() "
                "per i risultati. Se lo script fallisce ricevi traceback e output.",
                RunPythonArgs,
                _run_python,
            ),
            Tool(
                "query_duckdb",
                "Esegue una query SQL di sola lettura (DuckDB) sui file CSV e parquet di input/ e "
                "artifacts/, esposti come viste con il nome del file senza estensione.",
                QueryDuckdbArgs,
                _query_duckdb,
            ),
            Tool(
                "list_files",
                "Elenca i file di una cartella del run, con la dimensione in byte.",
                ListFilesArgs,
                _list_files,
            ),
        ]
    )
