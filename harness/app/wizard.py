"""La procedura "Nuova analisi" senza schermo: file, colonne, problema, obiettivo, argomenti.

Nessuna regola nuova: le metriche sono quelle di `schemas.METRIC_FOR`, e l'obiettivo usa le parole
che il codice di AF.1 già legge (`goal_numbers`, "F1"). Il percorso del CSV non entra mai in SQL:
DuckDB lo legge con la sua API Python, e i nomi delle colonne vanno tra virgolette. Dei valori di
una colonna si mostrano solo quelli di una classe (al massimo 20 diversi), con i conteggi: email,
nomi e codici non compaiono mai. Piano: docs/PIANO_APP.md, sezione 5.
"""

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import yaml

from harness.guided import columns_line
from harness.schemas import DataSpec

MAX_CLASSES = 20
TOP = 5
NUMBER_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
                "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DECIMAL")  # fmt: skip
WORDS = {2: "due", 3: "tre", 4: "quattro", 5: "cinque", 6: "sei", 7: "sette", 8: "otto", 9: "nove",
         10: "dieci", 11: "undici", 12: "dodici", 13: "tredici", 14: "quattordici",
         15: "quindici", 16: "sedici", 17: "diciassette", 18: "diciotto", 19: "diciannove",
         20: "venti"}  # fmt: skip


@dataclass
class CsvFile:
    path: Path
    size: int
    columns: int


@dataclass
class Column:
    name: str
    kind: str  # "number" o "text"
    distinct: int = 0
    top: list[tuple[str, int]] = field(default_factory=list)  # solo se distinct <= MAX_CLASSES
    low: float | None = None
    high: float | None = None


def csv_files(dirs: list[Path], limit: int = 20) -> list[CsvFile]:
    """I CSV delle cartelle (non ricorsivo), dal più recente."""
    found: dict[Path, os.stat_result] = {}
    for folder in dirs:
        try:
            for p in folder.iterdir():
                if p.suffix.lower() == ".csv" and p.is_file():
                    found[p.resolve()] = p.stat()
        except OSError:
            continue
    newest = sorted(found, key=lambda p: found[p].st_mtime, reverse=True)[:limit]
    out = []
    for p in newest:
        try:
            n = int(columns_line(p).split(" ", 1)[0])
        except (OSError, ValueError):
            n = 0
        out.append(CsvFile(path=p, size=found[p].st_size, columns=n))
    return out


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _kind(type_name: str) -> str:
    return "number" if type_name.upper().startswith(NUMBER_TYPES) else "text"


def columns(path: Path) -> list[Column] | None:
    """Nomi e tipi delle colonne; None se DuckDB non legge il file (l'ingresso dirà cosa serve)."""
    try:
        rel = duckdb.connect().read_csv(str(path))
        return [Column(name=n, kind=_kind(str(t))) for n, t in zip(rel.columns, rel.types,
                                                                    strict=True)]  # fmt: skip
    except (duckdb.Error, OSError, ValueError):
        return None


def summarize(path: Path, name: str) -> Column:
    """Il riassunto di una colonna: valori distinti, i più frequenti se è una classe, min e max."""
    con = duckdb.connect()
    rel = con.read_csv(str(path))
    kind = _kind(str(dict(zip(rel.columns, rel.types, strict=True))[name]))
    col = Column(name=name, kind=kind)
    q = _quote(name)
    col.distinct = int(rel.aggregate(f"count(DISTINCT {q})").fetchall()[0][0])
    if col.distinct <= MAX_CLASSES:
        rows = rel.aggregate(f"{q} AS v, count(*) AS n", group_expr=q).order("n DESC, v").limit(TOP)
        col.top = [(str(v), int(n)) for v, n in rows.fetchall() if v is not None]
    if kind == "number":
        low, high = rel.aggregate(f"min({q}), max({q})").fetchall()[0]
        col.low, col.high = low, high
    return col


def problem_of(col: Column) -> str:
    """binary, multiclass, regression; unsupported se non è né una classe né un numero."""
    if col.distinct == 2:
        return "binary"
    if 3 <= col.distinct <= MAX_CLASSES:
        return "multiclass"
    if col.kind == "number" and col.distinct > MAX_CLASSES:
        return "regression"
    return "unsupported"


def _num(x: float) -> str:
    return f"{x:g}"


def compose_goal(
    target: str,
    kind: str,
    positive: str | None = None,
    threshold: float | None = None,
    decision: str | None = None,
    costs: tuple[float, float] | None = None,
    classes: int | None = None,
) -> str:
    """L'obiettivo con le parole che AF.1 legge: i soli numeri sono soglia e costi."""
    if kind == "binary":
        goal = f"Prevedi {target} = {positive}. Metrica ROC-AUC"
    elif kind == "multiclass":
        goal = f"Prevedi {target} ({WORDS.get(classes or 0, 'più')} classi). Metrica F1 macro"
    else:
        goal = f"Prevedi {target} (un numero). Metrica R²"
    goal += (f", soglia {_num(threshold)}" if threshold is not None else "") + "."
    if decision == "f1":
        goal += " Per scegliere a chi dare l'allarme usa il massimo F1."
    elif decision == "costs" and costs:
        goal += f" Un falso allarme costa {_num(costs[0])}, un caso mancato {_num(costs[1])}."
    return goal


def run_args(data: Path, goal: str, spec: DataSpec | None) -> tuple[list[str], Path | None]:
    """Gli argomenti di `cli.py run`; con dichiarazioni anche il file --spec temporaneo."""
    argv = ["run", "--data", str(data), "--goal", goal]
    if spec is None:
        return argv, None
    fd, name = tempfile.mkstemp(prefix="kdd-spec-", suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(spec.model_dump(exclude_defaults=True), f, allow_unicode=True)
    return [*argv, "--spec", name], Path(name)
