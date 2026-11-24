"""La procedura "Nuova analisi" senza schermo: file, colonne, problema, obiettivo, argomenti.

Nessuna regola nuova: le metriche sono quelle di `schemas.METRIC_FOR`, e l'obiettivo usa le parole
che il codice di AF.1 già legge (`goal_numbers`, "F1"). Il percorso del CSV non entra mai in SQL:
DuckDB lo legge con la sua API Python, e i nomi delle colonne vanno tra virgolette. Dei valori di
una colonna si mostrano solo quelli di una classe (al massimo 20 diversi), con i conteggi: email,
nomi e codici non compaiono mai. Piano: docs/PIANO_APP.md, sezione 5.
"""

import csv
import math
import os
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from harness.pii import NAMES, normalize_name
from harness.schemas import DataSpec
from harness.text import printable

MAX_CLASSES = 20
TOP = 5
EXACT_BATCH = 200  # colonne per query nel conteggio esatto
# Colonne personali (R4) riconosciute dal nome: se ne dice quanti valori hanno, mai quali. Età e
# sesso sono quasi-identificatori e dicono cosa contiene la colonna: i loro valori restano visibili.
PERSONAL = frozenset().union(*(v for k, v in NAMES.items() if k not in ("eta", "sesso")))
NUMBER_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
                "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DECIMAL")  # fmt: skip
WORDS = {2: "due", 3: "tre", 4: "quattro", 5: "cinque", 6: "sei", 7: "sette", 8: "otto", 9: "nove",
         10: "dieci", 11: "undici", 12: "dodici", 13: "tredici", 14: "quattordici",
         15: "quindici", 16: "sedici", 17: "diciassette", 18: "diciotto", 19: "diciannove",
         20: "venti"}  # fmt: skip


COLUMNS_SHOWN = 12
HEADER_BYTES = 64 * 1024


def clean_path(text: str) -> Path:
    """Il percorso come arriva trascinando un file nel Terminale: tra apici o con `\\ `."""
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return Path(text.replace("\\ ", " ")).expanduser()


def columns_line(path: Path) -> str:
    """Quante colonne e i primi nomi, dalla prima riga."""
    with path.open("rb") as f:
        head = f.read(HEADER_BYTES).decode("utf-8", errors="replace")
    first = head.splitlines()[0] if head else ""
    try:
        dialect = csv.Sniffer().sniff(first, delimiters=",;\t|")
        names = next(csv.reader([first], dialect))
    except (csv.Error, StopIteration):
        names = first.split(",")
    shown = ", ".join(printable(n.strip()) for n in names[:COLUMNS_SHOWN])
    more = ", …" if len(names) > COLUMNS_SHOWN else ""
    return f"{len(names)} colonne: {shown}{more}"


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
    exact: bool = True  # False per i file grandi: valori da chiedere a parte con `summarize`
    counted: bool = True  # False se `distinct` è la stima di SUMMARIZE (colonne con molti valori)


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


def _personal(name: str) -> bool:
    return normalize_name(name) in PERSONAL


def _number(value: object) -> float | None:
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def summarize_all(path: Path, big: bool = False) -> list[Column] | None:
    """Tutte le colonne in una passata: tipi e min/max con SUMMARIZE, valori come testo.

    I valori si leggono come testo (`all_varchar`): DuckDB riconoscerebbe yes/no come vero/falso, e
    l'obiettivo direbbe "True" al posto di "yes". Sotto i 50 MB il file sta in memoria e i conteggi
    sono esatti; sopra, solo il riassunto stimato, e i valori della colonna scelta con `summarize`.
    """
    try:
        con = duckdb.connect()
        typed = con.read_csv(str(path))
        typed.create_view("t") if big else typed.to_table("t")
        stats = con.sql("SUMMARIZE t").fetchall()
        cols = [Column(name=str(name), kind=_kind(str(kind)), distinct=int(approx or 0),
                       low=_number(low) if _kind(str(kind)) == "number" else None,
                       high=_number(high) if _kind(str(kind)) == "number" else None, exact=not big,
                       counted=False)
                for name, kind, low, high, approx, *_ in stats]  # fmt: skip
        if big:
            return cols
        con.read_csv(str(path), all_varchar=True).to_table("v")
        # Conteggio esatto solo dove la stima dice "forse una classe", a blocchi: con 2.001 colonne
        # una query unica esaurisce la memoria (misurato su too_wide.csv).
        maybe = [c for c in cols if c.distinct <= 2 * MAX_CLASSES]
        for c in cols:
            c.counted = c.distinct <= 2 * MAX_CLASSES
        for i in range(0, len(maybe), EXACT_BATCH):
            batch = maybe[i : i + EXACT_BATCH]
            sql = ", ".join(f"count(DISTINCT {_quote(c.name)})" for c in batch)
            for c, n in zip(batch, con.sql(f"SELECT {sql} FROM v").fetchall()[0], strict=True):
                c.distinct = int(n)
        for c in maybe:
            if 0 < c.distinct <= MAX_CLASSES and not _personal(c.name):
                q = _quote(c.name)
                sql = (f"SELECT {q}, count(*) AS n FROM v WHERE {q} IS NOT NULL "
                       f"GROUP BY {q} ORDER BY n DESC, {q} LIMIT {TOP}")  # fmt: skip
                c.top = [(str(v), int(k)) for v, k in con.sql(sql).fetchall()]
        return cols
    except (duckdb.Error, OSError, ValueError):
        return None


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
    text = con.read_csv(str(path), all_varchar=True)  # yes/no restano parole, non True/False
    col.distinct = int(text.aggregate(f"count(DISTINCT {q})").fetchall()[0][0])
    if col.distinct <= MAX_CLASSES and not _personal(name):
        rows = text.filter(f"{q} IS NOT NULL").aggregate(f"{q} AS v, count(*) AS n", group_expr=q)
        col.top = [(str(v), int(n)) for v, n in rows.order("n DESC, v").limit(TOP).fetchall()]
    if kind == "number":
        low, high = rel.aggregate(f"min({q}), max({q})").fetchall()[0]
        col.low, col.high = _number(low), _number(high)
    return col


KNOWN_SHOWN = 8  # colonne mostrate nel passo "note prima dell'esito?"
SAMPLE_ROWS = 50_000


def association(path: Path, target: str, kind: str, positive: str | None,
                limit: int = KNOWN_SHOWN) -> list[tuple[str, str, float]]:  # fmt: skip
    """Le colonne più legate all'esito, con la misura del controllo del leakage (KDD-20).

    Su un campione: valori letti come testo (yes resta yes), poi i numeri tornano numeri.
    """
    from harness.checks import leakage_values  # sklearn e scipy solo quando servono

    con = duckdb.connect()
    con.read_csv(str(path), all_varchar=True).create_view("t")
    df = con.sql(f"SELECT * FROM t USING SAMPLE {SAMPLE_ROWS} ROWS (reservoir, 42)").df()
    for col in df.columns.drop(target):
        numbers = pd.to_numeric(df[col], errors="coerce")
        if numbers.notna().sum() >= 0.95 * df[col].notna().sum():
            df[col] = numbers
    df = df.dropna(subset=[target])
    if kind == "regression":
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df.dropna(subset=[target])
    values = leakage_values(
        df, target, kind == "regression", positive if kind == "binary" else None
    )
    return sorted(values, key=lambda v: _strength(v[1], v[2]), reverse=True)[:limit]


def _strength(method: str, value: float) -> float:
    """Su una scala sola, da 0 (nessun legame) a 1: l'AUC di una colonna parte da 0,5."""
    return 2 * (value - 0.5) if method == "single_feature_auc" else value


def problem_of(col: Column) -> str:
    """binary, multiclass, regression; unsupported se non è né una classe né un numero."""
    if col.distinct == 2:
        return "binary"
    if 3 <= col.distinct <= MAX_CLASSES:
        return "multiclass"
    if col.kind == "number" and col.distinct > MAX_CLASSES:
        return "regression"
    return "unsupported"


def number_text(x: float) -> str:
    """Per intero, senza esponente: AF.1 non riconosce 1.5e+06 come 1500000."""
    text = format(Decimal(repr(float(x))).normalize(), "f")
    return text.removesuffix(".0") if "." in text else text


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
    goal += (f", soglia {number_text(threshold)}" if threshold is not None else "") + "."
    if kind != "binary":  # a chi dare l'allarme ha senso solo con due classi
        return goal
    if decision == "f1":
        goal += " Per scegliere a chi dare l'allarme usa il massimo F1."
    elif decision == "costs" and costs:
        goal += (f" Un falso allarme costa {number_text(costs[0])}, un caso mancato "
                 f"{number_text(costs[1])}.")  # fmt: skip
    return goal


def run_args(data: Path, goal: str, spec: DataSpec | None) -> tuple[list[str], Path | None]:
    """Gli argomenti di `cli.py run`; con dichiarazioni anche il file --spec temporaneo."""
    argv = ["run", "--data", str(data), f"--goal={goal}"]  # anche un obiettivo che inizia con "-"
    if spec is None:
        return argv, None
    fd, name = tempfile.mkstemp(prefix="kdd-spec-", suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(spec.model_dump(exclude_defaults=True), f, allow_unicode=True)
    return [*argv, "--spec", name], Path(name)
