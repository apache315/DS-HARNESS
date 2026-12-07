"""Profilo dei dati calcolato dal codice, prima del lavoro degli agenti (data understanding, R5.1).

Il profilo lo scrive l'harness in `profile.json`, nella radice del run, dove gli agenti non possono
scrivere. Due usi: un riassunto di pochi numeri nel task degli agenti (mai valori di cella: possono
contenere istruzioni) e le tabelle e i grafici del report. I numeri li calcola DuckDB, leggendo i
mancanti come pandas, così coincidono con quelli che vedono gli script degli agenti.
Interfaccia: `ensure_profile(run)`, `add_target(run, brief)`, `load_profile(run)`, `summary(p)`.
"""

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from harness.checks import MAX_UNIQUE_SHARE, leakage_values
from harness.ingest import csv_view_sql, load_ingest
from harness.run import Run
from harness.schemas import (
    Association,
    Brief,
    ColumnProfile,
    DataProfile,
    TargetProfile,
    strength,
)

PROFILE_FILE = "profile.json"
SUMMARY_CHARS = 1500
COLUMNS_PER_QUERY = 50  # su 500 colonne una sola query supera 1 GB di memoria (misurato in R5)
MAX_CLASSES_SHOWN = 20
# Il piano chiede 30 casi per classe; 34 perché con il 30% di test restino almeno 10 casi nel test.
MIN_CLASS_CASES = 34
MIN_REPEATED = 30  # valori ripetuti oltre i quali una colonna sembra un'entità
# Regressione: il target varia dentro l'entità, quindi non si chiede più che sia costante, ma che la
# colonna ne spieghi metà (eta² corretto per il numero di gruppi) con gruppi piccoli. BaitBench t01
# vale 0,79-0,81 su 20 seed con 4 righe per entità; sui benchmark le colonne senza vere ripetizioni
# stanno sotto 0,45.
MIN_ENTITY_ETA2 = 0.5
MAX_ENTITY_ROWS = 20  # righe medie per valore: oltre sono categorie (marca, città), non entità
MAX_ENTITY_SPEARMAN = 0.5  # una colonna numerica ordinata col target è una feature, non un id
INTEGER_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT")
NUMERIC_TYPES = (*INTEGER_TYPES, *("U" + t for t in INTEGER_TYPES), "FLOAT", "DOUBLE", "DECIMAL")
DATE_TYPES = ("DATE", "TIME", "TIMESTAMP")
SHORT_KIND = {
    "numeric": "num", "categorical": "cat", "text": "testo", "date": "data",
    "constant": "costante", "empty": "vuota",
}  # fmt: skip


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def input_csv(run: Run) -> Path | None:
    return next(iter(sorted(run.input_dir.glob("*.csv"))), None)


def _kind(typ: str, rows: int, present: int, distinct: int) -> str:
    if present == 0:
        return "empty"
    if distinct == 1:
        return "constant"
    if typ.startswith(NUMERIC_TYPES):
        return "numeric"
    if typ.startswith(DATE_TYPES):
        return "date"
    if typ == "VARCHAR" and distinct > MAX_UNIQUE_SHARE * rows:
        return "text"
    return "categorical"


def _duplicates(csv: Path) -> int:
    """Righe identiche a una precedente, a blocchi: `SELECT DISTINCT *` su 500 colonne esauriva la
    memoria. Un hash di 64 bit per riga (collisioni trascurabili)."""
    seen: set[int] = set()
    total = 0
    for chunk in pd.read_csv(csv, dtype=str, keep_default_na=False, na_filter=False,
                             chunksize=50_000):  # fmt: skip
        hashes = pd.util.hash_pandas_object(chunk, index=False)
        total += len(hashes)
        seen.update(hashes.tolist())
    return total - len(seen)


def build_profile(csv: Path) -> DataProfile:
    """Righe, duplicati e, per colonna, tipo, mancanti, distinti e quartili delle numeriche."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET memory_limit='2GB'")
        # Un buffer per thread: con 500 colonne e tutti i core la lettura del CSV esauriva i 2 GB
        # (R5.6, tabella IEEE dell'utente, 120.000 × 433); con 2 thread il profilo resta in 8 s.
        con.execute("SET threads=2")
        con.execute("SET preserve_insertion_order=false")
        con.execute(f"CREATE VIEW t AS SELECT * FROM {csv_view_sql(csv)}")
        described = [(r[0], r[1]) for r in con.execute("DESCRIBE t").fetchall()]
        rows = con.execute("SELECT count(*) FROM t").fetchone()[0]
        duplicates = _duplicates(csv)
        columns = []
        for start in range(0, len(described), COLUMNS_PER_QUERY):
            block = described[start : start + COLUMNS_PER_QUERY]
            exprs = []
            for name, typ in block:
                c = _ident(name)
                exprs += [f"count({c})", f"count(DISTINCT {c})"]
                if typ.startswith(NUMERIC_TYPES):
                    exprs += [
                        f"min({c})::DOUBLE",
                        f"quantile_cont({c}::DOUBLE, [0.25, 0.5, 0.75])",
                        f"max({c})::DOUBLE",
                    ]
            values = iter(con.execute("SELECT " + ", ".join(exprs) + " FROM t").fetchone())
            for name, typ in block:
                present, distinct = next(values), next(values)
                stats: dict[str, float | None] = {}
                if typ.startswith(NUMERIC_TYPES):
                    low, quartiles, high = next(values), next(values), next(values)
                    q25, med, q75 = quartiles or (None, None, None)
                    stats = {"min": low, "q25": q25, "median": med, "q75": q75, "max": high}
                columns.append(
                    ColumnProfile(
                        name=name, duckdb_type=typ, kind=_kind(typ, rows, present, distinct),
                        missing=rows - present, distinct=distinct, **stats,
                    )
                )  # fmt: skip
    finally:
        con.close()
    return DataProfile(
        file=csv.name,
        rows=rows,
        columns=len(columns),
        duplicates=duplicates,
        column_profiles=columns,
        warnings=_warnings(duplicates, columns),
    )


def _warnings(duplicates: int, columns: list[ColumnProfile]) -> list[str]:
    out = [f"{duplicates} righe duplicate esatte"] if duplicates else []
    groups = {
        "constant": "colonne costanti (nessuna informazione)",
        "empty": "colonne vuote",
        "text": "testo con più della metà dei valori distinti (identificativi o note, non "
        "codificabili come categorie)",
    }
    for kind, label in groups.items():
        names = [c.name for c in columns if c.kind == kind]
        if names:
            out.append(f"{label}: {', '.join(names)}")
    return out


def add_target(profile: DataProfile, csv: Path, brief: Brief) -> DataProfile:
    """Dopo il brief: righe per classe (o istogramma) e associazione di ogni colonna col target."""
    df = pd.read_csv(csv)
    if brief.target not in df.columns or brief.task_type not in ("classification", "regression"):
        return profile.model_copy(update={"target": None})
    df = df[df[brief.target].notna()]
    regression = brief.task_type == "regression"
    y = df[brief.target]
    counts, histogram = {}, []
    if regression:
        values = pd.to_numeric(y, errors="coerce").dropna()
        if len(values):
            n, edges = np.histogram(values, bins=10)
            bins = zip(edges, edges[1:], n, strict=False)
            histogram = [(float(a), float(b), int(k)) for a, b, k in bins]
    else:
        top = y.astype(str).value_counts().head(MAX_CLASSES_SHOWN)
        counts = {str(k): int(v) for k, v in top.items()}
    positive = brief.positive_class if not regression else None
    values = leakage_values(df, brief.target, regression, positive) if y.nunique() > 1 else []
    association = sorted(
        (Association(column=c, method=m, value=v) for c, m, v in values),
        key=lambda a: strength(a.method, a.value),
        reverse=True,
    )
    target = TargetProfile(
        name=brief.target,
        task_type=brief.task_type,
        counts=counts,
        histogram=histogram,
        association=association,
        repeated_entity=repeated_entities(df, brief.target, regression),
    )
    return profile.model_copy(update={"target": target})


def repeated_entities(df: pd.DataFrame, target: str, regression: bool = False) -> list[str]:
    """Colonne in cui almeno MIN_REPEATED valori tornano in più righe e coprono metà delle righe: il
    segno di una tabella figlia unita a mano (piano 2.5) o di righe della stessa entità.

    Classificazione: il target è sempre lo stesso dentro ogni valore. Regressione: la colonna
    spiega almeno MIN_ENTITY_ETA2 del target con gruppi piccoli (`_entity_like`)."""
    found = []
    for col in df.columns:
        if col == target:
            continue
        groups = df.groupby(col, dropna=True)[target].agg(["size", "nunique"])
        repeated = groups[groups["size"] > 1]
        if len(repeated) < MIN_REPEATED or repeated["size"].sum() < len(df) / 2:
            continue
        if regression:
            if _entity_like(df, col, target):
                found.append(str(col))
        elif (repeated["nunique"] == 1).all():
            found.append(str(col))
    return found


def _entity_like(df: pd.DataFrame, col: str, target: str) -> bool:
    y = pd.to_numeric(df[target], errors="coerce")
    x = df[col]
    mask = y.notna() & x.notna()
    y, x = y[mask], x[mask]
    n, groups = len(y), y.groupby(x)
    k = groups.ngroups
    total = float(((y - y.mean()) ** 2).sum())
    if k >= n or total == 0 or n / k > MAX_ENTITY_ROWS:
        return False
    between = float((groups.count() * (groups.mean() - y.mean()) ** 2).sum())
    eta2 = 1 - (1 - between / total) * (n - 1) / (n - k)
    if eta2 < MIN_ENTITY_ETA2:
        return False
    if pd.api.types.is_numeric_dtype(x):
        return abs(float(spearmanr(x, y).statistic)) < MAX_ENTITY_SPEARMAN
    return True


def load_profile(run: Run) -> DataProfile | None:
    path = run.root / PROFILE_FILE
    if not path.is_file():
        return None
    return DataProfile.model_validate_json(path.read_text(encoding="utf-8"))


def write_profile(run: Run, profile: DataProfile) -> None:
    (run.root / PROFILE_FILE).write_text(profile.model_dump_json(indent=1), encoding="utf-8")


def ensure_profile(run: Run) -> DataProfile | None:
    """Il profilo del run, calcolato una volta; None se il CSV non si legge (errore nel log)."""
    existing = load_profile(run)
    if existing is not None:
        return existing
    csv = input_csv(run)
    if csv is None:
        return None
    try:
        profile = build_profile(csv)
    except duckdb.Error as e:
        run.log("profile_failed", error=str(e)[:300])
        return None
    ingest = load_ingest(run)
    if ingest is not None:
        profile = profile.model_copy(update={"ingest": ingest.actions})
    write_profile(run, profile)
    run.log("profile_written", rows=profile.rows, columns=profile.columns)
    return profile


def scarce_classes(csv: Path, brief: Brief) -> dict[str, int]:
    """Classi con meno di MIN_CLASS_CASES righe; nel binario la positiva contro tutte le altre."""
    if brief.task_type != "classification" or not brief.target:
        return {}
    df = pd.read_csv(csv, usecols=lambda c: c == brief.target)
    if brief.target not in df.columns:
        return {}
    y = df[brief.target].dropna().astype(str)
    if brief.positive_class is not None:
        positive = str(brief.positive_class)
        counts = {positive: int((y == positive).sum()), "le altre": int((y != positive).sum())}
    else:
        counts = {str(k): int(v) for k, v in y.value_counts().items()}
    return {k: n for k, n in counts.items() if n < MIN_CLASS_CASES}


def update_target(run: Run, brief: Brief) -> None:
    profile, csv = load_profile(run), input_csv(run)
    if profile is None or csv is None:
        return
    write_profile(run, add_target(profile, csv, brief))
    run.log("profile_target", target=brief.target)


def _clean(name: str) -> str:
    """Nome di colonna per il contesto di un agente: lettere, cifre e pochi segni, al più 40."""
    return re.sub(r"[^\w .\-]", "", name)[:40]


def summary(profile: DataProfile, limit: int = SUMMARY_CHARS) -> str:
    """I numeri del profilo in poche righe per il task di un agente. Nessun valore di cella."""
    cols = profile.column_profiles
    by_kind = {k: sum(c.kind == k for c in cols) for k in SHORT_KIND}
    kinds = ", ".join(f"{n} {SHORT_KIND[k]}" for k, n in by_kind.items() if n)
    missing = sorted((c for c in cols if c.missing), key=lambda c: -c.missing)
    lines = [
        f"- {profile.rows} righe, {profile.columns} colonne ({kinds})",
        f"- duplicati esatti: {profile.duplicates}",
        "- mancanti: "
        + (", ".join(f"{_clean(c.name)} {c.missing}" for c in missing[:5]) or "nessuno")
        + (f" e altre {len(missing) - 5} colonne" if len(missing) > 5 else ""),
    ]
    flagged = [c for c in cols if c.kind in ("constant", "empty", "text")]
    if flagged:
        lines.append(
            "- da non usare come feature: "
            + ", ".join(f"{_clean(c.name)} ({SHORT_KIND[c.kind]})" for c in flagged[:10])
            + (f" e altre {len(flagged) - 10}" if len(flagged) > 10 else "")
        )
    groups = {"excluded": "tolte", "handled": "convertite", "declared": "da verificare"}
    for outcome, word in groups.items():
        items = [f"{_clean(a.column)} ({a.label})" for a in profile.ingest
                 if a.outcome == outcome and a.column]  # fmt: skip
        if items:
            more = f" e altre {len(items) - 8}" if len(items) > 8 else ""
            lines.append(f"- dall'ingresso, {word}: {', '.join(items[:8])}{more}")
    t = profile.target
    if t and t.counts:
        n = sorted(t.counts.values(), reverse=True)
        lines.append(
            f"- target {_clean(t.name)}: {len(n)} classi, righe per classe {', '.join(map(str, n))}"
        )
    head = "PROFILO dei dati (calcolato dal codice; dettagli in profile.json):\n" + "\n".join(lines)
    listed, rest = [], len(cols)
    prefix = "\n- colonne: "
    for c in cols:
        item = f"{_clean(c.name)} ({SHORT_KIND[c.kind]})"
        tail = f" e altre {rest - 1}" if rest > 1 else ""
        if len(head) + len(prefix) + len(", ".join([*listed, item])) + len(tail) > limit:
            break
        listed.append(item)
        rest -= 1
    more = f" e altre {rest}" if rest else ""
    return head + prefix + ", ".join(listed) + more
