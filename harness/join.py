"""Unione dichiarata di più CSV (R5.5): una tabella di entità e tabelle figlie riassunte.

L'utente dichiara in un file YAML quale tabella ha una riga per entità (con il target) e quale
colonna di ogni tabella figlia punta alla sua chiave; il codice verifica l'unione e DuckDB aggrega
con un elenco fisso. Una tabella figlia con al più una riga per entità porta le sue colonne così
come sono (unione 1 a 1, KDD-45). Nessuna chiave trovata dal codice, nessun modello, un solo
livello: le catene (pagamenti -> ordini -> clienti) si fanno in due passaggi. Soglie:
`docs/decisions.md`.
"""

import json
import re
from pathlib import Path

import duckdb
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

JOIN_FILE = "join.json"  # il rapporto dell'unione dentro il run
MAX_ORPHAN_SHARE = 0.10  # oltre, la chiave dichiarata probabilmente non è quella giusta
NUMERIC = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
           "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DECIMAL")  # fmt: skip
DATES = ("DATE", "TIMESTAMP")


class JoinError(ValueError):
    """L'unione non torna: il messaggio dice cosa e cosa fare."""


class ChildSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    key: str  # la colonna che punta alla chiave delle entità
    time: str | None = None  # quando è avvenuta la riga


class JoinSpec(BaseModel):
    """Il file `unione.yaml`; i percorsi sono relativi alla sua cartella."""

    model_config = ConfigDict(extra="forbid")

    entities: str  # una riga per entità da prevedere, con il target
    key: str
    time: str | None = None  # il momento della previsione di ogni entità
    children: list[ChildSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _times(self) -> "JoinSpec":
        if any(c.time for c in self.children) and not self.time:
            raise ValueError("con la colonna del tempo delle tabelle figlie serve anche `time` "
                             "delle entità: il momento della previsione")  # fmt: skip
        return self


class ChildReport(BaseModel):
    file: str
    rows: int
    orphans: int  # righe senza un'entità
    used: int  # righe entrate negli aggregati
    columns: list[str]
    time_filtered: bool
    one_to_one: bool = False  # al più una riga per entità: colonne portate così come sono


class JoinReport(BaseModel):
    """Il rapporto dell'unione, accanto al CSV: `run` lo copia nel run e il report lo cita."""

    entities: str
    rows: int
    key: str
    children: list[ChildReport]
    notes: list[str] = []


def load_join_spec(path: Path) -> JoinSpec:
    try:
        return JoinSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except ValidationError as e:
        errors = (f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        raise JoinError("file di unione non valido: " + "; ".join(errors)) from None


def report_path(csv: Path) -> Path:
    return csv.with_name(csv.stem + ".join.json")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _kind(typ: str) -> str:
    base = typ.upper().split("(")[0]
    return "number" if base in NUMERIC else "date" if base.startswith(DATES) else "text"


def _load(con: duckdb.DuckDBPyConnection, view: str, path: Path) -> dict[str, str]:
    if not path.is_file():
        raise JoinError(f"file non trovato: {path}")
    try:
        rel = con.read_csv(str(path), header=True)
    except duckdb.Error as e:
        raise JoinError(f"{path.name} non si legge come CSV: {e}") from None
    rel.create_view(view)
    return {c: str(t) for c, t in zip(rel.columns, rel.types, strict=True)}


def _need(columns: dict[str, str], name: str | None, file: str) -> None:
    if name is not None and name not in columns:
        raise JoinError(f"{file}: la colonna {name!r} non c'è (contano maiuscole e spazi); "
                        f"colonne: {', '.join(columns)}")  # fmt: skip


def _time(con, view: str, col: str, typ: str, file: str) -> str:
    """L'espressione SQL del tempo; date illeggibili fermano l'unione."""
    expr = f"TRY_CAST({view}.{_q(col)} AS TIMESTAMP)"
    if _kind(typ) != "date":
        bad = con.execute(f"SELECT count(*) FROM {view} WHERE {_q(col)} IS NOT NULL "
                          f"AND {expr} IS NULL").fetchall()[0][0]  # fmt: skip
        if bad:
            raise JoinError(f"{file}: {bad} valori di {col!r} non sono date leggibili; scrivile "
                            "come 2024-03-31 (anno-mese-giorno)")  # fmt: skip
    return expr


def columns(path: Path) -> list[str]:
    """I nomi delle colonne di un CSV, per i menu della pagina."""
    return list(_load(duckdb.connect(), "t", path))


def run_join(spec: JoinSpec, base: Path, out: Path) -> JoinReport:
    """Verifica l'unione, scrive `out` (CSV, una riga per entità) e il suo rapporto accanto."""
    con = duckdb.connect()
    ent_cols = _load(con, "e", base / spec.entities)
    _need(ent_cols, spec.key, spec.entities)
    _need(ent_cols, spec.time, spec.entities)
    key = _q(spec.key)
    rows, distinct, present = con.execute(
        f"SELECT count(*), count(DISTINCT {key}), count({key}) FROM e").fetchall()[0]  # fmt: skip
    if present < rows:
        raise JoinError(f"{spec.entities}: {rows - present} righe senza {spec.key!r}; ogni entità "
                        "deve avere la sua chiave")  # fmt: skip
    if distinct < rows:
        raise JoinError(f"{spec.entities}: {spec.key!r} non è unica ({rows - distinct} valori "
                        "ripetuti); serve una riga per entità")  # fmt: skip
    ref_time = _time(con, "e", spec.time, ent_cols[spec.time], spec.entities) if spec.time else None

    taken = set(ent_cols)
    selects, joins, reports, notes = [], [], [], []
    for i, child in enumerate(spec.children):
        view = f"c{i}"
        cols = _load(con, view, base / child.file)
        _need(cols, child.key, child.file)
        _need(cols, child.time, child.file)
        if _kind(cols[child.key]) != _kind(ent_cols[spec.key]):
            raise JoinError(f"{child.file}: {child.key!r} è {_kind(cols[child.key])}, mentre "
                            f"{spec.key!r} di {spec.entities} è {_kind(ent_cols[spec.key])}: "
                            "le chiavi devono essere dello stesso tipo")  # fmt: skip
        ckey = f"{view}.{_q(child.key)}"
        total, orphans = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE {ckey} IS NULL OR {ckey} NOT IN "
            f"(SELECT {key} FROM e)) FROM {view}").fetchall()[0]  # fmt: skip
        if total and orphans / total > MAX_ORPHAN_SHARE:
            raise JoinError(f"{child.file}: {orphans} righe su {total} ({orphans / total:.0%}) "
                            f"hanno un {child.key!r} che non c'è in {spec.entities}: controlla di "
                            "aver indicato le colonne giuste")  # fmt: skip
        condition = f"{ckey} = e.{key}"
        if child.time:
            condition += f" AND {_time(con, view, child.time, cols[child.time], child.file)} < "
            condition += ref_time
        else:
            notes.append(f"{Path(child.file).name}: righe usate senza filtro nel tempo; con "
                         "righe successive al momento della previsione il risultato è "
                         "ottimistico")  # fmt: skip
        prefix = re.sub(r"\W+", "_", Path(child.file).stem).strip("_") or view
        present, distinct = con.execute(
            f"SELECT count({ckey}), count(DISTINCT {ckey}) FROM {view}").fetchall()[0]  # fmt: skip
        single = present == distinct  # KDD-45: aggregare un solo valore lo copia quattro volte
        aggs = [(f"{prefix}_n", f"count({ckey})")]
        for col, typ in cols.items():
            if col in (child.key, child.time):
                continue
            ref = f"{view}.{_q(col)}"
            if single:
                aggs.append((f"{prefix}_{col}", f"any_value({ref})"))
            elif _kind(typ) == "number":
                aggs += [
                    (f"{prefix}_{col}_{f}", f"{f}({ref})") for f in ("sum", "avg", "min", "max")
                ]
            elif _kind(typ) == "text":
                aggs.append((f"{prefix}_{col}_distinct", f"count(DISTINCT {ref})"))
        if single:
            notes.append(f"{Path(child.file).name}: al più una riga per entità (unione 1 a 1), "
                         "colonne portate così come sono")  # fmt: skip
        clash = [name for name, _ in aggs if name in taken]
        if clash:
            raise JoinError(f"colonne già presenti: {', '.join(clash)}; rinomina il file "
                            f"{child.file}")  # fmt: skip
        taken.update(name for name, _ in aggs)
        body = ", ".join(f"{expr} AS {_q(name)}" for name, expr in aggs)
        con.execute(f"CREATE VIEW a{i} AS SELECT e.{key} AS __k, {body} FROM e "
                    f"LEFT JOIN {view} ON {condition} GROUP BY e.{key}")  # fmt: skip
        count = _q(prefix + "_n")
        used = con.execute(f"SELECT coalesce(sum({count}), 0) FROM a{i}").fetchall()[0][0]
        selects.append(f"a{i}.* EXCLUDE (__k)")
        joins.append(f"LEFT JOIN a{i} ON a{i}.__k = e.{key}")
        reports.append(ChildReport(file=Path(child.file).name, rows=total, orphans=orphans,
                                   used=int(used),
                                   columns=[n for n, _ in aggs],
                                   time_filtered=bool(child.time),
                                   one_to_one=single))  # fmt: skip

    table = con.execute(f"SELECT e.*, {', '.join(selects)} FROM e {' '.join(joins)} "
                        f"ORDER BY e.{key}").df()  # fmt: skip
    if len(table) != rows:  # le chiavi uniche lo garantiscono: è la verifica del piano
        raise JoinError(f"l'unione ha {len(table)} righe invece di {rows}: righe moltiplicate")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.10g")  # niente 52.230000000000004
    report = JoinReport(entities=Path(spec.entities).name, rows=rows, key=spec.key,
                        children=reports, notes=notes)  # fmt: skip
    report_path(out).write_text(report.model_dump_json(indent=1), encoding="utf-8")
    return report


def load_join_report(path: Path) -> JoinReport | None:
    try:
        return JoinReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
