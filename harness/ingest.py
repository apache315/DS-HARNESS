"""Ingresso dei dati (R5.2): il CSV diventa la tabella canonica degli agenti, senza indovinare.

Ogni cosa rilevata ha uno e un solo esito, fissato da una regola scritta qui:
- gestita (`handled`): caso noto e non ambiguo, convertito dal codice (separatore, formato dei
  numeri, mancanti codificati in una colonna numerica);
- esclusa (`excluded`): colonna tolta dalla tabella e dichiarata (costante, vuota, data, testo quasi
  tutto distinto, esclusa dall'utente);
- dichiarata (`declared`): nessuna modifica, serve il dominio (valori sentinella, interi tutti
  distinti, duplicati esatti);
- se l'ambiguità tocca la correttezza ci si ferma (`Rejection`) con la causa e il rimedio: lo decide
  l'utente nel file di dichiarazioni (`DataSpec`, opzione `--spec`).
Le colonne non toccate restano con i loro valori di testo, cella per cella. Un file già canonico non
viene riscritto: stesso contenuto, stesso hash.
Interfaccia: `ingest_file(path, spec) -> (IngestReport, DataFrame | None)`, `csv_view_sql(path)`.
"""

import csv
import hashlib
import io
import re
import secrets
import stat
from pathlib import Path

import numpy as np
import pandas as pd

from harness import pii
from harness.run import Run
from harness.schemas import Action, DataSpec, IngestReport, PiiFinding, Rejection

MAX_ROWS = 200_000  # oltre, un campione casuale dichiarato: gli script stanno nei tempi (R5.6)
SAMPLE_SEED = 42
MAX_FILE_BYTES = 2 * 1024**3  # oltre, non si legge nemmeno: la memoria dell'harness non basta
NEAR_DUPLICATE_SHARE = 0.01  # sotto, due righe uguali per caso non sono un'entità ripetuta
MAX_COLUMNS = 2_000
DELIMITERS = (",", ";", "\t", "|")
# Le stringhe che pandas legge già come mancanti (STR_NA_VALUES; un test controlla che coincidano).
PANDAS_NA_VALUES = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
)  # fmt: skip
# Mancanti codificati in più, riconosciuti solo nelle colonne in cui tutto il resto è un numero.
MISSING_CODES = ("?", "-", "--", "n.d.", "nd", "N.D.", "none", "missing")
NEARLY_NUMERIC = 0.95  # da qui in su, una colonna con valori non numerici è ambigua: ci si ferma
MIN_ORDERED_VALUES = 30  # sotto, una colonna in ordine lungo il file può esserlo per caso
MAX_UNIQUE_SHARE = 0.5  # testo con più valori distinti di così: non codificabile come categoria
SYMBOLS = ("€", "$", "£", "%")
SENTINELS = (-9999.0, -999.0, -99.0, 999.0, 9999.0, 99999.0)
SENTINEL_SHARE = 0.01
# (migliaia, decimali): l'ordine conta solo per i messaggi.
NUMBER_FORMATS = {
    "plain": (None, "."),
    "decimal_comma": (None, ","),
    "dot_thousands": (".", ","),
    "comma_thousands": (",", "."),
}
DATE_FORMATS = (
    "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%Y/%m/%d", "%d-%m-%Y",
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M",
)  # fmt: skip


class _Stop(Exception):
    def __init__(self, rejection: Rejection) -> None:
        super().__init__(rejection.reason)
        self.rejection = rejection


def _stop(reason: str, remedy: str, details: list[str] | None = None) -> None:
    raise _Stop(Rejection(reason=reason, remedy=remedy, details=details or []))


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def csv_view_sql(path: Path) -> str:
    """Lettura DuckDB di un CSV canonico con i tipi e i mancanti di pandas (no BOOLEAN né DATE)."""
    nulls = ", ".join(_literal(v) for v in PANDAS_NA_VALUES)
    return (
        f"read_csv_auto({_literal(str(path))}, nullstr=[{nulls}], "
        "auto_type_candidates=['BIGINT', 'DOUBLE', 'VARCHAR'])"
    )


def _decode(raw: bytes, spec: DataSpec, actions: list[Action]) -> str:
    if spec.encoding.lower().replace("_", "-") in ("utf-8", "utf8"):
        if raw.startswith(b"\xef\xbb\xbf"):
            actions.append(
                Action(column=None, outcome="handled", label="BOM", description="BOM UTF-8 tolto")
            )
            raw = raw[3:]
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            line = raw[: e.start].count(b"\n") + 1
            _stop(
                f"il file non è in UTF-8 (byte non valido alla riga {line})",
                "dichiara la codifica nel file --spec, per esempio `encoding: cp1252` (Excel su "
                "Windows) o `encoding: latin-1`",
            )
    try:
        text = raw.decode(spec.encoding)
    except (LookupError, UnicodeDecodeError) as e:
        _stop(f"il file non si legge con la codifica dichiarata {spec.encoding} ({e})",
              "correggi `encoding` nel file --spec")  # fmt: skip
    actions.append(
        Action(
            column=None,
            outcome="handled",
            label="codifica",
            description=f"codifica {spec.encoding} -> UTF-8",
        )  # fmt: skip
    )
    return text


def _field_counts(text: str, delimiter: str) -> list[int]:
    return [len(r) for r in csv.reader(io.StringIO(text), delimiter=delimiter) if r]


def _delimiter(text: str, spec: DataSpec) -> str:
    """L'unico separatore che dà lo stesso numero di colonne (almeno 2) su tutte le righe."""
    candidates = [spec.delimiter] if spec.delimiter else list(DELIMITERS)
    counts = {d: _field_counts(text, d) for d in candidates}
    regular = [d for d, c in counts.items() if c and c[0] >= 2 and len(set(c)) == 1]
    if len(regular) == 1:
        return regular[0]
    shown = {"\t": "tab"}
    if len(regular) > 1:
        _stop(
            "separatore ambiguo: " + " e ".join(repr(shown.get(d, d)) for d in regular)
            + " danno entrambi un numero regolare di colonne",
            "dichiara il separatore nel file --spec, per esempio `delimiter: ';'`",
        )  # fmt: skip
    best = max(counts, key=lambda d: (counts[d] or [0])[0])
    c = counts[best]
    if not c or c[0] < 2:
        _stop(
            "il file ha una sola colonna: servono le variabili e la colonna da prevedere",
            "controlla il separatore; se è insolito dichiaralo con `delimiter` nel file --spec",
        )
    bad = [i + 1 for i, n in enumerate(c) if n != c[0]][:5]
    _stop(
        f"righe con un numero diverso di colonne (separatore {shown.get(best, best)!r}, "
        f"{c[0]} colonne nell'intestazione)",
        "correggi le righe indicate (spesso un separatore dentro un testo senza virgolette)",
        [f"riga {i} del file: {c[i - 1]} campi" for i in bad],
    )
    raise AssertionError("non raggiungibile")


def _number_pattern(thousands: str | None, decimal: str) -> re.Pattern[str]:
    whole = r"\d+" if thousands is None else rf"\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+|\d+"
    tail = r"(?:[eE][-+]?\d+)?" if (thousands, decimal) == (None, ".") else ""
    return re.compile(rf"[-+]?(?:{whole})(?:{re.escape(decimal)}\d+)?{tail}")


PATTERNS = {name: _number_pattern(t, d) for name, (t, d) in NUMBER_FORMATS.items()}


def _strip_symbol(values: pd.Series) -> tuple[pd.Series, str | None]:
    """Toglie un simbolo fisso (€, %, ...) se è uno solo in tutta la colonna."""
    found = {s for s in SYMBOLS if values.str.contains(re.escape(s), regex=True).any()}
    if len(found) != 1:
        return values, None
    symbol = found.pop()
    return values.str.replace(symbol, "", regex=False).str.strip(), symbol


def _convert(values: pd.Series, name: str) -> pd.Series:
    thousands, decimal = NUMBER_FORMATS[name]
    if thousands:
        values = values.str.replace(thousands, "", regex=False)
    return pd.to_numeric(values.str.replace(decimal, ".", regex=False))


def _numeric(
    col: str, raw: pd.Series, missing: set[str], spec: DataSpec, actions: list[Action]
) -> pd.Series | None:
    """La colonna convertita in numeri, oppure None se non è numerica (resta testo)."""
    is_missing = raw.isin(missing) | raw.str.strip().isin(missing)
    present = raw[~is_missing].str.strip()
    if present.empty:
        return None
    present, symbol = _strip_symbol(present)
    formats = [
        n for n in NUMBER_FORMATS if spec.decimal is None or NUMBER_FORMATS[n][1] == spec.decimal
    ]
    matches = {n: present.str.fullmatch(PATTERNS[n]) for n in formats}
    any_format = pd.concat(matches.values(), axis=1).any(axis=1)
    share = float(any_format.mean())
    if share < 1.0:
        if share >= NEARLY_NUMERIC:
            others = sorted(set(present[~any_format]))
            _stop(
                f"colonna {col!r}: {share:.1%} dei valori sono numeri, gli altri no",
                "se sono codici di mancante aggiungili a `na_values` nel file --spec; se la "
                "colonna non serve, mettila in `exclude`",
                [f"valori non numerici: {', '.join(repr(v[:30]) for v in others[:5])}"],
            )
        return None
    whole = [n for n, m in matches.items() if bool(m.all())]
    if not whole:
        examples = [str(present[m].iloc[0]) for m in matches.values() if m.any()]
        _stop(
            f"colonna {col!r}: numeri scritti in formati diversi nella stessa colonna",
            "uniforma il formato nel file di origine, oppure metti la colonna in `exclude` nel "
            "file --spec",
            [f"esempi: {', '.join(repr(v) for v in examples[:4])}"],
        )
    results = {n: _convert(present, n) for n in whole}
    # "1.169" accanto a "250": 1,169 o 1169? Non si sceglie, nemmeno la lettura di pandas.
    if len({tuple(r.round(12).tolist()) for r in results.values()}) > 1:
        _stop(
            f"colonna {col!r}: formato dei numeri ambiguo ({' o '.join(whole)})",
            "dichiara il separatore dei decimali nel file --spec: `decimal: ','` oppure "
            "`decimal: '.'`",
            [f"esempi: {', '.join(repr(v) for v in present.head(3))}"],
        )
    chosen, converted = next(iter(results.items()))
    codes = sorted(set(raw[is_missing]) - set(PANDAS_NA_VALUES))
    plain = _looks_numeric(present) and pd.to_numeric(present).astype(float).equals(
        converted.astype(float)
    )
    if plain and symbol is None and not codes:
        return None  # pandas la legge già così: nessuna modifica
    out = pd.Series(float("nan"), index=raw.index)
    out[~is_missing] = converted
    if (converted % 1 == 0).all():
        out = out.astype("Int64")  # interi restano interi nella tabella canonica
    notes = []
    if not plain:
        notes.append(f"numeri nel formato {chosen}")
    if symbol:
        notes.append(f"simbolo {symbol!r} tolto")
    if codes:
        n = int(raw.isin(codes).sum())
        notes.append(f"{n} valori codificati come mancanti ({', '.join(map(repr, codes[:5]))})")
    label = "mancanti codificati" if plain and symbol is None else "formato dei numeri"
    actions.append(Action(column=col, outcome="handled", label=label, description="; ".join(notes)))
    return out


def _date_format(values: pd.Series, spec: DataSpec) -> tuple[str | None, list[str]]:
    """Il formato di data che legge tutti i valori; più formati con date diverse = ambiguo."""
    formats = [spec.date_format] if spec.date_format else list(DATE_FORMATS)
    readable = {}
    for f in formats:
        parsed = pd.to_datetime(values, format=f, errors="coerce")
        if parsed.notna().all():
            readable[f] = parsed
    if len({tuple(p.tolist()) for p in readable.values()}) == 1:
        return next(iter(readable)), []
    return None, list(readable)


def _sentinels(col: str, values: pd.Series, actions: list[Action]) -> None:
    present = values.dropna()
    for s in SENTINELS:
        hits = present == s
        rest = present[~hits]
        isolated = len(rest) and (s < rest.min() or s > rest.max())
        if hits.mean() >= SENTINEL_SHARE and isolated:
            actions.append(
                Action(
                    column=col, outcome="declared", label="valori sentinella",
                    description=f"{int(hits.sum())} valori {s:g}, fuori scala rispetto agli altri: "
                    "se è un codice di mancante dichiaralo in `na_values`",
                )
            )  # fmt: skip


def _read(text: str, delimiter: str, actions: list[Action]) -> pd.DataFrame:
    """Tutte le righe fino a MAX_ROWS; oltre, un campione casuale con seed, a blocchi (R5.6)."""
    kw = {"sep": delimiter, "dtype": str, "keep_default_na": False, "na_filter": False}
    lines = text.count("\n") - text.endswith("\n")  # righe di dati: l'intestazione non conta
    if lines <= MAX_ROWS:
        return pd.read_csv(io.StringIO(text), **kw)
    keep = np.sort(np.random.default_rng(SAMPLE_SEED).choice(lines, MAX_ROWS, replace=False))
    parts, start = [], 0
    for chunk in pd.read_csv(io.StringIO(text), chunksize=100_000, **kw):
        inside = keep[(keep >= start) & (keep < start + len(chunk))] - start
        parts.append(chunk.iloc[inside])
        start += len(chunk)
    raw = pd.concat(parts, ignore_index=True)
    actions.append(Action(column=None, outcome="handled", label="campione",
                          description=f"analisi su {len(raw)} righe di {start}: campione casuale "
                          f"(seed {SAMPLE_SEED}); oltre {MAX_ROWS} righe gli script non stanno "
                          "nei tempi"))  # fmt: skip
    return raw


PII_ACTIONS = {  # (esito, etichetta per gli agenti) di ogni azione sui dati personali
    "tolta": ("excluded", "dato personale"),
    "pseudonimo": ("handled", "pseudonimo"),
    "dichiarata": ("declared", "forse dato personale"),
    "tenuta": ("declared", "dato personale tenuto"),
}


def _pii_description(f: PiiFinding) -> str:
    what = (
        f"dato personale ({f.kind.replace('_', ' ')})"
        if f.kind
        else "dato personale dichiarato da te"
    )
    if f.action == "dichiarata" and f.evidence == "nome":
        return (f"il nome della colonna fa pensare a un {what}, i valori no: se lo è, mettila "
                "in `pii_mask`")  # fmt: skip
    if f.action == "dichiarata":
        return f"{f.share:.1%} delle righe contiene un {what}: se va tolta, mettila in `pii_mask`"
    return {
        "tolta": f"{what}: colonna tolta",
        "pseudonimo": f"{what}: ogni valore sostituito da uno pseudonimo (chiave mai scritta)",
        "tenuta": "dichiarata da te in `pii_keep`: tenuta così com'è",
    }[f.action]


def _canonical(
    text: str, delimiter: str, spec: DataSpec, actions: list[Action], found: list[PiiFinding]
) -> pd.DataFrame:
    raw = _read(text, delimiter, actions)
    if raw.shape[1] > MAX_COLUMNS:
        _stop(
            f"{raw.shape[1]} colonne: questa versione ne gestisce al più {MAX_COLUMNS}",
            "togli le colonne che non servono o mettile in `exclude` nel file --spec",
        )
    declared = [c for c in (spec.time_column, spec.group_column) if c]
    named = [*spec.exclude, *declared, *spec.pii_keep, *spec.pii_mask, *spec.after_outcome,
             *spec.known_before]  # fmt: skip
    unknown = [c for c in named if c not in raw.columns]
    if unknown:
        _stop(f"colonne dichiarate che non esistono: {', '.join(unknown)}",
              "correggi i nomi nel file --spec (contano maiuscole e spazi)")  # fmt: skip
    missing = set(PANDAS_NA_VALUES) | set(MISSING_CODES) | set(spec.na_values)
    # Prima di tutto il resto: nessun messaggio successivo può citare un valore personale.
    found += pii.detect(raw, spec, missing)
    raw = pii.apply(raw, found, secrets.token_bytes(32), missing)
    raw, coarser, rare = pii.generalize(raw, found)
    for col, how in coarser:
        actions.append(Action(column=col, outcome="handled", label="generalizzata",
                              description=f"{how}: combinazioni rare di quasi-identificatori "
                              f"(k-anonimato, k={pii.K_ANON})"))  # fmt: skip
    if rare:
        note = (f"{rare} righe con una combinazione rara anche dopo la generalizzazione: i loro "
                "quasi-identificatori sono diventati mancanti")  # fmt: skip
        label = "quasi-identificatori soppressi"
        actions.append(Action(column=None, outcome="handled", label=label, description=note))
    for f in found:
        if f.kind in pii.QUASI:  # solo nel report: agli agenti non serve saperlo
            continue
        outcome, label = PII_ACTIONS[f.action]
        actions.append(Action(column=f.column, outcome=outcome, label=label,
                              description=_pii_description(f)))  # fmt: skip
    if delimiter != ",":
        shown = "tab" if delimiter == "\t" else repr(delimiter)
        actions.append(
            Action(
                column=None,
                outcome="handled",
                label="separatore",
                description=f"separatore {shown} -> ','",
            )  # fmt: skip
        )
    out = raw.copy()
    drop: list[str] = []
    ordered: list[str] = []
    for col in raw.columns:
        values = raw[col]
        stripped = values.str.strip()
        padded = int((stripped != values).sum())
        if padded and col not in spec.exclude:
            # ", " come separatore (Adult di UCI): lo spazio fa parte del valore per pandas.
            values = out[col] = stripped
            actions.append(
                Action(column=col, outcome="handled", label="spazi",
                       description=f"{padded} valori con spazi all'inizio o alla fine: tolti")
            )  # fmt: skip
        if col == spec.time_column:
            out[col] = _time_column(col, values, spec, actions)
            continue
        if col == spec.group_column:
            actions.append(
                Action(column=col, outcome="declared", label="gruppo",
                       description=f"{values.nunique()} gruppi dichiarati: le righe dello stesso "
                       "gruppo stanno tutte nel train o tutte nel test; non è una feature")
            )  # fmt: skip
            continue
        if col in spec.after_outcome:  # KDD-20: nota solo dopo l'esito, quindi mai al modello
            drop.append(col)
            actions.append(
                Action(column=col, outcome="excluded", label="nota dopo l'esito",
                       description="nota solo dopo l'esito (detto da te): tolta prima del modello")
            )  # fmt: skip
            continue
        if col in spec.exclude:
            drop.append(col)
            actions.append(
                Action(
                    column=col,
                    outcome="excluded",
                    label="esclusa da te",
                    description="esclusa da te",
                )
            )
            continue
        user_codes = sorted(set(values) & set(spec.na_values))
        pandas_missing = values.isin(PANDAS_NA_VALUES) | values.isin(user_codes)
        present = values[~pandas_missing]
        if present.empty:
            drop.append(col)
            actions.append(
                Action(column=col, outcome="excluded", label="vuota", description="colonna vuota")
            )
            continue
        if present.nunique() == 1:
            drop.append(col)
            actions.append(
                Action(
                    column=col, outcome="excluded", label="costante", description="colonna costante"
                )
            )
            continue
        number = _numeric(col, values, missing, spec, actions)
        if number is not None:
            out[col] = number
            _sentinels(col, number, actions)
            ordered += [col] if _in_file_order(number.dropna(), len(values)) else []
            continue
        if _looks_numeric(present):
            numbers = pd.to_numeric(present)
            _sentinels(col, numbers, actions)
            if _row_counter(numbers, len(values)) and col not in spec.known_before:
                # Dice solo la posizione nel file: con lo split nel tempo è un sostituto del tempo.
                drop.append(col)
                actions.append(
                    Action(column=col, outcome="excluded", label="contatore di riga",
                           description="interi che crescono di 1 a ogni riga: un contatore, dice "
                           "solo la posizione nel file; tolto dalle feature")
                )  # fmt: skip
                continue
            ordered += [col] if _in_file_order(numbers, len(values)) else []
            if (numbers % 1 == 0).all() and numbers.nunique() == len(present) > 30:
                actions.append(
                    Action(column=col, outcome="declared", label="interi tutti distinti",
                           description="interi tutti distinti: se è un identificativo, mettilo "
                           "in `exclude`")
                )  # fmt: skip
            continue
        fmt, ambiguous = _date_format(present, spec)
        if fmt or ambiguous:
            drop.append(col)
            what = f"date nel formato {fmt}" if fmt else (
                f"date ambigue ({' o '.join(ambiguous)}), non usate"
            )  # fmt: skip
            actions.append(
                Action(column=col, outcome="excluded", label="data",
                       description=f"{what}: tenute fuori dalle feature")
            )  # fmt: skip
            continue
        if present.nunique() > MAX_UNIQUE_SHARE * len(values):
            drop.append(col)
            actions.append(
                Action(column=col, outcome="excluded", label="testo",
                       description="testo con più della metà dei valori distinti (identificativi "
                       "o note): non codificabile come categoria")
            )  # fmt: skip
    duplicates = int(raw.duplicated().sum())
    if duplicates:
        actions.append(
            Action(column=None, outcome="declared", label="duplicati",
                   description=f"{duplicates} righe duplicate esatte (le toglie la preparazione)")
        )  # fmt: skip
    ids = [a.column for a in actions if a.label == "interi tutti distinti"]
    kept = out.drop(columns=drop + ids + [c for c in declared if c in out.columns])
    near = int(kept.duplicated().sum()) - duplicates
    if near > 0 and near >= NEAR_DUPLICATE_SHARE * len(out) and not spec.group_column:
        # Stessa riga con un identificativo diverso: se è la stessa entità, il test è ottimistico.
        note = (
            f"{near} righe uguali ad altre tranne colonne tolte o identificativi: se sono la "
            "stessa entità dichiara `group_column`, altrimenti il test è ottimistico"
        )
        actions.append(
            Action(column=None, outcome="declared", label="quasi duplicati", description=note)
        )
    if ordered and spec.split_kind() == "random":
        col = ordered[0]
        actions.append(
            Action(column=col, outcome="declared", label="file in ordine",
                   description=f"le righe sono in ordine di {col}: se è il tempo, dichiarala come "
                   "colonna del tempo (`time_column`), così il test sono i casi più recenti; con "
                   "lo split casuale il risultato può essere ottimista")
        )  # fmt: skip
    return out.drop(columns=drop)


def _row_counter(numbers: pd.Series, rows: int) -> bool:
    """Interi consecutivi lungo tutto il file: un target ordinato non sale mai di 1 esatto."""
    if len(numbers) != rows or rows <= MIN_ORDERED_VALUES or not (numbers % 1 == 0).all():
        return False
    return bool((numbers.diff().iloc[1:] == 1).all())


def _in_file_order(numbers: pd.Series, rows: int) -> bool:
    """Numeri sempre crescenti (o calanti) riga dopo riga, senza vuoti: il file è ordinato."""
    if len(numbers) != rows or numbers.nunique() <= MIN_ORDERED_VALUES:
        return False
    return bool(numbers.is_monotonic_increasing or numbers.is_monotonic_decreasing)


def _time_column(col: str, values: pd.Series, spec: DataSpec, actions: list[Action]) -> pd.Series:
    """La colonna del tempo dichiarata: numeri come sono, date in forma ISO; nessun vuoto."""
    empty = int(values.isin(PANDAS_NA_VALUES).sum())
    if empty:
        _stop(
            f"colonna del tempo '{col}': {empty} righe senza valore",
            "togli quelle righe dal file, oppure dichiara un'altra colonna del tempo",
        )
    label = "colonna del tempo"
    if _looks_numeric(values):
        note = "numeri usati come ordine nel tempo; non è una feature"
        actions.append(Action(column=col, outcome="handled", label=label, description=note))
        return values
    fmt, ambiguous = _date_format(values, spec)
    if not fmt:
        what = f"più formati possibili ({', '.join(ambiguous)})" if ambiguous else "non leggibili"
        _stop(
            f"colonna del tempo '{col}': date {what}",
            "dichiara il formato in `date_format` (es. %d/%m/%Y) nel file --spec",
        )
    dates = pd.to_datetime(values, format=fmt)
    iso = "%Y-%m-%d" if (dates == dates.dt.normalize()).all() else "%Y-%m-%d %H:%M:%S"
    note = f"date nel formato {fmt} riscritte come {iso}; non è una feature"
    actions.append(Action(column=col, outcome="handled", label=label, description=note))
    return dates.dt.strftime(iso)


def _looks_numeric(present: pd.Series) -> bool:
    return bool(present.str.strip().str.fullmatch(PATTERNS["plain"]).all())


def ingest_file(
    path: Path, spec: DataSpec | None = None
) -> tuple[IngestReport, pd.DataFrame | None]:
    """Legge il file e decide: tabella canonica (con le azioni) oppure rifiuto con il rimedio."""
    spec = spec or DataSpec()
    if (size := path.stat().st_size) > MAX_FILE_BYTES:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        stop = Rejection(reason=f"{size / 1024**3:.1f} GB: si leggono file fino a 2 GB",
                         remedy="usa un estratto del file, per esempio un periodo")  # fmt: skip
        return IngestReport(source_file=path.name, source_sha256=digest, spec=spec,
                            rejected=stop), None  # fmt: skip
    raw = path.read_bytes()
    report = IngestReport(
        source_file=path.name, source_sha256=hashlib.sha256(raw).hexdigest(), spec=spec
    )
    actions: list[Action] = []
    found: list[PiiFinding] = []
    try:
        text = _decode(raw, spec, actions)
        delimiter = _delimiter(text, spec)
        table = _canonical(text, delimiter, spec, actions, found)
    except _Stop as stop:
        update = {"rejected": stop.rejection, "actions": actions, "pii": found}
        return report.model_copy(update=update), None
    changed = any(a.outcome != "declared" for a in actions)
    update = {"actions": actions, "pii": found, "changed": changed, "rows": len(table)}
    return report.model_copy(update=update), table


def write_canonical(table: pd.DataFrame, path: Path) -> str:
    """Scrive la tabella canonica (UTF-8, virgola, punto decimale) e ne restituisce lo sha256."""
    table.to_csv(path, index=False, lineterminator="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


INGEST_FILE = "ingest.json"


def load_ingest(run: Run) -> IngestReport | None:
    path = run.root / INGEST_FILE
    if not path.is_file():
        return None
    return IngestReport.model_validate_json(path.read_text(encoding="utf-8"))


def ingest_run(run: Run, spec: DataSpec | None = None) -> IngestReport:
    """Una volta per run: la tabella canonica prende il posto dell'originale in `input/`.

    L'originale non resta nel run (R4): gli script leggono tutto il run, e l'originale può avere
    dati personali. Bastano il suo sha256 e il nome in `ingest.json`, fuori da `artifacts/` e
    `scripts/`: gli agenti non lo scrivono.
    """
    done = load_ingest(run)
    if done is not None:
        return done
    original = next(p for p in sorted(run.input_dir.iterdir()) if p.is_file())
    report, table = ingest_file(original, spec)
    if table is not None and report.changed:
        canonical = run.input_dir / f"{original.stem}.csv"
        original.chmod(stat.S_IRUSR | stat.S_IWUSR)
        original.unlink()
        sha = write_canonical(table, canonical)
        canonical.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        report = report.model_copy(update={"canonical_sha256": sha})
    elif table is not None:
        report = report.model_copy(update={"canonical_sha256": report.source_sha256})
    (run.root / INGEST_FILE).write_text(report.model_dump_json(indent=1), encoding="utf-8")
    run.log(
        "ingest",
        changed=report.changed,
        rejected=report.rejected.reason if report.rejected else None,
        actions=[f"{a.outcome}:{a.label}:{a.column}" for a in report.actions],
        canonical_sha256=report.canonical_sha256,
    )
    return report
