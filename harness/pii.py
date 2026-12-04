"""Dati personali (R4): colonne riconosciute sulle stringhe grezze, poi tolte o pseudonimizzate.

Una colonna ha un solo tipo, deciso da un campione dei suoi valori (come Presidio `structured` e
AWS Glue). I codici con cifra di controllo (codice fiscale, P.IVA, IBAN, carte) e le email bastano
da soli, con python-stdnum per i checksum. Telefono, nome, indirizzo e targa hanno forme troppo
comuni: servono anche il nome della colonna, da un elenco chiuso, e i valori della forma giusta.
Azioni: la colonna è tolta, oppure, se è la colonna dei gruppi, ogni valore diventa uno pseudonimo
HMAC-SHA-256 con una chiave creata nel run e mai scritta (la chiave transitoria di Google DLP).
Nei risultati nessun valore: solo nomi di colonna, tipi e quote. Soglie: le costanti del modulo.
Interfaccia: `detect(raw, spec, missing) -> list[PiiFinding]`, `apply(raw, findings, key, missing)`.
"""

import hashlib
import hmac
import re
import unicodedata
from collections.abc import Callable, Iterable

import pandas as pd
from stdnum import iban, luhn
from stdnum.it import codicefiscale, iva

from harness.pii_names import FIRST_NAMES, LAST_NAMES
from harness.schemas import DataSpec, PiiFinding

SAMPLE = 1000  # valori distinti esaminati per colonna, pesati con la loro frequenza
MIN_SHARE = 0.5  # quota delle righe con un valore valido: da qui la colonna è personale
ROLES = ("cliente", "paziente", "utente", "dipendente", "titolare", "contatto", "customer",
         "patient", "user", "employee")  # fmt: skip


def normalize_name(column: str) -> str:
    """`Codice Fiscale`, `codiceFiscale`, `codice-fiscale` -> `codice_fiscale`; accenti tolti."""
    text = unicodedata.normalize("NFKD", column)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text.strip())
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _names(*bases: str, roles: bool = True) -> frozenset[str]:
    out = set(bases)
    if roles:
        out |= {f"{b}_{r}" for b in bases for r in ROLES}
    return frozenset(out)


def _compact(value: str) -> str:
    return re.sub(r"[\s.\-/]", "", value)


def _codice_fiscale(v: str) -> bool:
    v = _compact(v).upper()
    return len(v) == 16 and codicefiscale.is_valid(v)


def _partita_iva(v: str) -> bool:
    v = _compact(v).upper().removeprefix("IT")
    return len(v) == 11 and v != "0" * 11 and iva.is_valid(v)


def _iban(v: str) -> bool:
    return len(v) >= 15 and iban.is_valid(v)


def _carta(v: str) -> bool:
    v = _compact(v)
    return v.isdigit() and 13 <= len(v) <= 19 and luhn.is_valid(v)


EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(\+|00)?[\d\s./()-]{6,20}")
PERSON = re.compile(r"[^\W\d_]+(?:['’ -]+[^\W\d_]+){0,3}")
STREET = re.compile(r"\b(via|viale|v\.le|piazza|p\.zza|piazzale|corso|largo|vicolo|strada|"
                    r"contrada|localit[aà]|street|st|road|rd|avenue|ave)\b",
                    re.IGNORECASE)  # fmt: skip
PLATE = re.compile(r"[A-Z]{2}\s?\d{3}\s?[A-Z]{2}")


def _telefono(v: str) -> bool:
    return bool(PHONE.fullmatch(v)) and 6 <= sum(c.isdigit() for c in v) <= 13


def _full_name(v: str) -> bool:
    """Un nome e un cognome dell'elenco in parole diverse (`De Luca` conta come una parola)."""
    words = [re.sub(r"[^a-z]", "", w) for w in normalize_name(v).split("_")]
    words = [w for w in words if w]
    if not 2 <= len(words) <= 5:
        return False
    pairs = [a + b for a, b in zip(words, words[1:], strict=False)]
    firsts = {i for i, w in enumerate(words) if w in FIRST_NAMES}
    lasts = {i for i, w in enumerate(words) if w in LAST_NAMES}
    lasts |= {i + 1 for i, w in enumerate(pairs) if w in LAST_NAMES}
    return any(f != last for f in firsts for last in lasts)


VALIDATORS: dict[str, Callable[[str], bool]] = {
    # Prima quelli con la cifra di controllo: un valore casuale li passa di rado.
    "codice_fiscale": _codice_fiscale,
    "iban": _iban,
    "partita_iva": _partita_iva,
    "carta": _carta,
    "email": lambda v: bool(EMAIL.fullmatch(v)),
    "telefono": _telefono,
    "nome": lambda v: bool(PERSON.fullmatch(v)),
    "indirizzo": lambda v: bool(STREET.search(v)) and any(c.isdigit() for c in v),
    "targa": lambda v: bool(PLATE.fullmatch(v.upper())),
    "nome_cognome": _full_name,  # dai soli valori, con l'elenco di `pii_names`
}
BY_VALUES = ("codice_fiscale", "iban", "partita_iva", "carta", "email")
# Anche sotto la soglia un solo valore valido è un indizio: non per P.IVA e carte (un numero a caso
# passa la loro cifra di controllo una volta su dieci).
HINTS = ("codice_fiscale", "iban", "email")
NAMES: dict[str, frozenset[str]] = {
    "codice_fiscale": _names("codice_fiscale", "cf", "fiscal_code", "tax_code"),
    "partita_iva": _names("partita_iva", "piva", "p_iva", "vat", "vat_number", roles=False),
    "iban": _names("iban"),
    "carta": _names(
        "carta", "carta_di_credito", "numero_carta", "card", "card_number", "credit_card"
    ),  # fmt: skip
    "email": _names("email", "e_mail", "mail", "posta_elettronica", "pec"),
    "telefono": _names(
        "telefono",
        "tel",
        "cellulare",
        "cell",
        "phone",
        "mobile",
        "fax",
        "numero_telefono",
        "phone_number",
        "recapito_telefonico",
    ),  # fmt: skip
    "nome": _names(
        "nome",
        "cognome",
        "nome_cognome",
        "cognome_nome",
        "nominativo",
        "name",
        "first_name",
        "last_name",
        "firstname",
        "lastname",
        "surname",
        "full_name",
        "fullname",
        "intestatario",
    ),  # fmt: skip
    "indirizzo": _names(
        "indirizzo", "address", "street", "street_address", "residenza", "domicilio", "via"
    ),  # fmt: skip
    "targa": _names("targa", "plate", "license_plate", "numero_targa", roles=False),
}
# Quasi-identificatori: da soli non identificano, insieme sì. Elencati, non toccati.
QUASI: dict[str, frozenset[str]] = {
    "cap": _names(
        "cap",
        "zip",
        "zipcode",
        "zip_code",
        "postcode",
        "postal_code",
        "codice_postale",
        roles=False,
    ),  # fmt: skip
    "eta": _names("eta", "age", "anni", roles=False),
    "sesso": _names("sesso", "genere", "gender", "sex", roles=False),
}


def _counts(values: pd.Series, missing: Iterable[str]) -> pd.Series:
    """Frequenze dei valori presenti, al più `SAMPLE` valori distinti (seed fisso)."""
    stripped = values.str.strip()
    counts = stripped[~stripped.isin(set(missing) | {""})].value_counts()
    if len(counts) > SAMPLE:
        counts = counts.sample(SAMPLE, random_state=0)
    return counts


def _share(counts: pd.Series, kind: str) -> float:
    if counts.empty:
        return 0.0
    valid = counts.index.map(VALIDATORS[kind]).to_numpy(dtype=bool)
    return float(counts[valid].sum() / counts.sum())


def _finding(column: str, spec: DataSpec, counts: pd.Series) -> PiiFinding | None:
    mask = "pseudonimo" if column == spec.group_column else "tolta"
    if column in spec.pii_keep or column in spec.pii_mask:
        action = "tenuta" if column in spec.pii_keep else mask
        return PiiFinding(column=column, kind=None, evidence="utente", share=0.0, action=action)
    name = normalize_name(column)
    for kind in BY_VALUES:
        if (share := _share(counts, kind)) >= MIN_SHARE:
            return PiiFinding(column=column, kind=kind, evidence="valori", share=share, action=mask)
    named = [k for k, names in NAMES.items() if name in names]
    for kind in named:
        if kind not in BY_VALUES and (share := _share(counts, kind)) >= MIN_SHARE:
            return PiiFinding(column=column, kind=kind, evidence="nome e valori", share=share,
                              action=mask)  # fmt: skip
    if (share := _share(counts, "nome_cognome")) >= MIN_SHARE:
        return PiiFinding(column=column, kind="nome", evidence="valori", share=share, action=mask)
    if named:
        return PiiFinding(column=column, kind=named[0], evidence="nome", share=0.0,
                          action="dichiarata")  # fmt: skip
    for kind in HINTS:
        if share := _share(counts, kind):
            return PiiFinding(column=column, kind=kind, evidence="valori", share=share,
                              action="dichiarata")  # fmt: skip
    quasi = next((k for k, names in QUASI.items() if name in names), None)
    if quasi:
        return PiiFinding(column=column, kind=quasi, evidence="nome", share=0.0,
                          action="dichiarata")  # fmt: skip
    return None


def detect(raw: pd.DataFrame, spec: DataSpec, missing: Iterable[str] = ()) -> list[PiiFinding]:
    """Un risultato per ogni colonna personale, dichiarata o sospetta; `raw` ha solo stringhe."""
    missing = tuple(missing)
    found = (_finding(col, spec, _counts(raw[col], missing)) for col in raw.columns)
    return [f for f in found if f is not None]


def pseudonym(value: str, key: bytes) -> str:
    return "p_" + hmac.new(key, value.strip().encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def apply(
    raw: pd.DataFrame, findings: list[PiiFinding], key: bytes, missing: Iterable[str] = ()
) -> pd.DataFrame:
    """Toglie le colonne `tolta`, pseudonimizza le `pseudonimo`; i mancanti restano mancanti."""
    out = raw.drop(columns=[f.column for f in findings if f.action == "tolta"])
    absent = set(missing) | {""}
    for f in findings:
        if f.action == "pseudonimo":
            out[f.column] = out[f.column].map(
                lambda v: v if v.strip() in absent else pseudonym(v, key)
            )
    return out


K_ANON = 5  # ogni combinazione di quasi-identificatori in almeno k righe (k-anonimato)
COARSER = {"cap": (3, 2), "eta": (5, 10)}  # per livello: cifre del CAP, ampiezza delle fasce d'età


def _rare_mask(raw: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Righe la cui combinazione compare meno di k volte; le righe già soppresse non contano."""
    sizes = raw.groupby(columns, dropna=False)[columns[0]].transform("size")
    suppressed = raw[columns].apply(lambda c: c.str.strip() == "").all(axis=1)
    return (sizes < K_ANON) & ~suppressed


def _rare_rows(raw: pd.DataFrame, columns: list[str]) -> int:
    return int(_rare_mask(raw, columns).sum())


def _coarsen(values: pd.Series, kind: str, level: int) -> pd.Series:
    step = COARSER[kind][level]
    stripped = values.str.strip()
    if kind == "cap":
        five = stripped.str.fullmatch(r"\d{5}")
        return values.where(~five, stripped.str[:step])
    years = pd.to_numeric(stripped, errors="coerce")
    whole = years.notna() & (years % 1 == 0) & years.between(0, 120)
    banded = (years // step * step).astype("Int64").astype(str)
    return values.where(~whole, banded)


def generalize(
    raw: pd.DataFrame, findings: list[PiiFinding]
) -> tuple[pd.DataFrame, list[tuple[str, str]], int]:
    """Combinazioni rare di quasi-identificatori: CAP e fasce d'età più larghe finché bastano.

    Solo con un CAP e almeno un altro quasi-identificatore: senza un dato geografico età e sesso
    identificano di rado (Sweeney 2000). Le righe ancora rare dopo due livelli perdono i
    quasi-identificatori (soppressione locale, come sdcMicro). Restituisce la tabella, le
    generalizzazioni fatte (colonna, descrizione) e le righe soppresse.
    """
    quasi = {f.kind: f.column for f in findings if f.kind in QUASI and f.column in raw.columns}
    if "cap" not in quasi or len(quasi) < 2:
        return raw, [], 0
    columns = list(quasi.values())
    done: dict[str, str] = {}
    for level in (0, 1):
        if not _rare_rows(raw, columns):
            break
        raw = raw.copy()
        for kind in ("cap", "eta"):
            if kind in quasi:
                raw[quasi[kind]] = _coarsen(raw[quasi[kind]], kind, level)
                step = COARSER[kind][level]
                done[quasi[kind]] = (f"CAP ridotto alle prime {step} cifre" if kind == "cap"
                                     else f"età in fasce di {step} anni")  # fmt: skip
    rare = _rare_mask(raw, columns)
    if rare.any():
        raw = raw.copy()
        raw.loc[rare, columns] = ""
    return raw, list(done.items()), int(rare.sum())
