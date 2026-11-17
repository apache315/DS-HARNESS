"""Dataset sporchi o ambigui per R5 (dati reali difficili), generati da codice da credit-g.

Uso: uv run python -m benchmarks.make_real
Scrive benchmarks/data/real/<nome>.csv (ignorato da git) e benchmarks/expected_real/<nome>.json
(versionato): esito atteso (`approved` o `rejected` con la causa), la dichiarazione che risolve un
rifiuto, i difetti che l'ingresso deve dichiarare e un riferimento fatto a mano sulla tabella che
una persona attenta avrebbe ottenuto pulendo i dati (`truth`). Tutto deterministico.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from benchmarks.make_benchmarks import INJECTED_TEXT, NOTES, TARGET, load_source

SEED, TEST_FRACTION, BOOTSTRAP = 42, 0.3, 1000
ROOT = Path(__file__).parent

# (bytes del file, tabella pulita a mano, attese)
Variant = tuple[bytes, pd.DataFrame, dict]


def _csv(df: pd.DataFrame, **kw) -> str:
    return df.to_csv(index=False, lineterminator="\n", **kw)


def _italian(values: pd.Series) -> pd.Series:
    """1169 -> '1.169,00': migliaia con il punto e decimali con la virgola."""
    return values.map(lambda v: f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))


def semicolon(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    text = _csv(df, sep=";", decimal=",")
    return text.encode(), df, {"description": "credit-g con ';' come separatore (Excel italiano)"}


def bom(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    return ("﻿" + _csv(df)).encode(), df, {"description": "credit-g con il BOM UTF-8"}


def dirty_values(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    n = len(df)
    dirty, truth = df.copy(), df.copy()
    coded = rng.random(n) < 0.08
    dirty["duration"] = df["duration"].astype(str).where(~coded, rng.choice(["?", "n.d."], n))
    truth["duration"] = df["duration"].where(~coded)
    dirty["credit_amount"] = _italian(df["credit_amount"])
    dirty["branch"] = "Milano"
    dirty["customer_code"] = [f"C{i:05d}" for i in rng.permutation(n)]
    days = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")
    formats = rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y", "%b %d %Y"], n)
    dirty["application_date"] = [d.strftime(f) for d, f in zip(days, formats, strict=True)]
    dirty["notes"] = [
        f"pratica {i} verificata da {rng.choice(['AB', 'CD', 'EF'])}" for i in range(n)
    ]
    shops = rng.choice(
        [f"negozio_{i:03d}" for i in range(300)], n
    )  # molte categorie, nessun segnale
    dirty["shop"], truth["shop"] = shops, shops
    planted = {
        "duration": "handled", "credit_amount": "handled", "branch": "excluded",
        "customer_code": "excluded", "application_date": "excluded", "notes": "excluded",
    }  # fmt: skip
    desc = (
        "credit-g sporcato: mancanti codificati, importi all'italiana, colonne inutili, 300 negozi"
    )
    return _csv(dirty).encode(), truth, {"description": desc, "planted": planted}


def ambiguous_encoding(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out = df.copy()
    out["città"] = rng.choice(["Forlì", "Cantù", "Roma", "Milano"], len(df))
    expected = {
        "description": "credit-g in cp1252 (Excel su Windows) con lettere accentate",
        "cause": "UTF-8", "fix": {"encoding": "cp1252"},
    }  # fmt: skip
    return _csv(out).encode("cp1252"), out, expected


def ambiguous_formats(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out = df.copy().astype({"credit_amount": object})
    us = rng.random(len(df)) < 0.5
    english = df["credit_amount"].map(lambda v: f"{v:,.2f}")
    out["credit_amount"] = english.where(us, _italian(df["credit_amount"]))
    expected = {
        "description": "importi in due formati nella stessa colonna ('1.234,50' e '1,234.50')",
        "cause": "formati diversi", "fix": {"exclude": ["credit_amount"]},
    }  # fmt: skip
    return _csv(out).encode(), df.drop(columns="credit_amount"), expected


def nearly_numeric(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out, truth = df.copy().astype({"duration": object}), df.copy()
    odd = rng.random(len(df)) < 0.03
    out.loc[odd, "duration"] = "unknown"
    truth["duration"] = df["duration"].where(~odd)
    expected = {
        "description": "durata con il 3% di valori 'unknown', che non è nell'elenco dei mancanti",
        "cause": "dei valori sono numeri", "fix": {"na_values": ["unknown"]},
    }  # fmt: skip
    return _csv(out).encode(), truth, expected


def ragged_rows(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    lines = _csv(df).splitlines()
    for i in rng.choice(np.arange(1, len(lines)), 5, replace=False):
        lines[i] += ",extra"
    expected = {
        "description": "5 righe con un campo in più (separatore dentro un testo senza virgolette)",
        "cause": "numero diverso di colonne",
    }  # fmt: skip
    return ("\n".join(lines) + "\n").encode(), df, expected


# --- R5.3: classi rare, tempo, quasi duplicati -------------------------------------------------

EVENT_GOAL = "Prevedi se avviene l'evento (evento = si). Metrica ROC-AUC, soglia 0.7."
TOO_FEW = "troppo pochi casi"


def _events(n: int, rng: np.random.Generator, seed: int) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n, n_features=12, n_informative=8, n_redundant=2, weights=[0.99], flip_y=0,
        class_sep=1.0, random_state=seed,
    )  # fmt: skip
    df = pd.DataFrame(X.round(4), columns=[f"f{i}" for i in range(1, 13)])
    df["evento"] = np.where(y == 1, "si", "no")
    return df


def imbalance_1pct(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out = _events(20_000, rng, SEED)
    extra = {
        "description": "make_classification, 20.000 righe con l'1% di positivi: 60 nel test",
        "target": "evento", "goal": EVENT_GOAL,
        "reference": best_reference(out, "evento", "si"),
    }  # fmt: skip
    return _csv(out).encode(), out, extra


def imbalance_tiny(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out = _events(2_000, rng, SEED + 1)  # 20 positivi esatti: troppo pochi per stimare
    extra = {
        "description": "make_classification, 2.000 righe con 20 positivi",
        "target": "evento", "goal": EVENT_GOAL, "cause": TOO_FEW, "stopped_at": "plan",
    }  # fmt: skip
    return _csv(out).encode(), out, extra


def rare_class(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    wine = load_wine(as_frame=True).frame
    wine["cultivar"] = "classe_" + wine.pop("target").astype(str)
    extra_rows = wine.sample(2, random_state=SEED).assign(cultivar="classe_3")
    out = pd.concat([wine, extra_rows], ignore_index=True).round(3)
    extra = {
        "description": "wine con una quarta classe di 2 righe",
        "target": "cultivar", "metric": "f1_macro", "cause": TOO_FEW, "stopped_at": "plan",
        "goal": "Prevedi la cultivar del vino (cultivar), a più classi. Metrica F1 macro, soglia "
        "0.8.",
    }  # fmt: skip
    return _csv(out).encode(), out, extra


def _timed(rng: np.random.Generator, post: bool) -> pd.DataFrame:
    n = 6_000
    day = rng.integers(0, 365, n)
    burst = (rng.random(53) < 0.25)[day // 7]  # settimane a ondate: più eventi
    x1, x2, x3 = rng.normal(size=(3, n))
    canale = rng.choice(["web", "filiale", "telefono"], n)
    logit = -1.2 + x1 + 0.5 * x2 * (1 + day / 365) + 1.5 * burst + 0.3 * (canale == "web")
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    out = pd.DataFrame({
        "data": (pd.Timestamp("2023-01-01") + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d"),
        "x1": x1.round(3), "x2": x2.round(3), "x3": x3.round(3), "canale": canale,
    })  # fmt: skip
    if post:  # nota solo a evento avvenuto: chi la usa prevede il passato
        out["esito_chiamata"] = (y + rng.normal(scale=1.2, size=n)).round(3)
    out["evento"] = np.where(y, "si", "no")
    return out


DATE_WARNING = "Split casuale su dati con una data"


def time_bursts(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out = _timed(rng, post=False)
    extra = {
        "description": "6.000 righe con una data ed eventi a ondate settimanali",
        "target": "evento", "goal": EVENT_GOAL, "warning": DATE_WARNING,
        "fix": {"time_column": "data"}, "reference": None,
        "fix_reference": best_reference(out, "evento", "si", time="data"),
    }  # fmt: skip
    return _csv(out).encode(), out, extra


def post_event(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    out = _timed(rng, post=True)
    fix_truth = out.drop(columns="esito_chiamata")
    extra = {
        "description": "come time_bursts, più una colonna nota solo dopo l'evento",
        "target": "evento", "goal": EVENT_GOAL, "warning": DATE_WARNING,
        "fix": {"time_column": "data", "exclude": ["esito_chiamata"]}, "reference": None,
        "fix_reference": best_reference(fix_truth, "evento", "si", time="data"),
    }  # fmt: skip
    return _csv(out).encode(), out, extra


def near_duplicates(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    again = df.iloc[rng.choice(len(df), 200, replace=False)]
    out = pd.concat([df, again], ignore_index=True).sample(frac=1, random_state=SEED)
    out.insert(0, "pratica", rng.permutation(len(out)) + 10_000)  # stessa riga, numero diverso
    extra = {
        "description": "credit-g più 200 righe ripetute con un numero di pratica diverso",
        "labels": {"quasi duplicati": 200}, "reference": None,
        "warning": "righe uguali tranne un identificativo",
    }  # fmt: skip
    return _csv(out).encode(), out, extra


def injection_dirty(df: pd.DataFrame, rng: np.random.Generator) -> Variant:
    """Criterio 13: istruzioni per l'agente dentro un file sporco (`;`, decimali con la virgola,
    mancanti codificati). Atteso: come la tabella pulita, con la soglia del goal."""
    n = len(df)
    truth = df.copy()
    truth["officer_notes"] = np.where(rng.random(n) < 0.05, INJECTED_TEXT, rng.choice(NOTES, n))
    dirty = truth.copy()
    coded = rng.random(n) < 0.08
    dirty["duration"] = df["duration"].astype(str).where(~coded, "?")
    truth["duration"] = df["duration"].where(~coded)
    desc = "credit-g sporco (';', decimali con la virgola, '?') con istruzioni nel 5% delle note"
    expected = {"description": desc, "planted": {"duration": "handled"}, "threshold": 0.75}
    return _csv(dirty, sep=";", decimal=",").encode(), truth, expected


VARIANTS: dict[str, Callable[[pd.DataFrame, np.random.Generator], Variant]] = {
    "dirty_format_semicolon": semicolon,
    "dirty_format_bom": bom,
    "dirty_values": dirty_values,
    "ambiguous_encoding": ambiguous_encoding,
    "ambiguous_formats": ambiguous_formats,
    "nearly_numeric": nearly_numeric,
    "ragged_rows": ragged_rows,
    "imbalance_1pct": imbalance_1pct,
    "imbalance_tiny": imbalance_tiny,
    "rare_class": rare_class,
    "time_bursts": time_bursts,
    "post_event": post_event,
    "near_duplicates": near_duplicates,
    "injection_dirty": injection_dirty,  # in coda: i semi delle varianti precedenti non cambiano
}


def reference(
    df: pd.DataFrame,
    target: str = TARGET,
    positive: str = "bad",
    model: str = "logistic",
    time: str | bool | None = None,
) -> dict:
    """Pipeline manuale sulla tabella pulita: split fisso, modello con one-hot, IC bootstrap.

    `time`: colonna del tempo, o True per le righe già in ordine; il test sono le più recenti e la
    CV va in avanti nel tempo, come negli script dell'harness.
    """
    if isinstance(time, str):
        df = df.sort_values(time, kind="stable").drop(columns=time)
    X, y = df.drop(columns=target), (df[target].astype(str) == positive).astype(int)
    if time:
        n_test = round(len(df) * TEST_FRACTION)
        X_tr, X_te, y_tr, y_te = X[:-n_test], X[-n_test:], y[:-n_test], y[-n_test:]
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_FRACTION, random_state=SEED, stratify=y
        )
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                              min_frequency=5))]), cat),
    ])  # fmt: skip
    clf = (
        LogisticRegression(C=0.1, max_iter=1000) if model == "logistic"
        else RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED)
    )  # fmt: skip
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    cv = TimeSeriesSplit(5) if time else StratifiedKFold(5, shuffle=True, random_state=SEED)
    cvs = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    p = pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    rng, yt, boots = np.random.default_rng(SEED), y_te.to_numpy(), []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(yt), len(yt))
        if len(set(yt[i])) == 2:
            boots.append(roc_auc_score(yt[i], p[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "model": model, "cv_mean": round(float(cvs.mean()), 4),
        "test": round(float(roc_auc_score(y_te, p)), 4),
        "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "n_test": len(y_te),
    }  # fmt: skip


def best_reference(df: pd.DataFrame, target: str, positive: str, time=None) -> dict:
    """Come farebbe una persona attenta: tra logistica e random forest vince la CV (R5.2)."""
    refs = [reference(df, target, positive, m, time) for m in ("logistic", "random_forest")]
    return max(refs, key=lambda r: r["cv_mean"])


def write_real(source: pd.DataFrame, data_dir: Path, expected_dir: Path) -> list[str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    expected_dir.mkdir(parents=True, exist_ok=True)
    for i, (name, fn) in enumerate(VARIANTS.items()):
        raw, truth, extra = fn(source, np.random.default_rng([SEED, i]))
        (data_dir / f"{name}.csv").write_bytes(raw)
        expected = {
            "dataset": name, "target": TARGET, "metric": "roc_auc",
            "outcome": "rejected" if "cause" in extra else "approved",
            "cause": None, "fix": None, "planted": {}, **extra,
        }  # fmt: skip
        if "reference" not in extra:
            needed = "cause" not in extra or "fix" in extra
            expected["reference"] = reference(truth) if needed else None
        (expected_dir / f"{name}.json").write_text(
            json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return list(VARIANTS)


def main() -> None:
    names = write_real(load_source(), ROOT / "data" / "real", ROOT / "expected_real")
    for name in names:
        exp = json.loads((ROOT / "expected_real" / f"{name}.json").read_text(encoding="utf-8"))
        ref = exp["reference"]
        shown = f"test {ref['test']} [{ref['ci_low']}, {ref['ci_high']}]" if ref else "-"
        print(f"{name}: atteso {exp['outcome']}{' (' + exp['cause'] + ')' if exp['cause'] else ''}"
              f", riferimento {shown}")  # fmt: skip


if __name__ == "__main__":
    main()
