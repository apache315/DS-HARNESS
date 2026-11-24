"""Dati pubblici reali per R5 (Adult e Bank Marketing di UCI, CC BY 4.0), dal file originale.

Uso: uv run python -m benchmarks.make_public && uv run python -m benchmarks.run_real \
    --data-dir benchmarks/data/public --expected-dir benchmarks/expected_public
Scarica gli zip da URL fissi (una volta, in benchmarks/data/public/raw, ignorato da git), ne
verifica lo sha256 e legge i file dentro lo zip senza estrarli. Adult non ha intestazione: si
aggiunge quella di `adult.names`, il resto dei byte resta com'è. Il riferimento a mano legge i file
come farebbe una persona attenta (spazi dopo la virgola, `;`), senza passare dall'ingresso, toglie i
duplicati esatti come lo script di preparazione e tiene il modello migliore per CV tra logistica e
random forest, i candidati dello script del Modeler sotto le 50.000 righe di train.
"""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from benchmarks.make_real import best_reference
from harness.importance import QUESTION

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "public"
EXPECTED = ROOT / "expected_public"
THRESHOLD = 0.75

# nome -> (url, sha256 dello zip, percorso dentro lo zip; uno zip annidato si apre con "|")
SOURCES = {
    "adult": (
        "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
        "adult.data",
    ),
    "bank_marketing": (
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
        "bank-additional.zip|bank-additional/bank-additional-full.csv",
    ),
}
ADULT_HEADER = (
    "age,workclass,fnlwgt,education,education-num,marital-status,occupation,relationship,race,sex,"
    "capital-gain,capital-loss,hours-per-week,native-country,income\n"
)
DATASETS = {
    "adult": {
        "description": "Adult (UCI): reddito oltre 50.000 dollari; virgola seguita da spazio, "
        "'?' nelle categoriche, intestazione aggiunta da adult.names",
        "target": "income", "positive": ">50K",
        "goal": "Prevedi se una persona ha un reddito annuo oltre 50.000 dollari (income = >50K). "
        f"Metrica ROC-AUC, soglia {THRESHOLD}.",
        "planted": {"income": "handled", "workclass": "handled"},
    },
    "bank_marketing": {
        "description": "Bank Marketing (UCI, bank-additional-full): separatore ';', 'unknown' come "
        "categoria, pdays = 999 per 'mai contattato'",
        "target": "y", "positive": "yes",
        "goal": "Prevedi se il cliente sottoscrive il deposito a termine (y = yes). "
        f"Metrica ROC-AUC, soglia {THRESHOLD}.",
        "planted": {"pdays": "declared"},
        # Note UCI: righe in ordine di data (maggio 2008 - novembre 2010); `duration` si conosce
        # solo a chiamata finita. Con la dichiarazione: split nel tempo e senza `duration`.
        "fix": {"time_order": True, "exclude": ["duration"]},
        "warning": QUESTION,  # senza dichiarazione: `duration` regge da sola il risultato (AF.3)
    },
}  # fmt: skip


def fetch(name: str) -> bytes:
    url, sha256, member = SOURCES[name]
    raw_dir = DATA / "raw"
    path = raw_dir / f"{name}.zip"
    if not path.is_file():
        raw_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310  URL fisso
            path.write_bytes(r.read())
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha256:
        raise SystemExit(f"{path}: sha256 diverso da quello atteso, file non usato")
    for part in member.split("|"):
        blob = zipfile.ZipFile(io.BytesIO(blob)).read(part)
    return blob


def by_hand(name: str, raw: bytes) -> pd.DataFrame:
    if name == "adult":
        return pd.read_csv(io.BytesIO(ADULT_HEADER.encode() + raw), skipinitialspace=True)
    return pd.read_csv(io.BytesIO(raw), sep=";")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    for name, meta in DATASETS.items():
        raw = fetch(name)
        data = (ADULT_HEADER.encode() + raw) if name == "adult" else raw
        (DATA / f"{name}.csv").write_bytes(data)
        table = by_hand(name, raw)
        ref = best_reference(table.drop_duplicates(), meta["target"], meta["positive"])
        fix = meta.get("fix")
        expected = {
            "dataset": name, "target": meta["target"], "metric": "roc_auc", "outcome": "approved",
            "cause": None, "fix": fix, "description": meta["description"],
            "goal": meta["goal"], "planted": meta["planted"], "reference": ref,
        }  # fmt: skip
        if meta.get("warning"):
            expected["warning"] = meta["warning"]
        if fix:
            kept = table.drop(columns=fix.get("exclude", [])).drop_duplicates()
            expected["fix_reference"] = best_reference(
                kept, meta["target"], meta["positive"], time=True
            )
        (EXPECTED / f"{name}.json").write_text(
            json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for key in ("reference", "fix_reference"):
            if r := expected.get(key):
                print(f"{name} {key}: {r['model']} (CV {r['cv_mean']}) test {r['test']} "
                      f"[{r['ci_low']}, {r['ci_high']}]")  # fmt: skip


if __name__ == "__main__":
    main()
