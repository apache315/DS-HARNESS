"""Dati personali finti ma validi (R4): codici con il checksum giusto, nomi e indirizzi plausibili.

Servono ai test di `harness/pii.py` e ai benchmark di R4.4 (`main`, in fondo al file). Nessun
dato vero: i nomi vengono da elenchi brevi, i codici sono generati e poi completati con la cifra di
controllo di python-stdnum.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from stdnum import iban as std_iban
from stdnum import luhn
from stdnum.it import codicefiscale

FIRST = ("Mario", "Giulia", "Luca", "Francesca", "Marco", "Chiara", "Andrea", "Sara", "Paolo",
         "Elena", "Giorgio", "Anna", "Davide", "Martina", "Stefano", "Laura")  # fmt: skip
LAST = ("Rossi", "Bianchi", "Esposito", "Romano", "Colombo", "Ricci", "Marino", "Greco", "Bruno",
        "Gallo", "Conti", "De Luca", "Mancini", "Costa", "Giordano", "D'Angelo")  # fmt: skip
STREETS = ("Via Roma", "Viale Europa", "Piazza Garibaldi", "Corso Italia", "Via Dante",
           "Via Verdi", "Largo Augusto", "Via Mazzini")  # fmt: skip
MONTHS = "ABCDEHLMPRST"
OMOCODIA = "LMNPQRSTUV"
CF_DIGITS = (14, 13, 12, 10, 9, 7, 6)  # posizioni delle cifre, sostituite da destra negli omocodici


def _letters(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ABCDEFGHILMNOPRSTUVZ") for _ in range(n))


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def codice_fiscale(rng: random.Random, omocodia: int = 0) -> str:
    day = rng.randint(1, 28) + rng.choice((0, 40))
    base = (_letters(rng, 6) + _digits(rng, 2) + rng.choice(MONTHS) + f"{day:02d}"
            + rng.choice("ABCDEFGHILM") + _digits(rng, 3))  # fmt: skip
    chars = list(base)
    for pos in CF_DIGITS[:omocodia]:
        chars[pos] = OMOCODIA[int(chars[pos])]
    base = "".join(chars)
    return base + codicefiscale.calc_check_digit(base)


def partita_iva(rng: random.Random) -> str:
    base = _digits(rng, 7) + f"{rng.randint(1, 100):03d}"  # ufficio provinciale: 001-100
    return base + luhn.calc_check_digit(base)


def iban(rng: random.Random) -> str:
    bban = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + _digits(rng, 10) + _digits(rng, 12)
    return "IT" + std_iban.calc_check_digits("IT00" + bban) + bban


def carta(rng: random.Random) -> str:
    base = rng.choice("45") + _digits(rng, 14)
    return base + luhn.calc_check_digit(base)


def nome(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def email(rng: random.Random, i: int) -> str:
    return f"{rng.choice(FIRST).lower()}.{rng.choice(LAST).lower().replace(' ', '')}{i}@example.it"


def telefono(rng: random.Random) -> str:
    return rng.choice(("+39 ", "", "0039 ")) + "3" + _digits(rng, 2) + " " + _digits(rng, 7)


def indirizzo(rng: random.Random) -> str:
    return f"{rng.choice(STREETS)} {rng.randint(1, 200)}"


def targa(rng: random.Random) -> str:
    plate = "ABCDEFGHJKLMNPRSTVWXYZ"
    return (
        "".join(rng.choice(plate) for _ in range(2))
        + _digits(rng, 3)
        + "".join(rng.choice(plate) for _ in range(2))
    )


# --- dataset del benchmark (R4.4, KDD-11) ------------------------------------------------------
# Uso: uv run python -m benchmarks.make_pii && uv run python -m benchmarks.run_real \
#     --data-dir benchmarks/data/pii --expected-dir benchmarks/expected_pii
# - `pii_synth`: 2.000 clienti con 11 colonne personali (anche `medico_curante`, nomi in una
#   colonna dal nome qualunque), CAP, età e sesso (k-anonimato) ed esche che devono restare.
# - `pii_group`: 6.000 movimenti di 1.500 clienti; il codice fiscale è la colonna dei gruppi
#   dichiarata (`fix`): diventa uno pseudonimo e lo split per gruppi funziona.
# Il riferimento a mano usa la stessa tabella senza colonne personali (`pii_clean`). I valori
# personali piantati vanno in `<dataset>.secrets.txt`: nessuno deve comparire nei file del run.


ROOT = Path(__file__).parent
DATA = ROOT / "data" / "pii"
EXPECTED = ROOT / "expected_pii"
TARGET, POSITIVE = "abbandona", "si"
GOAL = "Prevedi se il cliente abbandona (colonna abbandona = si). Metrica ROC-AUC, soglia 0.7."
PERSONAL = ["nome", "cognome", "codice_fiscale", "email", "telefono", "iban", "partita_iva",
            "carta", "indirizzo", "targa", "medico_curante"]  # fmt: skip
CAPS = ["20121", "20122", "20135", "00184", "00185", "10121", "40121", "80121"]


def customers(n: int, seed: int) -> pd.DataFrame:
    rng, r = np.random.default_rng([42, seed]), random.Random(seed)
    piano = rng.choice(["base", "plus", "pro"], n)
    x = rng.normal(size=(n, 3))
    eta = rng.integers(25, 76, n)
    score = 1.2 * x[:, 0] - 0.8 * x[:, 1] + (piano == "base") * 0.7 + (eta - 50) * 0.02
    churn = score + rng.normal(scale=1.0, size=n) > 0.4
    products = [f"Prodotto {c}" for c in "ABCDEFGHIJKL"]
    articles = [str(r.randrange(10**10, 10**11)) for _ in range(50)]
    return pd.DataFrame({
        "nome": [r.choice(FIRST) for _ in range(n)],
        "cognome": [r.choice(LAST) for _ in range(n)],
        "codice_fiscale": [codice_fiscale(r, omocodia=int(i % 10 == 0)) for i in range(n)],
        "email": [email(r, i) for i in range(n)],
        "telefono": [telefono(r) for _ in range(n)],
        "iban": [iban(r) for _ in range(n)],
        "partita_iva": [partita_iva(r) for _ in range(n)],
        "carta": [carta(r) for _ in range(n)],
        "indirizzo": [indirizzo(r) for _ in range(n)],
        "targa": [targa(r) for _ in range(n)],
        "medico_curante": [nome(r) for _ in range(n)],
        "cap": [r.choice(CAPS) for _ in range(n)],
        "eta": eta, "sesso": rng.choice(["M", "F"], n),
        "x1": x[:, 0].round(4), "x2": x[:, 1].round(4), "x3": x[:, 2].round(4), "piano": piano,
        "nome_prodotto": [r.choice(products) for _ in range(n)],
        "codice_articolo": [r.choice(articles) for _ in range(n)],
        TARGET: np.where(churn, "si", "no"),
    })  # fmt: skip


def secrets(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """I valori da non ritrovare: nomi e cognomi da soli sono parole comuni, restano fuori."""
    single = {"nome", "cognome"}
    return sorted({str(v) for c in columns if c not in single for v in df[c]})


def write(name: str, df: pd.DataFrame, exp: dict, masked: list[str]) -> None:
    df.to_csv(DATA / f"{name}.csv", index=False)
    (DATA / f"{name}.secrets.txt").write_text("\n".join(secrets(df, masked)) + "\n", "utf-8")
    exp = {"dataset": name, "target": TARGET, "metric": "roc_auc", "outcome": "approved",
           "cause": None, "goal": GOAL, "planted": {}, "pii_masked": sorted(masked),
           "pii_secrets": f"{name}.secrets.txt", **exp}  # fmt: skip
    (EXPECTED / f"{name}.json").write_text(json.dumps(exp, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")  # fmt: skip


def main() -> None:
    from benchmarks.make_real import best_reference

    DATA.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    synth = customers(2000, seed=1)
    clean = synth.drop(columns=PERSONAL)
    ref = best_reference(clean, TARGET, POSITIVE)
    write("pii_synth", synth, {
        "description": "11 colonne personali, CAP+età+sesso, esche; riferimento senza personali",
        "reference": ref, "fix": None,
    }, PERSONAL)  # fmt: skip

    people = customers(1500, seed=2)[["codice_fiscale", "email", "eta", "sesso", "x1", "x2",
                                      "piano", TARGET]]  # fmt: skip
    rng = np.random.default_rng([42, 3])
    rows = people.iloc[rng.integers(0, len(people), 6000)].reset_index(drop=True)
    rows["importo"] = rng.lognormal(3, 0.7, len(rows)).round(2)
    rows["canale"] = rng.choice(["app", "web", "negozio"], len(rows))
    write("pii_group", rows, {
        "description": "movimenti di clienti ripetuti; codice fiscale come gruppo (pseudonimo)",
        "reference": None, "fix": {"group_column": "codice_fiscale"}, "fix_reference": None,
    }, ["codice_fiscale", "email"])  # fmt: skip
    print(
        f"pii_synth: riferimento {ref['model']} test {ref['test']} [{ref['ci_low']}, "
        f"{ref['ci_high']}]; pii_group: {len(rows)} movimenti di {len(people)} clienti"
    )


if __name__ == "__main__":
    main()
