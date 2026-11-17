"""Dati personali finti ma validi (R4): codici con il checksum giusto, nomi e indirizzi plausibili.

Servono ai test di `harness/pii.py` e ai benchmark di R4.4. Nessun dato vero: i nomi vengono da
elenchi brevi, i codici sono generati e poi completati con la cifra di controllo di python-stdnum.
"""

import random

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
