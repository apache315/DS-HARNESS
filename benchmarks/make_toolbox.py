"""Cassetta degli attrezzi (Prodotto, P.1): ogni regola scatta dove deve e solo lì.

Uso: make bench-toolbox (genera i dati, poi benchmarks.run_real su data/toolbox e expected_toolbox).
- `extreme_values`: credit-g con il 2% dei valori di credit_amount, duration e age moltiplicato per
  20-100 (errori di inserimento). Attesi: quantili per il modello lineare e CV ripetuta (700 righe).
- `rare_positives`: 8.000 transazioni sintetiche, circa 5% di frodi. Attese probabilità naturali e
  la frase che lo spiega; niente CV ripetuta (5.600 righe di train), niente quantili.
- `plain`: credit-g così com'è, il controllo: nessun falso allarme sui valori lontani.
Esito atteso scritto prima di misurare: run approvato, sopra il riferimento fatto a mano.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.make_benchmarks import load_source
from benchmarks.make_real import best_reference
from benchmarks.run_pipeline_benchmark import GOAL

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "toolbox"
EXPECTED = ROOT / "expected_toolbox"
FRAUD_GOAL = (
    "Prevedi se una transazione è una frode (colonna frode = si). Metrica ROC-AUC, soglia 0.75."
)


def extreme_values(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.astype({"credit_amount": float, "duration": float, "age": float})
    for col in ("credit_amount", "duration", "age"):
        rows = rng.choice(len(df), int(0.02 * len(df)), replace=False)
        df.loc[rows, col] = (df[col].iloc[rows] * rng.uniform(20, 100, len(rows))).round(0)
    return df


def rare_positives(_: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = 8_000
    amount = rng.lognormal(4, 1.0, n).round(2)
    hour = rng.integers(0, 24, n)
    channel = rng.choice(["web", "app", "pos"], n, p=[0.5, 0.3, 0.2])
    prior = rng.poisson(2, n)
    night = (hour < 6) | (hour > 22)
    logit = -6.3 + 0.6 * np.log(amount) + 1.6 * night + 1.1 * (channel == "web") - 0.4 * prior
    fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({"importo": amount, "ora": hour, "canale": channel,
                         "acquisti_precedenti": prior,
                         "frode": np.where(fraud, "si", "no")})  # fmt: skip


VARIANTS = {
    "extreme_values": (extreme_values, "class", "bad", GOAL,
                       {"robust_scaling": True, "cv_repeats": 5, "imbalanced": False},
                       "trasformati in quantili"),
    "rare_positives": (rare_positives, "frode", "si", FRAUD_GOAL,
                       {"robust_scaling": False, "cv_repeats": 1, "imbalanced": True},
                       "probabilità restano quelle naturali"),
    "plain": (lambda df, _: df, "class", "bad", GOAL,
              {"robust_scaling": False, "cv_repeats": 5, "imbalanced": False},
              "nessuna correzione"),
}  # fmt: skip


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    source = load_source()
    for i, (name, (fn, target, positive, goal, toolbox, method)) in enumerate(VARIANTS.items()):
        df = fn(source.copy(), np.random.default_rng([42, 200 + i]))
        df.to_csv(DATA / f"{name}.csv", index=False)
        about = (__doc__ or "").split(f"`{name}`: ")[1].split("\n- ")[0]
        exp = {"dataset": name, "target": target, "metric": "roc_auc", "goal": goal,
               "outcome": "approved", "cause": None, "fix": None, "planted": {},
               "description": " ".join(about.split()),
               "toolbox": toolbox, "method": method,
               "reference": best_reference(df, target, positive)}  # fmt: skip
        (EXPECTED / f"{name}.json").write_text(json.dumps(exp, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")  # fmt: skip
        share = (df[target] == positive).mean()
        print(f"{name}: {len(df)} × {df.shape[1]}, positivi {share:.1%}, "
              f"riferimento {exp['reference']['model']} {exp['reference']['test']}")  # fmt: skip


if __name__ == "__main__":
    main()
