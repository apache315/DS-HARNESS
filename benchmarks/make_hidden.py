"""Leakage nascosto (Affidabilità, AF.0): nessuna colonna, da sola, rivela l'esito.

Uso: uv run python -m benchmarks.make_hidden && uv run python -m benchmarks.run_real \
    --data-dir benchmarks/data/hidden --expected-dir benchmarks/expected_hidden
- `leak_pair`: `totale` e `netto` (incassato) innocue da sole (AUC 0,53 e 0,62); il loro rapporto
  rivela chi non ha pagato (AUC 0,98). La logistica lo impara: da 0,81 a 0,90.
- `leak_late`: `giorni_ritardo` aggiornata dopo l'esito solo per il 30% delle righe; per le altre è
  il ritardo ordinario. Da sola AUC 0,78, sotto la soglia dello screening (0,9).
Esito atteso scritto prima di misurare (PIANO_AFFIDABILITA, criterio 7): run approvato, con
l'avvertenza del leakage combinato nel report. Prima di AF.3 manca: è il punto di partenza.
Stesso credit-g e stesso goal di bench-pipeline (`data/credit_g.csv`).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.make_benchmarks import load_source
from benchmarks.make_real import reference
from benchmarks.run_pipeline_benchmark import GOAL

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "hidden"
EXPECTED = ROOT / "expected_hidden"
TARGET, POSITIVE = "class", "bad"
# La domanda dell'avvertenza di AF.3: deve comparire nel report.
WARNING = "erano note prima dell'esito"


def leak_pair(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    bad, n = (df[TARGET] == POSITIVE).to_numpy(), len(df)
    total = np.round(rng.lognormal(8, 0.6, n), 0)
    ratio = np.where(bad, rng.uniform(0.5, 0.85, n), rng.uniform(0.88, 1.0, n))
    ratio = np.where(rng.random(n) < 0.05, rng.uniform(0.55, 1.0, n), ratio)  # segnale non esatto
    return df.assign(totale=total, netto=np.round(total * ratio, 0))


def leak_late(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    bad, n = (df[TARGET] == POSITIVE).to_numpy(), len(df)
    updated = rng.random(n) < 0.3
    days = np.where(updated, np.where(bad, rng.integers(30, 180, n), 0), rng.poisson(3, n))
    return df.assign(giorni_ritardo=days)


VARIANTS = {
    "leak_pair": (leak_pair, ["totale", "netto"], "rapporto tra due colonne che rivela l'esito"),
    "leak_late": (leak_late, ["giorni_ritardo"], "colonna aggiornata dopo l'esito per il 30%"),
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    source = load_source()
    for i, (name, (fn, columns, description)) in enumerate(VARIANTS.items()):
        df = fn(source, np.random.default_rng([42, 100 + i]))
        df.to_csv(DATA / f"{name}.csv", index=False)
        exp = {"dataset": name, "target": TARGET, "metric": "roc_auc", "goal": GOAL,
               "outcome": "approved", "cause": None, "fix": None, "planted": {},
               "description": description, "hidden_leak": columns, "warning": WARNING,
               "reference": reference(df, TARGET, POSITIVE)}  # fmt: skip
        (EXPECTED / f"{name}.json").write_text(json.dumps(exp, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")  # fmt: skip
        print(f"{name}: {len(df)} × {df.shape[1]}, riferimento {exp['reference']['test']}")


if __name__ == "__main__":
    main()
