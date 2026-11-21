"""Tabelle grandi di R5.6: generate da codice, con segnale noto.

Uso: uv run python -m benchmarks.make_large && uv run python -m benchmarks.run_real \
    --data-dir benchmarks/data/large --expected-dir benchmarks/expected_large
- `large_150k` (150.000 × 24): oltre il vecchio limite, sotto il nuovo; tutte le righe.
- `large_1m` (1.000.000 × 29): oltre 200.000 righe; analisi sul campione dichiarato.
- `wide_500` (20.000 × 500): tante colonne, quasi tutte rumore.
- `too_wide` (100 × 2.001): oltre il limite di colonne, si ferma all'ingresso.
Criteri (`scale` nelle attese, PIANO_R5 2.4): nessuno script in timeout o oltre il tetto di memoria,
run entro 15 minuti, nessun risultato di un tool oltre 6.000 caratteri, campione dichiarato quando
serve. Il riferimento a mano è una logistica (la foresta in CV su 200.000 righe non sta nei tempi).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.make_real import reference

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "large"
EXPECTED = ROOT / "expected_large"
TARGET, POSITIVE = "abbandona", "si"
GOAL = "Prevedi se il cliente abbandona (colonna abbandona = si). Metrica ROC-AUC, soglia 0.7."
REFERENCE_ROWS = 200_000


def table(n: int, columns: int, seed: int) -> pd.DataFrame:
    """Segnale in 3 numeriche e una categorica; il resto è rumore."""
    rng = np.random.default_rng([42, seed])
    x = rng.normal(size=(n, columns - 3)).astype(np.float32).round(3)
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(columns - 3)])
    df["piano"] = rng.choice(["base", "plus", "pro"], n)
    df["canale"] = rng.choice(["app", "web", "negozio", "telefono"], n)
    score = 1.1 * df["x0"] - 0.8 * df["x1"] + 0.5 * df["x2"] + (df["piano"] == "base") * 0.6
    df[TARGET] = np.where(score + rng.normal(scale=1.2, size=n) > 0.5, "si", "no")
    return df


def write(name: str, df: pd.DataFrame, **extra) -> None:
    path = DATA / f"{name}.csv"
    df.to_csv(path, index=False)
    exp = {"dataset": name, "target": TARGET, "metric": "roc_auc", "goal": GOAL, "fix": None,
           "planted": {}, "outcome": "approved", "cause": None, **extra}  # fmt: skip
    (EXPECTED / f"{name}.json").write_text(json.dumps(exp, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")  # fmt: skip
    size = path.stat().st_size / 1e6
    print(f"{name}: {len(df)} × {df.shape[1]}, {size:.0f} MB, riferimento {extra.get('reference')}")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    scale = {"max_minutes": 15, "max_tool_chars": 6000}
    for name, n, cols in (("large_150k", 150_000, 24), ("large_1m", 1_000_000, 29),
                          ("wide_500", 20_000, 500)):  # fmt: skip
        df = table(n, cols, seed=n + cols)
        ref_rows = df.sample(min(n, REFERENCE_ROWS), random_state=42)
        write(name, df, reference=reference(ref_rows, TARGET, POSITIVE, "logistic"),
              scale={**scale, "sample": n > REFERENCE_ROWS})  # fmt: skip
    wide = table(100, 2001, seed=7)
    write("too_wide", wide, outcome="rejected", cause="colonne", reference=None)


if __name__ == "__main__":
    main()
