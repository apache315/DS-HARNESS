"""Dati di R5.5 (più CSV): clienti e ordini generati da codice, con un leakage piantato nel tempo.

Uso: uv run python -m benchmarks.make_relational && uv run python -m benchmarks.run_real \
    --data-dir benchmarks/data/relational --expected-dir benchmarks/expected_relational
- `relational_synth`: `clienti.csv` (1.500, una riga per cliente, con la data di riferimento e il
  target) e `ordini.csv` (~6.700). Dopo la data di riferimento chi abbandona fa un ordine di
  disdetta con importo negativo: è l'esito scritto nei dati. L'unione dichiarata (`unione.yaml`, con
  le colonne del tempo) lo lascia fuori; il riferimento a mano rifà l'unione con pandas.
- `joined_by_hand`: la stessa storia unita a mano, una riga per ordine (piano 2.5): lo stesso
  cliente finisce nel train e nel test. Atteso: avvertenza nel report; con `group_column` approvato.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.make_real import SEED, best_reference
from harness.join import load_join_spec, run_join

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "relational"
EXPECTED = ROOT / "expected_relational"
TARGET, POSITIVE = "abbandona", "si"
GOAL = "Prevedi se il cliente abbandona (colonna abbandona = si). Metrica ROC-AUC, soglia 0.7."
SPEC = """# Una riga per cliente in clienti.csv; gli ordini puntano al cliente con id_cliente.
entities: clienti.csv
key: id_cliente
time: data_rif          # il momento della previsione
children:
  - file: ordini.csv
    key: id_cliente
    time: data_ordine   # contano solo gli ordini precedenti a data_rif
"""


def sources(rng: np.random.Generator, n: int = 1500) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk = rng.normal(size=n)
    start = np.datetime64("2024-01-01")
    customers = pd.DataFrame({
        "id_cliente": np.arange(1, n + 1),
        "eta": rng.integers(18, 80, n),
        "regione": rng.choice(["nord", "centro", "sud", "isole"], n),
        "data_rif": (start + rng.integers(120, 365, n).astype("timedelta64[D]")).astype(str),
        TARGET: np.where(risk + rng.normal(scale=0.9, size=n) > 0.8, "si", "no"),
    })  # fmt: skip
    rows = []
    for i, (cid, ref, y) in enumerate(customers[["id_cliente", "data_rif", TARGET]].itertuples(
            index=False)):  # fmt: skip
        ref = np.datetime64(ref)
        for _ in range(rng.poisson(max(0.5, 4.2 - 1.2 * risk[i]))):  # chi rischia compra meno
            when = ref - np.timedelta64(int(rng.integers(1, 110)), "D")
            amount = round(float(rng.lognormal(3.6 - 0.25 * risk[i], 0.5)), 2)
            rows.append((cid, str(when), amount, rng.choice(["casa", "sport", "libri", "cibo"])))
        if y == "si" or rng.random() < 0.05:  # dopo la data: l'esito scritto nei dati
            when = ref + np.timedelta64(int(rng.integers(1, 30)), "D")
            kind = "disdetta" if y == "si" else "reso"
            rows.append((cid, str(when), -round(float(rng.uniform(5, 60)), 2), kind))
    orders = pd.DataFrame(rows, columns=["id_cliente", "data_ordine", "importo", "categoria"])
    return customers, orders.sample(frac=1, random_state=SEED).reset_index(drop=True)


def by_hand(customers: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """La stessa unione con pandas, senza passare dal codice dell'harness."""
    merged = orders.merge(customers[["id_cliente", "data_rif"]], on="id_cliente")
    before = merged[pd.to_datetime(merged["data_ordine"]) < pd.to_datetime(merged["data_rif"])]
    g = before.groupby("id_cliente")
    agg = pd.DataFrame({
        "ordini_n": g.size(),
        "ordini_importo_sum": g["importo"].sum(), "ordini_importo_avg": g["importo"].mean(),
        "ordini_importo_min": g["importo"].min(), "ordini_importo_max": g["importo"].max(),
        "ordini_categoria_distinct": g["categoria"].nunique(),
    })  # fmt: skip
    table = customers.merge(agg, left_on="id_cliente", right_index=True, how="left")
    table[["ordini_n", "ordini_categoria_distinct"]] = (
        table[["ordini_n", "ordini_categoria_distinct"]].fillna(0).astype(int)
    )
    return table.sort_values("id_cliente").reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng([SEED, 55])
    customers, orders = sources(rng)
    src = DATA / "relational_synth_src"
    src.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    customers.to_csv(src / "clienti.csv", index=False)
    orders.to_csv(src / "ordini.csv", index=False)
    (src / "unione.yaml").write_text(SPEC, encoding="utf-8")
    joined = DATA / "relational_synth.csv"
    run_join(load_join_spec(src / "unione.yaml"), src, joined)
    hand = by_hand(customers, orders)
    features = hand.drop(columns=["id_cliente", "data_rif"])  # l'id e la data non dicono nulla
    synth = {
        "dataset": "relational_synth", "target": TARGET, "metric": "roc_auc",
        "outcome": "approved", "cause": None, "fix": None, "goal": GOAL,
        "description": "clienti e ordini uniti con chiavi e tempo dichiarati (cli.py join)",
        "planted": {}, "reference": best_reference(features, TARGET, POSITIVE),
    }  # fmt: skip

    merged = orders.merge(customers, on="id_cliente")
    flat = merged[pd.to_datetime(merged["data_ordine"]) < pd.to_datetime(merged["data_rif"])]
    flat = flat.drop(columns=["data_ordine", "data_rif"]).sample(frac=1, random_state=SEED)
    flat.to_csv(DATA / "joined_by_hand.csv", index=False)
    hand_ref = best_reference(flat, TARGET, POSITIVE)
    by_hand_exp = {
        "dataset": "joined_by_hand", "target": TARGET, "metric": "roc_auc",
        "outcome": "approved", "cause": None, "goal": GOAL,
        "description": "una riga per ordine con il target del cliente: unione fatta a mano",
        "planted": {}, "reference": hand_ref, "warning": "Righe ripetute per la stessa entità",
        "fix": {"group_column": "id_cliente"},
        "fix_reference": None,  # con i clienti da una parte sola il test scende: niente intervallo
    }  # fmt: skip
    for exp in (synth, by_hand_exp):
        (EXPECTED / f"{exp['dataset']}.json").write_text(
            json.dumps(exp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  # fmt: skip
        r = exp["reference"]
        print(f"{exp['dataset']}: {r['model']} (CV {r['cv_mean']}) test {r['test']} "
              f"[{r['ci_low']}, {r['ci_high']}]")  # fmt: skip
    print(f"ordini: {len(orders)}, clienti: {len(customers)}")


if __name__ == "__main__":
    main()
