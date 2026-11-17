import json
import pandas as pd
from sklearn.model_selection import train_test_split

report, brief = json.load(open("artifacts/quality_report.json")), json.load(open("artifacts/brief.json"))
target, seed, test_fraction = brief["target"], 42, 0.3
strata = None if brief["task_type"] == "regression" else target  # si stratifica solo una classificazione
drop = [c["column"] for c in report["leakage_checks"] if c["suspect"]]  # le sospette del profilo
df = pd.read_csv("input/NOME.csv")
rows_in = len(df)
no_target = int(df[target].isna().sum())                      # righe senza target: inutilizzabili
df = df[df[target].notna()].drop(columns=drop).drop_duplicates()  # duplicati dopo aver tolto le colonne
train_idx, test_idx = train_test_split(
    df.index, test_size=test_fraction, stratify=df[strata] if strata else None, random_state=seed
)
df["split"] = "train"
df.loc[test_idx, "split"] = "test"
split = {"kind": "random", "column": None, "stratified_by": strata}
# --- uguale in tutti gli script di preparazione ---
df.to_parquet("artifacts/clean.parquet", index=False)
n_test = int((df["split"] == "test").sum())
values = {c["column"]: c["value"] for c in report["leakage_checks"]}
report["rows_out"] = len(df)
report["duplicates_removed"] = rows_in - no_target - len(df)
report["transformations"] = [{"description": f"Rimossa la colonna {c}: leakage ({values.get(c)})",
                              "reason": "contiene quasi il target", "script": "scripts/prepara.py"}
                             for c in drop]
if no_target:
    report["transformations"].append({"description": f"Tolte {no_target} righe senza target",
                                      "reason": "non si possono usare", "script": "scripts/prepara.py"})
report["split"] = {**split, "seed": seed, "test_fraction": test_fraction,
                   "n_train": len(df) - n_test, "n_test": n_test}
json.dump(report, open("artifacts/quality_report.json", "w"), indent=1)
print(json.dumps({k: report[k] for k in ("rows_out", "duplicates_removed", "transformations", "split")}))
