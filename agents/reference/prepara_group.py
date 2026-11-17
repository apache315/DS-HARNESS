import json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

report, brief = json.load(open("artifacts/quality_report.json")), json.load(open("artifacts/brief.json"))
target, seed, test_fraction = brief["target"], 42, 0.3
COLUMN = "COLONNA"
drop = [c["column"] for c in report["leakage_checks"] if c["suspect"] and c["column"] != COLUMN]
df = pd.read_csv("input/NOME.csv")
rows_in = len(df)
no_target = int(df[target].isna().sum())                      # righe senza target: inutilizzabili
df = df[df[target].notna()].drop(columns=drop).drop_duplicates()  # duplicati dopo aver tolto le colonne
train_pos, test_pos = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
                           .split(df, groups=df[COLUMN]))      # un gruppo sta tutto da una parte
df["split"] = "train"
df.iloc[test_pos, df.columns.get_loc("split")] = "test"
split = {"kind": "group", "column": COLUMN, "stratified_by": None}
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
