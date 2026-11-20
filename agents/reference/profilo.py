import json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import roc_auc_score


def cramer(x, y):   # V di Cramér corretta (Bergsma): senza, cresce con il numero di categorie
    t = pd.crosstab(x, y)
    n, (r, k) = t.to_numpy().sum(), t.shape
    phi2 = max(0.0, chi2_contingency(t, correction=False).statistic / n - (k - 1) * (r - 1) / (n - 1))
    d = min(k - (k - 1) ** 2 / (n - 1), r - (r - 1) ** 2 / (n - 1)) - 1
    return (phi2 / d) ** 0.5 if d > 0 else 0.0


df = pd.read_csv("input/NOME.csv")
target, positive, task = "TARGET", "POSITIVE", "TASK"   # già compilati dal codice
rows_in = len(df)
df = df[df[target].notna()]   # le righe senza target non entrano in nessuna misura
limits = {"single_feature_auc": 0.9, "cramers_v": 0.6, "abs_spearman": 0.9, "correlation_ratio": 0.9}
y = df[target] if task == "regression" else df[target].astype(str)
classes = [str(positive)] if positive is not None else sorted(y.unique())
checks = []
for col in df.columns.drop(target):
    x = df[col]
    if x.nunique() < 2:   # colonna costante: nessuna informazione
        continue
    if pd.api.types.is_numeric_dtype(x):
        x = x.fillna(x.median())
        if task == "regression":
            method, v = "abs_spearman", abs(spearmanr(x, y).statistic)
        else:
            method, v = "single_feature_auc", max(max(a, 1 - a) for a in (roc_auc_score(y == k, x) for k in classes))
    elif x.nunique() <= len(x) / 2:
        if task == "regression":
            g = y.groupby(x.astype(str))
            method, v = "correlation_ratio", ((g.count() * (g.mean() - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()) ** 0.5
        else:
            method, v = "cramers_v", cramer(x, y)
    else:
        continue
    checks.append({"column": col, "method": method, "value": round(float(v), 4)})
force = [2 * c["value"] - 1 if c["method"] == "single_feature_auc" else c["value"] for c in checks]
middle = float(np.median(force))
strong = [c["value"] >= limits[c["method"]] and f >= middle + 0.25 for c, f in zip(checks, force)]
few = sum(strong) <= 2   # il leakage è raro: tante colonne forti sono un problema facile, non un trucco
for c, f, s in zip(checks, force, strong):
    c["suspect"] = bool((s and few) or f >= 0.98)
report = {"schema_version": 1, "rows_in": rows_in, "rows_out": rows_in,
          "missing_by_column": {c: int(n) for c, n in df.isna().sum().items() if n},
          "duplicates_found": int(df.duplicated().sum()), "duplicates_removed": 0,
          "transformations": [], "leakage_checks": checks}
json.dump(report, open("artifacts/quality_report.json", "w"), indent=1)
summary = {k: report[k] for k in ("rows_in", "duplicates_found", "missing_by_column")}
summary["columns_checked"] = len(checks)    # il rapporto completo è nel file, non nell'output
summary["suspect"] = [c["column"] for c in checks if c["suspect"]]
print(json.dumps(summary))
