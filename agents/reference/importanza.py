import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import OrdinalEncoder

# Script fisso dell'harness (Affidabilità, AF.3), mai scritto da un agente: quanto del risultato
# dipende da una o due colonne? Importanza per permutazione, media sui fold del solo train.
SEED, FOLDS, REPEATS = 42, 5, 3
MAX_FIT_CELLS, MAX_FIT_ROWS, MAX_VALID = 5_000_000, 50_000, 10_000   # tempi entro ~1 minuto
started = time.monotonic()
brief = json.load(open("artifacts/brief.json"))
split = json.load(open("artifacts/quality_report.json"))["split"]
df = pd.read_parquet("artifacts/clean.parquet")
target, positive = brief["target"], brief.get("positive_class")
kind, col = split.get("kind", "random"), split.get("column")
train = df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
regression = brief["task_type"] == "regression"
if regression:
    y, scoring = train[target].astype(float).to_numpy(), "r2"
elif positive is not None:
    y, scoring = (train[target].astype(str) == str(positive)).astype(int).to_numpy(), "roc_auc"
else:
    y, scoring = train[target].astype(str).to_numpy(), "f1_macro"
X = train.drop(columns=[target] + ([col] if col else []))
columns = X.columns.tolist()
cat = [c for c in columns if c not in X.select_dtypes("number").columns]
if cat:   # codici al posto delle categorie, una volta sola: le permutazioni non ricodificano
    X[cat] = OrdinalEncoder(encoded_missing_value=-1).fit_transform(X[cat].astype(str))
X = X.to_numpy(dtype=np.float32)
if kind == "time":   # righe in ordine di tempo: si valida sempre sul futuro, come la CV del Modeler
    folds = TimeSeriesSplit(FOLDS).split(X)
elif kind == "group":
    folds = GroupKFold(FOLDS).split(X, y, train[col])
elif regression:
    folds = KFold(FOLDS, shuffle=True, random_state=SEED).split(X)
else:
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y)
rng = np.random.default_rng(SEED)
max_fit = min(MAX_FIT_ROWS, MAX_FIT_CELLS // max(len(columns), 1))
Model = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
scores, importances = [], []
for fit_idx, val_idx in folds:
    if len(fit_idx) > max_fit:   # tabelle grandi: un campione basta a vedere chi domina
        fit_idx = rng.choice(fit_idx, max_fit, replace=False)
    if len(val_idx) > MAX_VALID // FOLDS:
        val_idx = rng.choice(val_idx, MAX_VALID // FOLDS, replace=False)
    model = Model(random_state=SEED).fit(X[fit_idx], y[fit_idx])
    scores.append(get_scorer(scoring)(model, X[val_idx], y[val_idx]))
    importances.append(permutation_importance(model, X[val_idx], y[val_idx], scoring=scoring,
                                              n_repeats=REPEATS, random_state=SEED).importances_mean)
imp = np.array(importances)
ranked = sorted(({"column": c, "mean": round(float(a), 4), "std": round(float(s), 4)}
                 for c, a, s in zip(columns, imp.mean(axis=0), imp.std(axis=0))), key=lambda d: -d["mean"])
out = {"schema_version": 1, "metric": scoring, "split": kind, "folds": len(scores), "rows": len(X),
       "rows_fit": max_fit, "validation": round(float(np.mean(scores)), 4), "importances": ranked,
       "seconds": round(time.monotonic() - started, 1)}
json.dump(out, open("artifacts/importance.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("metric", "folds", "validation", "seconds")}
                 | {"top": [(d["column"], d["mean"]) for d in ranked[:3]]}))
