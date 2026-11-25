import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold,
                                     TimeSeriesSplit)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

SEED = 42
REPEATS, ROBUST = 1, False
brief = json.load(open("artifacts/brief.json"))
df = pd.read_parquet("artifacts/clean.parquet")
target, positive = brief["target"], brief["positive_class"]
train, test = df[df["split"] == "train"], df[df["split"] == "test"]
split = json.load(open("artifacts/quality_report.json"))["split"]
kind, col = split.get("kind", "random"), split.get("column")
not_features = [target, "split"] + ([col] if col else [])         # tempo o gruppo: mai una feature
X_tr, X_te = train.drop(columns=not_features), test.drop(columns=not_features)
y_tr = (train[target].astype(str) == str(positive)).astype(int)   # target 0/1 o testo: confronto come testo
y_te = (test[target].astype(str) == str(positive)).astype(int)
num = X_tr.select_dtypes("number").columns.tolist()
cat = [c for c in X_tr.columns if c not in num]
big = len(X_tr) > 50_000   # oltre: niente foresta (non sta nei tempi), codifica densa


def make(est):
    dense = big or isinstance(est, HistGradientBoostingClassifier)   # il boosting vuole dati densi
    scale = (QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100_000,
                                 random_state=SEED) if ROBUST else StandardScaler())  # valori lontanissimi
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", scale)]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="infrequent_if_exist",  # categorie rare
                                              min_frequency=5, max_categories=50,     # in un gruppo
                                              sparse_output=not dense))]), cat)])
    return Pipeline([("pre", pre), ("clf", est)])


cands = {"logistic": LogisticRegression(C=0.1, max_iter=1000),
         "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED)}
if not big:   # oltre, la foresta in CV non sta nei tempi
    cands["random_forest"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED)
base = DummyClassifier(strategy="most_frequent")
rand = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED) if REPEATS > 1 else StratifiedKFold(5, shuffle=True, random_state=SEED)
cv = {"time": TimeSeriesSplit(5), "group": StratifiedGroupKFold(5, shuffle=True, random_state=SEED)}.get(kind, rand)  # la CV segue lo split
groups = train[col] if kind == "group" else None


def cv_run(est):   # CV con le previsioni fuori dal fold: servono all'harness per il punto di decisione
    scores, total, seen = [], np.zeros(len(y_tr)), np.zeros(len(y_tr))
    for f, v in cv.split(X_tr, y_tr, groups):
        p = make(est).fit(X_tr.iloc[f], y_tr.iloc[f]).predict_proba(X_tr.iloc[v])[:, 1]
        total[v], seen[v] = total[v] + p, seen[v] + 1
        scores.append(roc_auc_score(y_tr.iloc[v], p))
    return np.array(scores), np.where(seen > 0, total / np.maximum(seen, 1), np.nan)  # media tra le ripetizioni


runs = {n: cv_run(e) for n, e in {**cands, "base": base}.items()}
cvr = {n: r[0] for n, r in runs.items()}
best = max(cands, key=lambda n: cvr[n].mean())
p_best = make(cands[best]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]    # unica valutazione sul test
test_value = float(roc_auc_score(y_te, p_best))
pd.DataFrame({"split": ["train"] * len(y_tr) + ["test"] * len(y_te), "y": np.r_[y_tr, y_te],
              "p": np.r_[runs[best][1], p_best]}).dropna().to_parquet("artifacts/predictions.parquet")  # soglie e punto di decisione: li calcola l'harness, non questo script
rng, yt, boots = np.random.default_rng(SEED), y_te.to_numpy(), []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt))
    if len(set(yt[i])) == 2:
        boots.append(roc_auc_score(yt[i], p_best[i]))
lo, hi = np.percentile(boots, [2.5, 97.5])
base_test = float(roc_auc_score(y_te, make(base).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]))


def params(e):
    return {k: v for k, v in e.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))}


metrics = {
    "schema_version": 1, "metric": brief["success_metric"], "seed": SEED,
    "baseline": {"name": "majority_class", "cv_mean": float(cvr["base"].mean()), "test": base_test},
    "models": [{"name": n, "hyperparameters": params(e), "cv_mean": float(cvr[n].mean()),
                "cv_std": float(cvr[n].std())} for n, e in cands.items()],
    "best_model": best,
    "test": {"model": best, "value": test_value, "ci_low": float(lo), "ci_high": float(hi)},
    "test_evaluations": 1,  # solo il modello scelto è valutato sul test (la baseline è un riferimento)
    "secondary": {"average_precision": float(average_precision_score(y_te, p_best)),  # per chi decide
                  "prevalence": float(y_te.mean())},
    "procedure": {"cv_folds": 5, "cv_repeats": REPEATS, "robust_scaling": ROBUST},
}
json.dump(metrics, open("artifacts/metrics.json", "w"), indent=2)
print(json.dumps(metrics))
