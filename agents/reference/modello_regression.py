import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

SEED = 42
REPEATS, ROBUST = 1, False
brief = json.load(open("artifacts/brief.json"))
df = pd.read_parquet("artifacts/clean.parquet")
target = brief["target"]
train, test = df[df["split"] == "train"], df[df["split"] == "test"]
split = json.load(open("artifacts/quality_report.json"))["split"]
kind, col = split.get("kind", "random"), split.get("column")
not_features = [target, "split"] + ([col] if col else [])         # tempo o gruppo: mai una feature
X_tr, X_te = train.drop(columns=not_features), test.drop(columns=not_features)
y_tr, y_te = train[target].astype(float), test[target].astype(float)
num = X_tr.select_dtypes("number").columns.tolist()
cat = [c for c in X_tr.columns if c not in num]
big = len(X_tr) > 50_000   # oltre: niente foresta (non sta nei tempi), codifica densa


def make(est):
    dense = big or isinstance(est, HistGradientBoostingRegressor)   # il boosting vuole dati densi
    scale = (QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100_000,
                                 random_state=SEED) if ROBUST else StandardScaler())  # valori lontanissimi
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", scale)]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="infrequent_if_exist",  # categorie rare
                                              min_frequency=5, max_categories=50,     # in un gruppo
                                              sparse_output=not dense))]), cat)])
    return Pipeline([("pre", pre), ("clf", est)])


cands = {"ridge": Ridge(alpha=1.0),
         "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=SEED)}
if not big:   # oltre, la foresta in CV non sta nei tempi
    cands["random_forest"] = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=SEED)
base = DummyRegressor()   # predice la media del train
rand = RepeatedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED) if REPEATS > 1 else KFold(5, shuffle=True, random_state=SEED)
cv = {"time": TimeSeriesSplit(5), "group": GroupKFold(5)}.get(kind, rand)  # la CV segue lo split
groups = train[col] if kind == "group" else None
cvr = {n: cross_val_score(make(e), X_tr, y_tr, cv=cv, groups=groups, scoring="r2") for n, e in {**cands, "base": base}.items()}
best = max(cands, key=lambda n: cvr[n].mean())
p_best = make(cands[best]).fit(X_tr, y_tr).predict(X_te)    # unica valutazione sul test
test_value = float(r2_score(y_te, p_best))
rng, yt, boots = np.random.default_rng(SEED), y_te.to_numpy(), []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt))
    boots.append(r2_score(yt[i], p_best[i]))
lo, hi = np.percentile(boots, [2.5, 97.5])
base_test = float(r2_score(y_te, make(base).fit(X_tr, y_tr).predict(X_te)))


def params(e):
    return {k: v for k, v in e.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))}


metrics = {
    "schema_version": 1, "metric": brief["success_metric"], "seed": SEED,
    "baseline": {"name": "mean", "cv_mean": float(cvr["base"].mean()), "test": base_test},
    "models": [{"name": n, "hyperparameters": params(e), "cv_mean": float(cvr[n].mean()),
                "cv_std": float(cvr[n].std())} for n, e in cands.items()],
    "best_model": best,
    "test": {"model": best, "value": test_value, "ci_low": float(lo), "ci_high": float(hi)},
    "test_evaluations": 1,  # solo il modello scelto è valutato sul test (la baseline è un riferimento)
    "procedure": {"cv_folds": 5, "cv_repeats": REPEATS, "robust_scaling": ROBUST},
}
json.dump(metrics, open("artifacts/metrics.json", "w"), indent=2)
print(json.dumps(metrics))
