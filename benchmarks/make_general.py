"""Dataset reali di altri domini per M7, con un riferimento fatto a mano (come il notebook di M0).

Uso: uv run python -m benchmarks.make_general
Scrive benchmarks/data/general/<nome>.csv (ignorato da git) e
benchmarks/expected_general/<nome>.json (versionato): obiettivo, tipo di problema, metrica e i
numeri di una pipeline manuale semplice e corretta, contro cui confrontare quella degli agenti.
I dati sono inclusi in scikit-learn: niente download, niente dati personali identificabili.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_wine
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED, TEST_FRACTION, BOOTSTRAP = 42, 0.3, 1000
ROOT = Path(__file__).parent

DATASETS = {
    "diabetes": {
        "goal": (
            "Prevedi la progressione della malattia a un anno (colonna progression). "
            "Metrica R2, soglia 0.4."
        ),
        "task_type": "regression",
        "target": "progression",
        "metric": "r2",
    },
    "wine": {
        "goal": (
            "Prevedi la varietà del vino (colonna cultivar, tre classi). "
            "Metrica F1 macro, soglia 0.9."
        ),
        "task_type": "classification",
        "target": "cultivar",
        "metric": "f1_macro",
    },
}


def load(name: str) -> pd.DataFrame:
    if name == "diabetes":
        d = load_diabetes(as_frame=True, scaled=False)
        return d.frame.rename(columns={"target": "progression"})
    w = load_wine(as_frame=True)
    df = w.frame.drop(columns="target")
    df["cultivar"] = [w.target_names[i] for i in w.target]
    return df


def reference(df: pd.DataFrame, spec: dict) -> dict:
    """Pipeline manuale: split fisso, CV sul solo train, una valutazione sul test, IC bootstrap."""
    regression = spec["task_type"] == "regression"
    target = spec["target"]
    X, y = df.drop(columns=target), df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_FRACTION, random_state=SEED, stratify=None if regression else y
    )
    if regression:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        base, scoring = DummyRegressor(), "r2"
        cv = KFold(5, shuffle=True, random_state=SEED)

        def score(a, b):
            return r2_score(a, b)
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        base, scoring = DummyClassifier(strategy="most_frequent"), "f1_macro"
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

        def score(a, b):
            return f1_score(a, b, average="macro")

    cvs = cross_val_score(model, X_tr, y_tr, cv=cv, scoring=scoring)
    pred = model.fit(X_tr, y_tr).predict(X_te)
    rng, yt, boots = np.random.default_rng(SEED), np.asarray(y_te), []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(yt), len(yt))
        boots.append(score(yt[i], pred[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    base_test = score(y_te, base.fit(X_tr, y_tr).predict(X_te))
    return {
        "model": str(model.steps[-1][1]),
        "cv_mean": round(float(cvs.mean()), 4),
        "cv_std": round(float(cvs.std()), 4),
        "test": round(float(score(y_te, pred)), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "baseline_test": round(float(base_test), 4),
        "n_test": len(y_te),
    }


def write_general(data_dir: Path, expected_dir: Path) -> list[str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    expected_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in DATASETS.items():
        df = load(name)
        df.to_csv(data_dir / f"{name}.csv", index=False)
        expected = {
            "dataset": name, **spec, "rows": len(df), "columns": list(df.columns),
            "seed": SEED, "test_fraction": TEST_FRACTION, "reference": reference(df, spec),
        }  # fmt: skip
        (expected_dir / f"{name}.json").write_text(
            json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return list(DATASETS)


def main() -> None:
    for name in write_general(ROOT / "data" / "general", ROOT / "expected_general"):
        ref = json.loads((ROOT / "expected_general" / f"{name}.json").read_text())["reference"]
        print(
            f"{name}: test {ref['test']} [{ref['ci_low']}, {ref['ci_high']}], "
            f"CV {ref['cv_mean']} ± {ref['cv_std']}, baseline {ref['baseline_test']}"
        )


if __name__ == "__main__":
    main()
