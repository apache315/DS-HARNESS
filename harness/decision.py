"""Punto di decisione (Affidabilità, AF.2): a che probabilità segnalare un caso, dall'harness.

Lo script del Modeler salva le previsioni in `artifacts/predictions.parquet` (colonne `split`,
`y`, `p`): fuori dal fold per il train, quella già usata per la ROC-AUC per il test. Il codice:
- ricalcola la ROC-AUC del test e la confronta con `metrics.json`;
- sulle previsioni fuori dal fold, una tabella di punti di lavoro e, se il brief lo chiede
  (`decision`), la soglia che massimizza F1 o che costa meno;
- applica quella soglia una volta al test, con intervalli bootstrap.
Come `TunedThresholdClassifierCV` di scikit-learn: la soglia si sceglie fuori dal fold, mai sul
test.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import roc_auc_score

from harness.run import Run
from harness.schemas import (
    Brief,
    DecisionPoint,
    DecisionReport,
    Metrics,
    OperatingPoint,
    problem_kind,
)

PREDICTIONS = "predictions.parquet"
DECISION = "decision.json"
SHARES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)
BOOTSTRAP = 1000
AUC_TOLERANCE = 1e-6
# Numeri secondari che lo script di riferimento scrive; gli altri (soglie, F1 scelti sul test) no.
SECONDARY_KEYS = {"average_precision", "prevalence"}


def _load(run: Run, name: str, schema):
    path = run.artifacts_dir / name
    try:
        return schema.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None


def binary_brief(run: Run) -> Brief | None:
    brief = _load(run, "brief.json", Brief)
    return brief if brief is not None and problem_kind(brief) == "binary" else None


def read_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = {"split", "y", "p"} - set(df.columns)
    if missing:
        raise ValueError(f"colonne mancanti: {sorted(missing)}")
    if not df["split"].isin(["train", "test"]).all():
        raise ValueError("`split` deve valere train o test")
    if not df["y"].isin([0, 1]).all() or not df["p"].between(0, 1).all():
        raise ValueError("`y` deve essere 0/1 e `p` una probabilità tra 0 e 1")
    return df


def _counts(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[int, int, int]:
    """Segnalati, veri positivi tra i segnalati, positivi in tutto."""
    flagged = p >= threshold
    return int(flagged.sum()), int((flagged & (y == 1)).sum()), int(y.sum())


def _scores(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[float, float, float]:
    """Precisione, richiamo, F1 alla soglia."""
    k, tp, pos = _counts(y, p, threshold)
    precision = tp / k if k else 0.0
    recall = tp / pos if pos else 0.0
    f1 = 2 * tp / (k + pos) if k + pos else 0.0
    return precision, recall, f1


def operating_points(y: np.ndarray, p: np.ndarray) -> list[OperatingPoint]:
    order = np.sort(p)[::-1]
    out = []
    for share in SHARES:
        threshold = float(order[max(1, round(share * len(p))) - 1])
        precision, recall, _ = _scores(y, p, threshold)
        point = OperatingPoint(share=share, threshold=round(threshold, 4),
                               precision=round(precision, 4), recall=round(recall, 4))  # fmt: skip
        out.append(point)
    return out


def _candidates(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per ogni soglia distinta (probabilità in ordine decrescente): segnalati e veri positivi."""
    order = np.argsort(-p, kind="stable")
    ps, tp = p[order], np.cumsum(y[order])
    last = np.r_[ps[1:] != ps[:-1], True]  # a parità di probabilità si segnalano tutti insieme
    return ps[last], np.arange(1, len(p) + 1)[last], tp[last]


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    thresholds, k, tp = _candidates(y, p)
    return float(thresholds[np.argmax(2 * tp / (k + y.sum()))])


def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float, fp: float, fn: float) -> float:
    """Costo medio per caso: falsi allarmi per il loro costo più casi mancati per il loro."""
    k, tp, pos = _counts(y, p, threshold)
    return (fp * (k - tp) + fn * (pos - tp)) / len(y)


def min_cost_threshold(y: np.ndarray, p: np.ndarray, fp: float, fn: float) -> float:
    thresholds, k, tp = _candidates(y, p)
    costs = fp * (k - tp) + fn * (y.sum() - tp)
    if fn * y.sum() <= costs.min():  # non segnalare nessuno costa meno
        return float(np.nextafter(1.0, 2.0))
    return float(thresholds[np.argmin(costs)])


def _interval(values: list[float]) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def choose(brief: Brief, oof: pd.DataFrame, test: pd.DataFrame, seed: int) -> DecisionPoint | None:
    if brief.decision is None:
        return None
    y, p = oof["y"].to_numpy(), oof["p"].to_numpy()
    yt, pt = test["y"].to_numpy(), test["p"].to_numpy()
    fp = fn = None
    if brief.decision == "costs" and brief.costs:
        fp, fn = brief.costs["false_positive"], brief.costs["false_negative"]
        threshold = min_cost_threshold(y, p, fp, fn)
    else:
        threshold = best_f1_threshold(y, p)
    precision, recall, f1 = _scores(yt, pt, threshold)
    rng, precisions, recalls = np.random.default_rng(seed), [], []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(yt), len(yt))
        bp, br, _ = _scores(yt[i], pt[i], threshold)
        precisions.append(bp)
        recalls.append(br)
    costed = fp is not None and fn is not None
    return DecisionPoint(
        rule=brief.decision, threshold=round(min(threshold, 1.0), 4),
        oof_f1=round(_scores(y, p, threshold)[2], 4),
        oof_cost=round(expected_cost(y, p, threshold, fp, fn), 4) if costed else None,
        test_flagged=round(float((pt >= threshold).mean()), 4),
        test_precision=round(precision, 4), test_precision_ci=_interval(precisions),
        test_recall=round(recall, 4), test_recall_ci=_interval(recalls), test_f1=round(f1, 4),
        test_cost=round(expected_cost(yt, pt, threshold, fp, fn), 4) if costed else None,
    )  # fmt: skip


def write_decision(run: Run) -> DecisionReport | None:
    """Dopo il Modeler: `decision.json` per i problemi binari con previsioni leggibili."""
    target = run.artifacts_dir / DECISION
    target.unlink(missing_ok=True)  # mai un punto di decisione di un tentativo precedente
    brief, path = binary_brief(run), run.artifacts_dir / PREDICTIONS
    metrics = _load(run, "metrics.json", Metrics)
    if brief is None or metrics is None or not path.is_file():
        return None
    try:
        df = read_predictions(path)
    except (ValueError, OSError):
        return None  # lo dice la verifica delle previsioni
    oof, test = df[df["split"] == "train"], df[df["split"] == "test"]
    if oof["y"].nunique() < 2 or test["y"].nunique() < 2:
        return None
    report = DecisionReport(
        rows_oof=len(oof),
        prevalence_oof=round(float(oof["y"].mean()), 4),
        prevalence_test=round(float(test["y"].mean()), 4),
        points=operating_points(oof["y"].to_numpy(), oof["p"].to_numpy()),
        chosen=choose(brief, oof, test, metrics.seed),
    )
    target.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def load_decision(run: Run) -> DecisionReport | None:
    return _load(run, DECISION, DecisionReport)


def recomputed_auc(df: pd.DataFrame) -> float:
    test = df[df["split"] == "test"]
    return float(roc_auc_score(test["y"], test["p"]))


def decision_numbers(run: Run) -> list[float]:
    """Numeri di `decision.json`, ammessi nella narrativa del Reporter."""
    path = run.artifacts_dir / DECISION
    if not path.is_file():
        return []
    out: list[float] = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, int | float):
            out.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(json.loads(path.read_text(encoding="utf-8")))
    return out
