"""Verifiche deterministiche sugli artefatti di un run: codice, non giudizio di un modello.

Ogni verifica restituisce `CheckResult` con gravità; un `blocker` non superato ferma la pipeline.
L'orchestratore li tiene in `state.json` (non scrivibile dagli agenti) e ne scrive una copia in
`artifacts/checks.json`, che il Reporter legge per dichiarare i limiti.
Interfaccia: `run_checks(run, stage) -> list[CheckResult]`, `write_checks(run, stages)`.
"""

import dataclasses
import json
import re
from dataclasses import asdict, dataclass
from typing import Literal

import pandas as pd
from pydantic import ValidationError
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import roc_auc_score

from harness.decision import (
    AUC_TOLERANCE,
    PREDICTIONS,
    SECONDARY_KEYS,
    binary_brief,
    decision_numbers,
    read_predictions,
    recomputed_auc,
)
from harness.events import read_events
from harness.importance import QUESTION, RESULT, load_importance, suspects
from harness.ingest import load_ingest
from harness.run import Run
from harness.schemas import (
    METRIC_FOR,
    Brief,
    IngestReport,
    Issue,
    Metrics,
    Narrative,
    QualityReport,
    Verdict,
    expected_suspects,
    problem_kind,
)
from harness.toolbox import compiled_params, load_toolbox

Severity = Literal["blocker", "major", "minor"]
TEST_FRACTION_RANGE = (0.1, 0.5)
MAX_STRATA_GAP = 1.0  # casi di una classe nel test: al più uno lontano da righe × quota del test
MAX_UNIQUE_SHARE = (
    0.5  # una categorica quasi tutta di valori distinti è un identificatore, non un segnale
)
# Un test oltre la CV di più di così, con l'intervallo tutto sopra la CV, non è caso: il test è
# entrato nell'addestramento o nella scelta. Stessa soglia della regola dell'Evaluator.
MAX_TEST_OVER_CV = 0.08
MIN_GAIN_OVER_BASELINE = (
    0.02  # l'estremo inferiore dell'IC deve superare la baseline di almeno questo
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    severity: Severity
    ok: bool
    detail: str
    file: str | None = None
    # Valorizzati da run_checks: a chi rimandare il lavoro se questa verifica fallisce.
    category: str = "other"
    send_back_to: str | None = None


def load_artifact(run: Run, name: str, schema):
    """L'artefatto validato, o None se manca o non rispetta il contratto."""
    path = run.artifacts_dir / name
    if not path.is_file():
        return None
    try:
        return schema.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError:
        return None


# Risultato di un modello che tira a caso: una soglia non sopra non dice niente (IEEE: 0,5).
CHANCE = {"roc_auc": 0.5, "r2": 0.0}


def check_brief(run: Run) -> list[CheckResult]:
    brief = load_artifact(run, "brief.json", Brief)
    if brief is None:
        return [
            CheckResult(
                "brief valido", "blocker", False, "brief.json assente o non valido", "brief.json"
            )
        ]
    out = [CheckResult("brief valido", "blocker", True, "schema rispettato", "brief.json")]
    kind = problem_kind(brief)
    out.append(
        CheckResult(
            "brief: tipo di problema supportato",
            "blocker",
            kind is not None,
            f"{brief.task_type}: supportati classificazione (binaria o a più classi) e regressione"
            if kind is None
            else kind,
            "brief.json",
        )
    )
    if kind is None:
        return out
    out.append(
        CheckResult(
            "brief: target dichiarato",
            "blocker",
            bool(brief.target),
            "serve `target`, la colonna da prevedere" if not brief.target else brief.target,
            "brief.json",
        )
    )
    ingest = load_ingest(run)
    removed = {f.column for f in ingest.pii if f.action == "tolta"} if ingest else set()
    if brief.target in removed:
        out.append(
            CheckResult(
                "brief: target non è un dato personale",
                "blocker",
                False,
                f"`{brief.target}` è un dato personale ed è stata tolta dalla tabella: scegli "
                "un'altra colonna, oppure mettila in `pii_keep` (solo con un modello su questo "
                "computer)",
                "ingest.json",
            )  # fmt: skip
        )
    out.append(
        CheckResult(
            "brief: metrica adatta al problema",
            "blocker",
            brief.success_metric == METRIC_FOR[kind],
            f"{brief.success_metric}; per {kind} la metrica è {METRIC_FOR[kind]}",
            "brief.json",
        )
    )
    chance = CHANCE.get(brief.success_metric)
    if brief.threshold is not None and chance is not None:
        out.append(
            CheckResult(
                "brief: risultato minimo sopra il caso",
                "minor",
                brief.threshold > chance,
                f"{brief.threshold}: un modello che tira a caso fa {chance}"
                if brief.threshold <= chance
                else str(brief.threshold),
                "brief.json",
            )  # fmt: skip
        )
    return out


def check_scripts(run: Run) -> list[CheckResult]:
    """Ogni script citato nel rapporto esiste ed è stato eseguito con esito 0."""
    report = load_artifact(run, "quality_report.json", QualityReport)
    if report is None:
        return []
    ok_scripts = {
        e["script"]
        for e in read_events(run.root / "events.jsonl")
        if e["kind"] == "script_run" and e["exit_code"] == 0 and not e["timed_out"]
    }
    out = []
    for t in report.transformations:
        exists = (run.root / t.script).is_file()
        ran = t.script in ok_scripts
        out.append(
            CheckResult(
                f"script citato eseguito: {t.script}",
                "major",
                exists and ran,
                "ok"
                if exists and ran
                else ("script mancante" if not exists else "mai eseguito con esito 0"),
                t.script,
            )
        )
    return out


def check_report_columns(run: Run) -> list[CheckResult]:
    """Le colonne citate nel rapporto esistono nell'input; ogni colonna tolta è dichiarata."""
    report = load_artifact(run, "quality_report.json", QualityReport)
    source = next(iter(sorted(run.input_dir.glob("*.csv"))), None)
    if report is None or source is None:
        return []
    f = "quality_report.json"
    header = list(pd.read_csv(source, nrows=0).columns)
    unknown = sorted({c.column for c in report.leakage_checks} - set(header))
    out = [
        CheckResult(
            "colonne del rapporto presenti nell'input",
            "blocker",
            not unknown,
            f"colonne che non esistono nel dataset: {', '.join(unknown)}" if unknown else "ok",
            f,
        )
    ]
    parquet = run.artifacts_dir / "clean.parquet"
    if parquet.is_file():
        try:
            kept = set(pd.read_parquet(parquet).columns)
        except (OSError, ValueError):
            return out  # lo segnala check_split
        removed = [c for c in header if c not in kept]
        said = " ".join(t.description for t in report.transformations)
        undeclared = [  # a parola intera: "mileage" non dichiara "age"
            c for c in removed if not re.search(rf"(?<!\w){re.escape(c)}(?!\w)", said)
        ]
        out.append(
            CheckResult(
                "colonne tolte dichiarate nel rapporto",
                "blocker",
                not undeclared,
                f"tolte senza dichiararlo: {', '.join(undeclared)}" if undeclared else "ok",
                f,
            )
        )
    return out


def check_split(run: Run) -> list[CheckResult]:
    path = run.artifacts_dir / "clean.parquet"
    report = load_artifact(run, "quality_report.json", QualityReport)
    brief = load_artifact(run, "brief.json", Brief)
    f = "clean.parquet"
    if not path.is_file():
        return [CheckResult("clean.parquet presente", "blocker", False, "file mancante", f)]
    try:
        df = pd.read_parquet(path)
    except (OSError, ValueError) as e:
        return [
            CheckResult("clean.parquet leggibile", "blocker", False, f"{type(e).__name__}: {e}", f)
        ]

    if "split" not in df.columns:
        return [
            CheckResult("colonna split presente", "blocker", False, "manca la colonna `split`", f)
        ]
    values = set(df["split"].unique())
    valid_values = values <= {"train", "test"} and {"train", "test"} <= values
    out = [
        CheckResult(
            "split con valori train e test",
            "blocker",
            valid_values,
            f"valori trovati: {sorted(map(str, values))}",
            f,
        )
    ]
    if not valid_values:
        return out

    data = df.drop(columns="split")
    n_test = int((df["split"] == "test").sum())
    fraction = n_test / len(df)
    lo, hi = TEST_FRACTION_RANGE
    out.append(
        CheckResult(
            "quota del test ragionevole",
            "major",
            lo <= fraction <= hi,
            f"test = {fraction:.1%} delle righe (ammesso {lo:.0%}-{hi:.0%})",
            f,
        )
    )
    # Righe identiche tra train e test: il test non sarebbe più indipendente (leakage).
    hashes = pd.util.hash_pandas_object(data, index=False)
    shared = set(hashes[df["split"] == "train"]) & set(hashes[df["split"] == "test"])
    out.append(
        CheckResult(
            "nessuna riga identica tra train e test",
            "blocker",
            not shared,
            f"{len(shared)} righe distinte compaiono in entrambi" if shared else "ok",
            f,
        )
    )
    if report is not None:
        out.append(
            CheckResult(
                "rows_out coerente con clean.parquet",
                "major",
                report.rows_out == len(df),
                f"rapporto: {report.rows_out}, file: {len(df)}",
                f,
            )
        )
        out.append(
            CheckResult(
                "split documentato nel rapporto",
                "major",
                report.split is not None
                and (report.split.n_train, report.split.n_test) == (len(df) - n_test, n_test),
                "ok" if report.split else "il rapporto non descrive lo split",
                "quality_report.json",
            )
        )
    if brief is not None and brief.target and brief.target in data.columns:
        out += _split_kind_checks(run, df, report, brief)
    elif brief is not None and brief.target:
        out.append(
            CheckResult(
                "target presente in clean.parquet", "blocker", False, f"manca `{brief.target}`", f
            )
        )
    return out


def declared_split(run: Run) -> tuple[str, str | None]:
    """Lo split dichiarato dall'utente nel file --spec (ingest.json): tipo e colonna."""
    path = run.root / "ingest.json"
    if not path.is_file():
        return "random", None
    spec = IngestReport.model_validate_json(path.read_text(encoding="utf-8")).spec
    return spec.split_kind(), spec.time_column or spec.group_column


def declared_column_line(column: str | None) -> str:
    """La riga di `scripts/prepara.py` che fissa lo split dichiarato dall'utente."""
    what = " (l'ordine delle righe del file)" if column is None else ""
    return f"COLUMN = {column!r}  # dichiarato dall'utente{what}: non cambiarlo"


def _split_kind_checks(
    run: Run, df: pd.DataFrame, report: QualityReport | None, brief: Brief
) -> list[CheckResult]:
    """Lo split è quello dichiarato: tempo in avanti, gruppi separati, classi contate."""
    f = "clean.parquet"
    split = report.split if report is not None else None
    kind, column = (split.kind, split.column) if split else ("random", None)
    want = declared_split(run)
    detail = (f"dichiarato {want[0]} ({want[1] or 'ordine del file'}), fatto {kind} "
              f"({column or 'ordine del file'})")  # fmt: skip
    if (kind, column) != want and want[0] != "random":
        # Senza la riga esatta Gemma rifaceva lo stesso script al rimando (KDD-54).
        line = declared_column_line(want[1]).split("  #")[0]
        detail += f"; in scripts/prepara.py scrivi `{line}`"
    out = [CheckResult("split come dichiarato", "blocker", (kind, column) == want, detail,
                       "quality_report.json")]  # fmt: skip
    is_test = df["split"] == "test"
    if column is not None and column not in df.columns:
        return out + [CheckResult(f"colonna {column} presente", "blocker", False, "manca", f)]
    if kind == "time":
        if column is None:  # righe in ordine di tempo: il test sono le ultime
            ok = bool(is_test.iloc[len(df) - int(is_test.sum()) :].all())
            detail = "il test sono le ultime righe" if ok else "il test non sono le ultime righe"
        else:
            t = df[column]
            last_train, first_test = t[~is_test].max(), t[is_test].min()
            ok = bool(last_train <= first_test)
            detail = f"train fino a {last_train}, test da {first_test}"
        out.append(CheckResult("test dopo il train nel tempo", "blocker", ok, detail, f))
    elif kind == "group":
        shared = set(df.loc[~is_test, column]) & set(df.loc[is_test, column])
        detail = f"{len(shared)} gruppi in entrambi" if shared else "ok"
        out.append(CheckResult("nessun gruppo sia in train sia in test", "blocker", not shared,
                               detail, f, category="leakage"))  # fmt: skip
    elif problem_kind(brief) != "regression":  # la regressione non si stratifica
        y = df[brief.target].astype(str)
        share = is_test.mean()
        expected = y.value_counts() * share
        got = y[is_test].value_counts().reindex(expected.index, fill_value=0)
        gap = (got - expected).abs()
        worst = str(gap.idxmax())
        out.append(
            CheckResult(
                "split stratificato sul target",
                "major",
                float(gap.max()) <= MAX_STRATA_GAP,
                f"classe {worst}: {int(got[worst])} casi nel test, attesi {expected[worst]:.1f}",
                f,
            )
        )
    return out


def check_metrics(run: Run) -> list[CheckResult]:
    metrics = load_artifact(run, "metrics.json", Metrics)
    f = "metrics.json"
    if metrics is None:
        return [
            CheckResult(
                "metrics.json valido", "blocker", False, "assente o non conforme allo schema", f
            )
        ]
    out = [
        CheckResult("metrics.json valido", "blocker", True, "baseline, modelli e test presenti", f)
    ]
    out.append(
        CheckResult(
            "test set usato una sola volta",
            "blocker",
            metrics.test_evaluations == 1,
            f"test_evaluations = {metrics.test_evaluations}",
            f,
        )
    )
    best = next(m for m in metrics.models if m.name == metrics.best_model)
    out.append(
        CheckResult(
            "il modello scelto batte la baseline in CV",
            "major",
            best.cv_mean > metrics.baseline.cv_mean,
            f"{best.name}: {best.cv_mean:.3f} contro baseline {metrics.baseline.cv_mean:.3f}",
            f,
        )
    )
    # Le verifiche seguenti assumono una metrica in cui più alto è meglio (vedi check_usefulness).
    top = max(m.cv_mean for m in metrics.models)
    out.append(
        CheckResult(
            "modello scelto in CV, non sul test",
            "blocker",
            best.cv_mean >= top - 1e-9,
            f"scelto {best.name} (CV {best.cv_mean:.3f}), migliore in CV {top:.3f}",
            f,
        )
    )
    gap = metrics.test.value - best.cv_mean
    low = metrics.test.ci_low if metrics.test.ci_low is not None else metrics.test.value
    # Nel tempo CV e test misurano periodi diversi: lo scarto non prova un test usato per scegliere.
    timed = declared_split(run)[0] == "time"
    out.append(
        CheckResult(
            "test coerente con la CV",
            "minor" if timed else "blocker",
            not (gap > MAX_TEST_OVER_CV and low > best.cv_mean),
            f"test {metrics.test.value:.3f} (IC da {low:.3f}) contro CV {best.cv_mean:.3f}"
            + (" (split nel tempo: periodi diversi)" if timed else ""),
            f,
        )
    )
    brief = load_artifact(run, "brief.json", Brief)
    if brief is not None:
        out.append(
            CheckResult(
                "metrica uguale a quella del brief",
                "major",
                metrics.metric == brief.success_metric,
                f"metrics: {metrics.metric}, brief: {brief.success_metric}",
                f,
            )
        )
    report = load_artifact(run, "quality_report.json", QualityReport)
    if report is not None and report.split is not None:
        out.append(
            CheckResult(
                "seed coerente con lo split",
                "major",
                metrics.seed == report.split.seed,
                f"metrics: {metrics.seed}, split: {report.split.seed}",
                f,
            )
        )
    return out


def _visible_text(html: str) -> str:
    html = re.sub(r"<(style|script)\b.*?</\1>", " ", html, flags=re.S | re.I)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def _floats_in(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _floats_in(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _floats_in(v)]
    return []


# Numeri tra 0 e 1 con 2-4 decimali (metriche, intervalli, soglie) nel testo di un report.
_METRIC_NUMBER = re.compile(r"(?<![\d.])[01]\.\d{2,4}(?!\d)")


def check_report(run: Run) -> list[CheckResult]:
    path = run.artifacts_dir / "report.html"
    f = "report.html"
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return [CheckResult("report.html presente", "blocker", False, "file mancante o vuoto", f)]
    text = _visible_text(path.read_text(encoding="utf-8")).lower()
    out = [
        CheckResult("report.html presente", "blocker", True, f"{len(text)} caratteri di testo", f)
    ]
    metrics = load_artifact(run, "metrics.json", Metrics)
    if metrics is None:
        return out
    for label, value in (
        ("test del modello scelto", metrics.test.value),
        ("baseline sul test", metrics.baseline.test),
    ):
        shown = any(fmt.format(value) in text for fmt in ("{:.3f}", "{:.4f}", "{:.2f}"))
        out.append(
            CheckResult(
                f"il report riporta il valore: {label}",
                "major",
                shown,
                f"{value:.4f} {'presente' if shown else 'assente'} nel testo",
                f,
            )
        )
    out.append(
        CheckResult(
            "il report cita la baseline", "major", "baseline" in text, "parola `baseline`", f
        )
    )
    return out


def _harness_numbers(run: Run) -> set[str]:
    """Numeri citati dall'harness in state.json (verifiche e issue delle fasi diverse dal report).

    Si escludono quelli della fase report: citano i numeri respinti e li renderebbero ammessi.
    """
    path = run.root / "state.json"
    if not path.is_file():
        return set()
    state = json.loads(path.read_text(encoding="utf-8"))
    texts = [
        c["detail"]
        for stage, rec in state.get("stages", {}).items()
        if stage != "report"
        for c in rec["checks"]
    ]
    texts += [
        i["evidence"]
        for h in state.get("history", [])
        if h["stage"] != "report"
        for i in h["issues"]
    ]
    return {n for t in texts for n in _METRIC_NUMBER.findall(t)}


def check_narrative(run: Run) -> list[CheckResult]:
    """I numeri tra 0 e 1 del Reporter devono venire da metrics.json, dal brief o dall'harness.

    La narrativa è l'unico testo di un modello nel report: i numeri veri li compone il codice.
    """
    narrative = load_artifact(run, "narrative.json", Narrative)
    f = "artifacts/narrative.json"
    if narrative is None:
        return [CheckResult("narrative.json valido", "blocker", False, "assente o non valido", f)]
    brief = load_artifact(run, "brief.json", Brief)
    metrics = load_artifact(run, "metrics.json", Metrics)
    values = _floats_in(json.loads(metrics.model_dump_json())) if metrics else []
    if brief is not None and brief.threshold is not None:
        values.append(float(brief.threshold))
    values += decision_numbers(run)
    allowed = {fmt.format(v) for v in values for fmt in ("{:.2f}", "{:.3f}", "{:.4f}")}
    allowed |= _harness_numbers(run)
    text = " ".join([narrative.risposta, *narrative.note])
    unknown = sorted({n for n in _METRIC_NUMBER.findall(text) if n not in allowed})
    detail = "ok"
    if unknown:
        detail = "numeri non in metrics.json né nel brief: " + ", ".join(unknown)
    return [
        CheckResult(
            "i numeri nel testo vengono dai risultati", "blocker", not unknown, detail, f,
            category="other",
        )
    ]  # fmt: skip


LEAKAGE_LABEL = {
    "single_feature_auc": "AUC",
    "cramers_v": "Cramér's V",
    "abs_spearman": "|Spearman|",
    "correlation_ratio": "eta",
}


def _correlation_ratio(categories: pd.Series, y: pd.Series) -> float:
    groups = y.groupby(categories.astype(str))
    total = float(((y - y.mean()) ** 2).sum())
    between = float((groups.count() * (groups.mean() - y.mean()) ** 2).sum())
    return (between / total) ** 0.5 if total else 0.0


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """V di Cramér con la correzione di Bergsma.

    Senza correzione la V cresce con il numero di categorie: 600 valori senza segnale su 2.000 righe
    valgono 0.53 e superavano la soglia del leakage (misurato in R5).
    """
    table = pd.crosstab(x, y)
    n, (r, k) = table.to_numpy().sum(), table.shape
    if n < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False).statistic
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    d = min(k - (k - 1) ** 2 / (n - 1), r - (r - 1) ** 2 / (n - 1)) - 1
    return float((phi2 / d) ** 0.5) if d > 0 else 0.0


def leakage_values(
    df: pd.DataFrame, target: str, regression: bool, positive: str | None
) -> list[tuple[str, str, float]]:
    """(colonna, metodo, valore) per ogni colonna: la misura di quanto contiene il target."""
    y = df[target] if regression else df[target].astype(str)
    classes = [positive] if positive is not None else sorted(y.unique())
    out = []
    for col in df.columns.drop(target):
        x = df[col]
        if x.nunique() < 2:  # costante: nessuna informazione (e la V sarebbe NaN)
            continue
        if pd.api.types.is_numeric_dtype(x):
            x = x.fillna(x.median())
            if regression:
                rho = spearmanr(x, y).statistic
                out.append((col, "abs_spearman", round(abs(float(rho)), 4)))
            else:
                aucs = [roc_auc_score(y == k, x) for k in classes if 0 < (y == k).sum() < len(y)]
                if aucs:
                    best = max(max(a, 1 - a) for a in aucs)
                    out.append((col, "single_feature_auc", round(float(best), 4)))
        elif x.nunique() <= MAX_UNIQUE_SHARE * len(x):
            if regression:
                out.append((col, "correlation_ratio", round(_correlation_ratio(x, y), 4)))
            else:
                out.append((col, "cramers_v", round(cramers_v(x, y), 4)))
    return out


def check_leakage_screen(run: Run) -> list[CheckResult]:
    """Ricalcola nel codice, sulle sole righe di train, quali colonne contengono quasi il target.

    Non dipende da ciò che l'agente ha dichiarato. Stessa regola del contratto: oltre la soglia del
    metodo, e fuori scala rispetto alle altre colonne (`expected_suspects`).
    """
    brief = load_artifact(run, "brief.json", Brief)
    path = run.artifacts_dir / "clean.parquet"
    if brief is None or not brief.target or not path.is_file():
        return []
    f = "artifacts/clean.parquet"
    df = pd.read_parquet(path)
    if "split" not in df.columns or brief.target not in df.columns:
        return []
    column = declared_split(run)[1]  # tempo o gruppo: non è una feature, non si controlla
    train = df[df["split"] == "train"].drop(columns=["split", *([column] if column else [])],
                                            errors="ignore")  # fmt: skip
    regression = brief.task_type == "regression"
    if train[brief.target].nunique() < 2:
        return []
    values = leakage_values(train, brief.target, regression, brief.positive_class)
    flagged = expected_suspects(values)
    suspects = [f"{c} ({LEAKAGE_LABEL[m]} {v:.3f})" for c, m, v in values if c in flagged]
    return [
        CheckResult(
            "nessuna colonna con leakage evidente",
            "blocker",
            not suspects,
            "colonne che contengono quasi il target: " + ", ".join(suspects) if suspects else "ok",
            f,
            category="leakage",
        )
    ]


def check_combined_leakage(run: Run) -> list[CheckResult]:
    """Una o due colonne che reggono da sole il risultato (AF.3): avvertenza, non blocco.

    `importance.json` lo scrive l'harness dopo il Data Engineer (`importance.write_importance`).
    """
    if not (run.artifacts_dir / "clean.parquet").is_file():
        return []
    name, f = "nessuna colonna che regge da sola il risultato", f"artifacts/{RESULT}"
    report = load_importance(run)
    if report is None:
        detail = "importanza per permutazione non calcolata: il leakage combinato non è verificato"
        return [CheckResult(name, "minor", False, detail, f, category="leakage")]
    found = suspects(report)
    by_column = {i.column: i.mean for i in report.importances}
    listed = ", ".join(f"{c} (perde {by_column[c]:.2f})" for c in found)
    detail = f"{listed}: {QUESTION}?" if found else f"ok ({report.seconds:.0f} s)"
    return [CheckResult(name, "minor", not found, detail, f, category="leakage")]


def check_usefulness(run: Run) -> list[CheckResult]:
    """Il modello scelto deve distinguersi dalla baseline: assume una metrica più alta = meglio."""
    metrics = load_artifact(run, "metrics.json", Metrics)
    if metrics is None:
        return []
    low = metrics.test.ci_low if metrics.test.ci_low is not None else metrics.test.value
    needed = metrics.baseline.test + MIN_GAIN_OVER_BASELINE
    return [
        CheckResult(
            "il modello è distinguibile dalla baseline",
            "blocker",
            low > needed,
            f"estremo inferiore dell'IC {low:.3f} contro baseline {metrics.baseline.test:.3f} "
            f"(serve almeno {needed:.3f}): senza segnale non c'è un modello utile",
            "artifacts/metrics.json",
            category="metric",
        )
    ]


def check_review(run: Run) -> list[CheckResult]:
    verdict = load_artifact(run, "review.json", Verdict)
    f = "artifacts/review.json"
    if verdict is None:
        return [CheckResult("review.json valido", "blocker", False, "assente o non conforme", f)]
    out = [CheckResult("review.json valido", "blocker", True, f"{len(verdict.issues)} issue", f)]
    root = run.root.resolve()
    for i in verdict.issues:
        target = (run.root / i.file).resolve()
        exists = target.is_relative_to(root) and target.is_file()
        out.append(
            CheckResult(
                f"l'issue cita un file esistente: {i.file}",
                "blocker" if i.severity == "blocker" else "major",
                exists,
                "ok" if exists else f"file non trovato nel run per: {i.evidence[:80]}",
                f,
            )
        )
    return out


# Pesi delle classi e ricampionamento spostano le probabilità (van den Goorbergh et al., 2022).
REBALANCING = re.compile(
    r"class_weight\s*=\s*(?!None)|sample_weight|SMOTE|imblearn|Random(Over|Under)Sampler"
)


def check_procedure(run: Run) -> list[CheckResult]:
    """Lo script del Modeler ha validato come ha deciso il codice (`toolbox.json`, P.1)."""
    toolbox = load_toolbox(run)
    metrics = load_artifact(run, "metrics.json", Metrics)
    if toolbox is None or metrics is None:
        return []
    f = "metrics.json"
    want = (toolbox.cv_repeats, toolbox.robust_scaling)
    done = metrics.procedure
    got = (done.cv_repeats, done.robust_scaling) if done else None
    line = compiled_params(toolbox)
    out = [
        CheckResult(
            "validazione come scelta dal codice",
            "major",
            got == want,
            f"in scripts/modello.py serve `{line}`"
            + ("" if done else "; metrics.json non ha `procedure`")
            if got != want
            else f"ripetizioni {want[0]}, quantili {'sì' if want[1] else 'no'}",
            f,
        )
    ]
    script = run.scripts_dir / "modello.py"
    text = script.read_text(encoding="utf-8", errors="replace") if script.is_file() else ""
    found = REBALANCING.search(text)
    out.append(
        CheckResult(
            "probabilità naturali (nessun peso né ricampionamento)",
            "major",
            found is None,
            f"trovato `{found.group(0)}` in scripts/modello.py: falsa le probabilità e il punto "
            "di decisione"
            if found
            else "ok",
            "scripts/modello.py",
        )
    )
    return out


def check_predictions(run: Run) -> list[CheckResult]:
    """Previsioni del Modeler (AF.2): servono al punto di decisione e confermano il numero del test.

    Solo per due classi. Senza file il risultato resta valido: manca il punto di decisione
    (`major`). La ROC-AUC del test ricalcolata deve essere quella di `metrics.json` (`blocker`).
    """
    brief = binary_brief(run)
    metrics = load_artifact(run, "metrics.json", Metrics)
    clean = run.artifacts_dir / "clean.parquet"
    if brief is None or metrics is None:
        return []
    f = f"artifacts/{PREDICTIONS}"
    out = []
    extra = sorted(set(metrics.secondary or {}) - SECONDARY_KEYS)
    if extra:
        out.append(
            CheckResult(
                "nessuna soglia scelta dallo script",
                "minor",
                False,
                f"numeri dello script ignorati: {', '.join(extra)}; il punto di decisione lo "
                "calcola il codice, fuori dal fold",
                "artifacts/metrics.json",
                category="metric",
            )  # fmt: skip
        )
    path = run.artifacts_dir / PREDICTIONS
    if not path.is_file():
        out.append(
            CheckResult(
                "previsioni salvate per il punto di decisione",
                "major",
                False,
                f"{f} assente: il report non ha il punto di decisione",
                f,
            )  # fmt: skip
        )
        return out
    df = read_predictions(path)  # un file non leggibile ferma il passo (`_safely`)
    test = df[df["split"] == "test"]
    labels = pd.read_parquet(clean, columns=["split", brief.target])
    expected = labels.loc[labels["split"] == "test", brief.target].astype(str) == str(
        brief.positive_class
    )
    same = len(test) == len(expected) and (test["y"].to_numpy() == expected.to_numpy()).all()
    out.append(
        CheckResult(
            "previsioni del test allineate a clean.parquet",
            "blocker",
            bool(same),
            "ok"
            if same
            else f"{len(test)} righe di test nelle previsioni, {len(expected)} in "
            "clean.parquet, o etichette diverse",
            f,
        )  # fmt: skip
    )
    if not same:
        return out
    auc = recomputed_auc(df)
    ok = abs(auc - metrics.test.value) <= AUC_TOLERANCE
    out.append(
        CheckResult(
            "il numero del test viene dalle previsioni",
            "blocker",
            ok,
            f"ROC-AUC ricalcolata {auc:.4f}"
            if ok
            else f"ROC-AUC ricalcolata {auc:.4f}, in metrics.json {metrics.test.value:.4f}",
            f,
        )  # fmt: skip
    )
    return out


STAGE_CHECKS = {
    "plan": [check_brief],
    "prepare": [
        check_scripts,
        check_report_columns,
        check_split,
        check_leakage_screen,
        check_combined_leakage,
    ],
    "model": [check_metrics, check_usefulness, check_predictions, check_procedure],
    "evaluate": [check_review],
    "report": [check_narrative, check_report],
}
# Chi rifà il lavoro se una verifica della fase fallisce (None: la pipeline si ferma).
SEND_BACK = {
    "plan": "planner",
    "prepare": "data_engineer",
    "model": "modeler",
    "report": "reporter",
}
STAGE_CATEGORY = {"plan": "other", "prepare": "validation", "model": "validation"}


def _safely(fn, run: Run) -> list[CheckResult]:
    # Un artefatto rotto non deve far cadere l'harness: la fase non passa e l'agente lo rifà.
    try:
        return fn(run)
    except Exception as e:  # confine verifica/artefatto, come per i tool
        detail = f"{type(e).__name__}: {str(e)[:200]}"
        return [CheckResult(f"verifica non eseguibile: {fn.__name__}", "blocker", False, detail)]


def run_checks(run: Run, stage: str) -> list[CheckResult]:
    results = []
    for fn in STAGE_CHECKS[stage]:
        for r in _safely(fn, run):
            category = r.category if r.category != "other" else STAGE_CATEGORY.get(stage, "other")
            results.append(
                dataclasses.replace(r, category=category, send_back_to=SEND_BACK.get(stage))
            )
    return results


def issues_from_checks(results: list[CheckResult]) -> list[Issue]:
    """Blocker non superati che si possono correggere rifacendo il lavoro di un agente."""
    return [
        Issue(
            severity="blocker",
            category=r.category,  # type: ignore[arg-type]
            evidence=f"{r.name}: {r.detail}",
            file=r.file or "state.json",
            send_back_to=r.send_back_to,  # type: ignore[arg-type]
        )
        for r in blockers(results)
        if r.send_back_to
    ]


def blockers(results: list[CheckResult]) -> list[CheckResult]:
    return [r for r in results if r.severity == "blocker" and not r.ok]


def write_checks(run: Run, stages: dict[str, list[CheckResult]]) -> None:
    """Scrive artifacts/checks.json per intero. È una copia: l'originale sta in state.json."""
    data = {"stages": {name: [asdict(r) for r in results] for name, results in stages.items()}}
    (run.artifacts_dir / "checks.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
