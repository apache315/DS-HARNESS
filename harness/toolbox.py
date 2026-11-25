"""Cassetta degli attrezzi (Prodotto, P.1): le tecniche di metodo le sceglie il codice.

Dopo la preparazione l'harness guarda il train di `clean.parquet` e decide con regole scritte; le
scelte vanno in `artifacts/toolbox.json`, entrano già compilate nello script del Modeler, una
verifica controlla che `metrics.json` le rispetti e il report le spiega con le frasi qui sotto.
Ogni regola è entrata con una misura (docs/PIANO_PRODOTTO.md, sezione 10, P.1):

- classi sbilanciate: probabilità naturali, nessun peso né caso finto (falsano la calibrazione);
- pochi dati: validazione incrociata ripetuta, il rumore del confronto tra modelli si dimezza;
- valori lontanissimi: quantili al posto della standardizzazione, la logistica non ne soffre più;
- gradient boosting sempre tra i candidati; nessuna ricerca degli iperparametri (non migliorava).
"""

import pandas as pd
from pydantic import ValidationError

from harness.run import Run
from harness.schemas import Brief, ExtremeColumn, QualityReport, Toolbox, problem_kind

RESULT = "toolbox.json"
IMBALANCE_SHARE = 0.10  # sotto, la classe positiva è rara: conta la precisione media
SMALL_ROWS = 2_000  # sotto, una sola divisione in 5 fold inganna
REPEATS = 5
# Oltre 10 scarti interquartili: nessuna colonna di credit-g, Adult e Bank Marketing ci arriva per
# più dello 0,5% dei valori; i valori corrotti piantati (×20-100) sì.
EXTREME_IQR = 10
EXTREME_SHARE = 0.005
MIN_UNIQUE = 20  # meno valori distinti: codici o conteggi, non una misura con code
SAMPLE_ROWS = 50_000  # i quantili su un campione bastano e restano veloci sulle tabelle larghe
BIG_ROWS = 50_000  # come `big` negli script del Modeler: oltre, niente foresta casuale
# Lo script del Modeler, compilato dall'harness: lo cerca e sostituisce `compile_model_script`.
PARAMS = "REPEATS, ROBUST = 1, False"
LINEAR = {"binary": "logistic", "multiclass": "logistic", "regression": "ridge"}


def extreme_columns(train: pd.DataFrame) -> list[ExtremeColumn]:
    """Colonne numeriche con più dello 0,5% dei valori oltre 10 scarti interquartili."""
    sample = train.sample(SAMPLE_ROWS, random_state=0) if len(train) > SAMPLE_ROWS else train
    out = []
    for col in sample.select_dtypes("number").columns:
        values = sample[col].dropna()
        if values.nunique() < MIN_UNIQUE:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        far = (values < q1 - EXTREME_IQR * iqr) | (values > q3 + EXTREME_IQR * iqr)
        share = float(far.mean())
        if share >= EXTREME_SHARE:
            out.append(ExtremeColumn(column=str(col), share=round(share, 4)))
    return sorted(out, key=lambda e: -e.share)


def decide(
    train: pd.DataFrame, brief: Brief, problem: str, split_kind: str, split_column: str | None
) -> Toolbox:
    """Le regole, su un train già pulito: funzione pura, la provano i test senza run."""
    features = train.drop(columns=[c for c in (brief.target, split_column) if c in train.columns])
    prevalence = None
    if problem == "binary":
        y = train[brief.target].astype(str) == str(brief.positive_class)
        prevalence = round(float(y.mean()), 4)
    imbalanced = prevalence is not None and prevalence < IMBALANCE_SHARE
    # Nel tempo i fold vanno in avanti, per gruppo i gruppi stanno insieme: ripetere non ha senso.
    repeats = REPEATS if len(train) < SMALL_ROWS and split_kind == "random" else 1
    extreme = extreme_columns(features)
    candidates = [LINEAR[problem], "hist_gradient_boosting"]
    if len(train) <= BIG_ROWS:
        candidates.append("random_forest")
    toolbox = Toolbox(
        problem=problem, rows_train=len(train), prevalence=prevalence, imbalanced=imbalanced,
        cv_repeats=repeats, robust_scaling=bool(extreme), extreme=extreme,
        candidates=candidates, sentences=[],
    )  # fmt: skip
    return toolbox.model_copy(update={"sentences": sentences(toolbox)})


NAMES = {
    "logistic": "regressione logistica",
    "ridge": "regressione ridge",
    "hist_gradient_boosting": "gradient boosting",
    "random_forest": "foresta casuale",
}


def sentences(t: Toolbox) -> list[str]:
    """Cosa ha fatto il codice e perché, in parole: le legge chi riceve il report."""
    out = [
        f"Modelli confrontati: {', '.join(NAMES[c] for c in t.candidates)}, con le impostazioni "
        "standard: una ricerca delle impostazioni non migliorava sui dati di prova e costava "
        "venti volte il tempo."
    ]
    if t.prevalence is not None and t.imbalanced:
        out.append(
            f"Classi sbilanciate: i casi positivi sono il {t.prevalence:.1%} del train. Le "
            "probabilità restano quelle naturali (niente pesi né casi inventati, che le "
            "falsano); conta la precisione media accanto alla ROC-AUC e la soglia si sceglie "
            "fuori dal fold."
        )
    elif t.prevalence is not None:
        out.append(
            f"Classi: i casi positivi sono il {t.prevalence:.1%} del train, nessuna correzione."
        )
    if t.cv_repeats > 1:
        out.append(
            f"Pochi dati ({t.rows_train} righe di train): la validazione incrociata è ripetuta "
            f"{t.cv_repeats} volte, perché una sola divisione può ingannare nel confronto."
        )
    if t.robust_scaling:
        cols = ", ".join(f"{e.column} ({e.share:.1%})" for e in t.extreme[:5])
        out.append(
            f"Valori lontanissimi dagli altri in {cols}: i numeri sono trasformati in quantili, "
            "così non pesano troppo sul modello lineare. Nessuna riga è stata tolta."
        )
    return out


def write_toolbox(run: Run) -> Toolbox | None:
    """Dopo la preparazione: `toolbox.json`, o niente se mancano brief, rapporto o dati."""
    target = run.artifacts_dir / RESULT
    target.unlink(missing_ok=True)  # mai le scelte di un tentativo precedente
    try:
        brief = Brief.model_validate_json((run.artifacts_dir / "brief.json").read_text("utf-8"))
        report = QualityReport.model_validate_json(
            (run.artifacts_dir / "quality_report.json").read_text("utf-8")
        )
        df = pd.read_parquet(run.artifacts_dir / "clean.parquet")
    except (OSError, ValueError):
        return None  # le verifiche della preparazione dicono cosa manca
    problem = problem_kind(brief)
    if problem is None or "split" not in df.columns or brief.target not in df.columns:
        return None
    split = report.split
    kind, column = (split.kind, split.column) if split else ("random", None)
    train = df[df["split"] == "train"].drop(columns="split")
    toolbox = decide(train, brief, problem, kind, column)
    target.write_text(toolbox.model_dump_json(indent=2), encoding="utf-8")
    run.log("toolbox", cv_repeats=toolbox.cv_repeats, robust_scaling=toolbox.robust_scaling,
            imbalanced=toolbox.imbalanced)  # fmt: skip
    return toolbox


def load_toolbox(run: Run) -> Toolbox | None:
    try:
        return Toolbox.model_validate_json((run.artifacts_dir / RESULT).read_text("utf-8"))
    except (OSError, ValidationError):
        return None


def compiled_params(t: Toolbox | None) -> str:
    repeats, robust = (t.cv_repeats, t.robust_scaling) if t else (1, False)
    return f"REPEATS, ROBUST = {repeats}, {robust}"


def compile_model_script(script: str, t: Toolbox | None) -> str:
    """La riga dei parametri, scritta dal codice: come la colonna dello split (KDD-54)."""
    lines = [
        f"{compiled_params(t)}  # scelti dall'harness (artifacts/toolbox.json): non cambiarli"
        if line.startswith(PARAMS)
        else line
        for line in script.splitlines()
    ]
    return "\n".join(lines) + "\n"
