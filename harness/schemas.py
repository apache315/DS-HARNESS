"""Contratti pydantic: artefatti scambiati tra agenti e spec degli agenti.

Artefatti: `Brief` (Planner), `QualityReport` (Data Engineer), `Metrics` (Modeler), `Verdict`
(Evaluator). `clean.parquet` e `report.html` non sono JSON: li verificano i controlli
deterministici in `checks.py`.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Transformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    reason: str
    script: str  # percorso in scripts/ dello script che ha prodotto i numeri a supporto


# Soglie del leakage per metodo. Una colonna così contiene quasi il target, ma la soglia non basta:
# su un problema facile anche le colonne legittime la superano (wine: 6 colonne con AUC tra 0.93 e
# 0.985, misurato in M7). Una colonna con leakage spicca sulle altre: oltre la soglia deve superare
# di STAND_OUT_BY la forza tipica delle colonne (mediana), oppure determinare quasi da sola il
# target. Le usano il contratto e checks.py.
SUSPECT_AT = {
    "single_feature_auc": 0.9,  # numerica, classificazione (max sulle classi di max(auc, 1-auc))
    "cramers_v": 0.6,  # categorica, classificazione
    "abs_spearman": 0.9,  # numerica, regressione
    "correlation_ratio": 0.9,  # categorica, regressione
}
STAND_OUT_BY = 0.25
NEARLY_DETERMINES = 0.98
# Il leakage è raro: una o due colonne. Più candidate insieme sono un gruppo di colonne vere forti
# (tumori al seno: 5 colonne di misure del tumore, misurato in M8), non un trucco.
MAX_LEAKED_COLUMNS = 2


def strength(method: str, value: float) -> float:
    """Forza dell'associazione da 0 a 1, confrontabile tra metodi (l'AUC parte da 0.5)."""
    return 2 * value - 1 if method == "single_feature_auc" else value


def expected_suspects(checks: list[tuple[str, str, float]]) -> set[str]:
    """Colonne sospette tra (colonna, metodo, valore): sopra soglia e fuori scala sulle altre."""
    if not checks:
        return set()
    forces = sorted(strength(m, v) for _, m, v in checks)
    mid = len(forces) // 2
    median = forces[mid] if len(forces) % 2 else (forces[mid - 1] + forces[mid]) / 2
    standing_out = {
        c for c, m, v in checks if v >= SUSPECT_AT[m] and strength(m, v) >= median + STAND_OUT_BY
    }
    if len(standing_out) > MAX_LEAKED_COLUMNS:
        standing_out = set()
    return standing_out | {c for c, m, v in checks if strength(m, v) >= NEARLY_DETERMINES}


class LeakageCheck(BaseModel):
    """Esito di un controllo di leakage su una colonna, rispetto al target."""

    model_config = ConfigDict(extra="forbid")

    column: str
    method: Literal["single_feature_auc", "cramers_v", "abs_spearman", "correlation_ratio"]
    value: float = Field(ge=0, le=1)
    suspect: bool


class SplitInfo(BaseModel):
    """Come è stato fissato lo split train/test di clean.parquet (colonna `split`)."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    test_fraction: float = Field(gt=0, lt=1)
    stratified_by: str | None  # None per la regressione: lo split non si stratifica
    n_train: int = Field(gt=0)
    n_test: int = Field(gt=0)
    # random; time = train sulle righe più vecchie; group = un gruppo sta tutto da una parte.
    kind: Literal["random", "time", "group"] = "random"
    column: str | None = None  # colonna del tempo o del gruppo (None: righe già in ordine di tempo)


class QualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    rows_in: int = Field(ge=0)
    rows_out: int = Field(ge=0)
    missing_by_column: dict[str, int]
    duplicates_found: int = Field(ge=0)
    duplicates_removed: int = Field(ge=0)
    transformations: list[Transformation]
    leakage_checks: list[LeakageCheck]
    # Presente quando il Data Engineer produce anche clean.parquet (pipeline completa).
    split: SplitInfo | None = None

    @model_validator(mode="after")
    def _suspects_follow_the_rule(self) -> Self:
        # La regola la fissa il contratto, non lo script del modello (che ha già cambiato soglia).
        expected = expected_suspects([(c.column, c.method, c.value) for c in self.leakage_checks])
        declared = {c.column for c in self.leakage_checks if c.suspect}
        if declared != expected:
            raise ValueError(
                f"suspect deve essere true esattamente per {sorted(expected) or 'nessuna colonna'}"
                f" (dichiarate: {sorted(declared) or 'nessuna'}): soglia del metodo e colonna che "
                f"spicca sulle altre di almeno {STAND_OUT_BY}"
            )
        return self


COST_KEYS = {"false_positive", "false_negative"}


class Brief(BaseModel):
    """Domanda, metrica e soglia di successo, fissate dal Planner prima di vedere i risultati.

    `threshold` è il risultato minimo indicato dall'utente; `decision` dice come scegliere il punto
    di decisione (a che probabilità segnalare un caso): massimo F1, o costo minimo con `costs`.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    question: str
    task_type: Literal["classification", "regression", "clustering", "association", "anomaly"]
    target: str | None = None
    positive_class: str | None = None
    success_metric: str
    threshold: float | None = None
    constraints: list[str] = []
    decision: Literal["f1", "costs"] | None = None
    costs: dict[str, float] | None = None

    @model_validator(mode="after")
    def _costs_complete(self) -> Self:
        if self.costs is not None:
            if set(self.costs) != COST_KEYS or any(v <= 0 for v in self.costs.values()):
                raise ValueError(f"costs: servono {sorted(COST_KEYS)}, numeri positivi")
        if self.decision == "costs" and self.costs is None:
            raise ValueError("decision 'costs' senza costs")
        return self


_NUMBER = re.compile(r"(\d+(?:[.,]\d+)?)\s*(%?)")
_F1 = re.compile(r"\bf1\b", re.IGNORECASE)


def goal_numbers(goal: str) -> set[float]:
    """I numeri scritti dall'utente: `0,75` vale 0.75, `75%` vale anche 0.75."""
    out = set()
    for digits, percent in _NUMBER.findall(goal):
        value = float(digits.replace(",", "."))
        out.add(value)
        if percent:
            out.add(value / 100)
    return out


def _said(value: float, numbers: set[float]) -> bool:
    return any(abs(value - n) < 1e-9 for n in numbers)


def keep_user_numbers(brief: Brief, goal: str) -> tuple[Brief, list[str]]:
    """Il brief tiene soglia, costi e regola di decisione solo se li ha chiesti l'utente (KDD-22).

    Nel run IEEE il Planner scrisse una soglia di 0,75 e poi di 0,5 che l'utente non aveva indicato.
    """
    numbers, update, notes = goal_numbers(goal), {}, []
    if brief.threshold is not None and not _said(brief.threshold, numbers):
        update["threshold"] = None
        notes.append(f"soglia {brief.threshold} non indicata dall'utente: tolta")
    if brief.costs is not None and not all(_said(v, numbers) for v in brief.costs.values()):
        update["costs"] = None
        notes.append("costi non indicati dall'utente: tolti")
    decision = brief.decision
    if (decision == "costs" and "costs" in update) or (decision == "f1" and not _F1.search(goal)):
        update["decision"] = None
        notes.append(f"punto di decisione '{decision}' non chiesto dall'utente: tolto")
    if not update:
        return brief, []
    update["constraints"] = [*brief.constraints, *notes]
    return brief.model_copy(update=update), notes


# Tipi di problema supportati e la loro metrica: sempre "più alto è meglio", così le verifiche su
# baseline, utilità e coerenza tra test e CV valgono per tutti.
METRIC_FOR = {"binary": "roc_auc", "multiclass": "f1_macro", "regression": "r2"}


def problem_kind(brief: Brief) -> str | None:
    """binary (c'è una classe positiva), multiclass, regression; None se non supportato."""
    if brief.task_type == "regression":
        return "regression"
    if brief.task_type == "classification":
        return "binary" if brief.positive_class is not None else "multiclass"
    return None


class Baseline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    cv_mean: float
    test: float


class ModelCV(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    hyperparameters: dict[str, Any]
    cv_mean: float
    cv_std: float = Field(ge=0)


class TestScore(BaseModel):
    """Punteggio sul test set del solo modello scelto, con intervallo di confidenza."""

    model_config = ConfigDict(extra="forbid")

    model: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None


class Procedure(BaseModel):
    """Come lo script del Modeler ha validato: lo confronta l'harness con `toolbox.json` (P.1)."""

    model_config = ConfigDict(extra="forbid")

    cv_folds: int = Field(ge=2)
    cv_repeats: int = Field(ge=1)
    robust_scaling: bool


class Metrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    metric: str
    seed: int
    baseline: Baseline
    models: list[ModelCV] = Field(min_length=1)
    best_model: str
    test: TestScore
    # Quante volte il test set è stato usato per valutare: deve essere 1.
    test_evaluations: int = Field(ge=0)
    # Numeri per chi decide, senza effetto sul flusso (es. average_precision e prevalence).
    secondary: dict[str, float] | None = None
    procedure: Procedure | None = None

    @model_validator(mode="after")
    def _best_model_is_known(self) -> Self:
        names = {m.name for m in self.models}
        if self.best_model not in names:
            raise ValueError(f"best_model {self.best_model!r} non è tra i modelli: {sorted(names)}")
        if self.test.model != self.best_model:
            raise ValueError("il test deve riguardare il best_model")
        return self


class OperatingPoint(BaseModel):
    """Punto di lavoro: segnalando la quota `share` dei casi, a che probabilità e con che esito."""

    model_config = ConfigDict(extra="forbid")

    share: float
    threshold: float
    precision: float
    recall: float


class DecisionPoint(BaseModel):
    """Soglia scelta sulle previsioni fuori dal fold e applicata una volta al test."""

    model_config = ConfigDict(extra="forbid")

    rule: Literal["f1", "costs"]
    threshold: float
    oof_f1: float
    oof_cost: float | None = None
    test_flagged: float
    test_precision: float
    test_precision_ci: tuple[float, float]
    test_recall: float
    test_recall_ci: tuple[float, float]
    test_f1: float
    test_cost: float | None = None


class DecisionReport(BaseModel):
    """`artifacts/decision.json`, scritto dall'harness dalle previsioni del Modeler (AF.2)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    rows_oof: int
    prevalence_oof: float
    prevalence_test: float
    points: list[OperatingPoint]
    chosen: DecisionPoint | None = None


class ExtremeColumn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    share: float  # quota dei valori del train oltre la soglia di `toolbox.EXTREME_IQR`


class Toolbox(BaseModel):
    """`artifacts/toolbox.json`: le tecniche scelte dal codice dopo la preparazione (P.1)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    problem: Literal["binary", "multiclass", "regression"]
    rows_train: int
    prevalence: float | None = None  # solo per il binario
    imbalanced: bool
    cv_repeats: int = Field(ge=1)
    robust_scaling: bool
    extreme: list[ExtremeColumn]
    candidates: list[str]
    sentences: list[str]  # per il report, scritte dal codice


class Importance(BaseModel):
    """Quanto si perde mescolando una colonna: media e deviazione tra i fold."""

    model_config = ConfigDict(extra="forbid")

    column: str
    mean: float
    std: float


class ImportanceReport(BaseModel):
    """`artifacts/importance.json`, da `scripts/importanza.py`, script fisso dell'harness (AF.3)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    metric: Literal["roc_auc", "r2", "f1_macro"]
    split: Literal["random", "time", "group"]
    folds: int = Field(ge=1)
    rows: int
    rows_fit: int
    validation: float
    importances: list[Importance]  # dalla più importante
    seconds: float


# Leakage combinato (AF.3): numeri fissati in AF.0, ognuno a metà tra il caso pulito più vicino e
# il caso piantato più debole su 22 dataset e 5 seed (PIANO_AFFIDABILITA, sezione 7).
LEAK_MIN_DROP = 0.17  # la metrica persa mescolando la colonna (o la coppia, sommata)
LEAK_ALONE_BY = 3.0  # una colonna: almeno 3 volte la seconda
LEAK_PAIR_SIMILAR = 0.7  # una coppia: la più debole almeno il 70% della più forte
LEAK_PAIR_BY = 6.0  # e almeno 6 volte la terza


def _beats(a: float, b: float, by: float) -> bool:
    return b <= 0 or a >= by * b


def combined_suspects(importances: list[Importance]) -> list[str]:
    """Le colonne che reggono da sole il risultato: una, una coppia o nessuna.

    Una combinazione che funziona solo insieme rende le due colonne ugualmente importanti:
    mescolarne una qualunque la rompe.
    """
    ranked = sorted(importances, key=lambda i: -i.mean)
    first, second, third = ([i.mean for i in ranked] + [0.0, 0.0, 0.0])[:3]
    if first >= LEAK_MIN_DROP and _beats(first, second, LEAK_ALONE_BY):
        return [ranked[0].column]
    if (
        second > 0
        and second >= LEAK_PAIR_SIMILAR * first
        and first + second >= LEAK_MIN_DROP
        and _beats(second, third, LEAK_PAIR_BY)
    ):
        return [ranked[0].column, ranked[1].column]
    return []


Severity = Literal["blocker", "major", "minor"]
Category = Literal["leakage", "validation", "data_quality", "overfitting", "metric", "other"]
Agent = Literal["planner", "data_engineer", "modeler", "reporter"]


class Issue(BaseModel):
    """Un problema trovato dall'Evaluator o da una verifica deterministica."""

    model_config = ConfigDict(extra="forbid")

    severity: Severity
    category: Category
    evidence: str  # che cosa non va e il numero che lo dimostra
    file: str  # file del run che lo prova, relativo alla radice (es. artifacts/clean.parquet)
    send_back_to: Agent


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    approved: bool
    issues: list[Issue]
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _blocker_prevents_approval(self) -> Self:
        # Regola del piano: un blocker impedisce l'approvazione anche se l'Evaluator dice di sì.
        if self.approved and any(i.severity == "blocker" for i in self.issues):
            raise ValueError("approved=true con un blocker tra le issue")
        return self


class Narrative(BaseModel):
    """Il testo che scrive il Reporter: tutto il resto del report lo compone il codice."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    risposta: str = Field(min_length=20)
    note: list[str] = []


class DataSpec(BaseModel):
    """Ciò che il codice non può sapere e l'utente dichiara (file YAML passato con `--spec`)."""

    model_config = ConfigDict(extra="forbid")

    encoding: str = "utf-8"
    delimiter: str | None = Field(None, min_length=1, max_length=1)
    decimal: Literal[".", ","] | None = None
    na_values: list[str] = []
    exclude: list[str] = []
    date_format: str | None = None
    # Il codice non può sapere quando una colonna diventa nota né quali righe sono la stessa entità.
    time_column: str | None = None
    time_order: bool = False  # le righe del file sono già in ordine di tempo
    group_column: str | None = None
    # Dati personali (R4): colonne da mascherare in più, o da tenere (solo con un server locale).
    pii_keep: list[str] = []
    pii_mask: list[str] = []
    # KDD-20: quali colonne si conoscono solo dopo l'esito (tolte) e quali prima (confermate).
    after_outcome: list[str] = []
    known_before: list[str] = []

    @model_validator(mode="after")
    def _one_split(self) -> Self:
        declared = [bool(self.time_column), self.time_order, bool(self.group_column)]
        if sum(declared) > 1:
            raise ValueError("dichiara un solo split: time_column, time_order oppure group_column")
        if self.time_column and self.time_column in self.exclude:
            raise ValueError("la colonna del tempo non può stare anche in exclude")
        if both := sorted(set(self.pii_keep) & set(self.pii_mask)):
            raise ValueError(f"{', '.join(both)}: una colonna non può stare in pii_keep e pii_mask")
        if self.time_column and self.time_column in self.pii_mask:
            raise ValueError("la colonna del tempo non può stare in pii_mask: serve allo split")
        if both := sorted(set(self.after_outcome) & set(self.known_before)):
            raise ValueError(f"{', '.join(both)}: una colonna non può essere nota prima e dopo")
        if self.time_column and self.time_column in self.after_outcome:
            raise ValueError(
                "la colonna del tempo non può stare in after_outcome: serve allo split"
            )
        return self

    def split_kind(self) -> str:
        return "time" if self.time_column or self.time_order else (
            "group" if self.group_column else "random"
        )  # fmt: skip


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str | None
    outcome: Literal["handled", "excluded", "declared"]
    label: str  # etichetta breve da un elenco fisso: l'unica parte che arriva agli agenti
    description: str  # per l'utente e il report: può citare valori del file


class Rejection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str
    remedy: str
    details: list[str] = []


class PiiFinding(BaseModel):
    """Una colonna personale, dichiarata o sospetta (R4): mai un valore, solo tipo e quota."""

    model_config = ConfigDict(extra="forbid")

    column: str
    kind: str | None  # codice_fiscale, partita_iva, iban, carta, email, telefono, nome, ...
    evidence: Literal["valori", "nome e valori", "nome", "utente"]
    share: float  # quota delle righe con un valore valido per il tipo
    action: Literal["tolta", "pseudonimo", "dichiarata", "tenuta"]


class IngestReport(BaseModel):
    """Cosa ha fatto l'ingresso: scritto dall'harness in `ingest.json`, nella radice del run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_file: str
    source_sha256: str
    canonical_sha256: str | None = None
    changed: bool = False
    rows: int = 0
    spec: DataSpec = DataSpec()
    actions: list[Action] = []
    pii: list[PiiFinding] = []
    rejected: Rejection | None = None


class ColumnProfile(BaseModel):
    """Una colonna del dataset, misurata dal codice. Numeri soltanto: nessun valore di cella."""

    model_config = ConfigDict(extra="forbid")

    name: str
    duckdb_type: str
    # text = testo con più della metà dei valori distinti: non codificabile come categoria
    kind: Literal["numeric", "categorical", "text", "date", "constant", "empty"]
    missing: int = Field(ge=0)
    distinct: int = Field(ge=0)
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None


class Association(BaseModel):
    """Quanto una colonna contiene il target: la stessa misura dello screening del leakage."""

    model_config = ConfigDict(extra="forbid")

    column: str
    method: Literal["single_feature_auc", "cramers_v", "abs_spearman", "correlation_ratio"]
    value: float = Field(ge=0, le=1)


class TargetProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    task_type: Literal["classification", "regression"]
    counts: dict[str, int] = {}  # classificazione: righe per classe, le più frequenti
    histogram: list[tuple[float, float, int]] = []  # regressione: (da, a, righe)
    association: list[Association] = []  # dalla più forte
    # Colonne con molti valori ripetuti e target costante dentro ciascuno: una tabella unita a mano.
    repeated_entity: list[str] = []


class DataProfile(BaseModel):
    """Profilo dei dati, scritto dall'harness in `profile.json` nella radice del run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    file: str
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    duplicates: int = Field(ge=0)
    column_profiles: list[ColumnProfile]
    warnings: list[str] = []
    ingest: list[Action] = []  # cosa ha fatto l'ingresso (ingest.json)
    target: TargetProfile | None = None


# Nome file in artifacts/ -> modello pydantic che lo valida (None = non JSON). Le spec possono
# dichiarare solo output e input presenti qui.
ARTIFACTS: dict[str, type[BaseModel] | None] = {
    "brief.json": Brief,
    "quality_report.json": QualityReport,
    "clean.parquet": None,
    "metrics.json": Metrics,
    "review.json": Verdict,
    "narrative.json": Narrative,
    "report.html": None,
}

# Parola riservata negli `inputs` di una spec: i file del dataset in input/.
DATASET_INPUT = "dataset"


class SpecError(ValueError):
    """Spec di un agente non valida: blocca il run all'avvio."""


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    model: str
    tools: list[str]
    inputs: list[str]
    outputs: list[str] = Field(min_length=1)
    max_steps: int = Field(gt=0)
    # Budget cumulativo di token (input + output, somma di tutte le chiamate) per run_agent.
    max_tokens: int = Field(gt=0)
    # Finestra di contesto che l'agente può usare (token): sopra il 60% i risultati dei tool più
    # vecchi vengono abbreviati, e lo spazio per l'output si riduce di conseguenza.
    max_context: int = Field(8192, gt=0)
    # Tempo massimo dell'agente (secondi), controllato prima di ogni chiamata al modello.
    max_seconds: int = Field(900, gt=0)
    system_prompt: str
    # Hash del file di spec: finisce nel manifest del run per riprodurre l'esperimento.
    source_sha256: str = ""


def load_spec(path: Path, known_tools: set[str]) -> AgentSpec:
    text = path.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    if len(parts) < 3 or parts[0].strip():
        raise SpecError(f"{path}: manca il frontmatter YAML delimitato da '---'")
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: YAML non valido: {e}") from e
    if not isinstance(meta, dict):
        raise SpecError(f"{path}: il frontmatter deve essere una mappa")
    try:
        spec = AgentSpec(
            **meta,
            system_prompt=parts[2].strip(),
            source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
    except ValidationError as e:
        raise SpecError(f"{path}: {e}") from e

    errors = [f"tool sconosciuto: {t}" for t in spec.tools if t not in known_tools]
    errors += [f"output sconosciuto: {o}" for o in spec.outputs if o not in ARTIFACTS]
    errors += [
        f"input sconosciuto: {i}" for i in spec.inputs if i not in ARTIFACTS and i != DATASET_INPUT
    ]
    if errors:
        raise SpecError(f"{path}: " + "; ".join(errors))
    return spec
