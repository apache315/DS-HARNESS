"""Contratti pydantic: artefatti scambiati tra agenti e spec degli agenti.

Artefatti: `Brief` (Planner), `QualityReport` (Data Engineer), `Metrics` (Modeler), `Verdict`
(Evaluator). `clean.parquet` e `report.html` non sono JSON: li verificano i controlli
deterministici in `checks.py`.
"""

import hashlib
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Transformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    reason: str
    script: str  # percorso in scripts/ dello script che ha prodotto i numeri a supporto


# Soglie del leakage: una colonna così contiene quasi il target. Le usano il contratto e checks.py.
SUSPECT_AT = {"single_feature_auc": 0.9, "cramers_v": 0.6}


class LeakageCheck(BaseModel):
    """Esito di un controllo di leakage su una colonna, rispetto al target."""

    model_config = ConfigDict(extra="forbid")

    column: str
    # single_feature_auc: max(auc, 1-auc) di una colonna numerica; cramers_v: associazione di una
    # colonna categorica con il target.
    method: Literal["single_feature_auc", "cramers_v"]
    value: float = Field(ge=0, le=1)
    suspect: bool

    @model_validator(mode="after")
    def _suspect_follows_the_threshold(self) -> Self:
        # La soglia la fissa il contratto, non lo script del modello (un modello l'ha cambiata).
        expected = self.value >= SUSPECT_AT[self.method]
        if self.suspect != expected:
            raise ValueError(
                f"{self.column}: suspect deve essere {str(expected).lower()} per {self.method} = "
                f"{self.value} (soglia {SUSPECT_AT[self.method]})"
            )
        return self


class SplitInfo(BaseModel):
    """Come è stato fissato lo split train/test di clean.parquet (colonna `split`)."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    test_fraction: float = Field(gt=0, lt=1)
    stratified_by: str | None
    n_train: int = Field(gt=0)
    n_test: int = Field(gt=0)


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


class Brief(BaseModel):
    """Domanda, metrica e soglia di successo, fissate dal Planner prima di vedere i risultati."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    question: str
    task_type: Literal["classification", "regression", "clustering", "association", "anomaly"]
    target: str | None = None
    positive_class: str | None = None
    success_metric: str
    threshold: float | None = None
    constraints: list[str] = []
    costs: dict[str, float] | None = None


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

    @model_validator(mode="after")
    def _best_model_is_known(self) -> Self:
        names = {m.name for m in self.models}
        if self.best_model not in names:
            raise ValueError(f"best_model {self.best_model!r} non è tra i modelli: {sorted(names)}")
        if self.test.model != self.best_model:
            raise ValueError("il test deve riguardare il best_model")
        return self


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
