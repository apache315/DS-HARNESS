"""Contratti pydantic: artefatti scambiati tra agenti e spec degli agenti.

Per ora contiene solo ciò che serve al Data Engineer: `QualityReport` e `AgentSpec`.
Gli altri artefatti (Brief, Metrics, Verdict) arrivano con le milestone che li usano.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Transformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    reason: str
    script: str  # percorso in scripts/ dello script che ha prodotto i numeri a supporto


class QualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows_in: int = Field(ge=0)
    rows_out: int = Field(ge=0)
    missing_by_column: dict[str, int]
    duplicates_removed: int = Field(ge=0)
    transformations: list[Transformation]
    leakage_checks: list[str]


# Nome file in artifacts/ -> modello pydantic che lo valida (None = non JSON). Le spec possono
# dichiarare solo output e input presenti qui.
ARTIFACTS: dict[str, type[BaseModel] | None] = {"quality_report.json": QualityReport}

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
    system_prompt: str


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
        spec = AgentSpec(**meta, system_prompt=parts[2].strip())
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
