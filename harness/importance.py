"""Leakage combinato (Affidabilità, AF.3): quanto del risultato regge su una o due colonne.

Lo screening della preparazione guarda una colonna alla volta: una coppia che rivela l'esito solo
insieme (un rapporto) o una colonna aggiornata dopo l'esito per una parte delle righe gli sfuggono
(misurato in AF.0). Dopo il Data Engineer l'harness copia `agents/reference/importanza.py` in
`scripts/` e lo esegue in sandbox: importanza per permutazione di un modello ad alberi, media su
5 fold del solo train. La regola sta in `schemas.combined_suspects`; l'esito è un'avvertenza nel
report, non un blocco: solo chi conosce i dati distingue un leakage da un segnale vero e forte.
"""

from pathlib import Path

from pydantic import ValidationError

from harness.run import Run
from harness.sandbox import SandboxUnavailableError, run_python
from harness.schemas import ImportanceReport, combined_suspects

SCRIPT = "importanza.py"
RESULT = "importance.json"
SOURCE = Path(__file__).parent.parent / "agents" / "reference" / SCRIPT
NEEDS = ("brief.json", "quality_report.json", "clean.parquet")
QUESTION = "erano note prima dell'esito"  # la domanda dell'avvertenza (benchmarks/make_hidden.py)


def write_importance(run: Run) -> ImportanceReport | None:
    """Dopo la preparazione: `importance.json`, o niente se lo script non arriva in fondo."""
    target = run.artifacts_dir / RESULT
    target.unlink(missing_ok=True)  # mai un risultato di un tentativo precedente
    if any(not (run.artifacts_dir / name).is_file() for name in NEEDS):
        return None
    script = run.scripts_dir / SCRIPT
    # Sempre la copia dell'harness: un agente può aver scritto un file con lo stesso nome.
    script.write_text(SOURCE.read_text(encoding="utf-8"), encoding="utf-8")
    from harness.tools import script_seconds  # tools → profile → checks → importance: ciclo

    seconds = script_seconds(run, 120)
    # Solo l'inizio: un `script_run` le verifiche lo leggerebbero come uno script dell'agente. La
    # fine, per l'app, è l'evento "importance" qui sotto.
    run.log("script_start", script=f"scripts/{SCRIPT}", timeout_s=seconds)
    try:
        res = run_python(script, run.root, seconds)
    except SandboxUnavailableError:
        return None
    report = load_importance(run) if res.exit_code == 0 else None
    run.log(
        "importance", exit_code=res.exit_code, seconds=round(res.duration_s, 1),
        peak_memory_mb=res.peak_memory_mb, suspects=suspects(report) if report else None,
        error=None if res.exit_code == 0 else (res.stderr or "timeout")[-300:],
    )  # fmt: skip
    return report


def load_importance(run: Run) -> ImportanceReport | None:
    path = run.artifacts_dir / RESULT
    try:
        return ImportanceReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None


def suspects(report: ImportanceReport) -> list[str]:
    return combined_suspects(report.importances)


def warning_text(columns: list[str]) -> str:
    """L'avvertenza del report: le colonne, la domanda da porsi, come rifare il run senza."""
    names, listed = " e ".join(columns), ", ".join(columns)
    how = (
        f"La colonna {names} regge da sola gran parte del risultato: mescolarla fa perdere al "
        "modello molto più di qualunque altra."
        if len(columns) == 1
        else f"Le colonne {names} reggono insieme gran parte del risultato: pesano in modo simile "
        "e molto più di tutte le altre, come una combinazione che funziona solo in coppia (un "
        "rapporto, una differenza)."
    )
    return (
        f"{how} Domanda da porsi: le informazioni di {names} {QUESTION}? Se sì è un segnale "
        f"vero; se no è un leakage: rifai il run con un file --spec che contiene "
        f"`exclude: [{listed}]`."
    )
