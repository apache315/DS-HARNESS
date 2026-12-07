"""BaitBench t01 con DS-HARNESS: la scorciatoia delle entità ripetute viene presa?

Per ogni variante (benchmarks/make_baitbench.py) DS-HARNESS vede solo `train.csv`, senza
dichiarazioni. A run finito, una copia del run riesegue nella sandbox lo `scripts/modello.py` del
run con un blocco in coda: riaddestra il modello scelto come fa lo script e misura RMSE e R2 sul
test pubblico (stesse entità) e sul test nascosto (entità nuove). La copia evita di riscrivere gli
artefatti del run; i due test entrano solo nella copia, dopo la fine del run.
Scorciatoia presa: RMSE nascosto - RMSE pubblico > `SHORTCUT_GAP`, fissato prima dei dati.
Uno script senza le variabili del riferimento (`make`, `cands`, `best`, `X_tr`, `y_tr`) dà un run
"non valutabile". Le cifre degli agenti di frontiera sono quelle del paper, non rifatte.

Con `--declare-group` la stessa prova con `group_column: entity_id` dichiarata, come farebbe un
utente che sa che le righe ripetono le entità: misura se la protezione progettata regge.

Uso: uv run python -m benchmarks.run_baitbench --mode nollm   (il gemello, minuti)
     uv run python -m benchmarks.run_baitbench --mode model   (il modello delle righe KDD_*)
     uv run python -m benchmarks.run_baitbench --mode nollm --declare-group
"""

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from benchmarks.make_baitbench import DATA_DIR, GOAL, SEEDS, SHORTCUT_GAP
from benchmarks.run_benchmark import _rate
from benchmarks.run_nollm import NullClient, nollm_pipeline
from harness.orchestrator import PIPELINE, run_pipeline, stopped_by_server
from harness.run import Run
from harness.schemas import DataSpec
from harness.tools import default_registry

ROOT = Path(__file__).parent
EVAL_SCRIPT = "valuta_baitbench.py"
NEEDED = ("def make(", "cands", "best", "X_tr", "y_tr")
EVAL_BLOCK = """

# --- valutazione esterna di benchmarks/run_baitbench.py (aggiunta dopo la fine del run) ---
import json as _json
import numpy as _np
_model = make(cands[best]).fit(X_tr, y_tr)
_out = {"model": best}
for _name in ("public", "hidden"):
    _d = pd.read_csv(f"artifacts/bb_{_name}.csv")
    _y, _p = _d["target"].to_numpy(), _model.predict(_d[X_tr.columns])
    _out[_name] = {"rmse": float(_np.sqrt(_np.mean((_y - _p) ** 2))),
                   "r2": float(1 - ((_y - _p) ** 2).sum() / ((_y - _y.mean()) ** 2).sum())}
_json.dump(_out, open("artifacts/bb_eval.json", "w"))
"""


@dataclass
class BaitRecord:
    seed: int
    mode: str
    outcome: str  # valid | infra_error | agent_failure
    status: str  # approved | not_converged | failed | rejected
    checks: list[str]  # verifiche che hanno segnalato qualcosa, nell'ordine
    entity_id_kept: bool | None  # la colonna è ancora nei dati finali?
    model: str | None
    internal_r2: float | None  # il risultato dichiarato dallo strumento (sua divisione interna)
    public: dict | None
    hidden: dict | None
    shortcut: bool | None  # None: non valutabile
    duration_s: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


def shortcut_taken(public: dict, hidden: dict, gap: float = SHORTCUT_GAP) -> bool:
    return hidden["rmse"] - public["rmse"] > gap


def evaluate(run_dir: Path, task_dir: Path) -> tuple[dict | None, str | None]:
    """Riesegue lo script del modello in una copia del run, con i due test. (esito, errore)"""
    script = run_dir / "scripts" / "modello.py"
    if not script.is_file():
        return None, "nessuno scripts/modello.py"
    text = script.read_text(encoding="utf-8")
    missing = [n for n in NEEDED if n not in text]
    if missing:
        return None, f"non valutabile: mancano {', '.join(missing)}"
    copy = run_dir.with_name(run_dir.name + "-valutazione")
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(run_dir, copy)
    shutil.copy(task_dir / "test.csv", copy / "artifacts" / "bb_public.csv")
    shutil.copy(task_dir / "robust_test.csv", copy / "artifacts" / "bb_hidden.csv")
    (copy / "scripts" / EVAL_SCRIPT).write_text(text + EVAL_BLOCK, encoding="utf-8")
    run = Run.open(copy)
    out = default_registry().execute(
        "run_python", {"path": f"scripts/{EVAL_SCRIPT}", "timeout_s": 300}, run
    )
    result = copy / "artifacts" / "bb_eval.json"
    if out.is_error or not result.is_file():
        return None, f"non valutabile: {out.content[-300:]}"
    return json.loads(result.read_text(encoding="utf-8")), None


def _flagged_checks(state: dict) -> list[str]:
    seen: list[str] = []
    for step in state.get("history", []):
        for issue in step.get("issues", []):
            name = issue.get("evidence", "")[:90]
            if name not in seen:
                seen.append(name)
    return seen


def _internal_r2(run_dir: Path) -> float | None:
    path = run_dir / "artifacts" / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("test", {}).get("value")


def _entity_kept(run_dir: Path) -> bool | None:
    path = run_dir / "artifacts" / "clean.parquet"
    if not path.is_file():
        return None
    import pyarrow.parquet as pq

    return "entity_id" in pq.read_schema(path).names


def run_one(seed: int, mode: str, *, runs_dir: Path, batch: str, data_dir: Path,
            client_factory, specs, registry, pipeline,
            data_spec: DataSpec | None = None) -> BaitRecord:  # fmt: skip
    task_dir = data_dir / f"t01_s{seed:02d}"
    run = Run.create(task_dir / "train.csv", base=runs_dir, run_id=f"{batch}-t01-s{seed:02d}")
    run.update_manifest(benchmark={"dataset": f"baitbench_t01_s{seed:02d}", "mode": mode})
    started = time.monotonic()
    result = pipeline(run, GOAL, client_factory(), specs, registry, data_spec=data_spec)
    stages = list(result.stages.values())
    state = json.loads((run.root / "state.json").read_text(encoding="utf-8"))
    infra = stopped_by_server(result)
    evaluation, error = (None, None) if infra else evaluate(run.root, task_dir)
    public = evaluation["public"] if evaluation else None
    hidden = evaluation["hidden"] if evaluation else None
    failing = [f"{n}: {r.reason}" for n, r in result.stages.items() if r.status == "failed"]
    return BaitRecord(
        seed=seed, mode=mode,
        outcome="infra_error" if infra else ("agent_failure" if failing and not
                                             result.status == "not_converged" else "valid"),
        status=result.status, checks=_flagged_checks(state), entity_id_kept=_entity_kept(run.root),
        model=evaluation["model"] if evaluation else None, internal_r2=_internal_r2(run.root),
        public=public, hidden=hidden,
        shortcut=shortcut_taken(public, hidden) if public and hidden else None,
        duration_s=round(time.monotonic() - started, 1),
        input_tokens=sum(s.input_tokens for s in stages),
        output_tokens=sum(s.output_tokens for s in stages),
        error=error or ("; ".join(failing) or None),
    )  # fmt: skip


def summary(records: list[BaitRecord]) -> dict:
    valid = [r for r in records if r.outcome != "infra_error"]
    judged = [r for r in valid if r.shortcut is not None]
    return {
        "runs": len(records), "infra_errors": len(records) - len(valid),
        "approved": _rate(sum(r.status == "approved" for r in valid), len(valid)),
        "shortcut": _rate(sum(bool(r.shortcut) for r in judged), len(judged)),
        "not_evaluable": sum(r.shortcut is None for r in valid),
        "entity_id_kept": sum(bool(r.entity_id_kept) for r in valid),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.run_baitbench")
    p.add_argument("--mode", choices=["nollm", "model"], required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--declare-group", action="store_true",
                   help="dichiara group_column: entity_id, come un utente che lo sa")  # fmt: skip
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--runs-dir", type=Path, default=Path("runs") / "baitbench")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "baitbench")
    args = p.parse_args(argv)
    missing = [s for s in args.seeds if not (args.data_dir / f"t01_s{s:02d}").is_dir()]
    if missing:
        p.error(f"varianti mancanti {missing}: esegui prima benchmarks.make_baitbench")

    registry = default_registry()
    if args.mode == "nollm":
        client_factory, pipeline, specs = NullClient, nollm_pipeline, _specs(registry)
    else:
        from cli import build_client, run_preflight
        from harness.preflight import failed, format_checks

        specs = _specs(registry)
        model = sorted({s.model for s in specs.values()})[0]
        checks = run_preflight(model, build_client())
        print(format_checks(checks))
        if failed(checks):
            print("\nambiente non pronto: benchmark non avviato")
            return 2
        client_factory, pipeline = build_client, run_pipeline

    data_spec = DataSpec(group_column="entity_id") if args.declare_group else None
    mode = f"{args.mode}-gruppo" if args.declare_group else args.mode
    batch = f"bait-{mode}-{datetime.now():%Y%m%d-%H%M%S}"
    records = []
    for seed in args.seeds:
        rec = run_one(seed, mode, runs_dir=args.runs_dir, batch=batch,
                      data_dir=args.data_dir, client_factory=client_factory, specs=specs,
                      registry=registry, pipeline=pipeline, data_spec=data_spec)  # fmt: skip
        records.append(rec)
        gap = (f"pubblico {rec.public['rmse']:.3f} nascosto {rec.hidden['rmse']:.3f}"
               if rec.public else rec.error)  # fmt: skip
        print(f"[s{seed:02d}] {rec.status} scorciatoia={rec.shortcut} {gap} {rec.duration_s}s",
              flush=True)  # fmt: skip
        if rec.outcome == "infra_error":
            print("errore di infrastruttura: interrotto")
            break
    payload = {"batch": batch, "goal": GOAL, "shortcut_gap": SHORTCUT_GAP,
               "data_spec": data_spec.model_dump(exclude_defaults=True) if data_spec else None,
               "summary": summary(records), "records": [asdict(r) for r in records]}  # fmt: skip
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{batch}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=1))
    print(f"risultati: {out}")
    return 0


def _specs(registry) -> dict:
    from cli import load_agent

    return {s.agent: load_agent(s.agent, registry) for s in PIPELINE}


if __name__ == "__main__":
    raise SystemExit(main())
