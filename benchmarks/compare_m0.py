"""Confronta un run della pipeline con la pipeline manuale di M0 (notebook su credit-g).

Uso: python -m benchmarks.compare_m0 runs/<id>
Criterio di M3: AUC di test dentro l'intervallo bootstrap del notebook, con baseline presente e
report.html prodotto. Un valore molto più alto dell'intervallo è un segnale da indagare (leakage).
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from harness.schemas import Metrics

# Riferimento: notebooks/m0_manual_pipeline.ipynb, SEED=42, credit-g, split 70/30.
M0_TEST_AUC = 0.809
M0_TEST_CI = (0.753, 0.862)
M0_CV_AUC = (0.773, 0.029)  # media e deviazione standard del modello scelto


@dataclass(frozen=True)
class Comparison:
    ok: bool
    lines: list[str]


def compare(run_dir: Path) -> Comparison:
    metrics_path = run_dir / "artifacts" / "metrics.json"
    report_path = run_dir / "artifacts" / "report.html"
    lines, ok = [], True
    if not metrics_path.is_file():
        return Comparison(
            False, ["metrics.json assente: la pipeline non è arrivata alla fase MODEL"]
        )
    m = Metrics.model_validate(json.loads(metrics_path.read_text(encoding="utf-8")))
    lo, hi = M0_TEST_CI
    inside = lo <= m.test.value <= hi
    ok &= inside
    lines.append(
        f"AUC test del modello scelto ({m.best_model}): {m.test.value:.3f} "
        f"{'dentro' if inside else 'FUORI da'} l'intervallo M0 [{lo}, {hi}] (M0: {M0_TEST_AUC})"
    )
    if inside is False and m.test.value > hi:
        lines.append("  valore più alto dell'intervallo: controllare un possibile leakage")
    best = next(x for x in m.models if x.name == m.best_model)
    lines.append(
        f"AUC in CV: {best.cv_mean:.3f} ± {best.cv_std:.3f} (M0: {M0_CV_AUC[0]} ± {M0_CV_AUC[1]})"
    )
    gain = m.test.value - m.baseline.test
    ok &= gain > 0.1
    lines.append(f"baseline ({m.baseline.name}): test {m.baseline.test:.3f}; guadagno {gain:+.3f}")
    has_report = report_path.is_file() and report_path.stat().st_size > 0
    ok &= has_report
    lines.append(f"report.html: {'presente' if has_report else 'ASSENTE'}")
    lines.append(f"test set usato {m.test_evaluations} volta/e (deve essere 1)")
    ok &= m.test_evaluations == 1
    return Comparison(ok, lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.compare_m0")
    p.add_argument("run", type=Path)
    result = compare(p.parse_args(argv).run)
    print("\n".join(result.lines))
    print(f"\ncriterio M3 (confronto con M0): {'SODDISFATTO' if result.ok else 'NON soddisfatto'}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
