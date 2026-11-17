"""Dataset sporchi di R5.2 e il loro ingresso, senza modello: criteri (b), (c) ed (e) del piano."""

import io

import numpy as np
import pandas as pd
import pytest

from benchmarks.make_real import VARIANTS, write_real
from harness.ingest import ingest_file
from harness.schemas import DataSpec

N = 1000  # come credit-g: 300 negozi restano una categorica (meno della metà distinti)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    rng = np.random.default_rng(0)
    source = pd.DataFrame(
        {
            "duration": rng.integers(4, 60, N),
            "credit_amount": rng.integers(300, 15000, N),
            "housing": rng.choice(["own", "rent", "free"], N),
            "class": rng.choice(["good", "bad"], N, p=[0.7, 0.3]),
        }
    )
    root = tmp_path_factory.mktemp("real")
    write_real(source, root / "data", root / "expected")
    import json

    expected = {n: json.loads((root / "expected" / f"{n}.json").read_text()) for n in VARIANTS}
    return source, root / "data", expected


def table_of(path, spec=None):
    report, table = ingest_file(path, spec)
    if table is None:
        return report, None
    buffer = io.StringIO()
    table.to_csv(buffer, index=False)
    return report, pd.read_csv(io.StringIO(buffer.getvalue()))


@pytest.mark.parametrize("name", list(VARIANTS))
def test_each_dataset_ends_as_expected_without_a_model(generated, name):
    source, data, expected = generated
    exp = expected[name]
    report, table = table_of(data / f"{name}.csv")
    if exp.get("stopped_at") == "plan":  # classi rare: l'ingresso accetta, si ferma dopo il brief
        from harness.profile import scarce_classes
        from harness.schemas import Brief

        positive = "si" if exp["target"] == "evento" else None
        brief = Brief(question="?", task_type="classification", target=exp["target"],
                      positive_class=positive, success_metric="roc_auc")  # fmt: skip
        assert report.rejected is None and scarce_classes(data / f"{name}.csv", brief)
        return
    if exp["outcome"] == "rejected":
        assert table is None and exp["cause"] in report.rejected.reason
        if exp["fix"]:
            report, table = table_of(data / f"{name}.csv", DataSpec(**exp["fix"]))
            assert report.rejected is None
    else:
        assert report.rejected is None
    if table is not None and exp["planted"]:
        got = {a.column: a.outcome for a in report.actions if a.column}
        assert all(got.get(c) == o for c, o in exp["planted"].items()), got
    if exp["reference"]:
        assert 0.0 <= exp["reference"]["ci_low"] <= exp["reference"]["ci_high"] <= 1.0


@pytest.mark.parametrize("name", ["dirty_format_semicolon", "dirty_format_bom"])
def test_format_only_variants_give_the_clean_table_cell_by_cell(generated, name):
    source, data, _ = generated
    _, table = table_of(data / f"{name}.csv")
    assert table.equals(source)


def test_dirty_values_become_the_table_a_careful_person_would_write(generated):
    source, data, _ = generated
    _, table = table_of(data / "dirty_values.csv")
    assert list(table.columns) == [*source.columns, "shop"]
    assert table["credit_amount"].equals(source["credit_amount"])
    coded = table["duration"].isna()
    assert 0.04 < coded.mean() < 0.12
    assert table.loc[~coded, "duration"].astype(int).equals(source.loc[~coded, "duration"])


def test_a_declared_fix_gives_the_clean_values(generated):
    source, data, expected = generated
    _, table = table_of(data / "nearly_numeric.csv", DataSpec(**expected["nearly_numeric"]["fix"]))
    present = table["duration"].notna()
    assert present.mean() > 0.9
    assert table.loc[present, "duration"].astype(int).equals(source.loc[present, "duration"])
    _, table = table_of(
        data / "ambiguous_encoding.csv", DataSpec(**expected["ambiguous_encoding"]["fix"])
    )
    assert set(table["città"]) == {"Forlì", "Cantù", "Roma", "Milano"}


def test_runner_rejects_without_model_calls_and_judges_the_fixed_runs(generated, tmp_path, capsys):
    from benchmarks.run_real import main
    from harness.orchestrator import run_pipeline
    from harness.preflight import Check
    from tests.test_orchestrator import Stub

    _, data, _ = generated
    stub = Stub()

    def runner(*a, **kw):
        return run_pipeline(*a, agent_runner=stub, **kw)

    code = main(
        ["--data-dir", str(data), "--expected-dir", str(data.parent / "expected"),
         "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out"),
         "--repeats", "1", "--datasets", "ragged_rows", "nearly_numeric"],
        client_factory=lambda: None, preflight=lambda m, c=None: [Check("s", True, "ok")],
        pipeline_runner=runner,
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    assert "[ragged_rows as_is 1] valid (rejected) OK" in out
    assert "[nearly_numeric as_is 1] valid (rejected) OK" in out
    assert "[nearly_numeric with_fix 1] valid (approved)" in out
    assert "[ok] ragged_rows: rifiutato" in out


def test_runner_uses_the_goal_of_each_dataset(generated, tmp_path):
    """I dati pubblici hanno un loro obiettivo; senza, vale quello di credit-g."""
    import json

    from benchmarks.run_real import main
    from harness.orchestrator import PipelineResult
    from harness.preflight import Check

    _, data, _ = generated
    expected = tmp_path / "expected"
    expected.mkdir()
    exp = json.loads((data.parent / "expected" / "ragged_rows.json").read_text())
    exp.update(outcome="approved", cause=None, goal="Prevedi y.")
    (expected / "ragged_rows.json").write_text(json.dumps(exp))
    goals = []

    def runner(run, goal, *a, **kw):
        goals.append(goal)
        return PipelineResult(status="failed", stopped_at="plan", stages={})

    main(
        ["--data-dir", str(data), "--expected-dir", str(expected), "--repeats", "1",
         "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")],
        client_factory=lambda: None, preflight=lambda m, c=None: [Check("s", True, "ok")],
        pipeline_runner=runner,
    )  # fmt: skip
    assert goals == ["Prevedi y."]


@pytest.mark.parametrize("value,ok", [(0.70, False), (0.80, True), (0.95, True)])
def test_judge_accepts_a_test_at_or_above_the_reference(tmp_path, value, ok):
    """Sotto l'intervallo del riferimento è un degrado; sopra è un modello migliore."""
    import json

    from benchmarks.run_real import judge
    from harness.orchestrator import PipelineResult
    from harness.run import Run
    from tests.test_checks import metrics

    csv = tmp_path / "x.csv"
    csv.write_text("a,y\n1,0\n")
    run = Run.create(csv, base=tmp_path / "runs", run_id="r")
    (run.artifacts_dir / "metrics.json").write_text(json.dumps(metrics(test=value)))
    exp = {"outcome": "approved", "planted": {},
           "reference": {"test": 0.80, "ci_low": 0.75, "ci_high": 0.85}}  # fmt: skip
    passed, note = judge(run, PipelineResult("approved", None, {}), exp, "as_is")
    assert passed is ok, note
