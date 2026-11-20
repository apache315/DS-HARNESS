"""Dati personali (R4.1): colonne riconosciute, tolte o pseudonimizzate, mai citate."""

import random
import re

import pandas as pd
import pytest

from benchmarks import make_pii as fake
from harness.ingest import ingest_file, ingest_run
from harness.pii import apply, detect, normalize_name, pseudonym
from harness.run import Run
from harness.schemas import DataSpec

N = 200
KEY = b"k" * 32


def column(make, n: int = N, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [make(rng) for _ in range(n)]


def found(raw: pd.DataFrame, spec: DataSpec | None = None) -> dict[str, tuple]:
    return {f.column: (f.kind, f.evidence, f.action) for f in detect(raw, spec or DataSpec())}


def test_normalize_name():
    assert normalize_name("Codice Fiscale") == "codice_fiscale"
    assert normalize_name("nomeCliente") == "nome_cliente"
    assert normalize_name(" Età ") == "eta"
    assert normalize_name("E-Mail") == "e_mail"


def test_strong_kinds_are_found_by_values_alone():
    rng = random.Random(3)
    raw = pd.DataFrame({
        "x1": column(fake.codice_fiscale), "x2": column(fake.partita_iva),
        "x3": column(fake.iban), "x4": column(fake.carta),
        "x5": [fake.email(rng, i) for i in range(N)],
    })  # fmt: skip
    got = found(raw)
    kinds = ["codice_fiscale", "partita_iva", "iban", "carta", "email"]
    for col, kind in zip(raw.columns, kinds, strict=True):
        assert got[col] == (kind, "valori", "tolta"), col


def test_weak_kinds_need_the_column_name():
    phones = column(fake.telefono)
    raw = pd.DataFrame({
        "telefono": phones, "misura": phones, "Nome Cliente": column(fake.nome),
        "indirizzo": column(fake.indirizzo), "targa": column(fake.targa),
    })  # fmt: skip
    got = found(raw)
    assert got["telefono"] == ("telefono", "nome e valori", "tolta")
    assert "misura" not in got
    assert got["Nome Cliente"] == ("nome", "nome e valori", "tolta")
    assert got["indirizzo"][0] == "indirizzo" and got["targa"][0] == "targa"


def test_decoys_are_left_alone():
    rng = random.Random(5)
    products = [f"Prodotto {c}" for c in "ABCDEFGHIJKL"]
    raw = pd.DataFrame({
        "nome_prodotto": [rng.choice(products) for _ in range(N)],
        "codice_articolo": [str(rng.randrange(10**10, 10**11)) for _ in range(N)],
        "importo": [f"{rng.uniform(1, 500):.2f}" for _ in range(N)],
        "telefono": [rng.choice(("sì", "no")) for _ in range(N)],
    })  # fmt: skip
    got = found(raw)
    assert "nome_prodotto" not in got and "codice_articolo" not in got and "importo" not in got
    assert got["telefono"] == ("telefono", "nome", "dichiarata")  # il nome sì, i valori no


def test_omocodici_lowercase_and_spaces():
    rng = random.Random(7)
    codes = [fake.codice_fiscale(rng, omocodia=i % 4) for i in range(N)]
    codes = [
        c.lower() if i % 3 == 0 else f"{c[:6]} {c[6:11]} {c[11:]}" for i, c in enumerate(codes)
    ]
    assert found(pd.DataFrame({"x": codes}))["x"][0] == "codice_fiscale"


def test_sparse_column_share_counts_present_values():
    values = [""] * N
    values[:3] = column(fake.codice_fiscale, n=3)
    assert found(pd.DataFrame({"x": values}))["x"][2] == "tolta"


def test_leading_zeros_survive():
    rng = random.Random(9)
    vat = []
    while len(vat) < N:  # P.IVA che iniziano con 0: lette come numero perderebbero la cifra
        v = fake.partita_iva(rng)
        vat.append("0" + v[1:-1] + fake.luhn.calc_check_digit("0" + v[1:-1]))
    raw = pd.DataFrame(
        {"piva": vat, "cellulare": ["0039" + p[-11:] for p in column(fake.telefono)]}
    )
    got = found(raw)
    assert got["piva"][0] == "partita_iva" and got["cellulare"][0] == "telefono"


def test_a_few_valid_codes_in_a_mixed_column_are_declared_without_values():
    values = ["nessuna nota"] * N
    values[:5] = column(fake.codice_fiscale, n=5)
    finding = detect(pd.DataFrame({"note": values}), DataSpec())[0]
    assert (finding.kind, finding.action) == ("codice_fiscale", "dichiarata")
    assert finding.share == pytest.approx(5 / N)  # quota delle righe, non dei valori distinti


def test_user_declarations_win():
    raw = pd.DataFrame({"x": column(fake.codice_fiscale), "medico": column(fake.nome)})
    got = found(raw, DataSpec(pii_keep=["x"], pii_mask=["medico"]))
    assert got["x"] == (None, "utente", "tenuta") and got["medico"] == (None, "utente", "tolta")
    with pytest.raises(ValueError, match="pii_keep e pii_mask"):
        DataSpec(pii_keep=["x"], pii_mask=["x"])
    with pytest.raises(ValueError, match="tempo"):
        DataSpec(time_column="t", pii_mask=["t"])


def test_quasi_identifiers_are_listed():
    raw = pd.DataFrame({"CAP": ["20100", "00184"] * 50, "eta": ["40", "51"] * 50})
    got = found(raw)
    assert got["CAP"] == ("cap", "nome", "dichiarata") and got["eta"][0] == "eta"


def test_quasi_identifiers_do_not_reach_the_agents(tmp_path):
    path = tmp_path / "d.csv"
    pd.DataFrame({"age": [30 + i % 7 for i in range(60)], "y": [0, 1] * 30}).to_csv(
        path, index=False
    )
    report, table = ingest_file(path)
    assert [f.column for f in report.pii] == ["age"]
    assert not [a for a in report.actions if a.column == "age"]
    assert not report.changed and list(table.columns) == ["age", "y"]


def test_group_column_becomes_a_pseudonym():
    codes = column(fake.codice_fiscale, n=50) * 4
    raw = pd.DataFrame({"cf": codes, "y": ["1", "0"] * 100})
    findings = detect(raw, DataSpec(group_column="cf"))
    assert [(f.column, f.action) for f in findings] == [("cf", "pseudonimo")]
    out = apply(raw, findings, KEY)
    assert out["cf"].str.fullmatch(r"p_[0-9a-f]{16}").all()
    assert out["cf"].nunique() == 50 and not set(codes) & set(out["cf"])
    assert (out["cf"] == apply(raw, findings, KEY)["cf"]).all()
    assert pseudonym(codes[0], KEY) != pseudonym(codes[0], b"x" * 32)  # chiave nuova, nomi nuovi


def planted(tmp_path, group: bool = False):
    rng = random.Random(11)
    n = 300
    customers = [fake.codice_fiscale(rng) for _ in range(n // 3)]
    data = pd.DataFrame({
        "codice_fiscale": [customers[i % len(customers)] for i in range(n)],
        "email": [fake.email(rng, i) for i in range(n)],
        "telefono": [fake.telefono(rng) for _ in range(n)],
        "nome": [fake.nome(rng) for _ in range(n)],
        "iban": [fake.iban(rng) for _ in range(n)],
        "x": [f"{rng.gauss(0, 1):.4f}" for _ in range(n)],
        "y": [rng.choice("01") for _ in range(n)],
    })  # fmt: skip
    path = tmp_path / "clienti.csv"
    data.to_csv(path, index=False, sep=";")
    secrets = {v for c in ("codice_fiscale", "email", "telefono", "iban") for v in data[c]}
    secrets |= set(data["nome"])
    return path, secrets


def test_ingest_drops_pii_and_never_quotes_values(tmp_path):
    path, secrets = planted(tmp_path)
    report, table = ingest_file(path)
    assert list(table.columns) == ["x", "y"]
    text = report.model_dump_json() + table.to_csv()
    assert not [s for s in secrets if s in text]
    labels = {a.column: a.label for a in report.actions}
    assert labels["codice_fiscale"] == labels["nome"] == "dato personale"
    assert {f.column for f in report.pii} == {"codice_fiscale", "email", "telefono", "nome", "iban"}


def test_no_copy_of_the_original_anywhere_in_the_run(tmp_path):
    path, secrets = planted(tmp_path)
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    report = ingest_run(run, DataSpec(group_column="codice_fiscale"))
    assert not (run.root / "source").exists()
    assert "pseudonimo" in {a.label for a in report.actions if a.column == "codice_fiscale"}
    digits = {re.sub(r"\D", "", s) for s in secrets}
    digits = {d for d in digits if len(d) >= 6}
    for file in run.root.rglob("*"):
        if file.is_file():
            text = file.read_text(encoding="utf-8", errors="replace")
            assert not [s for s in secrets | digits if s in text], file


def test_masked_target_stops_with_a_clear_message(tmp_path):
    from harness.checks import check_brief
    from tests.test_checks import BRIEF, by_name, put

    path, _ = planted(tmp_path)
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    ingest_run(run)
    put(run, "brief.json", {**BRIEF, "target": "email", "positive_class": None})
    check = by_name(check_brief(run))["brief: target non è un dato personale"]
    assert not check.ok and check.severity == "blocker" and "pii_keep" in check.detail
    put(run, "brief.json", {**BRIEF, "target": "y"})
    assert "brief: target non è un dato personale" not in by_name(check_brief(run))


def test_pii_keep_refused_with_a_remote_server(tmp_path, monkeypatch, capsys):
    from cli import main
    from tests.replay import ReplayClient
    from tests.test_cli import CSV40, fake_pipeline

    seen = fake_pipeline(monkeypatch)
    spec = tmp_path / "spec.yaml"
    spec.write_text("pii_keep: [age]\n")
    args = ["run", "--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path / "r"),
            "--spec", str(spec)]  # fmt: skip
    monkeypatch.setenv("KDD_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(SystemExit) as e:
        main(args, client=ReplayClient([]))
    assert e.value.code == 2 and "solo con un modello su questo computer" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()  # nessun run creato
    monkeypatch.setenv("KDD_PROVIDER", "anthropic")
    monkeypatch.setenv("KDD_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(SystemExit):
        main(args, client=ReplayClient([]))
    monkeypatch.delenv("KDD_PROVIDER")
    assert main(args, client=ReplayClient([])) == 0 and seen["data_spec"].pii_keep == ["age"]


def test_pii_declarations_on_unknown_columns_stop(tmp_path):
    path, _ = planted(tmp_path)
    report, table = ingest_file(path, DataSpec(pii_mask=["mancante"]))
    assert table is None and "mancante" in report.rejected.reason


def test_report_lists_findings_without_values(tmp_path):
    from harness.report import render_report
    from tests.test_report import full

    path, secrets = planted(tmp_path)
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    ingest_run(run, DataSpec(group_column="codice_fiscale"))
    full(run)
    page = render_report(run).read_text()
    assert "<h2>Dati personali</h2>" in page and "non anonimizzazione" in page
    assert "codice_fiscale: codice fiscale, riconosciuta dai valori; sostituita" in page
    assert not [s for s in secrets if s in page]
    assert "Nessun dato personale riconosciuto" not in page


def test_person_names_are_found_in_a_column_with_any_name():
    rng = random.Random(13)
    doctors = [f"{rng.choice(fake.FIRST)} {rng.choice(fake.LAST)}" for _ in range(N)]
    doctors[:20] = [f"Dott. {d}" for d in doctors[:20]]
    cities = ["Roma", "Milano", "Marino", "Bruno", "Rosa"] * (N // 5)
    got = found(
        pd.DataFrame(
            {
                "medico_curante": doctors,
                "luogo": cities,
                "colore": [rng.choice(["Rosa", "Verde"]) for _ in range(N)],
            }
        )
    )
    assert got["medico_curante"] == ("nome", "valori", "tolta")
    assert "luogo" not in got and "colore" not in got  # una parola sola non basta


def test_full_name_rule():
    from harness.pii import _full_name

    assert (
        _full_name("Mario De Luca") and _full_name("D'Angelo Giulia") and _full_name("rossi mario")
    )
    assert (
        not _full_name("Mario") and not _full_name("Mario Kart") and not _full_name("Rossi Bianchi")
    )


def quasi_table(n=400, seed=17, cap=True):
    rng = random.Random(seed)
    data = {
        "eta": [str(rng.randint(30, 60)) for _ in range(n)],
        "sesso": [rng.choice("MF") for _ in range(n)],
        "x": [f"{rng.gauss(0, 1):.4f}" for _ in range(n)],
    }
    if cap:
        data["cap"] = [rng.choice(["20121", "20122", "20123", "00184", "00185"]) for _ in range(n)]
    df = pd.DataFrame(data)
    if cap:
        df.loc[0, ["eta", "sesso", "cap"]] = ["93", "F", "20125"]  # la persona unica
    return df


def test_rare_combinations_are_generalized_until_k_rows():
    from harness.pii import K_ANON, _rare_rows, generalize

    raw = quasi_table()
    findings = detect(raw, DataSpec())
    out, done, rare = generalize(raw, findings)
    assert _rare_rows(raw, ["eta", "sesso", "cap"]) > 0
    assert 0 < rare < 20 and _rare_rows(out, ["eta", "sesso", "cap"]) == 0
    assert dict(done)["cap"].startswith("CAP ridotto") and "fasce" in dict(done)["eta"]
    kept = out[out["cap"] != ""]
    assert kept["eta"].astype(int).mod(5).eq(0).all()  # resta un numero: il limite della fascia
    assert (kept.groupby(["eta", "sesso", "cap"]).size() >= K_ANON).all()
    assert out.loc[0, "eta"] == "" and out.loc[0, "cap"] == ""  # la persona unica: soppressa
    assert out["x"].equals(raw["x"])  # il resto non si tocca


def test_without_a_postal_code_nothing_is_generalized():
    from harness.pii import generalize

    raw = quasi_table(cap=False)  # come Adult: età e sesso senza un dato geografico
    out, done, rare = generalize(raw, detect(raw, DataSpec()))
    assert out is raw and done == [] and rare == 0


def test_generalization_reaches_ingest_and_report(tmp_path):
    from harness.report import render_report
    from tests.test_report import full

    path = tmp_path / "pazienti.csv"
    quasi_table().assign(y=lambda d: [str(i % 2) for i in range(len(d))]).to_csv(path, index=False)
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    report = ingest_run(run)
    labels = {a.column: a.label for a in report.actions if a.label == "generalizzata"}
    assert labels == {"cap": "generalizzata", "eta": "generalizzata"}
    full(run)
    page = render_report(run).read_text()
    assert "CAP ridotto alle prime" in page and "k-anonimato" in page and "20125" not in page


def test_with_a_remote_model_nothing_reaches_it_before_confirmation(tmp_path, monkeypatch, capsys):
    import json as jsonlib

    from cli import main
    from tests.replay import ReplayClient

    path, secrets = planted(tmp_path)
    monkeypatch.setenv("KDD_BASE_URL", "https://api.openai.com/v1")
    client = ReplayClient([])
    args = ["run", "--data", str(path), "--goal", "Prevedi y", "--runs-dir", str(tmp_path / "r"),
            "--run-id", "remoto"]  # fmt: skip
    assert main(args, client=client) == 3 and client.calls == []
    out = capsys.readouterr().out
    assert "resume --run" in out and "--confirm-pii" in out and "email: email" in out
    assert not [s for s in secrets if s in out]
    state = jsonlib.loads((tmp_path / "r" / "remoto" / "state.json").read_text())
    assert state["status"] == "awaiting_confirmation" and state["stages"] == {}


def test_confirmation_lets_the_run_go_on(tmp_path, monkeypatch):
    from cli import main
    from harness.orchestrator import PipelineResult
    from tests.replay import ReplayClient
    from tests.test_cli import CSV40

    seen = []

    def fake(run, goal, client, specs, registry, prices=None, **kw):
        seen.append(kw["pause_after_ingest"])
        return PipelineResult("approved", None, {}, 0, [])

    monkeypatch.setattr("cli.run_pipeline", fake)
    monkeypatch.setattr("cli.summarize_result", lambda run, result: "")
    base = ["run", "--data", str(CSV40), "--goal", "g", "--runs-dir", str(tmp_path / "r")]
    monkeypatch.setenv("KDD_BASE_URL", "https://api.openai.com/v1")
    main(base, client=ReplayClient([]))
    main([*base, "--confirm-pii"], client=ReplayClient([]))
    monkeypatch.setenv("KDD_BASE_URL", "http://127.0.0.1:8888/v1")
    main(base, client=ReplayClient([]))
    assert seen == [True, False, False]  # in pausa solo con un modello remoto e senza conferma


def test_the_benchmark_judge_finds_leaks_and_missed_columns(tmp_path):
    from benchmarks.run_real import pii_problem

    path, secrets = planted(tmp_path)
    run = Run.create(path, base=tmp_path / "runs", run_id="r")
    ingest_run(run)
    masked = ["codice_fiscale", "email", "iban", "nome", "telefono"]
    exp = {"pii_masked": masked, "_secrets": sorted(secrets)}
    assert pii_problem(run, exp) is None
    assert "attese" in pii_problem(run, {**exp, "pii_masked": [*masked, "x"]})
    phone = next(s for s in secrets if s.startswith("+39"))
    (run.artifacts_dir / "nota.txt").write_text("numero " + phone.replace(" ", "").lstrip("+"))
    assert pii_problem(run, exp) == "1 valori personali piantati nei file del run"  # solo cifre
    assert pii_problem(run, {}) is None  # dataset senza attese sui dati personali
