# kdd-agents

Fonte di verità: [docs/PLAN.md](docs/PLAN.md), piano v2 approvato il 2026-11-12 (architettura, contratti, sicurezza,
valutazione, roadmap). Il piano originale è in [docs/PLAN_v1.md](docs/PLAN_v1.md) come storia. Le decisioni stanno in
[docs/decisions.md](docs/decisions.md). Se il piano sembra sbagliato o ambiguo, segnalarlo e chiedere: non correggerlo
in silenzio.

## Obiettivo

Harness Python snello ma completo che esegue 5 agenti LLM (Planner, Data Engineer, Modeler, Evaluator,
Reporter) lungo il ciclo CRISP-DM, coordinati da una macchina a stati deterministica.
Dato un dataset tabellare e una domanda produce un'analisi riproducibile (script, modelli, metriche, report)
e una revisione critica indipendente che dice se il risultato è affidabile.
Vincoli: model agnostic, esecuzione locale, dati di input in sola lettura, codice generato eseguito in sandbox.
Usi: strumento riutilizzabile per analisi tabellari, costruito capendo ogni parte del loop; base sperimentale
per un'eventuale tesi magistrale.

## Principi di design (dal piano, sezione Architettura)

1. Un agente è configurazione, non una classe: un solo loop, ogni agente è un file (`agents/*.md`).
2. L'orchestratore è codice deterministico, non un LLM. Le transizioni dipendono da `review.json`.
3. Gli agenti comunicano solo tramite artefatti su disco validati con pydantic. Output non conforme ferma il passo.
4. Memoria su tre livelli: stato del run (artefatti + log), contesto di lavoro (pulito per ogni agente),
   lezioni apprese (`memory/lessons.md`).
5. Gli agenti scrivono script, l'harness li esegue in sandbox. Dati di input in sola lettura.
6. Osservabilità dal primo giorno: ogni chiamata e ogni tool finisce in `events.jsonl`.
7. Guardrail su step, token, iterazioni e tempo per ogni agente.

Regole che ne derivano: nessuna funzione oltre la milestone corrente; ogni ottimizzazione parte da un dato di
`events.jsonl`; un `blocker` impedisce l'approvazione per codice, non per prompt.

## Convenzioni di codice

- Python 3.12, gestito con uv (`.python-version`). Identificatori in inglese; docstring, commenti e documentazione
  in italiano, coerenti con il piano.
- Commenti: nessuno di default; una riga solo per le scelte non ovvie (il perché, non il cosa).
- `ruff` con line-length 100 (`E,F,I,B,UP`). Type hint sulle interfacce pubbliche; contratti degli artefatti
  con pydantic v2 in `harness/schemas.py`.
- Un solo seed per run, registrato in `metrics.json` e nel log. Versione del modello LLM fissata nella spec
  dell'agente e registrata nel log.
- Test con risposte registrate (replay): nessuna chiamata API reale nei test.
- Niente `[build-system]`: non è un pacchetto pubblicato; pytest importa dalla root (`pythonpath = ["."]`).
- Dipendenze extra rispetto al piano: `pyyaml` (frontmatter delle spec, richiesto dal piano ma non elencato) e,
  solo dev, `ipykernel`, `nbformat`, `nbconvert` per eseguire il notebook M0 da riga di comando.
- **Model agnostic:** il loop dipende solo dal Protocol `ModelClient` (`harness/models.py`, tipi neutri). Oggi c'è un
  client, `OpenAICompatClient`, per qualunque server `/v1/chat/completions` (Unsloth Studio, llama.cpp, Ollama, LM Studio,
  vLLM): si cambia con `KDD_BASE_URL` e `KDD_MODEL`. Un provider con API diversa = una nuova classe con `complete(...)`
  e il suo uso in `cli.py`; loop, tool e test restano invariati.
- Percorsi dei tool sempre relativi alla radice del run (`input/x.csv`, `artifacts/x.json`); scrittura solo in
  `artifacts/` e `scripts/`, controllata in `Run.resolve(write=True)`.
- Budget: `spec.max_tokens` è il totale cumulativo input+output di `run_agent`, controllato prima di ogni chiamata.

## Comandi utili

```bash
uv sync                                   # crea .venv con Python 3.12 e installa le dipendenze
uv run pytest                             # test (nessuna chiamata di rete)
uv run ruff check . && uv run ruff format --check .
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/m0_manual_pipeline.ipynb   # "Run All"
cp .env.example .env                      # facoltativo: serve solo per cambiare server/modello (.env è ignorato da git)
# benchmark con difetti piantati (genera i dataset, poi ~30 min in locale con 5 ripetizioni):
uv run python -m benchmarks.make_benchmarks && uv run python -m benchmarks.run_benchmark
# run reale con Gemma locale (Unsloth Studio aperto, modello caricato con contesto 8192, API su :8888):
uv run python cli.py run-agent --data data/credit_g.csv --task "... il target è la colonna 'class' ..."
```

## Struttura

`harness/` (M1-M2: `models`, `schemas`, `events`, `run`, `tools`, `loop`, `sandbox`; ancora solo docstring:
`orchestrator`, `memory`) · `agents/data_engineer.md` (gli altri sono placeholder) · `cli.py` (solo `run-agent`) ·
`prices.toml` (prezzi USD/Mtok, da compilare) · `data/` (CSV di prova, ignorato da git) ·
`benchmarks/` (`make_benchmarks`, `scoring`, `run_benchmark`; `expected/` versionato, `data/` e `results/` ignorati) ·
`memory/lessons.md` · `notebooks/` · `tests/` (`replay.py` = modello finto, `fixtures/` = risposte registrate) ·
`docs/PLAN.md` · `runs/<run_id>/` (ignorato da git, creato dai run).
La cartella radice del progetto è questa; il piano la chiama `kdd-agents/`.

## Stato

**Milestone corrente: M2.1 · Sandbox e tool robusti (branch `m2.1-sandbox-robusta`), in corso.** Storia, risultati e
direzione: [docs/REPORT.md](docs/REPORT.md). Roadmap e criteri: sezione 9 di `docs/PLAN.md`.

Fatto prima di M2.1 (155 test, nessuna chiamata di rete, ruff pulito): M0 (notebook su `credit-g`; riferimento per M3,
SEED=42: baseline ROC-AUC 0.50, logistica test 0.809, IC95% 0.753-0.862), M1 (loop, tool, client locale), M2 (sandbox,
`run_python`, `query_duckdb`, Data Engineer che calcola i numeri con script), benchmark con difetti piantati in
`benchmarks/`. Run reali con Gemma locale (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, contesto 8192, ragionamento spento):
su `credit_g.csv` 8-12 step, 66-84 s, report corretto.

Problemi noti da risolvere in M2.1 (dalla revisione del 2026-11-12, confermati con attacchi eseguiti): segnali a processi
esterni, letture nella home, figlio che sopravvive al timeout, FIFO che blocca i tool, query DuckDB senza timeout, coda
dell'output persa, symlink creabili dallo script, nessun tetto di spazio per run.

Limiti permanenti: contesto massimo 8192 token (con 32768 il modello non entra in RAM); la sandbox non è un container
(memoria non limitata, `sandbox-exec` deprecato e solo macOS).

Prossimi passi: chiudere M2.1 (criterio nel piano), poi M2.2 (benchmark affidabile), poi M3.
