# kdd-agents

Fonte di verità: [docs/PLAN.md](docs/PLAN.md) (architettura, contratti, requisiti, milestone). Esiste una proposta di
revisione, [docs/PLAN_v2.md](docs/PLAN_v2.md), in attesa di approvazione: finché non è approvata vale la v1. Se il piano
sembra sbagliato o ambiguo, segnalarlo e chiedere: non correggerlo in silenzio.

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

## Scostamenti e lacune rispetto al piano

Decisioni prese (il piano non è stato modificato; riportarle in `docs/PLAN.md` quando lo si aggiorna):
1. **Model agnostic:** interfaccia neutra `complete()` con tipi propri; un solo client, compatibile OpenAI (default,
   Unsloth Studio). Il client Anthropic, che il piano prevedeva, è stato rimosso: l'utente non lo usa e non era verificato.
2. **Sandbox:** subprocess con `sandbox-exec`, non Docker (RAM: 24 GB, modello da 13 GB). Da rivalutare in M3.
3. **`max_tokens` della spec** = budget cumulativo input+output per `run_agent` (il piano non lo precisava).
4. **`Transformation.script` obbligatorio** (il piano: "lista con script e motivazione").
5. **Aggiunte fuori piano, motivate da run reali:** `run_python` rifiuta gli script con `except` che inghiottono
   l'errore; evento `script_run`; SHA-256 dell'input nel log; `extra_body` per le opzioni del server locale.

Lacune e punti aperti:
- Guardrail di **tempo per agente** (principio 7) non implementato: c'è solo il timeout per script.
- **DATAGEN non letto**, benché il piano lo preveda prima del codice.
- `clean.parquet` con "split già fissato": formato non specificato. Proposta: colonna `split` (`train`/`test`).
- `Issue.send_back_to` non ammette il Planner: un brief sbagliato non si può rimandare indietro.
- `leakage_checks` è scritto prima che esista un modello: i leakage emersi dopo restano all'Evaluator.
- Decisioni aperte del piano: modelli e budget per agente, se diventa tesi, Docker contro subprocess.

## Stato

**Milestone corrente: M2 chiusa (2026-11-12). Prossimo: benchmark minimo con difetti piantati, poi M3.**
Storia, risultati e direzione: [docs/REPORT.md](docs/REPORT.md).

Fatto (155 test, nessuna chiamata di rete, ruff pulito; repository git inizializzato il 2026-11-12):
- **M0:** setup e `notebooks/m0_manual_pipeline.ipynb` su `credit-g` (verificato da zero), con 30 errori tipici di un
  agente. Riferimento per M3 (SEED=42): baseline ROC-AUC 0.50; logistica CV 0.773 ± 0.029, test 0.809 (IC95% 0.753-0.862).
- **M1:** `models`, `schemas`, `events`, `run`, `tools` (read/write/list), `loop`, `cli.py run-agent`; test con modello
  finto e risposte registrate (`tests/replay.py`, `tests/fixtures/`).
- **Benchmark** (`benchmarks/`): 5 dataset da credit-g con verità attesa (`clean`, `leak_numeric`, `leak_categorical`,
  `duplicates`, `no_signal`), punteggio per corrispondenza di testo e numeri sul `quality_report.json`, runner con N ripetizioni.
- **M2:** `sandbox.py` (scrittura solo in `artifacts/`, `scripts/`, `tmp/`; rete bloccata; credenziali non leggibili;
  timeout con kill dei figli; ambiente ripulito), tool `run_python` e `query_duckdb`, Data Engineer che calcola i numeri
  con script.
- **Run reali con Gemma locale** (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, ~20 token/s, contesto 8192, ragionamento
  spento): su `credit_g.csv` completo 8-12 step, 66-84 s, report corretto (1000 righe, 0 mancanti, 0 duplicati, AUC
  massimo `duration` 0.6286). Con il ragionamento attivo un run è fallito: 5021 token di ragionamento hanno saturato
  il contesto. Con modelli piccoli le regole di prompt non bastano: i controlli vanno nel codice (vedi punto 5 sopra).

Limiti noti: contesto massimo 8192 (con 32768 il modello non entra in RAM); la sandbox non è un container (letture
altrove permesse salvo lista nera, memoria e processi figli non limitati, `sandbox-exec` deprecato e solo macOS).

Prossimi passi:
1. Leggere i risultati del benchmark (`benchmarks/results/`) e migliorare il Data Engineer dove fallisce (atteso:
   leakage categorico, che l'agente non controlla).
2. M3: Planner, Modeler, Reporter, `clean.parquet` con colonna `split`, `Brief`/`Metrics`, orchestratore con checkpoint.
