# kdd-agents

Fonte di verità: [docs/PLAN.md](docs/PLAN.md), approvato il 2026-11-12 (architettura, contratti, sicurezza,
valutazione, roadmap). Il piano originale è in [docs/PLAN_v1.md](docs/PLAN_v1.md) come storia; cosa è cambiato è nel
[report](docs/REPORT.md). Le decisioni stanno in [docs/decisions.md](docs/decisions.md). Se il piano sembra sbagliato
o ambiguo, segnalarlo e chiedere: non correggerlo in silenzio.

## Obiettivo

Harness Python snello ma completo che esegue 5 agenti LLM (Planner, Data Engineer, Modeler, Evaluator,
Reporter) lungo il ciclo CRISP-DM, coordinati da una macchina a stati deterministica.
Dato un dataset tabellare e una domanda produce un'analisi riproducibile (script, modelli, metriche, report)
e una revisione critica indipendente che dice se il risultato è affidabile.
Vincoli: model agnostic, esecuzione locale, dati di input in sola lettura, codice generato eseguito in sandbox.
Uso: strumento riutilizzabile per analisi tabellari, costruito capendo ogni parte del loop. Non è una tesi
(decisione del 2026-11-13): le misure servono a decidere sullo strumento, non a pubblicare.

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
uv run ruff check . && uv run ruff format --check .      # oppure: make check (lint, formato, test)
make doctor                               # sandbox, server, modello, contesto: tutto pronto?
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/m0_manual_pipeline.ipynb   # "Run All"
cp .env.example .env                      # facoltativo: cambia server/modello; cli.py lo legge da sé, senza sovrascrivere l'ambiente (ignorato da git)
# benchmark con difetti piantati (genera i dataset, poi ~30 min in locale con 5 ripetizioni):
uv run python -m benchmarks.make_benchmarks && uv run python -m benchmarks.run_benchmark
# Gemma locale (Unsloth Studio aperto, modello caricato con contesto 8192, API su :8888):
make pipeline                             # pipeline completa su credit-g (~3 min): PLAN, PREPARE, MODEL, EVALUATE, REPORT
uv run python cli.py run --data X.csv --goal "Prevedi ... Metrica ROC-AUC, soglia 0.75."
uv run python cli.py resume --run runs/<id>   # riprende dall'ultima fase valida
uv run python -m benchmarks.compare_m0 runs/<id>   # confronto con la pipeline manuale di M0
make bench-pipeline                       # criterio di M4 sui dataset con difetti piantati (~65 min, 20 run)
uv run python -m benchmarks.run_pipeline_benchmark --datasets leak_numeric clean --repeats 2 --lessons benchmarks/results/bench_lessons.md   # con lezioni apprese
uv run python -m benchmarks.compare_batches prima.json dopo.json   # criterio di M5: token e iterazioni giù, tassi non peggiori
uv run python cli.py run --data X.csv --goal "..." --no-lessons   # senza leggere né scrivere memory/lessons.md
uv run python cli.py run --data X.csv --goal "..." --with-evaluator   # aggiunge l'Evaluator (spento di default)
make bench-evaluator                      # esperimento con difetti nel Modeler, con e senza Evaluator (~45 min)
make bench-general                        # criterio di M7: diabetes (regressione) e wine (3 classi) contro riferimenti a mano (~6 min)
uv run python cli.py run-agent --data X.csv --task "..."   # un solo agente
```

## Struttura

`harness/` (`models`, `schemas`, `events`, `run`, `tools`, `loop`, `sandbox`, `preflight`, `checks`, `orchestrator`,
`report`, `memory`) · `agents/` (`planner`, `data_engineer`, `modeler`, `evaluator`, `reporter`; `reference/` = script del Modeler per tipo di problema, messi nel task, esclusi da ruff) · `cli.py` (`run`, `resume`, `run-agent`, `doctor`) · `Makefile` ·
`prices.toml` (prezzi USD/Mtok, da compilare) · `data/` (CSV di prova, ignorato da git) ·
`benchmarks/` (`make_benchmarks`, `make_general`, `scoring`, `run_benchmark`, `run_pipeline_benchmark`, `run_evaluator_benchmark`, `run_general`, `compare_m0`, `compare_batches`; `expected_general/` versionato; `expected/` versionato, `data/` e `results/`
ignorati) ·
`memory/lessons.md` · `notebooks/` · `tests/` (`replay.py` = modello finto, `fixtures/` = risposte registrate) ·
`docs/PLAN.md` · `runs/<run_id>/` (ignorato da git, creato dai run).
La cartella radice del progetto è questa; il piano la chiama `kdd-agents/`.

## Stato

**Roadmap completa.** M8 chiusa il 2026-11-16 con una riserva (tag `m8`, vedi sotto). M7 chiusa il 2026-11-15 (tag `m7`, vedi sotto). M6 chiusa il 2026-11-15 (tag `m6`). M5 chiusa il 2026-11-13 con una riserva (tag `m5`). M4 chiusa il 2026-11-12 (tag `m4`). M3 chiusa il 2026-11-12 (tag `m3`). M2.2 chiusa con una
riserva (tag `m2.2`): il benchmark non è ancora stato eseguito su un secondo modello. M2.1 chiusa (tag `m2.1`). Storia,
risultati e direzione: [docs/REPORT.md](docs/REPORT.md). Roadmap e criteri: sezione 8 di `docs/PLAN.md`.

Fatto prima di M2.1 (155 test, nessuna chiamata di rete, ruff pulito): M0 (notebook su `credit-g`; riferimento per M3,
SEED=42: baseline ROC-AUC 0.50, logistica test 0.809, IC95% 0.753-0.862), M1 (loop, tool, client locale), M2 (sandbox,
`run_python`, `query_duckdb`, Data Engineer che calcola i numeri con script), benchmark con difetti piantati in
`benchmarks/`. Run reali con Gemma locale (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, contesto 8192, ragionamento spento):
su `credit_g.csv` 8-12 step, 66-84 s, report corretto.

M2.1 (176 test, ruff pulito): i problemi trovati dalla revisione con attacchi eseguiti sono corretti e ognuno ha un test
in `tests/test_security.py`, che contro il codice di prima falliva in 15 casi su 21. Sandbox: segnali verso altri
processi vietati, letture nella home vietate salvo run e installazione di Python (lista bianca), `fork` ed `exec` di
altri programmi vietati (niente figli, quindi niente discendenti che sopravvivano al timeout), symlink e FIFO non
creabili, output con testa e coda reali. Tool: solo file regolari (FIFO e device rifiutati), `read_file` rifiuta file
sopra 50 MB, `write_file` sopra 1 M caratteri, `query_duckdb` interrotta dopo 20 s, tetto di 1 GiB per run controllato
prima e dopo ogni script. Run reale con Gemma completato con la sandbox nuova (10 step, 46 s, report corretto).

M2.2 (196 test): contratto strutturato (`leakage_checks` tipizzati con AUC e Cramér's V, `duplicates_found`), controlli
preliminari (`make doctor`), esiti `valid`/`agent_failure`/`infra_error` con arresto su errore di infrastruttura, intervalli
di Wilson, verifica automatica del criterio, `run.json` (codice, input, spec, server, seed), un retry sull'output non
valido, `make check` e `make bench`. Benchmark con Gemma, 25 run, 30 minuti: `leak_numeric` 5/5, `duplicates` 5/5,
`leak_categorical` 5/5, falsi allarmi su `clean` 0/5, nessun errore di infrastruttura; `no_signal` 3 validi e 2 fallimenti
dell'agente (satura il contesto dopo tre script falliti: motivo del budget di contesto di M3). Criterio soddisfatto
sulle soglie. Limite del metodo: con temperatura 0 e seed fisso le 5 ripetizioni NON sono indipendenti (stessa
traiettoria in 1-4 varianti su 5), quindi gli intervalli sovrastimano l'informazione. Residuo: secondo modello.

M3 (238 test): orchestratore con `state.json` (nella radice del run, non scrivibile dagli agenti) e ripresa; Planner,
Data Engineer (anche `clean.parquet` e split), Modeler, Reporter, ciascuno con uno script di riferimento nel prompt che un
test esegue a catena nella sandbox; verifiche deterministiche in `checks.py` (schema, split, righe in comune tra train e
test, baseline, seed, test usato una volta, script citati davvero eseguiti, numeri del report coerenti con `metrics.json`);
`metrics.json` e `clean.parquet` scrivibili solo da script; budget di contesto (oltre il 60% della finestra i risultati
vecchi si abbreviano). Run reale con Gemma su `credit-g`: 4 fasi in ~2,5 min, AUC test 0.790 dentro l'intervallo di M0
[0.753, 0.862], CV 0.782 ± 0.032 (M0: 0.773 ± 0.029), baseline 0.50, 18 verifiche superate, report onesto sull'incertezza.
Ripresa verificata con `kill -9` a metà della fase MODEL: `resume` ha saltato PLAN e PREPARE e ha completato.
Limiti: un solo run riuscito (Gemma è quasi deterministico a temperatura 0, quindi ripeterlo dice poco: servono dataset
diversi); `quality_report.json` è ancora scritto dal modello con `write_file` (da portare a script dopo aver rimisurato il
benchmark); il benchmark di M2.2 non è stato rieseguito con il nuovo prompt del Data Engineer.

Limiti permanenti: contesto massimo 8192 token (con 32768 il modello non entra in RAM). Sandbox: non è un container,
memoria non limitata, `sandbox-exec` deprecato e solo macOS, letture fuori dalla home permesse, metadati dei file
visibili ovunque, niente multiprocessing (`n_jobs > 1` con processi fallisce; i thread funzionano), il tetto di spazio
è verificato dopo lo script e non durante.

M4 (286 test): Evaluator con contesto pulito (rifà un modello di riferimento e confronta il test dichiarato), `Verdict`,
ciclo di ritorno (max 3 iterazioni, esiti `approved`/`not_converged`/`failed`), screening di leakage e controllo di utilità nel
codice, report HTML reso dal codice con il Reporter che scrive solo la narrativa. Benchmark della pipeline con Gemma (20 run,
64 min): leakage trovato 4/5 (`leak_numeric`) e 5/5 (`leak_categorical`), `no_signal` mai approvato (5/5 `not_converged`),
falsi allarmi su `clean` 0/5, 0 errori di infrastruttura: criterio soddisfatto. Riserve: (1) ogni blocker del benchmark viene dai
controlli deterministici, nessuno dall'Evaluator, quindi il suo contributo non è misurato (lo misura M6 con e senza Evaluator);
(2) `clean` 1 run su 5 fallito perché l'Evaluator ha esaurito `max_steps`; (3) su `no_signal` il ciclo ripete 3 volte lo stesso
blocker, che il Modeler non può correggere: iterazioni sprecate, non errore; (4) temperatura 0 e seed fisso, ripetizioni non
indipendenti; un solo modello.

M5 (330 test): lezioni apprese (`harness/memory.py`, scritte dal codice solo da run approvati dopo un rimando, mai
all'Evaluator), `--no-lessons` e `--lessons`, `benchmarks/compare_batches.py`; durata, step e token di una fase sono ora totali
su tutti i tentativi (prima i rimandi non venivano contati); il benchmark conta le colonne tolte a torto. Misure con Gemma
(6 run per batch, `leak_categorical`, `leak_numeric`, `clean`): token medi per run 152,7k -> 135,8k (-11%), iterazioni
0,7 -> 0,2, tempo 243 -> 203 s (indicativo); leakage tolto 2/2 ovunque, nessuna colonna tolta a torto; su `clean` la lezione
costa +6% di token. Riserva: su `clean` un run su 2 fallito per `max_steps` dell'Evaluator (lo stesso difetto di M4, che
non riceve lezioni). Cache dei prefissi già usata dal server; tool in parallelo e modello per agente senza guadagno oggi.
Errore trovato dal benchmark: un paragrafo aggiunto al prompt del Data Engineer faceva fallire `leak_numeric` 2 su 2;
ritirato. Ogni modifica a un prompt va seguita da un benchmark.

M6 (369 test): `quality_report.json` scritto solo da script (`profilo.py` lo crea, `prepara.py` lo completa, colonne da
togliere nella lista `drop`); `check_report_columns` (colonne citate esistenti, colonne tolte dichiarate); soglie del
leakage nel contratto (`SUSPECT_AT`); arresto anticipato quando la stessa verifica fallisce di nuovo dopo un rimando
(`stop_reason`); `max_seconds` per agente; `write_file` segnala un contenuto identico (freno ai cicli); due verifiche in
`check_metrics` (modello scelto in CV, test coerente con la CV). Benchmark con Gemma: pipeline 20/20 validi, leakage tolto
10/10, ~110 s per run (M5: 165-245), `no_signal` 2 iterazioni; Data Engineer 25/25, 0 falsi allarmi. Esperimento
sull'Evaluator (25 run, Modeler a script fisso con difetti): coglie `train_on_test` 4/5 e `select_on_test` 1/5, 0 falsi
allarmi; le due verifiche nel codice coprono gli stessi casi. Decisione (utente, 2026-11-15): **Evaluator spento di
default**, attivabile con `--with-evaluator`; la ripresa usa le fasi scelte alla partenza (`stage_names` in `state.json`).
Limite: un addestramento sul test che gonfia poco (+0.04) non lo vede né il codice né l'Evaluator. Errori trovati e
corretti strada facendo: soglia 0.6 usata da Gemma anche per l'AUC; `bool()` tolto dallo script di profilo; link
simbolico `data` rotto in git (dati ripristinati).

M7 (391 test): tre tipi di problema dal brief (`problem_kind`): binario (`roc_auc`), più classi (`f1_macro`), regressione
(`r2`), metrica sempre "più alto è meglio" (`METRIC_FOR`) e verificata in `check_brief`. Leakage per tipo (AUC uno contro
gli altri, Cramér's V, |Spearman|, rapporto di correlazione) con una regola relativa nel contratto (`expected_suspects`):
oltre la soglia del metodo e fuori scala sulle altre colonne (+0.25 sulla mediana della forza), o quasi deterministica;
motivo: su wine 6 colonne legittime superavano 0.9. Split stratificato solo per la classificazione. Script del Modeler in
`agents/reference/modello_{binary,multiclass,regression}.py`, messo nel task dall'orchestratore; Evaluator saltato fuori
dal binario. Dataset reali `diabetes` e `wine` (inclusi in scikit-learn) con riferimenti a mano in
`benchmarks/expected_general/`. Misure con Gemma: diabetes R² 0.478 e wine F1 1.000, 4/4 approvati e dentro l'intervallo
del riferimento; credit-g senza regressioni (pulito 5/5, leakage 10/10, `no_signal` 5/5 non convergente dopo la correzione
della regola del Modeler, 66-93 s per run). Limiti: un leakage debole su un problema facile non si distingue dalle colonne
vere; una colonna legittima che da sola spiega quasi tutto il target viene segnalata; su wine l'IC bootstrap di un test
perfetto si riduce a [1, 1]. Incidente: `data/credit_g.csv` di nuovo perso (il vecchio link `data` ricreato da un checkout
di `main`), ripristinato: non può ripetersi.

M8 (400 test): README da utente, riassunto finale della CLI (esito, metrica con IC, baseline, soglia, modello, percorsi),
controllo del CSV prima di partire (`check_csv`: estensione, separatore, almeno 2 colonne e 30 righe), suggerimenti "come
risolvere" in `make doctor`, `.env` letto da `cli.py` senza sovrascrivere l'ambiente. Prova da utente nuovo da un clone pulito
su un CSV mai visto (tumori al seno): la regola relativa segnalava 5 misure legittime a cascata; ora il leakage segnalato è al
massimo di due colonne (`MAX_LEAKED_COLUMNS`), le quasi deterministiche restano sempre sospette; poi approvato, AUC 0.999.
Regressioni con Gemma: Data Engineer 25/25 (0 falsi allarmi), pipeline 20/20 (leakage tolto 10/10, `no_signal` mai approvato,
70-105 s per run), diabetes e wine 4/4. Riserve: prova da utente nuovo simulata; secondo modello rinviato.

Prossimi passi (proposti, da approvare): revisione su sicurezza, ottimizzazioni e semplicità con un modello più forte, poi
benchmark di regressione; secondo modello ed Evaluator con un modello NVIDIA (chiave in `.env` come `NVIDIA_API_KEY`, solo dati
pubblici); mascheramento dei dati personali (es. Rizzo PII) prima di dati reali. Il progetto è uno strumento, non una tesi.
