# kdd-agents

Fonte di verità: [docs/PLAN.md](docs/PLAN.md), unico piano (architettura, contratti, sicurezza, valutazione,
roadmap e prossimi passi), aggiornato il 2026-11-25. Per chi usa lo strumento: [README](README.md) e
[docs/GUIDA.md](docs/GUIDA.md). Il piano originale è nella storia git; cosa è cambiato è nel
[report](docs/REPORT.md). Le decisioni stanno in [docs/decisions.md](docs/decisions.md). Se il piano sembra sbagliato
o ambiguo, segnalarlo e chiedere: non correggerlo in silenzio.

## Obiettivo

Harness Python snello ma completo che esegue agenti LLM (Planner, Data Engineer, Modeler, Reporter, più un
Evaluator facoltativo) lungo il ciclo CRISP-DM, coordinati da una macchina a stati deterministica.
Dato un dataset tabellare e una domanda produce un'analisi riproducibile (script, modelli, metriche, report)
e una revisione critica indipendente che dice se il risultato è affidabile.
Vincoli: model agnostic, esecuzione locale, dati di input in sola lettura, codice generato eseguito in sandbox.
Uso: strumento riutilizzabile per analisi tabellari, costruito capendo ogni parte del loop. Non è una tesi
(decisione del 2026-11-13): le misure servono a decidere sullo strumento, non a pubblicare.

## Principi di design (dal piano, sezione Architettura)

1. Un agente è configurazione, non una classe: un solo loop, ogni agente è un file (`agents/*.md`).
2. L'orchestratore è codice deterministico, non un LLM. Le transizioni dipendono da `review.json`.
3. Gli agenti comunicano solo tramite artefatti su disco validati con pydantic. Output non conforme ferma il passo.
4. Memoria su due livelli: stato del run (artefatti + log), contesto di lavoro (pulito per ogni agente).
   Le lezioni apprese tra un run e l'altro sono state tolte il 2026-11-16 (misurate senza guadagno, R1).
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
- Dipendenze extra rispetto al piano: `anthropic` (SDK ufficiale, solo per `KDD_PROVIDER=anthropic`), `python-stdnum` (checksum dei dati personali, R4), `pyyaml` (frontmatter delle spec, richiesto dal piano ma non elencato), `rich` (testo a colori; la usa Textual, con markdown-it-py e mdurl), `textual` (l'app a schermo intero, A.1, con mdit-py-plugins e linkify-it-py) e,
  solo dev, `ipykernel`, `nbformat`, `nbconvert` per eseguire il notebook M0 da riga di comando.
- **Model agnostic:** il loop dipende solo dal Protocol `ModelClient` (`harness/models.py`, tipi neutri). Due client:
  `OpenAICompatClient` per qualunque server `/v1/chat/completions` (Unsloth Studio, Ollama, LM Studio, vLLM, e OpenAI,
  Google, DeepSeek, Qwen, Kimi, GLM, NVIDIA) e `AnthropicClient` (`harness/anthropic_client.py`, SDK ufficiale) con
  `KDD_PROVIDER=anthropic`. Si cambia con le righe `KDD_*` di `.env`, o dalla pagina del modello di `make ui`. Un
  provider con API diversa = una nuova classe con `complete(...)` e il suo uso in `cli.py`; loop, tool e test invariati.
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
# benchmark con difetti piantati (genera i dataset, poi ~3 min in locale con 2 ripetizioni; --repeats 5 a richiesta):
uv run python -m benchmarks.make_benchmarks && uv run python -m benchmarks.run_benchmark
# Gemma locale (Unsloth Studio aperto, modello caricato con contesto 8192, API su :8888):
make pipeline                             # pipeline completa su credit-g (~3 min): PLAN, PREPARE, MODEL, EVALUATE, REPORT
uv run python cli.py run --data X.csv --goal "Prevedi ... Metrica ROC-AUC, soglia 0.75."
uv run python cli.py                      # l'app nel terminale: menu, modello, analisi passate (docs/PIANO_APP.md)
uv run python cli.py run                  # senza argomenti, in un terminale: l'app su Nuova analisi
uv run python cli.py resume --run runs/<id>   # riprende dall'ultima fase valida
uv run python cli.py watch runs/<id>    # l'app su un run in corso o finito (run e resume la aprono da soli in un terminale; --no-live per il solo riepilogo)
uv run python -m benchmarks.compare_m0 runs/<id>   # confronto con la pipeline manuale di M0
make bench-pipeline                       # criterio di M4 sui dataset con difetti piantati (~11 min, 8 run)
uv run python -m benchmarks.compare_batches prima.json dopo.json   # criterio di M5: token e iterazioni giù, tassi non peggiori
uv run python cli.py run --data X.csv --goal "..." --with-evaluator   # aggiunge l'Evaluator (spento di default)
make bench-evaluator                      # esperimento con difetti nel Modeler, con e senza Evaluator (~45 min)
make bench-general                        # criterio di M7: diabetes (regressione) e wine (3 classi) contro riferimenti a mano (~6 min)
make bench-real                           # R5: CSV sporchi e ambigui (gestiti, rifiutati, poi dichiarati con --spec)
make bench-public                         # R5: Adult e Bank Marketing di UCI dal file originale (scaricati una volta, sha256 verificato)
uv run python cli.py join clienti.csv ordini.csv   # propone unione.yaml (chiavi e date, con i motivi)
uv run python cli.py join --spec unione.yaml --out tabella.csv   # più CSV: chiavi dichiarate, una riga per entità (docs/GUIDA.md, "Più tabelle")
make bench-relational                     # R5.5: clienti e ordini uniti con join, e la stessa tabella unita a mano
make bench-pii                            # R4: dati personali finti, mascherati e mai nei file del run
make bench-large                          # R5.6: 150.000 righe, 1 milione (campione), 500 e 2.001 colonne (~15 min)
make bench-hidden                         # Affidabilità: leakage nascosto (coppia di colonne, colonna aggiornata dopo l'esito), ~5 min
make bench-toolbox                        # Prodotto P.1: le scelte di metodo scattano dove devono (valori lontanissimi, frodi rare, controllo)
uv run python cli.py resume --run runs/<id> --confirm-pii   # con un modello remoto: prosegue dopo aver visto il mascheramento
make ui                                   # pagina locale (127.0.0.1, token): CSV, modello, avanzamento, report; o doppio clic su "Avvia kdd-agents.command"
uv run python cli.py run-agent --data X.csv --task "..."   # un solo agente
```

## Struttura

`harness/` (`models`, `schemas`, `events`, `run`, `tools`, `loop`, `sandbox`, `preflight`, `checks`, `decision` (punto di decisione), `importance` (leakage combinato, AF.3), `toolbox` (scelte di metodo del codice, P.1), `run_state` (stato del run da `events.jsonl`), `text` (testo per lo schermo: ripulito, anteprime con un tetto), `office` (la scena dell'ufficio, C.4; la anima `static/office.js`), `app/` (l'app nel terminale con Textual: `app`, `banner`, `commands`, `runs`, `wizard` = la procedura di Nuova analisi, `transcript` = il run nello storico), `ingest`, `pii` (+ `pii_names`), `profile`, `join`, `orchestrator`,
`report`, `ui` = server della pagina locale, `ui_pages` = il suo HTML) · `agents/` (`planner`, `data_engineer`, `modeler`, `evaluator`, `reporter`; `reference/` = script del Modeler per tipo di problema, messi nel task, e `importanza.py`, script fisso dell'harness (AF.3); esclusi da ruff) · `cli.py` (`run`, `resume`, `watch`, `join`, `run-agent`, `ui`, `doctor`) · `Avvia kdd-agents.command` (doppio clic: `cli.py ui`) · `Makefile` ·
`prices.toml` (prezzi USD/Mtok, da compilare) · `data/` (CSV di prova, ignorato da git) ·
`benchmarks/` (`make_benchmarks`, `make_general`, `make_real`, `make_public`, `make_relational`, `make_pii`, `make_large`, `make_hidden`, `make_toolbox`, `run_real`, `scoring`, `run_benchmark`, `run_pipeline_benchmark`, `run_evaluator_benchmark`, `run_general`, `compare_m0`, `compare_batches`; `expected_general/`, `expected_real/`, `expected_public/`, `expected_relational/`, `expected_pii/`, `expected_large/`, `expected_hidden/` ed `expected_toolbox/` versionati; `expected/` versionato, `data/` e `results/`
ignorati) ·
`notebooks/` · `tests/` (`replay.py` = modello finto, `fixtures/` = risposte registrate) ·
`docs/PLAN.md` · `docs/GUIDA.md` (la guida per chi usa lo strumento) · `runs/<run_id>/` (ignorato da git, creato dai run).
La cartella radice del progetto è questa; il piano la chiama `kdd-agents/`.

## Stato

**Roadmap completa (M0-M8, tag `m2.1`-`m8`).** R1 e R2 fatti (revisione su sicurezza, ottimizzazioni e semplicità:
[docs/REVISIONE_R1.md](docs/REVISIONE_R1.md)); R3 fatto. R5 (dati reali difficili) in corso secondo
[docs/PIANO_R5.md](docs/PIANO_R5.md): R5 fatto il 2026-11-17 (tag `r5.1`-`r5.7`; esiti nella sezione 7; criterio 14 aperto); R5.6 (tabelle grandi) fatta il 2026-11-22 (tag `r5.6`). **R4 (dati personali) fatta il 2026-11-20 secondo [docs/PIANO_R4.md](docs/PIANO_R4.md) (tag `r4.1`-`r4.4`). Da qui il lavoro si traccia su Linear (workspace KDD-agents, team KDD): Unione semplice, CLI dal vivo, Affidabilità, poi la riscrittura della documentazione.** Unione semplice in [docs/PIANO_UNIONE.md](docs/PIANO_UNIONE.md) (U.1-U.2 fatte; U.3, la prova con una persona nuova, da fare); CLI dal vivo in [docs/PIANO_CLI.md](docs/PIANO_CLI.md) (C.1-C.3 fatte, tag `c.1`-`c.3`; C.4: la pagina si rifà come ufficio con gli omini secondo [docs/PIANO_UFFICIO.md](docs/PIANO_UFFICIO.md), O.1-O.2 fatte, tag `o.1`-`o.2`; O.3 = `/web` nell'app, fatta con A.3; O.4 dopo); app nel terminale in [docs/PIANO_APP.md](docs/PIANO_APP.md) (A.1-A.3 fatte, tag `a.1`-`a.3`: il run si segue nell'app, la vista Rich e l'avvio guidato di C.2-C.3 sono andati); Affidabilità in [docs/PIANO_AFFIDABILITA.md](docs/PIANO_AFFIDABILITA.md) (AF.0-AF.4 fatte, tag `af.0`-`af.4`: chiusa il 2026-11-25, 101 run con Gemma e 0 fallimenti). KDD-20 (colonne note prima o dopo l'esito, dichiarate in Nuova analisi) e KDD-38 (README corto, guida in `docs/GUIDA.md`, PLAN aggiornato) fatti il 2026-11-25; resta la prova con persone nuove (criterio 14 di R5, U.3, O.4). KDD-54 fatto il 2026-11-25 (tag `kdd.54`). **Prodotto** approvato il 2026-11-25 secondo [docs/PIANO_PRODOTTO.md](docs/PIANO_PRODOTTO.md) (cassetta degli attrezzi, esplorazione, risultato, interfaccia unica; P.0-P.7): P.1 fatta il 2026-11-25 (tag `p.1`, esiti nella sezione 10), poi P.2. Storia di M0-R3: [docs/REPORT.md](docs/REPORT.md), che non si aggiorna più.

Da ricordare: Gemma locale (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, contesto 8192, ragionamento spento); a temperatura 0
le ripetizioni non sono indipendenti; ogni modifica a un prompt va seguita da un benchmark; Evaluator spento di
default; la chiave NVIDIA è in `.env` come `NVIDIA_API_KEY` (non caricata: `cli.py` legge solo le righe `KDD_*`), solo
per dati pubblici. R3 fatto: Gemma, Nemotron Ultra e Nemotron Super danno gli stessi esiti su M2.2, M4 e M7;
l'Evaluator non aggiunge nulla alle verifiche del codice (sezioni 9-10 di `docs/REVISIONE_R1.md`). Il loop ferma
un agente appena le sue uscite sono riscritte e valide (R5.2).
