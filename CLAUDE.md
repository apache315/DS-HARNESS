# DS-HARNESS (già kdd-agents: il prefisso Linear resta KDD)

Fonte di verità: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (principi, componenti, macchina a stati, contratti,
sicurezza, processo). Misure: [docs/RESULTS.md](docs/RESULTS.md). Decisioni: [docs/decisions.md](docs/decisions.md).
Per chi usa lo strumento: [README](README.md) (italiano), [README.en.md](README.en.md) e [docs/GUIDE.md](docs/GUIDE.md).
La roadmap e il lavoro aperto stanno su Linear (workspace KDD-agents, team KDD), non in file di piano. I vecchi
piani (`PLAN.md`, `PIANO_*.md`, `REPORT.md`, `REVISIONE_R1.md`) sono nella storia git, tolti il 2026-12-04. Se
l'architettura o una decisione sembrano sbagliate o ambigue, segnalarlo e chiedere: non correggerle in silenzio.

## Obiettivo

Harness Python snello ma completo che esegue agenti LLM (Planner, Data Engineer, Modeler, Reporter, più un
Evaluator facoltativo) lungo il ciclo CRISP-DM, coordinati da una macchina a stati deterministica.
Dato un dataset tabellare e una domanda produce un'analisi riproducibile (script, modelli, metriche, report)
e verifiche nel codice che dicono se il risultato è affidabile.
Vincoli: model agnostic, esecuzione locale, dati di input in sola lettura, codice generato eseguito in sandbox.
Uso: strumento riutilizzabile per analisi tabellari, costruito capendo ogni parte del loop. Non è una tesi
(decisione del 2026-11-13): le misure servono a decidere sullo strumento.

## Principi di design (da docs/ARCHITECTURE.md)

1. Un agente è configurazione, non una classe: un solo loop, ogni agente è un file (`agents/*.md`).
2. L'orchestratore è codice deterministico, non un LLM. Le transizioni dipendono dalle verifiche di `checks.py`.
3. Gli agenti comunicano solo tramite artefatti su disco validati con pydantic. Output non conforme ferma il passo.
4. Memoria su due livelli: stato del run (artefatti + log), contesto di lavoro (pulito per ogni agente).
5. Gli agenti scrivono script, l'harness li esegue in sandbox. Dati di input in sola lettura.
6. Osservabilità dal primo giorno: ogni chiamata e ogni tool finisce in `events.jsonl`.
7. Guardrail su step, token, iterazioni e tempo per ogni agente.

Regole che ne derivano: nessuna funzione oltre il lavoro approvato; ogni ottimizzazione parte da un dato di
`events.jsonl`; un `blocker` impedisce l'approvazione per codice, non per prompt.

## Convenzioni di codice

- Python 3.12, gestito con uv (`.python-version`). Identificatori in inglese; docstring e commenti in italiano.
- **Documentazione in inglese** (`README.en.md` e `docs/`), tranne `README.md`, in italiano, per chi usa lo
  strumento in italiano. L'interfaccia (app, pagina, report) resta in italiano. Niente file di piano nel repository: i piani
  di lavoro vanno su Linear; un risultato che conta va in `docs/RESULTS.md`, una decisione in `docs/decisions.md`.
- Commenti: nessuno di default; una riga solo per le scelte non ovvie (il perché, non il cosa).
- `ruff` con line-length 100 (`E,F,I,B,UP`). Type hint sulle interfacce pubbliche; contratti degli artefatti
  con pydantic v2 in `harness/schemas.py`.
- Un solo seed per run, registrato in `metrics.json` e nel log. Versione del modello LLM fissata nella spec
  dell'agente e registrata nel log.
- Test con risposte registrate (replay): nessuna chiamata API reale nei test.
- Niente `[build-system]`: non è un pacchetto pubblicato; pytest importa dalla root (`pythonpath = ["."]`).
- Dipendenze oltre le base (pydantic, duckdb, pandas, pyarrow, scikit-learn): `anthropic` (SDK ufficiale, solo per
  `KDD_PROVIDER=anthropic`), `python-stdnum` (checksum dei dati personali), `pyyaml` (frontmatter delle spec),
  `rich` e `textual` (l'app nel terminale) e, solo dev, `ipykernel`, `nbformat`, `nbconvert` per il notebook M0.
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
make check                                # lint, formato, test
make doctor                               # sandbox, server, modello, contesto: tutto pronto?
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/m0_manual_pipeline.ipynb   # "Run All"
cp .env.example .env                      # facoltativo: cambia server/modello; cli.py legge solo le righe KDD_*
# Gemma locale (Unsloth Studio aperto, modello caricato con contesto 8192, API su :8888):
make pipeline                             # pipeline completa su credit-g (~3 min)
uv run python cli.py                      # l'app nel terminale: menu, modello, analisi passate
uv run python cli.py run --data X.csv --goal "Prevedi ... Metrica ROC-AUC, soglia 0.75."
uv run python cli.py resume --run runs/<id>   # riprende dall'ultima fase valida
uv run python cli.py watch runs/<id>      # l'app su un run in corso o finito (--no-live per il solo riepilogo)
uv run python cli.py resume --run runs/<id> --confirm-pii   # con un modello remoto, dopo aver visto il mascheramento
uv run python cli.py run --data X.csv --goal "..." --with-evaluator   # aggiunge l'Evaluator (spento di default)
uv run python cli.py join clienti.csv ordini.csv   # propone unione.yaml (chiavi e date, con i motivi)
uv run python cli.py join --spec unione.yaml --out tabella.csv   # più CSV: una riga per entità
uv run python cli.py run-agent --data X.csv --task "..."   # un solo agente
make ui                                   # pagina locale (127.0.0.1, token), o doppio clic su "Avvia DS-HARNESS.command"
uv run python -m benchmarks.compare_m0 runs/<id>   # confronto con la pipeline manuale di M0
uv run python -m benchmarks.compare_batches prima.json dopo.json   # token e iterazioni giù, tassi non peggiori
# benchmark con Gemma (elenco e tempi in docs/RESULTS.md):
make bench bench-pipeline bench-general bench-real bench-public bench-relational bench-pii bench-hidden \
  bench-toolbox bench-large bench-evaluator
```

## Struttura

`harness/` (`models`, `anthropic_client`, `schemas`, `events`, `run`, `tools`, `loop`, `sandbox`, `preflight`,
`checks`, `decision`, `importance`, `toolbox`, `run_state`, `text`, `office` + `static/office.js`, `app/`
(l'app con Textual: `app`, `banner`, `commands`, `runs`, `wizard`, `transcript`), `ingest`, `pii` (+ `pii_names`),
`profile`, `join`, `orchestrator`, `report`, `ui` = server della pagina locale, `ui_pages` = il suo HTML) ·
`agents/` (`planner`, `data_engineer`, `modeler`, `evaluator`, `reporter`; `reference/` = script compilati nei
task e `importanza.py`, script fisso dell'harness; esclusi da ruff) · `cli.py` · `Avvia DS-HARNESS.command` ·
`Makefile` · `prices.toml` (prezzi USD/Mtok, da compilare) · `data/` (CSV di prova, ignorato da git) ·
`benchmarks/` (generatori `make_*`, runner `run_*`, `scoring`, `compare_*`; `expected*/` versionati, `data/` e
`results/` ignorati) · `notebooks/` (pipeline manuale M0) · `tests/` (`replay.py` = modello finto, `fixtures/` =
risposte registrate) · `docs/` (`ARCHITECTURE`, `RESULTS`, `GUIDE`, `decisions`) · `runs/<run_id>/` (ignorato da
git, creato dai run).

## Stato

Roadmap M0-M8 fatta (tag `m2.1`-`m8`), poi R1-R5, R4, Unione semplice, CLI dal vivo, app nel terminale,
Affidabilità (tag fino a `af.4`, 101 run con Gemma e 0 fallimenti) e Prodotto P.1 (tag `p.1`). Il lavoro aperto
è su Linear: Prodotto P.2-P.7 (KDD-56 e seguenti), la prova con persone nuove (KDD-62), l'esperimento BaitBench
sul branch `exp/baitbench`.

Da ricordare: Gemma locale (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, contesto 8192, ragionamento spento); a
temperatura 0 le ripetizioni non sono indipendenti; ogni modifica a un prompt va seguita da un benchmark;
Evaluator spento di default; la chiave NVIDIA è in `.env` come `NVIDIA_API_KEY` (non caricata: `cli.py` legge
solo le righe `KDD_*`), solo per dati pubblici. Gemma, Nemotron Ultra e Nemotron Super danno gli stessi esiti
sui benchmark; l'Evaluator non aggiunge nulla alle verifiche del codice.
