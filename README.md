# DS-HARNESS

[![check](https://github.com/apache315/DS-HARNESS/actions/workflows/check.yml/badge.svg)](https://github.com/apache315/DS-HARNESS/actions/workflows/check.yml)

**Un harness di agenti per la data science su dati tabellari: gli LLM lavorano, il codice deterministico verifica.**

*[Read in English](README.en.md)*

Dai un file CSV e una domanda, per esempio "prevedi chi non ripagherà il prestito". Gli agenti, basati su un
modello linguistico, preparano i dati, addestrano e confrontano modelli e scrivono un report. Ogni numero
viene da codice eseguito, non dal modello; il codice scritto dagli agenti gira in una sandbox; il tuo file
non viene mai modificato. Con un modello locale tutto resta sul tuo computer.

```
✓ Approvato · 3:12 · 45.908 token
Prevedere se un richiedente sarà un cattivo pagatore
ROC-AUC sul test   0,790  [0,738 – 0,842]
baseline         0,500 · soglia 0.75: non conclusivo, l'intervallo la contiene
modello          random_forest
```

*La fine di un run su credit-g: ROC-AUC sul test con il suo intervallo al 95%, la baseline e un verdetto che
dice che la soglia 0.75 non è raggiunta con certezza.*

![La vista "ufficio" della pagina locale su un run concluso su credit-g: gli agenti alle scrivanie, le fasi con i tempi e l'esito](docs/img/office.png)

*La pagina locale mostra un run come un ufficio: una scrivania per agente (l'Evaluator è spento di default),
le fasi con i tempi sulla lavagna e l'esito alla fine.*

L'interfaccia e i report sono in italiano; la documentazione di dettaglio è in inglese:
[guida](docs/GUIDE.md), [architettura](docs/ARCHITECTURE.md), [risultati](docs/RESULTS.md),
[decisioni](docs/decisions.md).

## Perché è fatto così

Gli agenti LLM per la data science sbagliano in due modi: fanno errori, e riportano risultati che sembrano
migliori di quelli veri. Un modello locale piccolo rende più probabile il primo; un report sicuro di sé rende
pericoloso il secondo. Il progetto segue da qui.

- **L'orchestratore è codice deterministico, non un LLM.** Una macchina a stati esegue
  `PLAN → PREPARE → MODEL → REPORT` e decide cosa fare dopo dai risultati delle verifiche, non da ciò che
  dice un agente.
- **Le verifiche stanno nel codice, non nei prompt.** Dopo ogni fase `harness/checks.py` controlla gli
  artefatti: nessuna riga in comune tra train e test, ricerca del leakage, una baseline, un modello scelto con
  la cross-validation e non sul test, risultati sul test coerenti con la CV, numeri del report uguali a quelli
  calcolati. Un `blocker` fallito rimanda il lavoro all'agente responsabile (fino a 3 volte); nessun prompt lo
  può approvare.
- **Gli agenti scrivono script; l'harness li esegue.** Gli artefatti numerici (`metrics.json`,
  `clean.parquet`) si scrivono solo con script eseguiti nella sandbox: un modello non può scrivere a mano un
  numero in un risultato.
- **Gli agenti parlano solo tramite file validati con pydantic.** Ognuno parte con un contesto pulito.
- **Un agente è un file di configurazione**, non una classe: un solo ciclo, cinque file `agents/*.md`.
- **Tutto finisce nel registro** `events.jsonl` (token, tempi, ogni chiamata a un tool), e le ottimizzazioni
  partono da un numero di quei registri, non da un'ipotesi.

Il resto in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Su cosa è stato misurato

Benchmark con difetti piantati (leakage, duplicati, nessun segnale, prompt injection nei dati, CSV sporchi e
ambigui, dati personali, leakage combinato su due colonne), dataset pubblici (UCI Adult, Bank Marketing,
diabetes e wine di scikit-learn) contro riferimenti fatti a mano, e tabelle fino a 1 milione di righe e 500
colonne.

- L'ultima regressione completa con Gemma in locale: **101 run, 0 fallimenti degli agenti, 0 errori di
  infrastruttura.**
- Tre modelli di famiglie e dimensioni diverse (Gemma 4 26B in locale, Nemotron Ultra 550B e Nemotron Super
  120B via API) danno **gli stessi esiti** sugli stessi benchmark: il risultato dipende dalle verifiche nel
  codice, non dal modello.
- Un revisore LLM (l'agente Evaluator) ha trovato un modello scelto sul test in 1 run su 5 e un addestramento
  sul test in 4 su 5. Due verifiche deterministiche che lo hanno sostituito fermano 16 dei 18 run in cui il
  difetto cambiava i numeri, senza falsi allarmi su 50 run puliti. L'Evaluator è spento di default.
- Un esperimento esterno, BaitBench, ha trovato un buco vero nelle verifiche (righe della stessa entità senza
  una colonna che la dichiari). È documentato e corretto: si veda
  [docs/RESULTS.md](docs/RESULTS.md#baitbench-a-shortcut-the-checks-did-not-stop).

I numeri, il metodo e i limiti noti sono in [docs/RESULTS.md](docs/RESULTS.md); le decisioni che stanno
dietro, con le alternative scartate, in [docs/decisions.md](docs/decisions.md).

## Che problemi risolve

| Problema | Esempio | Metrica |
|---|---|---|
| Due classi | "Il cliente abbandona? (colonna churn = yes)" | ROC-AUC |
| Più classi | "Quale varietà di vino? (colonna cultivar)" | F1 macro |
| Un numero | "Quanto costerà la casa? (colonna price)" | R² |

Serve una tabella con una riga per ciò che vuoi prevedere. Non fa clustering, serie temporali, testo o
immagini. Più file (clienti e ordini) si uniscono prima con `cli.py join`.

## Cosa serve

- **Un Mac**: la sandbox usa `sandbox-exec`, che c'è solo su macOS.
- **[uv](https://docs.astral.sh/uv/)**: `brew install uv` (installa da sé Python 3.12).
- **Un modello.** Provato con [Unsloth Studio](https://unsloth.ai) e `unsloth/gemma-4-26B-A4B-it-qat-GGUF`,
  contesto 8192 token, circa 24 GB di RAM. Vanno bene anche Ollama, LM Studio, llama.cpp o vLLM, oppure un
  servizio in cloud (Anthropic, OpenAI, Google e altri), solo per dati pubblici.

## La prima analisi

```bash
git clone https://github.com/apache315/DS-HARNESS.git
cd DS-HARNESS
uv sync
make doctor          # devono risultare tutti [ok]; sotto un [KO] c'è scritto come risolvere
uv run python cli.py # l'app nel terminale: scegli Nuova analisi
```

L'app fa una domanda per volta: il file, la colonna da prevedere, il caso da trovare, le colonne che si
conoscono solo dopo l'esito, il risultato minimo. Alla fine mostra la scheda del risultato e apre il report.
Chi preferisce il browser fa doppio clic su `Avvia DS-HARNESS.command` (o `make ui`).

Lo stesso dalla riga di comando:

```bash
uv run python cli.py run --data percorso/del/tuo.csv \
  --goal "Prevedi se il cliente abbandona (colonna churn = yes). Soglia 0.75."
```

Per provarlo senza dati tuoi:

```bash
uv run python -m benchmarks.make_general   # scrive benchmarks/data/general/{diabetes,wine}.csv
uv run python cli.py run --data benchmarks/data/general/wine.csv \
  --goal "Prevedi la varietà del vino (colonna cultivar, tre classi)."
```

## Leggere il risultato

| Esito | Cosa vuol dire |
|---|---|
| **approvato** | il modello supera la baseline e tutte le verifiche automatiche |
| **non convergente** | non c'è un modello utile: spesso i dati non contengono segnale. È un risultato, non un errore |
| **dati non accettati** | il file ha un'ambiguità che il programma non vuole indovinare: ti dice cosa dichiarare |
| **interrotto** | un agente non è riuscito a finire: `uv run python cli.py resume --run runs/<id>` |

Il numero viene con un intervallo (IC95%): se contiene la soglia, il risultato non è conclusivo. Tutto il
lavoro è in `runs/<id>/`: gli script eseguiti, i dati preparati, le metriche, il report e il registro di ogni
passo; puoi rieseguire gli script per controllare i numeri.

**"Approvato" non vuol dire "adatto al tuo scopo"**: vuol dire corretto nei modi che il codice sa
controllare. Il leakage lo riconosci tu: il codice trova le colonne sospettamente forti, ma non sa se erano
note al momento della decisione, e per questo te lo chiede.

## Limiti

- **La ricerca del leakage è statistica.** Una colonna che da sola contiene quasi la risposta ferma la fase;
  una o due colonne che portano quasi tutto il risultato danno un'avvertenza. Solo chi conosce i dati può
  distinguere un leakage da un segnale forte e vero: per questo l'app chiede quali colonne si conoscono solo
  dopo l'esito.
- **"Approvato" vuol dire corretto nei modi che il codice può controllare**, non adatto al tuo scopo.
- **Righe della stessa entità** senza una colonna di gruppo dichiarata possono finire sia nel train sia nel
  test e gonfiare il risultato: dichiara `group_column`. Con una colonna che le identifica, in regressione il
  report ora avverte; senza, il caso resta aperto.
- **Solo macOS**, per via della sandbox; non è un container.

## Sviluppo

```bash
make check            # ruff, formato e 791 test; nessuna chiamata al modello (risposte registrate)
make bench-pipeline   # pipeline completa su difetti piantati (Gemma, ~11 min)
```

I benchmark e cosa misura ciascuno sono elencati in [docs/RESULTS.md](docs/RESULTS.md#benchmarks).
Le convenzioni per lavorare sul codice sono in [CLAUDE.md](CLAUDE.md).

```
cli.py          run, resume, watch, join, run-agent, ui, doctor
harness/        ciclo, orchestratore, verifiche, sandbox, ingest, pii, report, app nel terminale, pagina locale
agents/         planner, data_engineer, modeler, evaluator, reporter (+ script di riferimento)
benchmarks/     generatori di dati con difetti piantati, runner, esiti attesi
tests/          unitari, contratti, replay del ciclo, suite di sicurezza, app
```

## Come è stato costruito

DS-HARNESS è stato costruito tra il 12 novembre e il 7 dicembre 2026 (229 commit) da Dylan Toscano insieme a
Claude Code. La direzione, i vincoli e le decisioni sono dell'autore, e sono scritti:

- **Uno strumento, non una tesi.** Uno strumento riutilizzabile, capito parte per parte; le misure servono a
  decidere sullo strumento ([decisione del 2026-11-13](docs/decisions.md)).
- **Ogni scelta ha un motivo.** [`docs/decisions.md`](docs/decisions.md) ha 32 voci, ciascuna con
  l'alternativa scartata. Diverse sono rimozioni: funzioni costruite, misurate e tolte perché i numeri non le
  giustificavano ([RESULTS](docs/RESULTS.md#things-built-and-then-removed)).
- **Tutto è misurato, fallimenti inclusi.** Benchmark con difetti piantati, 101 run di pipeline con un modello
  locale e un esperimento che ha trovato un buco vero nelle verifiche
  ([BaitBench](docs/RESULTS.md#baitbench-a-shortcut-the-checks-did-not-stop)): il buco è documentato, poi
  corretto.
- **Il lavoro è tracciato.** I commenti come `KDD-20` rimandano a un workspace Linear privato.
- **L'assistente ha delle regole.** [CLAUDE.md](CLAUDE.md) contiene i principi di design, le convenzioni e
  l'istruzione di segnalare una decisione dubbia e chiedere, invece di correggerla in silenzio.

## Licenza

[MIT](LICENSE).
