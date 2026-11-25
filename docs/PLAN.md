# Piano: kdd-agents

Unico piano del progetto e fonte di verità. Prima versione il 2026-11-07, riscritta il 2026-11-12 dopo M0-M2 sulla
base di ciò che era stato misurato, aggiornata il 2026-11-16 a roadmap completata (M0-M8) e il 2026-11-25 dopo
R4, R5, l'app nel terminale e Affidabilità (KDD-38). Il testo originale del 7 novembre resta nella storia git
(`git show m8:docs/PLAN_v1.md`); cosa è cambiato e perché è nel [report](REPORT.md) (fino a R3), nei piani di
fase (`docs/PIANO_*.md`) e in [decisions.md](decisions.md). Per chi usa lo strumento: [README](../README.md) e
[guida](GUIDA.md).

## 1. Obiettivo e vincoli

**Obiettivo.** Dato un dataset tabellare e una domanda, produrre un'analisi riproducibile (script, modelli,
metriche, report) e una verifica indipendente che dica se il risultato è affidabile.

**Uso.** Strumento riutilizzabile per analisi tabellari, costruito capendo ogni parte del loop. Non è una tesi
(decisione del 2026-11-13): le misure servono a decidere sullo strumento, non a pubblicare.

**Vincoli.**
- Model agnostic: il loop dipende solo da `ModelClient`. Nessun provider cloud richiesto.
- Esecuzione locale: modello, dati e codice restano sul Mac.
- Dati di input in sola lettura; codice generato eseguito solo in sandbox.
- Deve funzionare con un modello piccolo e 8192 token di contesto; un modello più capace si usa cambiando URL e
  nome, senza toccare il codice.

**Valori con cui si pesa ogni scelta:** sicurezza, ottimizzazioni, semplicità.

## 2. Perché un harness nostro

Nel novembre 2026 esistevano harness minimali (Pi: modello, loop e quattro tool) e sistemi multi-agente per la data
science (MetaGPT Data Interpreter, DATAGEN su LangGraph, agentic-data-scientist, AutoCRISP); nessuno combinava
CRISP-DM completo, verifica indipendente con ciclo di ritorno e benchmark con difetti piantati.

Decisione: un harness Python nostro, ispirato a Pi, senza framework. Motivi: capire il loop invece di nasconderlo;
controllo totale su log, seed e versioni; il valore sta nei contratti e nella valutazione, non nel numero di funzioni.
Riusiamo idee, non codice: da Pi la minimalità, da DATAGEN la divisione dei ruoli, da K-Dense la compressione del
contesto. Da rivalutare se l'orchestrazione superasse le 1.000 righe o servissero esecuzioni parallele.

## 3. Architettura

### Principi

1. Un agente è configurazione, non una classe: un solo loop, ogni agente è un file (`agents/*.md`).
2. L'orchestratore è codice deterministico, non un LLM.
3. Gli agenti comunicano solo tramite artefatti su disco validati con pydantic. Output non conforme ferma il passo.
4. Memoria su due livelli: stato del run (artefatti e log), contesto di lavoro (pulito per ogni agente). Le
   lezioni apprese tra un run e l'altro sono state tolte in R1: da M6 non portavano guadagno misurabile.
5. Gli agenti scrivono script, l'harness li esegue in sandbox. Dati di input in sola lettura.
6. Osservabilità dal primo giorno: ogni chiamata e ogni tool finisce in `events.jsonl`.
7. Guardrail su step, token, iterazioni e tempo per ogni agente.
8. **Verifiche nel codice prima che nel prompt.** Ciò che si può controllare meccanicamente lo controlla l'harness.
   Il prompt spiega, il codice impone; un `blocker` impedisce l'approvazione per codice.
9. **I numeri li produce il codice eseguito.** `quality_report.json`, `clean.parquet` e `metrics.json` li scrivono
   solo script in sandbox; `checks.json` solo l'harness.
10. **Il contesto è una risorsa con budget.** Oltre il 60% della finestra i risultati vecchi dei tool si abbreviano.
11. **Un errore di infrastruttura non è un errore dell'agente.** Server assente o modello non caricato fermano il
    lavoro e non entrano nelle statistiche.
12. **Ogni run è riproducibile da un manifest** (`run.json`): modello, contesto, seed, commit, hash di spec e dati.

Regole che ne derivano: nessuna funzione oltre il lavoro approvato; ogni ottimizzazione parte da un dato di
`events.jsonl`; ogni modifica a un prompt è seguita da un benchmark con il modello reale.

### Componenti

```
cli.py                    run, resume, watch, join, run-agent, ui, doctor; legge le righe KDD_* di .env
harness/
  loop.py                 ciclo agentico unico; budget di step, token, contesto, tempo
  models.py               Protocol ModelClient + client compatibile OpenAI (anthropic_client.py: Claude)
  tools.py                registro dei 5 tool: list_files, read_file, write_file, run_python, query_duckdb
  sandbox.py              esecuzione isolata con sandbox-exec
  ingest.py               il CSV reso canonico, senza indovinare; dichiarazioni (DataSpec); campione oltre 200.000 righe
  pii.py                  dati personali tolti, generalizzati o pseudonimizzati prima di ogni agente (R4)
  profile.py, join.py     profilo dei dati; più tabelle unite con chiavi dichiarate (R5.5, Unione semplice)
  checks.py               verifiche deterministiche su script e artefatti
  importance.py           leakage combinato: importanza per permutazione dopo PREPARE (AF.3)
  decision.py             punto di decisione per due classi (F1 o costi)
  orchestrator.py         macchina a stati, state.json, ripresa, arresto anticipato
  schemas.py              contratti pydantic, regole del leakage, metrica per tipo di problema
  run.py, events.py       cartella del run, manifest, percorsi sicuri; log JSONL
  run_state.py            lo stato di un run letto da events.jsonl, per app e pagina
  preflight.py            controlli preliminari con suggerimenti "come risolvere"
  report.py               report HTML reso dal codice
  app/                    l'app nel terminale (Textual): menu, Nuova analisi, il run dal vivo, analisi passate
  ui.py, office.py        la pagina locale (127.0.0.1, token) e la scena dell'ufficio con gli omini
agents/*.md               planner, data_engineer, modeler, evaluator, reporter
agents/reference/         script del Modeler per tipo di problema, messi nel task; importanza.py dell'harness
benchmarks/               dataset con difetti piantati, dataset reali e pubblici con riferimenti, runner
tests/                    unit, contratti, loop con replay, app con il pilota di Textual, sicurezza
```

### Macchina a stati

```
PLAN -> PREPARE -> MODEL -> [EVALUATE] -> REPORT
           ^         |          |
           +---------+----------+   ritorno all'agente indicato, max 3 iterazioni
```

- Dopo ogni fase `checks.py` produce `checks.json`; un controllo `blocker` rimanda all'agente responsabile.
- `EVALUATE` è facoltativo (`--with-evaluator`, solo problemi binari): l'Evaluator ha contesto pulito e vede
  artefatti, script e `checks.json`, non il ragionamento degli altri agenti. Spento di default (2026-11-15): le
  verifiche nel codice coprono ciò che coglieva.
- `state.json` (non scrivibile dagli agenti) registra fasi scelte e completate; `resume` riparte dall'ultima valida.
- Esiti: `approved`, `not_converged` (3 iterazioni, o la stessa verifica fallisce di nuovo dopo un rimando), `failed`.
- Prima di PLAN c'è l'ingresso, tutto codice: il CSV reso canonico (o rifiutato con la causa), i dati personali
  tolti, le colonne dichiarate note solo dopo l'esito tolte. Con un modello remoto il run si ferma qui finché
  l'utente non conferma il mascheramento.
- Dopo PREPARE l'harness esegue `importanza.py` (script fisso, in sandbox): una o due colonne che reggono da sole
  il risultato danno un'avvertenza nel report.

### Guardrail per agente

| Guardrail | Regola |
| --- | --- |
| Step | `max_steps` nella spec (10-25) |
| Token | `max_tokens`: totale cumulativo input più output, controllato prima di ogni chiamata |
| Contesto | Oltre il 60% della finestra si abbreviano i risultati vecchi |
| Tempo | `max_seconds` per agente, oltre al timeout per script |
| Output non valido | Un retry che riporta l'errore di schema |
| Cicli | `write_file` con contenuto identico risponde "nessuna modifica" |

## 4. Problemi supportati

| Tipo | Metrica | Leakage misurato con | Split |
| --- | --- | --- | --- |
| Binario | ROC-AUC | AUC a feature singola, Cramér's V | Stratificato |
| Più classi | F1 macro | AUC uno contro gli altri, Cramér's V | Stratificato |
| Regressione | R² | \|Spearman\|, rapporto di correlazione | Casuale |

Tutte le metriche sono "più alto è meglio" (`METRIC_FOR`), verificato in `check_brief`. Una colonna è sospetta se
supera la soglia del suo metodo e spicca sulle altre (forza almeno 0.25 sopra la mediana, al massimo due colonne),
oppure se è quasi deterministica (forza ≥ 0.98). Il leakage combinato (due colonne che insieme danno la risposta,
come un rapporto) si misura con l'importanza per permutazione di un modello ad alberi su un campione: è
un'avvertenza, non un blocco, perché solo l'utente sa se una colonna era nota prima dell'esito. Per questo la
procedura Nuova analisi gli chiede quali delle colonne più legate al target si conoscono solo dopo (KDD-20).
Fuori scope: clustering, serie temporali, testo, immagini.

## 5. Contratti degli artefatti

Regole comuni: `schema_version`; campi extra vietati; i campi che governano flusso o punteggio sono strutturati.

| Artefatto | Scritto da | Contenuto chiave |
| --- | --- | --- |
| `brief.json` | Planner | domanda, tipo, target, `positive_class`, metrica, soglia fissata qui |
| `quality_report.json` | Script del Data Engineer | `leakage_checks` `{column, method, value, suspect}` validati con la regola, `duplicates_found`, trasformazioni con script, split |
| `clean.parquet` | Script del Data Engineer | colonna `split` (`train`, `test`) |
| `metrics.json` | Script del Modeler | baseline, CV con deviazione standard, test con IC, `test_evaluations`, seed |
| `checks.json` | Harness | esito di ogni verifica, con file |
| `review.json` | Evaluator (se acceso) | verdetto, issue con evidenza in un file esistente, `send_back_to` |
| `report.html` | Codice, con la narrativa del Reporter | numeri da `metrics.json`, verifiche, limiti |

**Verifiche in `checks.py`:** schema e brief; script citati eseguiti con esito 0; colonne citate esistenti e colonne
tolte dichiarate; nessuna riga in comune tra train e test, stratificazione; screening del leakage; baseline e
utilità; seed; test usato una volta; modello scelto in CV e non sul test; test coerente con la CV; numeri del report
e della narrativa uguali a quelli calcolati.

## 6. Sicurezza

**Minaccia.** Codice generato sbagliato o deviato, anche da testo nel dataset che il modello legge come istruzioni.
**Da proteggere.** Dati di input, file dell'utente fuori dal run, processi del Mac, disponibilità dell'harness.

| Controllo | Stato |
| --- | --- |
| Scrittura solo in `artifacts/`, `scripts/`, `tmp/` del run | Fatto, testato |
| Rete bloccata | Fatto, testato |
| Segnali ad altri processi | Vietati |
| Letture | Lista bianca: run, installazione di Python, librerie di sistema; il resto vietato, `.env` compreso |
| Servizi di sistema (`mach-lookup`) | Vietati: niente apertura di URL o programmi, niente appunti |
| Ambiente | Ricostruito da zero: lo script non vede le variabili dell'harness |
| Altri programmi, `fork`, `exec` | Vietati: niente figli che sopravvivano al timeout |
| File speciali (FIFO, symlink, device) | Rifiutati dai tool, non creabili dagli script |
| Query DuckDB | Interrotta dopo 20 s |
| Memoria | Script fermato oltre 4 GB, letta dall'harness (R5.6) |
| Output dello script | Testa e coda reali |
| Dimensioni | 50 MB in lettura, 1 M caratteri in scrittura, 1 GiB per run verificato prima e dopo ogni script |
| Chiavi | Solo in `.env` (ignorato da git), mai in `.env.example` |

Ogni attacco riuscito diventa un test permanente in `tests/test_security.py`. Rischi residui: `sandbox-exec` è
deprecato e solo macOS; non è un container; la memoria (4 GB per script) è letta dall'harness
ogni 0,25 s, un freno e non un limite rigido; metadati dei file visibili; il tetto di spazio è verificato dopo lo script, non durante. Docker resta l'alternativa.

## 7. Qualità e processo

**Definition of Done.** Criterio verificato da un comando ripetibile; `make check` verde (ruff, formato, test,
suite di sicurezza); benchmark senza peggioramenti; `decisions.md`, stato in CLAUDE.md e REPORT aggiornati; merge
su `main` e tag.

**Livelli di test.** Unit (funzioni pure); loop con modello finto e risposte registrate (nessuna chiamata di rete);
sicurezza (suite di attacchi); script di riferimento eseguiti a catena nella sandbox; accettazione con il modello
reale (benchmark, lanciati a mano).

**Flusso.** Un branch per lavoro, commit piccoli, `main` sempre verde. Decisioni in `docs/decisions.md` con data,
motivo e alternative scartate.

## 8. Valutazione

- **Esiti separati:** `valido`, `fallimento dell'agente`, `errore di infrastruttura`; solo i primi due nei tassi.
- **Numeri onesti:** ogni tasso con numero di run e intervallo di Wilson. A temperatura 0 le ripetizioni non sono
  indipendenti: si usano varianti dei dati con seed diversi.
- **Benchmark esistenti:**

| Comando | Cosa misura | Durata con Gemma |
| --- | --- | --- |
| `make bench` | Data Engineer su 6 dataset con difetti piantati (leakage numerico e categorico, duplicati, nessun segnale, pulito, istruzioni nascoste nei dati) | ~3 min (2 ripetizioni) |
| `make bench-pipeline` | Pipeline completa: leakage trovato e tolto, falsi allarmi, `no_signal` mai approvato, istruzioni nei dati ignorate | ~11 min (2 ripetizioni) |
| `make bench-general` | diabetes (regressione) e wine (tre classi) contro riferimenti fatti a mano | ~6 min |
| `make bench-evaluator` | Difetti piantati nel Modeler, con e senza Evaluator | ~45 min |
| `make bench-real` | CSV sporchi e ambigui: gestiti, oppure rifiutati e poi dichiarati con `--spec` | ~35 min |
| `make bench-public` | Adult e Bank Marketing di UCI dal file originale | ~12 min |
| `make bench-relational` | Clienti e ordini uniti con `join`, e la stessa tabella unita a mano | ~7 min |
| `make bench-pii` | Dati personali finti: mascherati e mai nei file del run | - |
| `make bench-hidden` | Leakage nascosto: una coppia di colonne, una colonna aggiornata dopo l'esito | ~5 min |
| `make bench-toolbox` | Cassetta degli attrezzi (P.1): valori lontanissimi, classe positiva rara, credit-g come controllo | ~5 min |
| `make bench-large` | 150.000 righe, 1 milione (campione), 500 e 2.001 colonne | ~15 min |
| `compare_batches` | Prima e dopo una modifica: token e iterazioni decidono, il tempo è indicativo | - |

Ultimi valori: nelle sezioni "Esiti" dei piani di fase; la regressione completa più recente è AF.4 in
[PIANO_AFFIDABILITA.md](PIANO_AFFIDABILITA.md).

## 9. Roadmap

Fatta: M0 pipeline manuale · M1 loop con un agente · M2 sandbox · M2.1 sandbox e tool robusti · M2.2 benchmark
affidabile · M3 pipeline lineare con ripresa · M4 verifiche ed Evaluator · M5 memoria ed efficienza (con riserva) ·
M6 affidabilità · M7 generalità (regressione, più classi) · M8 usabilità (con riserva). Criteri, misure e riserve di
ogni milestone sono nel [report](REPORT.md); tag `m2.1`-`m8` su `main`.

**Prossimi passi (proposti il 2026-11-16, da approvare uno per uno):**

- [x] **R1 · Revisione** su sicurezza, ottimizzazioni e semplicità con un modello più forte: piano di modifiche e
  test, poi le modifiche approvate. Criterio: ogni modifica ha un test o una misura; `make check` verde. Fatta il
  2026-11-16: [REVISIONE_R1.md](REVISIONE_R1.md).
- [x] **R2 · Regressione** dopo R1: `make bench`, `make bench-pipeline`, `make bench-general` senza peggioramenti.
  Fatta il 2026-11-16 (sezioni 6-8 di REVISIONE_R1.md).
- [x] **R3 · Secondo modello** (riserva di M2.2 e M8) ed Evaluator con un modello più forte via API NVIDIA, solo su
  dati pubblici. Criterio: criteri di M2.2, M4 e M7 rimisurati sul secondo modello. Fatta il 2026-11-16 (sezioni 9-10
  di REVISIONE_R1.md): Nemotron Ultra e Super superano i criteri come Gemma; l'Evaluator non aggiunge nulla al codice.
- [x] **R4 · Dati personali:** mascheramento automatico all'ingresso, conferma prima di un modello
  remoto, nomi in colonne qualunque, k-anonimato su CAP, età e sesso. Piano ed esiti in
  [PIANO_R4.md](PIANO_R4.md). Fatta il 2026-11-20 (tag `r4.1`-`r4.4`): 80 run con Gemma senza
  fallimenti; il lavoro da qui in poi è su Linear (workspace KDD-agents).
- [x] **R5 · Dati reali difficili:** data understanding, CSV sporchi, classi rare e tempo, interfaccia locale, più
  CSV. Piano, misure e criteri in [PIANO_R5.md](PIANO_R5.md), approvato il 2026-11-16. Fatta il 2026-11-17 (tag
  `r5.1`-`r5.7`): criteri 1-13 della sezione 6 superati, con riserve scritte; R5.6 (tabelle grandi) fatta poi il
  2026-11-22 (tag `r5.6`): fino a 200.000 righe, campione dichiarato oltre; il criterio 14 (persona esterna) resta da fare.
- [x] **Dopo R4, su Linear (workspace KDD-agents):** Unione semplice ([PIANO_UNIONE.md](PIANO_UNIONE.md),
  U.1-U.2); CLI dal vivo e ufficio ([PIANO_CLI.md](PIANO_CLI.md), [PIANO_UFFICIO.md](PIANO_UFFICIO.md), C.1-C.3,
  O.1-O.3); app nel terminale ([PIANO_APP.md](PIANO_APP.md), A.1-A.3); Affidabilità
  ([PIANO_AFFIDABILITA.md](PIANO_AFFIDABILITA.md), AF.0-AF.3, AF.4 la regressione completa); colonne note
  prima o dopo l'esito dichiarate in Nuova analisi (KDD-20); documentazione riscritta (KDD-38, 2026-11-25).
- [ ] **Prova con persone nuove:** criterio 14 di R5, U.3 e O.4. Una o più persone che non conoscono lo
  strumento fanno un'analisi con la sola documentazione; si annota dove si fermano. Protocollo in
  [PROVA_DUSO.md](PROVA_DUSO.md).
- [ ] **Prodotto (la via di mezzo, approvata il 2026-11-25):** cassetta di tecniche standard scelte dal codice e
  spiegate nel report, esplorazione con grafici, risultato che dice cosa fare, un'interfaccia sola a due livelli,
  documentazione Diátaxis. Fasi P.0-P.7 in [PIANO_PRODOTTO.md](PIANO_PRODOTTO.md); la prova con persone nuove
  diventa P.0 (misura di partenza) e P.7 (prova finale). P.1 fatta il 2026-11-25 (tag `p.1`).
- [ ] **Solo se servono:** sandbox per Linux (bubblewrap o container), se gira su un server o su un altro
  computer.

Tolti il 2026-11-13: 20 ripetizioni per cella, AutoML come riferimento, confronto tra modelli come esperimento,
lettura di DATAGEN.

## 10. Rischi

| Rischio | Conseguenza | Mitigazione |
| --- | --- | --- |
| Modello piccolo che sbaglia o si ferma | Run falliti o lavoro scorretto | Numeri dal codice, verifiche deterministiche, ripresa |
| Contesto di 8192 token | Agenti con molti step falliscono | Budget di contesto; i dati non passano mai dal contesto; script di riferimento nel task |
| Leakage statistico imperfetto | Leakage debole non visto; colonna vera dominante segnalata | Regola relativa e leakage combinato come avvertenze; l'utente dichiara le colonne note dopo l'esito; limiti nella guida |
| Sandbox non è un container | Danni fuori dal run | Controlli della sezione 6 e suite di attacchi |
| Dati personali verso un modello remoto | Dati che escono dal computer | Mascheramento all'ingresso e conferma prima di inviare (R4) |
| Istruzioni malevole nei dati | L'agente esegue ciò che legge | Sandbox e tool limitati |
| Un solo modello misurato | "Model agnostic" non dimostrato | R3: Nemotron 3 Ultra dà gli stessi esiti di Gemma su M4 e M7 |
| Server locale instabile | Benchmark inutilizzabili | Controlli preliminari; arresto su errore di infrastruttura |
| Scope creep | Progetto mai concluso | Nessuna funzione oltre il lavoro approvato; interfaccia solo locale e senza dipendenze (R5.4) |
