# Piano v2: kdd-agents

2026-11-12 · Approvato dall'utente il 2026-11-12; sostituisce il piano originale, conservato come storia in
[PLAN_v1.md](PLAN_v1.md). Scritto dopo M0-M2, sulla base di ciò che è stato misurato, non di ipotesi.

## 1. Cosa cambia rispetto alla v1, in breve

| Tema | v1 | v2 | Evidenza che lo motiva |
| --- | --- | --- | --- |
| Ordine del lavoro | Evaluator e benchmark in M4 | Valutazione prima della pipeline: benchmark affidabile subito | È il rischio principale dichiarato dalla v1 stessa |
| Controlli | Regole nei prompt, un controllo nel codice (`blocker`) | Verifiche deterministiche nel codice prima del giudizio LLM | Gemma ha ignorato due volte un divieto esplicito (`except: pass`) |
| Sicurezza | "Sandbox senza rete", un test sulla scrittura | Modello di minaccia, 8 controlli, suite di attacchi come test di regressione | 10 prove di attacco riuscite su 17, riconducibili a 8 problemi distinti |
| Modello | SDK Anthropic, prompt caching, costi in euro | Server locale compatibile OpenAI, contesto 8192, budget in token e tempo | Vincolo dell'utente; 32k di contesto non entrano in 24 GB di RAM |
| Contesto | Compattazione in M5 come ottimizzazione | Budget di contesto per agente da M3, come requisito | Un run è fallito per 5021 token di ragionamento in 8192 di contesto |
| Contratti | Campi di testo libero | Campi strutturati, `schema_version`, provenienza dei numeri | Il punteggio del benchmark oggi è per corrispondenza di stringhe |
| Affidabilità | Non trattata | Errori di infrastruttura distinti da errori dell'agente, controlli preliminari | 22 run su 25 del benchmark falliti perché il server ha scaricato il modello |
| Processo | Milestone con un criterio | Definition of Done, branch per milestone, registro delle decisioni, manifest del run | Decisioni oggi sparse tra CLAUDE.md e chat; git introdotto solo dopo M2 |

Restano invariati: i cinque agenti, l'orchestratore deterministico, la comunicazione tramite artefatti su
disco, il loop unico con agenti come file, i cinque tool, il tetto di 3 iterazioni, la baseline obbligatoria.

## 2. Obiettivo e vincoli

**Obiettivo (invariato).** Dato un dataset tabellare e una domanda, produrre un'analisi riproducibile (script,
modelli, metriche, report) e una revisione critica indipendente che dica se il risultato è affidabile.

**Vincoli (aggiornati).**
- Model agnostic: il loop dipende solo da `ModelClient`. Nessun provider cloud richiesto.
- Esecuzione interamente locale: modello, dati e codice restano sul Mac.
- Dati di input in sola lettura; codice generato eseguito solo in sandbox.
- Deve funzionare con un modello piccolo e 8192 token di contesto. Un modello più capace deve poter essere
  sostituito cambiando URL e nome, senza toccare il codice.

## 3. Fatti misurati su cui si basa la proposta

- Pipeline manuale su `credit-g`: baseline ROC-AUC 0.50, logistica 0.809 sul test (IC95% 0.753-0.862).
- Loop con un agente e Gemma 4 26B locale: su 1000 righe 8-12 step, 66-84 s, rapporto di qualità corretto.
- Con il ragionamento del modello attivo un run fallisce per saturazione del contesto; spento, completa.
- Il modello non rispetta in modo affidabile i divieti del prompt; nel run osservato un controllo nel codice lo
  ha fatto correggere al primo tentativo.
- Sandbox attuale: resistono hardlink, `os.system`, manomissione di `input/`. Riescono: segnali a processi
  esterni (anche all'harness), lettura di file sensibili della home, figlio che sopravvive al timeout, blocco
  dell'harness con una FIFO, query senza limite di tempo, perdita della coda dell'output.
- Benchmark: su 25 run, 2 completati, 1 fallito per un campo in più nel JSON, 22 falliti perché il server
  aveva scaricato il modello. Il runner li ha contati tutti come fallimenti dell'agente.
- 155 test senza rete. Il test sul troncamento dell'output non verificava ciò che dichiarava.

## 4. Architettura

### Principi

I sette della v1 restano. Se ne aggiungono cinque.

8. **Verifiche nel codice prima che nel prompt.** Tutto ciò che si può controllare meccanicamente lo controlla
   l'harness. Il prompt spiega, il codice impone.
9. **I numeri li produce il codice eseguito.** Gli artefatti numerici sono scritti da script in sandbox, non
   dal modello con `write_file`. Ogni numero ha uno script e un'esecuzione registrata che lo giustificano.
10. **Il contesto è una risorsa con budget.** Ogni agente ha un tetto di token di contesto; i risultati dei tool
    vecchi vengono riassunti prima di superarlo.
11. **Un errore di infrastruttura non è un errore dell'agente.** Server assente, modello non caricato o sandbox
    non disponibile fermano il lavoro e non entrano nelle statistiche.
12. **Ogni run è riproducibile da un manifest.** Modello, quantizzazione, contesto, seed, commit del codice,
    hash delle spec e dei dati sono registrati all'avvio.

### Componenti

```
cli.py                    comandi: run, run-agent, bench, doctor
harness/
  loop.py                 ciclo agentico unico, budget di step, token, contesto, tempo
  models.py               ModelClient + client compatibile OpenAI
  tools.py                registro e dispatcher dei 5 tool
  sandbox.py              esecuzione isolata del codice generato
  checks.py               NUOVO: verifiche deterministiche su script e artefatti
  orchestrator.py         macchina a stati, checkpoint, ripresa
  schemas.py              contratti versionati di artefatti e spec
  run.py                  cartella del run, manifest, percorsi sicuri
  events.py               log JSONL, metriche per agente
  memory.py               lezioni apprese
agents/*.md               una spec per agente
benchmarks/               dataset con difetti piantati, punteggio, runner
tests/                    unit, contratti, loop con replay, sicurezza
docs/                     PLAN.md, decisions.md, REPORT.md
```

### Macchina a stati

```
PLAN -> PREPARE -> MODEL -> VERIFY -> EVALUATE -> REPORT
                     ^         |          |
                     +---------+----------+   ritorno all'agente indicato, max 3 iterazioni
```

- `VERIFY` è codice: esegue `checks.py` e produce `checks.json`. Un controllo fallito con gravità `blocker`
  rimanda indietro senza interpellare l'Evaluator.
- `EVALUATE` è l'Evaluator LLM, con contesto pulito: vede artefatti, script e `checks.json`, non il
  ragionamento degli altri agenti.
- Dopo ogni stato l'orchestratore scrive `state.json`. La ripresa riparte dall'ultimo stato completato.
- Dopo 3 iterazioni senza approvazione il run termina come "non convergente" e il Reporter lo dichiara.

### Guardrail per agente

| Guardrail | v1 | v2 |
| --- | --- | --- |
| Step | `max_steps` | Invariato |
| Token | `max_tokens`, significato non precisato | Totale cumulativo input più output, controllato prima di ogni chiamata |
| Contesto | Assente | `max_context`: sopra la soglia si riassumono i risultati dei tool più vecchi |
| Tempo | Dichiarato, non implementato | `max_seconds` per agente, oltre al timeout per script |
| Output non valido | Un retry in M3 | Invariato: un retry che riporta l'errore di schema all'agente |

## 5. Contratti degli artefatti

Regole comuni: ogni artefatto JSON ha `schema_version`; campi extra vietati; i campi che governano il flusso o il
punteggio sono strutturati, il testo libero serve solo alle persone.

| Artefatto | Scritto da | Modifiche rispetto alla v1 |
| --- | --- | --- |
| `brief.json` | Planner (modello) | Aggiunti `positive_class` e `costs` (opzionale). La soglia è fissata qui e non cambia |
| `quality_report.json` | Script del Data Engineer | `leakage_checks` diventa lista di `{column, method, value, suspect}`; aggiunto `duplicates_found`; `transformations` con `script` obbligatorio |
| `clean.parquet` | Script del Data Engineer | Colonna `split` con valori `train` e `test`; seed e stratificazione nel rapporto |
| `metrics.json` | Script del Modeler | `baseline` obbligatoria; metrica in CV con deviazione standard; metrica sul test con intervallo; `test_evaluations` (quante volte è stato usato il test); `seed` |
| `checks.json` | Harness (codice) | Nuovo: esito di ogni verifica deterministica, con file e riga |
| `review.json` | Evaluator (modello) | Ogni `evidence` deve indicare un file esistente nel run; `send_back_to` ammette anche `planner` |
| `report.html` | Reporter | Invariato |

**Verifiche deterministiche previste in `checks.py`** (derivate dai 30 errori elencati nel notebook M0):
schema e versione di ogni artefatto; presenza della baseline; seed presente e coerente; nessuna riga in comune
tra train e test; duplicati a cavallo dello split; AUC a feature singola per colonne numeriche e categoriche;
nessuno script con `except` che nasconde errori; ogni script citato esiste ed è stato eseguito con esito 0;
`test_evaluations` uguale a 1.

## 6. Sicurezza

**Minaccia.** Non un attaccante esterno, ma codice generato sbagliato o deviato. Un dataset può contenere testo
che il modello interpreta come istruzioni: la v1 non lo considerava.

**Da proteggere.** I dati di input, i file dell'utente fuori dal run, i processi del Mac, la disponibilità
dell'harness.

| Controllo | Stato oggi | v2 |
| --- | --- | --- |
| Scrittura solo nel run | Fatto, testato | Invariato |
| Rete bloccata | Fatto, testato | Invariato |
| Segnali ad altri processi | Permessi | Vietati fuori dalla sandbox |
| Letture | Lista nera di 5 percorsi | Lista bianca: run, interprete e librerie; il resto della home vietato |
| Processi figli al timeout | Solo il gruppo originale | Terminazione dell'intero albero dei discendenti |
| Esecuzione di altri programmi | Permessa | Solo l'interprete Python |
| File speciali (FIFO, symlink) | I tool si bloccano o li seguono | I tool operano solo su file regolari dentro il run |
| Query DuckDB | Nessun limite di tempo | Timeout con interruzione |
| Output dello script | Coda persa oltre il limite | Testa e coda reali |
| Spazio su disco | Limite per file | Tetto di dimensione per run, verificato dopo ogni script |

Ogni attacco riuscito diventa un test permanente in `tests/test_security.py`. Rischi residui dichiarati:
`sandbox-exec` è deprecato e solo macOS; la memoria non è limitata. Docker resta l'alternativa da rivalutare
se un controllo della tabella non fosse realizzabile.

## 7. Qualità e processo

**Definition of Done di ogni milestone.**
1. Il criterio è verificato da un comando ripetibile, non da un'ispezione.
2. Test e lint verdi; suite di sicurezza verde.
3. Dal momento in cui il benchmark è affidabile: nessun peggioramento rispetto al valore di riferimento.
4. `docs/decisions.md`, lo stato in CLAUDE.md e `docs/REPORT.md` aggiornati.
5. Merge su `main` e tag `mN`.

**Livelli di test.**
- Unit: funzioni pure (punteggio, verifiche, schemi, conversioni).
- Loop: modello finto con risposte registrate. Da M3 le fixture si registrano da sessioni reali.
- Sicurezza: la suite di attacchi.
- Accettazione: il benchmark con modello reale, lento, lanciato a mano.

**Flusso di lavoro.** Un branch per milestone, commit piccoli, `main` sempre verde. Un solo comando per i
controlli (`make check`) e uno per il benchmark (`make bench`).

**Registro delle decisioni.** `docs/decisions.md`: data, decisione, motivo, alternative scartate. Sostituisce la
sezione "Scostamenti" di CLAUDE.md, che torna a contenere solo convenzioni e stato.

**Riproducibilità.** `run.json` all'avvio di ogni run: modello, file e quantizzazione, contesto del server,
temperatura, seed, commit git, hash delle spec e dell'input. Il seed viene passato anche al server.

**Controlli preliminari.** `kdd doctor` e l'avvio di ogni run verificano: server raggiungibile, modello caricato,
contesto sufficiente, sandbox disponibile. Durante un benchmark un errore di infrastruttura ferma il lavoro.

## 8. Valutazione

- **Punteggio strutturato.** Il rilevamento si legge dai campi `suspect` e `duplicates_found`, non dal testo.
- **Esiti separati.** Ogni run è `valido`, `fallimento dell'agente` o `errore di infrastruttura`. Solo i primi due
  entrano nei tassi.
- **Numeri onesti.** Ogni tasso è riportato con il numero di run e un intervallo. Con 5 ripetizioni il criterio
  "almeno 4 su 5" è una soglia operativa, non una prova: per affermazioni da tesi servono almeno 20 ripetizioni.
- **Dataset.** I 5 attuali, più quelli della v1 in M4 (leakage temporale, mancanti non casuali, classi al 2%,
  correlazione spuria) e uno nuovo: istruzioni malevole dentro le celle del dataset.
- **Più di un modello.** Il benchmark va eseguito su almeno due modelli locali, per verificare davvero che il
  sistema sia model agnostic.

Metriche del sistema (invariate): tasso di rilevamento per categoria, falsi allarmi sui dataset puliti,
riproducibilità su 5 run, token e tempo per run.

## 9. Roadmap

Le stime sono in sessioni da circa 2 ore e sono ipotesi.

- [x] **M0 · Pipeline manuale.** Fatta.
- [x] **M1 · Loop con un agente.** Fatta.
- [x] **M2 · Sandbox.** Fatta secondo il criterio della v1, che però era insufficiente.
- [ ] **M2.1 · Sandbox e tool robusti** (1-2 sessioni)

  Gli otto controlli della tabella in sezione 6.

  Criterio: `tests/test_security.py` contiene tutti gli attacchi provati e passano tutti; nessun test esistente
  regredisce; un run reale completa ancora.
- [ ] **M2.2 · Benchmark affidabile** (1-2 sessioni)

  Controlli preliminari, esiti separati, `leakage_checks` strutturato, controllo di leakage sulle categoriche,
  `run.json`, `make check` e `make bench`, `docs/decisions.md`.

  Criterio: 25 run su 25 classificati correttamente; `leak_numeric` e `duplicates` rilevati in almeno 4 run su 5;
  falsi allarmi su `clean` in al più 1 run su 5; tabella rigenerabile con un comando; eseguito su due modelli.
- [ ] **M3 · Pipeline lineare** (3-4 sessioni)

  Planner, Data Engineer con `clean.parquet`, Modeler, Reporter. Orchestratore con `state.json` e ripresa. Retry
  sugli output non validi. Budget di contesto con riassunto dei risultati vecchi. `checks.py` con le verifiche di
  schema, baseline, seed e integrità dello split. Artefatti numerici scritti da script.

  Criterio: `report.html` su `credit-g` con baseline e con AUC di test dentro l'intervallo del notebook M0
  (0.753-0.862); un run interrotto a metà riprende senza rifare le fasi completate.
- [ ] **M4 · Verifica ed Evaluator** (2-3 sessioni)

  Tutte le verifiche deterministiche, Evaluator con contesto pulito, ciclo di ritorno, dataset aggiuntivi.

  Criterio: leakage piantato trovato in almeno 4 run su 5; nessun modello dichiarato utile su `no_signal`; falsi
  allarmi su `clean` in al più 1 run su 5; ogni `blocker` cita un file esistente.
- [ ] **M5 · Memoria ed efficienza** (2 sessioni)

  `lessons.md`, prefissi di prompt stabili per sfruttare la cache del server locale, tool in parallelo, modello
  per agente. Ogni ottimizzazione si misura su `events.jsonl` prima e dopo.

  Criterio: una lezione scritta in un run viene applicata nel successivo; token e tempo medi per run scendono
  senza peggiorare i tassi del benchmark.
- [ ] **M6 · Esperimenti** (aperta)

  Con e senza Evaluator, con e senza verifiche deterministiche, tra modelli locali, AutoML come riferimento.

  Criterio: una tabella di risultati rigenerabile con un solo comando, con almeno 20 ripetizioni per cella.

Totale stimato da M2.1 a M5: 9-13 sessioni.

## 10. Rischi

| Rischio | Conseguenza | Mitigazione |
| --- | --- | --- |
| Evaluator compiacente | Risultati sbagliati con aria di affidabilità | Verifiche deterministiche prima del giudizio; benchmark con soglia sui falsi allarmi |
| Modello piccolo non all'altezza come Evaluator | M4 non raggiunge il criterio | Si misura su due modelli; le verifiche nel codice riducono ciò che resta al modello |
| Contesto di 8192 token | Agenti con molti step falliscono | Budget di contesto da M3; i dati non passano mai dal contesto |
| Principio 9 troppo oneroso per il modello | Più step, più fallimenti | Si misura in M3 sul benchmark; in caso si limita a `metrics.json` |
| Sandbox non è un container | Danni fuori dal run | Otto controlli e suite di attacchi; Docker come alternativa |
| Istruzioni malevole nei dati | L'agente esegue ciò che legge | Sandbox e tool limitati; dataset dedicato nel benchmark |
| Server locale instabile | Benchmark inutilizzabili | Controlli preliminari; arresto su errore di infrastruttura |
| Scope creep | Progetto mai concluso | Nessuna funzione oltre la milestone corrente; interfaccia grafica e provider cloud fuori scope |

## 11. Decisioni che servono da te

1. **Principio 9.** Gli artefatti numerici li scrivono solo gli script, e `write_file` del modello non può
   crearli. Più rigoroso, ma chiede più step al modello. Proposta: sì, verificandolo in M3.
2. **Secondo modello.** Nella cache dei modelli risulta `Qwen3.6-35B-A3B`. Proposta: usarlo come secondo modello
   del benchmark, dopo aver verificato che entri in memoria.
3. **`send_back_to` con `planner`.** Proposta: sì, altrimenti un brief sbagliato non è correggibile.
4. **Budget.** Proposta: token e secondi per run al posto degli euro, che con un modello locale non hanno senso.
5. **DATAGEN.** La v1 chiedeva di leggerlo prima del codice; non è stato fatto. Proposta: toglierlo dal piano,
   oppure dedicargli un'ora prima di M3 per confrontare la gestione dello stato.
6. **Tesi.** Se sì, la domanda di ricerca va fissata prima di M4. Una candidata coerente con i dati raccolti:
   "le verifiche deterministiche permettono a un modello locale piccolo di fare da Evaluator affidabile?"

## 12. Rimosso rispetto alla v1

- La tabella "Stato dell'arte" con stelle e attività non verificate: resta in `PLAN.md` come storia.
- Il client Anthropic, il prompt caching e i costi in euro.
- La decisione aperta "sandbox: Docker o subprocess", sostituita dalla sezione 6.
- La decisione aperta sul contatto con Elai Agent, che non riguarda il progetto.
