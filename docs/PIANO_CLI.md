# Piano · CLI dal vivo (KDD-44)

Scritto il 2026-11-24, approvato lo stesso giorno. Progetto Linear "CLI dal vivo" (P-KDD-3): KDD-34 stato del run,
KDD-35 vista dal vivo, KDD-36 avvio guidato, KDD-37 futuro della pagina locale. KDD-52 (ragionamento di
Gemma acceso per errore) è già fatto.

## 1. Il problema

Mentre un'analisi gira, oggi si vede solo il riepilogo finale di `cli.py run`, oppure si legge a mano
`events.jsonl`. Eppure il file registra già quasi tutto: chiamate al modello con token e costo, ogni
tool con argomenti ed esito, ogni script con tempo e memoria, inizio e fine di fasi e agenti, verifiche.
Manca chi lo mostri dal vivo e chi guidi l'avvio. Obiettivo del progetto: "avere tutto sotto controllo
mentre un'analisi gira: quale fase, quale agente, cosa sta scrivendo o eseguendo, quali file ha creato,
quanto è costato".

## 2. Vincoli (dal progetto, invariati)

- La vista legge soltanto `events.jsonl`, `state.json`, `run.json` e gli artefatti: non cambia il run.
- Chiudere la vista non ferma il run.
- Funziona anche su un run finito, per rivedere cosa è successo.
- Al massimo una dipendenza nuova, scaricata solo con il sì dell'utente.

## 3. Le scelte

### C.1 · Stato del run da `events.jsonl` (KDD-34)

Il cuore, separato dalla grafica: `harness/run_state.py`, `RunState.update(run) -> RunState`.
- **Lettura incrementale:** ricorda la posizione nel file e legge solo le righe nuove. Una riga a metà
  (scritta mentre si legge) resta in attesa della lettura dopo.
- **Stato:**
  - fase e agente;
  - step e tetto (`agent_start.max_steps`);
  - ultimo tool, con argomenti ed esito;
  - script in esecuzione o appena finito (esito, secondi, memoria);
  - file di `artifacts/` e `scripts/`;
  - token, costo e tempo per fase e totali;
  - verifiche della fase (da `state.json`);
  - esito finale.
- **Un evento nuovo nell'harness, `script_start`** (script, tempo massimo), scritto prima di lanciare lo
  script. Oggi `script_run` arriva solo alla fine, quindi uno script di due minuti sembrerebbe un blocco.
  È l'unica modifica al codice del run.
- **Attesa del modello:** `model_call` si scrive quando la risposta arriva. Tra un evento e l'altro la vista
  mostra "il modello pensa da N s", calcolato dall'ultimo evento.

### C.2 · La vista dal vivo (KDD-35)

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| **A. Rich** (`Live` e `Layout`) | Una dipendenza pura Python molto diffusa, più 2 piccole (markdown-it-py, mdurl); pygments c'è già | Ridisegna 4 volte al secondo leggendo solo le righe nuove | Vista di sola lettura in circa 200 righe; test su testo reso (`Console(record=True)`) | **Scelta** |
| B. Textual | Più pacchetti (Rich compreso, più i plugin di markdown) | Simile | Un framework asincrono a eventi da imparare e testare con il suo pilota; serve se si vogliono pannelli che scorrono e si cliccano | Rimandata: si aggiunge sopra lo stesso `RunState` se Rich non basta |
| C. Solo libreria standard (codici ANSI, `curses`) | Nessuna dipendenza | Simile | Molto codice per tabelle e colori; difficile da testare | Scartata |
| D. Langfuse, Arize Phoenix | Docker e database, oppure strumentare il codice | Pesanti | Mostrano chiamate al modello, non fasi CRISP-DM | Scartate nel progetto |
| E. La pagina locale con aggiornamento | Già c'è (R5.4) | — | Fuori dal terminale | È il tema di C.4 |

**Tasti** (letti con `termios` e `select` della libreria standard, senza Textual):
- `r` apre `report.html` quando c'è;
- `f` passa all'anteprima del file successivo;
- `q` esce dalla vista, e il run continua.

**Come si avvia:**
- `cli.py run …` in un terminale apre la vista. Il run gira in un processo a sé (`start_new_session`,
  come fa la pagina), quindi chiudere la vista o premere Ctrl-C non lo ferma: alla domanda "Fermare anche
  il run? [s/N]" si risponde.
- Senza terminale (benchmark, script, `| tee`) l'uscita resta quella di oggi.
- `cli.py watch runs/<id>` riapre la vista su un run in corso o finito.

### C.3 · Avvio guidato (KDD-36)

`cli.py run` senza `--data` o `--goal`, in un terminale, chiede uno alla volta:
1. il file;
2. l'obiettivo, con l'esempio e il suggerimento su risultato minimo e decisione (AF.1);
3. le dichiarazioni facoltative: tempo, gruppo, colonne da escludere. Invio per saltarle.

Poi:
- **Con un modello in cloud:** mostra il mascheramento dei dati personali (la pausa `awaiting_confirmation`
  di R4) e chiede "Confermi? [s/N]".
- **Infine** parte la vista dal vivo.

Usa `DataSpec`, `check_csv` e `run_preflight` di oggi: nessuna regola duplicata. Le domande si fanno con il
modulo `Prompt` di Rich, quindi nessuna dipendenza in più.

### C.4 · La pagina locale (KDD-37)

Decisione dell'utente, dopo aver provato la CLI. Le tre strade:

| | Costo | Quando |
|---|---|---|
| **Congelata:** resta com'è, solo correzioni e la parte sottile dell'Unione semplice | Basso | Proposta per ora |
| Rifatta sullo stesso `RunState` (stesse informazioni della vista) | Medio | Se la usa anche chi non apre il terminale |
| Tolta | Basso, ma si perde il doppio clic | Se la CLI basta |

## 4. Le schermate

I numeri sono quelli di un run vero di bench-pipeline su credit-g (`clean`, 2026-11-22, Gemma locale).

### Vista dal vivo, durante la fase MODEL

```
┌ kdd-agents · credit_g.csv ─────────────────────────────── 01:04 · 42.864 token · 0,00 $ ┐
│ Fasi              │ Modeler · step 2 di 20                    │ File                       │
│ ✓ PLAN     8 s    │ ✓ write_file scripts/modello.py  4.908 car │ artifacts/                 │
│ ✓ PREPARE 38 s    │ ▶ run_python scripts/modello.py           │   brief.json        0,3 KB │
│ ▶ MODEL   18 s    │   in esecuzione da 3 s (max 62 s)         │   quality_report    2,4 KB │
│ · REPORT          │                                           │   clean.parquet    25 KB   │
│                   │ Verifiche di PREPARE: 10 su 10            │ scripts/                   │
│                   │                                           │   profilo.py, prepara.py,  │
│                   │                                           │   modello.py               │
├───────────────────┴───────────────────────────────────────────┴────────────────────────────┤
│ r report · f file · q esci (il run continua)                                               │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Run finito (anche con `cli.py watch` su un run vecchio)

```
┌ kdd-agents · credit_g.csv ───────────────────────────── approvato · 70 s · 44.091 token ┐
│ Fasi                       │ Risultato                                                 │
│ ✓ PLAN     2 step  3.270 t │ random_forest · ROC-AUC 0,790 [0,738-0,842]               │
│ ✓ PREPARE  6 step 29.932 t │ sopra la baseline · risultato minimo 0,75 raggiunto       │
│ ✓ MODEL    2 step  9.662 t │ Come usarlo: decision.json                                │
│ ✓ REPORT   1 step  1.227 t │ Avvertenze: nessuna                                       │
├────────────────────────────┴───────────────────────────────────────────────────────────┤
│ r apri il report · f file · q esci                                                     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Avvio guidato

```
$ uv run python cli.py run
File CSV: data/credit_g.csv
  ✓ 1.000 righe, 21 colonne
Obiettivo (cosa prevedere, con quale colonna; facoltativi risultato minimo e decisione):
> Prevedi i cattivi pagatori (class = bad). Metrica ROC-AUC, soglia 0.75.
Dichiarazioni (Invio per saltare)
  Colonna del tempo: 
  Colonna del gruppo: 
  Colonne da escludere: 
Modello: Gemma locale (Unsloth Studio) · ✓ pronto
Avvio… (vista dal vivo)
```

## 5. Criteri di accettazione

Scritti prima di misurare.

| # | Criterio | Come si verifica |
|---|---|---|
| 1 | Lo stato è giusto | Su un run registrato (pipeline e2e dei test) lo stato finale coincide con `state.json` e `metrics.json` (test) |
| 2 | Righe a metà | Un `events.jsonl` troncato a metà riga non rompe niente; la riga si legge al giro dopo (test) |
| 3 | Sola lettura | Dopo la vista nessun file del run è cambiato: hash prima e dopo (test) |
| 4 | Chiudere non ferma | `q` o Ctrl-C con "no": il processo del run continua fino alla fine (test con un run registrato) |
| 5 | Niente codici nascosti a schermo | Testo da agenti e file con sequenze di controllo (`\x1b[...`) mostrato ripulito (test) |
| 6 | Senza terminale non cambia niente | Benchmark e `cli.py run … | cat`: stessa uscita di oggi |
| 7 | Leggera | Su un run di IEEE (`events.jsonl` di centinaia di righe) ogni aggiornamento legge solo le righe nuove; CPU della vista sotto il 2% |
| 8 | Avvio guidato senza regole doppie | Le risposte diventano gli stessi argomenti di `cli.py run`; gli errori sono quelli di `check_csv` e `DataSpec` (test) |

## 6. Limiti dichiarati

- L'uscita di uno script in esecuzione non si vede fino alla fine: la sandbox la scrive in file anonimi,
  per non riempire la memoria. Si vedono il nome, i secondi e il tempo massimo.
- La vista non mostra il ragionamento del modello, solo quello che fa.
- Tasti e ridisegno sono per macOS e Linux, come la sandbox.

## 7. Fasi

| Fase | Cosa | Dipendenze | Gemma |
|---|---|---|---|
| C.1 · 1 sessione | `run_state.py`, evento `script_start`, test (criteri 1-3) | Nessuna | No |
| C.2 · 1-2 sessioni | Vista con Rich, `cli.py watch`, tasti; test (4-7) | Rich, con il sì dell'utente prima di scaricarla | Un run di prova su credit-g (~3 min) |
| C.3 · 1 sessione | Avvio guidato (8) | Nessuna in più | No |
| C.4 | Decisione sulla pagina | — | — |

## 8. Screening (sicurezza, ottimizzazioni, semplicità)

Cosa cambia rispetto alla bozza del progetto (Textual, pannelli, tasti):

- **Rich invece di Textual** (semplicità e sicurezza). La vista è di sola lettura: Rich dà la stessa resa
  grafica con meno pacchetti, meno codice e test che leggono testo invece di pilotare un'app asincrona.
  Textual resta possibile dopo, sopra lo stesso `RunState`, se servono pannelli che scorrono.
- **Il run in un processo a sé** (sicurezza dei risultati): la vista non può bloccare né rallentare il run,
  e chiuderla non lo ferma. È lo stesso schema della pagina locale.
- **Testo ripulito prima di mostrarlo** (sicurezza): argomenti dei tool, anteprime e file vengono dagli
  agenti e dai dati. Una sequenza di controllo del terminale potrebbe cambiare quello che si vede (testo
  nascosto, titolo della finestra). Si tolgono tutti i caratteri di controllo tranne a capo e
  tabulazione.
- **Anteprima dei file con un tetto** (ottimizzazioni e sicurezza): JSON e script fino a 2 KB; dei dati
  (`.parquet`, `.csv`) solo nome e dimensione. La vista non apre mai una tabella intera.
- **Lettura incrementale** (ottimizzazioni): solo le righe nuove a ogni giro, mai tutto il file.
- **Un solo evento nuovo nell'harness** (`script_start`) invece di registrare l'uscita degli script
  mentre girano. Quella richiederebbe di cambiare la sandbox, che oggi scrive su file anonimi per una
  ragione di sicurezza.
- **Avvio guidato dentro `cli.py run`**, non un comando nuovo (semplicità): senza argomenti chiede, con gli
  argomenti fa come oggi.
- **Test senza dati dell'utente** (sicurezza): i run registrati per i test vengono dalla pipeline e2e con
  dati sintetici, mai da IEEE, i cui `events.jsonl` contengono nomi di colonne e anteprime dei dati.
- **Pagina locale congelata finché non si decide** (semplicità): due interfacce da far crescere insieme
  costano il doppio.

## 9. Esiti

### C.1 · fatta il 2026-11-24 (tag `c.1`)

- **`harness/run_state.py`:** `RunReader(root).update() -> RunState`.
  - Legge da `events.jsonl` solo le righe nuove, in byte. Così una riga a metà e un carattere accentato
    spezzato tra due letture aspettano il giro dopo.
  - **Stato:**
    - fasi con stato, step, token, costo, tentativi e verifiche;
    - fase e agente in corso, step e tetto;
    - ultimi 5 tool;
    - script in corso o appena finito;
    - file di `artifacts/` e `scripts/` con le dimensioni;
    - esito;
    - risultato da `metrics.json`.
  - Non usa `Run` e apre tutto in sola lettura.
- **Evento nuovo `script_start`** (script e tempo massimo), scritto da `run_python` prima di lanciare lo
  script. È l'unica modifica al run.
- **Criterio 1:** sul run registrato della pipeline end-to-end, step, token, tentativi, stato e numero
  di verifiche di ogni fase coincidono con `state.json`, e il risultato con `metrics.json` (test). Anche
  sul run vero di credit-g del 2026-11-22: 2, 6, 2 e 1 step; 3.270, 29.932, 9.662 e 1.227 token.
- **Criterio 2:** riga a metà e carattere spezzato (test). Ogni evento si legge una volta sola.
- **Criterio 3:** hash di tutti i file del run uguali prima e dopo tre letture (test).
- **Rilettura evento per evento:** tra `script_start` e `script_run` la vista vede `scripts/modello.py` in
  corso nella fase MODEL (test).
- **`make check`:** 647 test.
- **Prossima fase, C.2:** la vista con Rich. Serve il sì dell'utente prima di scaricarla.

### C.2 · fatta il 2026-11-24 (tag `c.2`)

- **Dipendenza:** Rich 15.0.0, con markdown-it-py 4.3.0 e mdurl 0.1.2, scaricati con `uv add rich` dopo il
  sì dell'utente.
- **`harness/live.py`:**
  - `render(state, now, selected)` disegna fasi, lavoro in corso (agente, step, ultimi tool, script in
    esecuzione o "il modello pensa da N s", verifiche dell'ultima fase), poi risultato a run finito, e
    file raggruppati per cartella;
  - `follow(root, proc)` segue il run con i tasti `r`, `f` e `q` (termios della libreria standard);
    Ctrl-C chiede se fermare anche il run;
  - `printable` toglie i caratteri di controllo da tutto il testo che viene da agenti e dati.
- **`cli.py`:**
  - `run` e `resume` in un terminale (stdin e stdout) lanciano il run in un processo a sé
    (`start_new_session`) e aprono la vista. Alla fine stampano il riepilogo del run, come oggi.
  - `--no-live`, una pipe o un client passato dai test: niente vista.
  - `watch runs/<id>` riapre la vista.
  - Anche l'anteprima dell'unione usa `printable`.
- **`Run.new_id()`:** l'identificativo del run, condiviso tra la vista e il processo del run.
- **Criterio 4:** `q` e Ctrl-C con "no" lasciano il processo vivo; Ctrl-C con "sì" lo ferma (test con un
  processo vero).
- **Criterio 5:** sequenze di controllo in nome del file, argomenti dei tool e contenuto dei file mai
  sullo schermo (test).
- **Criterio 6:** vista solo con un terminale vero; `--no-live`, pipe e test ne restano fuori (test).
- **Criterio 7:** un giro a vuoto su un log di 20.000 righe sotto i 10 ms (test).
- **Altre prove:**
  - il comando vero con un processo figlio che riscrive gli eventi di un run registrato: la vista lo
    segue e alla fine stampa il suo riepilogo (test);
  - `watch` dentro uno pseudo-terminale (`script`) su un run finito: esce da solo, terminale ripristinato;
  - `make check`: 657 test.
- **Prova vera:** credit-g con Gemma in un terminale del pannello (run `20261124-101451-5cbc`).
  - Il primo tentativo si è fermato al preflight: il `.env` ha ancora `KDD_EXTRA_BODY={}` (KDD-52, come
    voluto). Il secondo ha passato il ragionamento spento nell'ambiente, senza toccare il `.env`.
  - La vista ha seguito PLAN, PREPARE, MODEL e REPORT; a run finito: approvato, random_forest, ROC-AUC
    0,790 [0,738-0,842], 01:14, 38.727 token (2, 5, 2 e 1 step). Poi si è chiusa da sola, è comparso il
    riepilogo e il terminale è tornato al prompt.
  - Due difetti visti a occhio e corretti, con un test ciascuno: durante la prima chiamata la vista
    mostrava "step 0" (lo step si conta a chiamata finita: ora 1); all'inizio di una fase restavano i
    tool della fase prima (ora la lista riparte vuota).
  - `make check`: 659 test.
- **Correzione dopo C.3:** `watch` su un run finito usciva subito, e i tasti `r` e `f` scritti in basso
  non servivano. Ora resta aperta fino a `q` (test).

### C.3 · fatta il 2026-11-24 (tag `c.3`)

- **`harness/guided.py`:** `ask_run(data, goal, ask_spec, check)` chiede solo quello che manca, una domanda
  alla volta, finché la risposta è valida.
  - **File:** il percorso si ripulisce (apici e `\ ` di un file trascinato dal Finder) e passa da
    `check_csv`. Poi si mostrano il numero di colonne e i primi 12 nomi, letti dalla prima riga e
    ripuliti con `printable`: aiutano a rispondere alle dichiarazioni.
  - **Obiettivo:** l'esempio e i facoltativi di AF.1 (risultato minimo, soglia di decisione), come
    nell'aiuto di `--goal`.
  - **Dichiarazioni:** tempo, gruppo, colonne da escludere; Invio per saltarle. Passano da `DataSpec`, e
    i nomi delle colonne li controlla l'ingresso: nessuna regola ripetuta.
- **`cli.py run`:**
  - `--data` e `--goal` non sono più obbligatori per argparse. Se mancano in un terminale parte l'avvio
    guidato; senza terminale resta un errore.
  - Le risposte diventano `--data`, `--goal` e `--spec` (YAML temporaneo, cancellato appena il run lo ha
    letto; le dichiarazioni restano in `ingest.json`). Prima di partire si stampa il comando equivalente.
  - **Modello remoto:** la pausa di R4 (`awaiting_confirmation`) mostra il mascheramento, poi "Confermi?
    [s/N]". Con il sì si riprende con `resume --confirm-pii`, nella vista dal vivo.
  - Ctrl-D o Ctrl-C durante le domande: "avvio annullato", nessun run creato.
- **Differenze dal piano:**
  - domande con `input()` della libreria standard invece di `Prompt` di Rich: basta, ed è più semplice da
    testare;
  - nessun controllo del modello prima delle domande: lo fa il run stesso, che costa una chiamata al
    modello. Se il server non risponde lo si scopre dopo aver risposto, ma il comando equivalente è già
    stampato, da rilanciare.
- **Criterio 8:** risposte uguali agli argomenti di `run` (anche nella vista: stesso `argv` del processo
  del run), errori uguali a quelli di `check_csv` e `DataSpec` (test).
- **Prova in un terminale vero** (pseudo-terminale con `script`, server finto per non usare Gemma):
  - file sbagliato rifiutato con il messaggio di `check_csv`, poi la domanda di nuovo;
  - percorso tra virgolette ripulito, 21 colonne mostrate, obiettivo vuoto richiesto;
  - tempo ed esclusione sulla stessa colonna rifiutati da `DataSpec`, poi le dichiarazioni di nuovo;
  - comando equivalente stampato;
  - controlli iniziali falliti senza cartella del run, file YAML temporaneo cancellato.
- **`make check`:** 671 test.

### Superate da A.3 (2026-11-24)

La vista Rich di C.2 e l'avvio guidato di C.3 sono stati tolti: l'app a schermo intero
(docs/PIANO_APP.md) li sostituisce. `run`, `resume` e `watch` in un terminale aprono l'app su quel
run. `run_state.RunReader` (C.1) resta: è quello che l'app legge. Restano anche `printable` e
`file_preview`, ora in `harness/text.py`.
