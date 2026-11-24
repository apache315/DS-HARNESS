# kdd-agents

Dai un CSV e una domanda ("prevedi chi non ripagherà il prestito"); quattro agenti basati su un
modello linguistico locale preparano i dati, addestrano e confrontano modelli e scrivono un report.
Ogni numero viene da codice eseguito, non dal modello, e il codice generato gira in una sandbox.
Tutto resta sul tuo computer.

Cosa ottieni alla fine di un run (2-4 minuti):

```
Risultato
  esito: approvato, il modello supera la baseline e le verifiche automatiche
  domanda: Prevedere se un richiedente sarà un cattivo pagatore
  roc_auc sul test: 0.790 (IC95% 0.738-0.842), baseline 0.500, soglia 0.75: non conclusivo: l'intervallo la contiene
  modello scelto: random_forest
  report: runs/20261115-101500-ab12/artifacts/report.html
```

## Che problemi risolve

| Problema | Esempio di domanda | Metrica |
|---|---|---|
| Classificazione con due classi | "Prevedi se il cliente abbandona (colonna churn = yes)" | ROC-AUC |
| Classificazione con più classi | "Prevedi la varietà del vino (colonna cultivar)" | F1 macro |
| Regressione | "Prevedi il prezzo della casa (colonna price)" | R² |

Dati tabellari in un CSV: una riga per osservazione, una colonna per variabile, compresa quella da
prevedere. Non fa clustering, serie temporali, testo o immagini.

## Cosa serve

- **macOS**: il codice scritto dagli agenti gira dentro `sandbox-exec`, che c'è solo su macOS.
- **[uv](https://docs.astral.sh/uv/)** per Python: `brew install uv` (installa da sé Python 3.12).
- **Un server di modelli locale** compatibile con l'API di OpenAI. Il progetto è provato con
  [Unsloth Studio](https://unsloth.ai) e `unsloth/gemma-4-26B-A4B-it-qat-GGUF` con un contesto di 8192
  token (servono circa 24 GB di RAM). Vanno bene anche llama.cpp, Ollama, LM Studio o vLLM: vedi
  [Usare un altro server o modello](#usare-un-altro-server-o-modello).

## Installazione

```bash
git clone <indirizzo del repository> kdd-agents
cd kdd-agents
uv sync
```

## Primo avvio: controlla che sia tutto pronto

Apri il server del modello (con Unsloth Studio: apri l'app, carica Gemma con contesto 8192 e attiva
l'API sulla porta 8888), poi:

```bash
make doctor
```

Devono risultare tutti `[ok]`. Se una riga è `[KO]`, subito sotto c'è scritto come risolvere.

## Analizzare un tuo CSV

Il modo più semplice è l'app nel terminale, a schermo intero:

```bash
uv run python cli.py
```

Si apre con il nome in grande, una riga sul modello (pronto, oppure cosa non va e come
risolverlo) e un menu da usare con le frecce e Invio:
- **Nuova analisi:** sei passi, ognuno con le frecce.
  1. il file;
  2. la colonna da prevedere, con un riassunto: i valori di una classe con i conteggi, oppure
     minimo e massimo; delle colonne con dati personali o con molti valori solo quanti sono;
  3. il caso da trovare;
  4. il risultato minimo;
  5. come scegliere a chi dare l'allarme (massimo F1 o costi);
  6. le dichiarazioni facoltative (tempo, gruppo, colonne da escludere).

  Alla fine l'obiettivo scritto per intero, modificabile, e "Avvia l'analisi". Esc torna indietro
  tenendo le scelte. Se il file non si legge, l'obiettivo si scrive a mano e l'ingresso del run dirà
  cosa dichiarare.
- **Analisi passate:** le tue analisi dalla più recente (i benchmark su richiesta), i loro file con
  l'anteprima e il report.
- **Modello:** il modello e il fornitore, sul computer (Unsloth Studio, Ollama, LM Studio), in cloud
  (Anthropic, OpenAI, Google, DeepSeek, Qwen, Kimi, GLM, NVIDIA) o qualsiasi server compatibile
  OpenAI. Salva in `.env` con le stesse regole della pagina locale.
- **Aiuto.**

Il run si segue nell'app:
- una riga per ogni fase, tool e script che finisce;
- sopra la casella chi sta lavorando ("Data Engineer pensa… 12 s · step 3 di 25") o quale script
  gira nella sandbox;
- alla fine la scheda del risultato (metrica con l'intervallo, baseline, soglia, modello, tempi) e un
  menu: Apri il report · File dell'analisi · Guarda l'ufficio (gli omini, nel browser) · Nuova
  analisi.

Tasti durante il run:
- `ctrl-c` chiede se fermare il run;
- `ctrl-d` chiude l'app e il run continua: lo ritrovi con `uv run python cli.py watch runs/<id>` o
  in Analisi passate, con "Segui il run".

Con un modello remoto, prima di inviare i dati l'app mostra il mascheramento e chiede "Confermi?".

Chi preferisce scrive i comandi: `/` porta nella casella in basso, e Tab completa. Lo stesso run da
riga di comando (in un terminale si apre l'app su quel run; con `--no-live`, o in una pipe, resta il
solo riepilogo finale):

```bash
uv run python cli.py run --data percorso/del/tuo.csv \
  --goal "Prevedi se il cliente abbandona (colonna churn = yes). Soglia 0.75."
```

Nell'obiettivo puoi indicare, se ti servono, il **risultato minimo** per considerare utile il modello
("soglia 0.75", cioè ROC-AUC almeno 0,75) e **come scegliere a chi dare l'allarme**: "scegli la soglia che
massimizza F1", oppure i costi ("un falso allarme costa 5, un caso mancato 50"). Il codice tiene nel brief
solo i numeri che hai scritto: senza risultato minimo, il modello si giudica rispetto alla baseline.

`uv run python cli.py run` senza argomenti apre l'app su Nuova analisi.

Oppure dalla pagina locale, senza riga di comando: fai doppio clic su **`Avvia kdd-agents.command`**
nella cartella del progetto (puoi trascinarlo nel Dock), oppure

```bash
make ui        # uguale a: uv run python cli.py ui
```

Si apre il browser su una pagina servita solo a questo computer; la pagina resta attiva finché è aperta
la finestra del Terminale. Carichi il CSV (fino a 200 MB) o ne scrivi il percorso, scrivi cosa vuoi
prevedere e, se servono, le dichiarazioni. La pagina segue l'analisi fase per fase, mostra il profilo dei
dati appena è pronto, la causa se l'ingresso si ferma (con il modulo per rilanciare con la dichiarazione
mancante) e alla fine il risultato e il report. Da **Cambia**, accanto al nome del modello, scegli server,
modello e chiave API e li verifichi prima di partire. Il run è lo stesso di `cli.py run`.

Come scrivere l'obiettivo (`--goal`):

- **nomina la colonna da prevedere** con il nome esatto che ha nel CSV;
- per due classi, **di' qual è la classe che ti interessa** (`churn = yes`, `class = bad`);
- se hai una **soglia di successo**, scrivila; se no la propone il Planner, prudente, e lo dichiara;
- la metrica non serve indicarla: è fissata dal tipo di problema (tabella sopra).

Prima di partire il codice legge il file e lo rende uniforme, senza indovinare:

- **gestisce** i casi noti e non ambigui: separatore `;` o tab, BOM, numeri come `1.234,5` o `12 €`,
  mancanti scritti `?`, `n.d.`, `-` in una colonna numerica;
- **toglie e dichiara** le colonne che non servono: costanti, vuote, date, testo con quasi tutti i
  valori diversi (codici, note);
- **segnala senza toccare** ciò che solo tu puoi giudicare: valori come `-999`, interi tutti diversi
  (forse un identificativo), righe duplicate;
- **si ferma** con la causa e il rimedio quando un'ambiguità cambierebbe i risultati: codifica non UTF-8,
  `1.169` che può valere 1,169 o 1169, una colonna quasi tutta numerica con qualche valore strano, righe
  con un numero diverso di colonne. Nessun agente parte.

Nel run entra solo la tabella canonica, senza le colonne personali; l'originale resta dove l'hai messo
(nel run ci sono il suo nome e lo sha256). Cosa è stato fatto è in `ingest.json` e nel report. Per
superare un rifiuto dichiari ciò che il codice non può sapere in un file YAML e rilanci con `--spec`:

```yaml
encoding: cp1252          # codifica del file (Excel su Windows)
delimiter: ";"            # separatore, se ambiguo
decimal: ","              # separatore dei decimali, se ambiguo
na_values: ["unknown", "-999"]   # altri modi in cui il file scrive un valore mancante
exclude: [customer_id]    # colonne da non usare
date_format: "%d/%m/%Y"   # formato delle date, se ambiguo
pii_mask: [medico]        # altri dati personali da togliere (sezione "Dati personali")
```

Limiti di questa versione: file fino a 2 GB e 2.000 colonne, almeno 30 righe, un solo file. Fino a 200.000 righe si usano tutte; oltre, l'analisi si fa su un campione casuale di 200.000 righe (sempre lo stesso per lo stesso file), dichiarato nel report. Uno script degli agenti che supera 4 GB di memoria viene fermato.

Esempi pronti con dati pubblici (inclusi in scikit-learn, niente da scaricare):

```bash
uv run python -m benchmarks.make_general      # scrive benchmarks/data/general/{diabetes,wine}.csv
uv run python cli.py run --data benchmarks/data/general/wine.csv \
  --goal "Prevedi la varietà del vino (colonna cultivar, tre classi)."
uv run python cli.py run --data benchmarks/data/general/diabetes.csv \
  --goal "Prevedi la progressione della malattia a un anno (colonna progression)."
```

## Più tabelle (per esempio clienti e ordini)

L'analisi vuole **una riga per ciò che vuoi prevedere**: se prevedi l'abbandono dei clienti, una riga per
cliente. Se i dati stanno in più file, per esempio `clienti.csv` (una riga per cliente, con il target) e
`ordini.csv` (tante righe per cliente), prima li unisci. Il programma propone come si collegano, con il
motivo di ogni scelta; tu controlli e confermi.

**Dalla pagina** (`make ui` o il doppio clic): «Hai più tabelle?» → **Unisci più tabelle**. Carichi le tabelle
(o ne scrivi il percorso). Al passo dopo i menu sono già compilati con chiavi e date proposte, ciascuna con il
suo motivo, e sotto c'è l'anteprima: righe escluse, colonne nuove, le prime 5 righe. Nessun file si scrive
finché non premi **Usa questa tabella**; poi **Avvia l'analisi**. Con la data della previsione la pagina
propone anche lo split nel tempo.

**Dal Terminale:** con i CSV nella stessa cartella, prima la tabella con una riga per entità,

```bash
uv run python cli.py join cartella/clienti.csv cartella/ordini.csv
```

scrive `cartella/unione.yaml` con le chiavi e le date proposte, ciascuna con il suo motivo, e mostra
l'anteprima; dove il programma non è sicuro scrive `DA SCEGLIERE`. `--spec unione.yaml --preview` rifà
l'anteprima dopo una modifica. Oppure lo scrivi tu:

```yaml
entities: clienti.csv   # la tabella con una riga per entità e il target
key: id_cliente         # la sua chiave
time: data_rif          # facoltativo: il momento in cui fai la previsione
children:
  - file: ordini.csv
    key: id_cliente     # la colonna di ordini.csv che punta a clienti.id_cliente
    time: data_ordine   # facoltativo: contano solo gli ordini precedenti a data_rif
```

```bash
uv run python cli.py join --spec cartella/unione.yaml --out cartella/tabella.csv
```

Il programma controlla che `id_cliente` sia unico in `clienti.csv`, che le chiavi abbiano lo stesso tipo,
che quasi tutti gli ordini trovino il loro cliente e che alla fine resti una riga per cliente; se qualcosa
non torna si ferma e dice cosa. Poi riassume gli ordini di ogni cliente: quanti, somma, media, minimo e
massimo di ogni colonna numerica, quanti valori diversi di ogni colonna di testo. Se invece una tabella ha al più
una riga per cliente (per esempio un profilo o un'anagrafica), le sue colonne arrivano così come sono, testo
compreso, con `<file>_n` = 0 o 1 per dire chi ha una riga (unione 1 a 1). Scrive `tabella.csv`, su cui
lanci l'analisi di sempre (`run` o la pagina), e `tabella.join.json`, il rapporto che il report cita.

**Perché il tempo conta.** Un ordine fatto *dopo* il momento della previsione (per esempio una disdetta) contiene
già la risposta: con `time` delle due tabelle restano fuori; senza, il report avverte che il risultato può essere
ottimistico. Più livelli (pagamenti → ordini → clienti) si fanno in due passaggi: prima unisci i pagamenti
agli ordini, poi gli ordini ai clienti.

**Se hai già unito a mano** (una riga per ordine con il target del cliente), lo stesso cliente finisce sia
nel train sia nel test e il risultato è ottimistico: il report lo segnala ("righe ripetute per la stessa
entità"); dichiara `group_column: id_cliente` oppure rifai l'unione con `join`.

## Leggere il risultato

- **Il riassunto** in fondo all'output: esito, metrica sul test con intervallo di confidenza, baseline,
  soglia, modello scelto.
- **Il report** `runs/<id>/artifacts/report.html`: apri il file nel browser. Contiene risposta, risultati,
  dati, verifiche fatte e limiti.
- **Tutto il lavoro** in `runs/<id>/`: gli script eseguiti (`scripts/`), i dati preparati con la colonna
  `split` (`artifacts/clean.parquet`), le metriche (`artifacts/metrics.json`), il registro di ogni
  passo (`events.jsonl`). Puoi rieseguire gli script per verificare i numeri.

I tre esiti possibili:

| Esito | Cosa vuol dire |
|---|---|
| **approvato** | il modello supera la baseline e tutte le verifiche automatiche |
| **non convergente** | dopo i tentativi di correzione non c'è un modello utile: spesso i dati non contengono segnale. È un risultato, non un errore |
| **dati non accettati** | l'ingresso si è fermato su un'ambiguità: il riassunto dice cosa dichiarare con `--spec` |
| **interrotto** | un agente non è riuscito a finire; il riassunto dice dove e il comando per riprendere: `uv run python cli.py resume --run runs/<id>` |

Le verifiche automatiche, sempre attive: split tra train e test senza righe in comune, colonne che
contengono quasi la risposta (leakage), baseline, modello scelto con la validazione incrociata e non
sul test, test coerente con la validazione, numeri del report uguali a quelli calcolati.

## Opzioni

| Opzione | Effetto |
|---|---|
| `--spec FILE.yaml` | dichiarazioni sui dati: codifica, separatori, mancanti, colonne escluse, formato delle date |
| `--with-evaluator` | aggiunge un quinto agente che rilegge il lavoro (solo per due classi; più lento, di solito non necessario: vedi `docs/decisions.md`) |
| `--runs-dir CARTELLA` | dove salvare i run (default `runs/`) |
| `--open` | a fine run apre il report nel browser |

## Usare un altro server o modello

Dalla pagina locale: **Cambia** accanto al nome del modello, scegli il **fornitore** (Unsloth Studio,
Ollama o LM Studio sul tuo computer; Anthropic, OpenAI, Google Gemini, DeepSeek, Qwen, Kimi, GLM o NVIDIA
con una chiave; oppure un altro server compatibile OpenAI, di cui scrivi l'indirizzo), il nome del modello
e la chiave, poi **Salva e verifica**: scrive le righe `KDD_*` di `.env` e fa gli stessi controlli di
`make doctor`. L'indirizzo del servizio lo mette il programma; la chiave di un fornitore viene tolta se
passi a un altro, così non arriva mai a un servizio diverso. Claude usa l'API nativa di Anthropic (SDK
ufficiale), gli altri il formato compatibile OpenAI.

Oppure a mano: copia `.env.example` in `.env` e togli il `#` dalle righe che ti servono:

```bash
cp .env.example .env
```

- `KDD_BASE_URL`: indirizzo del server, es. `http://127.0.0.1:11434/v1` per Ollama;
- `KDD_MODEL`: nome esatto del modello come lo espone il server;
- `KDD_API_KEY`: solo se il server chiede una chiave;
- `KDD_PROVIDER=anthropic`: Claude con l'API di Anthropic (l'indirizzo non serve);
- `KDD_MAX_TOKENS_FIELD=max_completion_tokens` e `KDD_TEMPERATURE=none`: per i modelli recenti di OpenAI;
- `KDD_EXTRA_BODY`: opzioni extra della richiesta in JSON (quella di default spegne il ragionamento di
  Gemma, che altrimenti riempie il contesto); con un server che non la accetta metti `{}`.

`.env` lo legge il programma da solo (solo le righe `KDD_*`) ed è ignorato da git. **Le chiavi vanno solo in `.env`, mai in
`.env.example`**, che è versionato.

Gli esiti dei benchmark sono misurati solo con Gemma in locale e con Nemotron via NVIDIA: con un altro
fornitore il collegamento è verificato, il comportamento degli agenti no (vedi sotto).

Il progetto è provato con Gemma in locale e con `nvidia/nemotron-3-ultra-550b-a55b` via API NVIDIA
(`KDD_BASE_URL=https://integrate.api.nvidia.com/v1`, `KDD_EXTRA_BODY={}`): stessi esiti sui benchmark. Con un
servizio remoto i dati escono dal computer (usalo solo con dati pubblici o anonimizzati) e i piani gratuiti hanno
limiti di richieste: se il servizio smette di rispondere il run si ferma e si riprende con `resume`. Con un altro
modello verifica i risultati (`make bench-pipeline` misura il comportamento su dati con difetti noti).

## Dati personali

All'ingresso il codice cerca le colonne con dati personali e le toglie prima che le veda qualunque
agente o modello, locale o in cloud:

- **dai soli valori**: codice fiscale (anche omocodico), partita IVA, IBAN, numero di carta, con la cifra
  di controllo verificata; email;
- **dal nome della colonna e dai valori**: telefono, nome e cognome, indirizzo, targa (per esempio una
  colonna `telefono` con numeri di telefono; gli stessi numeri in `misura` restano).

Se la colonna personale è la colonna dei gruppi (`group_column`), invece di toglierla ogni valore diventa
uno pseudonimo (`p_` e 16 caratteri), con una chiave creata per quel run e mai salvata: lo split per
gruppi funziona, il valore vero non c'è più. Il report ha la sezione "Dati personali": quali colonne,
come sono state riconosciute e cosa ne è stato fatto, mai i valori.

Due dichiarazioni, nel file `--spec` o nella pagina:

```yaml
pii_mask: [medico_curante]   # altri dati personali che il codice non riconosce
pii_keep: [codice_articolo]  # non sono dati personali: solo con un modello su questo computer
```

Con un modello in cloud, dopo l'ingresso il run si ferma e mostra cosa è stato tolto, generalizzato e cosa resta, prima di inviare qualsiasi cosa: prosegui con `cli.py resume --run runs/<id> --confirm-pii` o con il pulsante "Conferma e continua" della pagina (`--confirm-pii` già su `run` conferma subito, per gli script). Nomi di persona sono riconosciuti anche in colonne dal nome qualunque, se nome e cognome sono tra i più comuni; se CAP ed età o sesso insieme rendono riconoscibile qualcuno (meno di 5 righe con la stessa combinazione), età e CAP vengono generalizzati e, se non basta, tolti in quelle righe. Con un modello in cloud `pii_keep` ferma il run prima che parta. Limiti: i nomi rari, o scritti senza cognome, non vengono riconosciuti (usa `pii_mask`); senza un
CAP età e sesso restano, e il report li elenca; lo pseudonimo è pseudonimizzazione, non
anonimizzazione, quindi per il GDPR i dati restano personali. I file caricati dalla pagina restano in
`runs/ui/` sul tuo computer.

## Sicurezza e privacy

- **Locale**: i dati non escono dal computer, se usi un server locale; con un server remoto
  `make doctor` e ogni run lo dicono prima di partire.
- **Dati in sola lettura**: il tuo CSV non viene mai modificato; nel run entra la tabella canonica, senza
  i dati personali riconosciuti (sezione "Dati personali").
- **Codice generato in sandbox**: gli script degli agenti non hanno rete, leggono e scrivono solo dentro
  il run, non vedono le tue variabili d'ambiente né `.env`, non possono avviare altri programmi né
  usare i servizi di sistema (appunti, apertura di URL e app).
- **Pagina locale** (`cli.py ui`): ascolta solo su 127.0.0.1 a una porta casuale, risponde solo con il
  token dell'indirizzo stampato all'avvio e solo se il browser la chiama con quell'indirizzo; un run alla
  volta; serve solo file sotto `runs/`; nessuno script e nessuna risorsa esterna nelle pagine. I file
  caricati restano in `runs/ui/`.
- **Limiti della sandbox**: non è un container; la memoria non è limitata; nomi e dimensioni dei file
  restano visibili. Non usarla su dati o macchine in cui questo non è accettabile.

## Limiti da conoscere

- Il controllo del leakage è statistico e ha due parti. Una colonna che da sola contiene quasi la
  risposta ferma il passo; una o due colonne che reggono da sole gran parte del risultato (anche solo
  insieme, come un rapporto) danno un'avvertenza nel report con la domanda "erano note prima
  dell'esito?". Il codice non distingue un leakage da un segnale vero e forte: lo sa solo chi conosce i
  dati. La seconda parte usa un modello ad alberi su un campione: un leakage che emerge solo con tutte
  le righe può sfuggire. Chiediti sempre se ogni colonna sarebbe nota al momento della decisione.
- Il punto di decisione (sezione "Come usarlo" del report) c'è solo per la classificazione a due classi.
  Con lo split nel tempo, una soglia scelta sul passato vale meno sul futuro se la prevalenza cambia: il
  report lo segnala quando cambia di oltre il 20%.
- Un modello locale piccolo può sbagliare o fermarsi: per questo i numeri li produce il codice e le
  verifiche sono deterministiche. Un esito "approvato" dice che il lavoro è corretto nei modi che il
  codice sa controllare, non che il modello sia adatto al tuo scopo.
- Con poche righe l'intervallo sul test è largo: leggilo sempre.

## Per chi sviluppa

```bash
make check            # ruff e test (nessuna chiamata al modello)
make bench-pipeline   # pipeline su dati con difetti piantati (Gemma, ~11 min)
make bench-general    # diabetes e wine contro riferimenti fatti a mano (~6 min)
make bench-real       # CSV sporchi e ambigui: gestiti, oppure rifiutati e poi dichiarati (~35 min)
make bench-public     # Adult e Bank Marketing di UCI dal file originale (~12 min)
make bench-relational # clienti e ordini uniti con join, e la stessa tabella unita a mano (~7 min)
make bench-hidden     # leakage nascosto: una coppia di colonne, una colonna aggiornata dopo l'esito (~5 min)
```

Piano e architettura: [docs/PLAN.md](docs/PLAN.md). Storia e risultati: [docs/REPORT.md](docs/REPORT.md).
Decisioni con motivazioni: [docs/decisions.md](docs/decisions.md). Convenzioni: [CLAUDE.md](CLAUDE.md).
