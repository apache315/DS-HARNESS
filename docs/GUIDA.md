# Guida di kdd-agents

Il [README](../README.md) basta per la prima analisi. Qui c'è il resto: cosa fa il programma con il tuo file,
come dichiarare ciò che non può indovinare, più tabelle, dati personali, altri modelli, sicurezza e limiti.

- [L'app passo per passo](#lapp-passo-per-passo)
- [Dalla riga di comando](#dalla-riga-di-comando)
- [La pagina nel browser](#la-pagina-nel-browser)
- [Cosa succede al tuo file](#cosa-succede-al-tuo-file)
- [Le dichiarazioni (`--spec`)](#le-dichiarazioni---spec)
- [Più tabelle](#più-tabelle-per-esempio-clienti-e-ordini)
- [Leggere il risultato](#leggere-il-risultato)
- [Dati personali](#dati-personali)
- [Usare un altro server o modello](#usare-un-altro-server-o-modello)
- [Sicurezza e privacy](#sicurezza-e-privacy)
- [Limiti da conoscere](#limiti-da-conoscere)

## L'app passo per passo

`uv run python cli.py` apre l'app a schermo intero. Il menu si usa con le frecce e Invio; chi preferisce scrive
i comandi (`/` porta nella casella in basso, Tab completa, `/aiuto` li elenca).

**Nuova analisi** fa una domanda per volta. Esc torna indietro tenendo le scelte.

1. **Il file.** I CSV delle cartelle note, oppure un percorso scritto a mano.
2. **La colonna da prevedere.** Accanto a ogni colonna un riassunto: per una classe i valori con i conteggi,
   per un numero minimo e massimo. Delle colonne con dati personali o con molti valori diversi l'app dice solo
   quanti valori hanno, mai quali.
3. **Il caso da trovare** (solo con due classi): per esempio `bad` in una colonna `good`/`bad`.
4. **Le colonne note solo dopo l'esito.** L'app mostra le otto colonne più legate a ciò che vuoi prevedere,
   ciascuna con la sua misura, e chiede quali si conoscono solo *dopo* l'esito. Invio segna o toglie il segno.
   Esempio: in un archivio di prestiti, "giorni di ritardo nel rimborso" si sa solo dopo che il prestito è
   andato male. Le colonne segnate non arrivano mai al modello; le altre restano, confermate come note prima.
   Il report elenca le une e le altre.
5. **Il risultato minimo**, facoltativo: per esempio 0.75 di ROC-AUC. Senza, il modello si giudica rispetto
   alla baseline.
6. **Come scegliere a chi dare l'allarme** (solo con due classi): il massimo F1, oppure i costi di un falso
   allarme e di un caso mancato.
7. **Dichiarazioni facoltative:** la colonna del tempo (split nel tempo), la colonna dei gruppi (lo stesso
   cliente non finisce sia nel train sia nel test), le colonne da escludere.

Alla fine c'è l'obiettivo scritto per intero, che puoi modificare, e "Avvia l'analisi". Se il file non si legge,
l'obiettivo si scrive a mano e l'ingresso del run dirà cosa dichiarare.

**Durante il run** l'app scrive una riga per ogni fase, tool e script che finisce. Sopra la casella c'è chi sta
lavorando ("Data Engineer pensa… 12 s · step 3 di 25") o quale script gira nella sandbox. Alla fine compare la
scheda del risultato (metrica con l'intervallo, baseline, soglia, modello, tempi) con un menu: Apri il report,
File dell'analisi, Guarda l'ufficio (gli omini al lavoro, nel browser), Nuova analisi.

| Tasto o comando | Cosa fa |
|---|---|
| `ctrl-c` o `/stop` | chiede se fermare il run |
| `ctrl-d` o `/esci` | chiude l'app; il run continua e lo ritrovi in Analisi passate ("Segui il run") o con `cli.py watch runs/<id>` |
| `/report` | apre il report nel browser |
| `/file` | i file del run, con l'anteprima (delle tabelle solo nome e dimensione) |
| `/web` | l'ufficio con gli omini nel browser |
| `/modello` | cambia modello o fornitore |
| `/controlla` | rifà i controlli di `make doctor` |

Con un modello remoto, prima di inviare qualsiasi cosa l'app mostra cosa è stato tolto o generalizzato e chiede
"Confermi?" (sezione [Dati personali](#dati-personali)).

**Analisi passate** elenca le tue analisi dalla più recente (i benchmark su richiesta), con i file, l'anteprima e
il report. **Modello** sceglie fornitore e modello e li salva in `.env` (sezione
[Usare un altro server o modello](#usare-un-altro-server-o-modello)).

## Dalla riga di comando

Lo stesso run, senza domande:

```bash
uv run python cli.py run --data percorso/del/tuo.csv \
  --goal "Prevedi se il cliente abbandona (colonna churn = yes). Soglia 0.75."
```

In un terminale si apre l'app su quel run; con `--no-live`, o in una pipe, resta il solo riepilogo finale. Senza
argomenti (`cli.py run`) apre l'app su Nuova analisi.

Come scrivere l'obiettivo (`--goal`):

- **nomina la colonna da prevedere** con il nome esatto che ha nel CSV;
- con due classi, **di' qual è il caso che ti interessa** (`churn = yes`, `class = bad`);
- se hai un **risultato minimo**, scrivilo ("soglia 0.75"); il codice tiene nel brief solo i numeri che hai
  scritto, e senza soglia il modello si giudica sulla baseline;
- per **scegliere a chi dare l'allarme**: "scegli la soglia che massimizza F1", oppure i costi ("un falso
  allarme costa 5, un caso mancato 50");
- la metrica non serve indicarla: la fissa il tipo di problema (ROC-AUC, F1 macro, R²).

| Opzione | Effetto |
|---|---|
| `--spec FILE.yaml` | le dichiarazioni sui dati (sezione dopo) |
| `--confirm-pii` | con un modello remoto, conferma subito il mascheramento (per gli script) |
| `--with-evaluator` | un quinto agente che rilegge il lavoro (solo due classi; più lento e di solito inutile: vedi [decisions.md](decisions.md)) |
| `--runs-dir CARTELLA` | dove salvare i run (default `runs/`) |
| `--open` | a fine run apre il report nel browser |
| `--no-live` | niente app: solo il riepilogo finale |

Altri comandi:

```bash
uv run python cli.py resume --run runs/<id>   # riprende dall'ultima fase valida
uv run python cli.py watch runs/<id>          # l'app su un run in corso o finito
uv run python cli.py doctor                   # come make doctor
```

Esempi con dati pubblici, inclusi in scikit-learn (niente da scaricare):

```bash
uv run python -m benchmarks.make_general      # scrive benchmarks/data/general/{diabetes,wine}.csv
uv run python cli.py run --data benchmarks/data/general/wine.csv \
  --goal "Prevedi la varietà del vino (colonna cultivar, tre classi)."
uv run python cli.py run --data benchmarks/data/general/diabetes.csv \
  --goal "Prevedi la progressione della malattia a un anno (colonna progression)."
```

## La pagina nel browser

Per chi non vuole il terminale: doppio clic su **`Avvia kdd-agents.command`** nella cartella del progetto (si può
trascinare nel Dock), oppure `make ui`. Si apre il browser su una pagina servita solo a questo computer, attiva
finché è aperta la finestra del Terminale.

Carichi il CSV (fino a 200 MB) o ne scrivi il percorso, scrivi cosa vuoi prevedere e, se servono, le
dichiarazioni. La pagina segue l'analisi fase per fase: il profilo dei dati appena è pronto, la causa se
l'ingresso si ferma (con il modulo per rilanciare con la dichiarazione mancante), alla fine il risultato, il
report e l'ufficio con gli omini. Da **Cambia**, accanto al nome del modello, scegli server, modello e chiave e li
verifichi prima di partire. Il run è lo stesso di `cli.py run`; la pagina non ha la domanda sulle colonne note
dopo l'esito, che si dichiarano con `after_outcome` nel file `--spec`.

## Cosa succede al tuo file

Prima che parta qualunque agente, il codice legge il file e lo rende uniforme, senza indovinare:

- **gestisce** i casi noti e non ambigui: separatore `;` o tab, BOM, numeri come `1.234,5` o `12 €`, mancanti
  scritti `?`, `n.d.`, `-` in una colonna numerica;
- **toglie e dichiara** le colonne che non servono: costanti, vuote, date, testo con quasi tutti i valori diversi
  (codici, note), dati personali, colonne che hai segnato come note solo dopo l'esito, contatori di riga (interi
  che crescono di 1 a ogni riga: dicono solo la posizione nel file);
- **segnala senza toccare** ciò che solo tu puoi giudicare: valori come `-999`, interi tutti diversi (forse un
  identificativo), righe duplicate, un file già in ordine di una colonna numerica (se è il tempo, dichiarala come
  `time_column`: con lo split casuale il risultato può essere ottimista);
- **si ferma** con la causa e il rimedio quando un'ambiguità cambierebbe i risultati: codifica non UTF-8, `1.169`
  che può valere 1,169 o 1169, una colonna quasi tutta numerica con qualche valore strano, righe con un numero
  diverso di colonne. Nessun agente parte.

Nel run entra solo questa tabella canonica; l'originale resta dove l'hai messo, e nel run ci sono il suo nome e lo
sha256. Cosa è stato fatto è in `ingest.json` e nel report.

Limiti: file fino a 2 GB e 2.000 colonne, almeno 30 righe, un solo file (più file si uniscono prima, sezione
[Più tabelle](#più-tabelle-per-esempio-clienti-e-ordini)). Fino a 200.000 righe si usano tutte; oltre, l'analisi
si fa su un campione casuale di 200.000 righe, sempre lo stesso per lo stesso file, dichiarato nel report. Uno
script degli agenti che supera 4 GB di memoria viene fermato.

## Le dichiarazioni (`--spec`)

Ciò che il codice non può sapere lo dichiari in un file YAML e rilanci con `--spec`. Tutte le righe sono
facoltative:

```yaml
encoding: cp1252          # codifica del file (Excel su Windows)
delimiter: ";"            # separatore, se ambiguo
decimal: ","              # separatore dei decimali, se ambiguo
na_values: ["unknown", "-999"]   # altri modi in cui il file scrive un valore mancante
date_format: "%d/%m/%Y"   # formato delle date, se ambiguo
exclude: [customer_id]    # colonne da non usare
time_column: data_rif     # split nel tempo: il test è il periodo più recente
group_column: id_cliente  # le righe dello stesso gruppo stanno tutte nel train o tutte nel test
after_outcome: [giorni_ritardo]   # note solo dopo l'esito: mai al modello
known_before: [eta, importo]      # note prima dell'esito: confermate, il report le elenca
pii_mask: [medico]        # altri dati personali da togliere
pii_keep: [codice_articolo]       # non sono dati personali (solo con un modello locale)
```

Il programma rifiuta le dichiarazioni incoerenti: due split insieme (`time_column` e `group_column`), una colonna
sia in `after_outcome` sia in `known_before`, la colonna del tempo anche tra quelle escluse. Un nome che non esiste nel file ferma l'ingresso.

## Più tabelle (per esempio clienti e ordini)

L'analisi vuole **una riga per ciò che vuoi prevedere**: se prevedi l'abbandono dei clienti, una riga per
cliente. Se i dati stanno in più file, per esempio `clienti.csv` (una riga per cliente, con il target) e
`ordini.csv` (tante righe per cliente), prima li unisci. Il programma propone come si collegano, con il motivo di
ogni scelta; tu controlli e confermi.

**Dalla pagina:** «Hai più tabelle?» → **Unisci più tabelle**. Carichi le tabelle o ne scrivi il percorso. Al
passo dopo i menu sono già compilati con chiavi e date proposte, ciascuna con il suo motivo, e sotto c'è
l'anteprima: righe escluse, colonne nuove, le prime 5 righe. Nessun file si scrive finché non premi **Usa questa
tabella**; poi **Avvia l'analisi**. Con la data della previsione la pagina propone anche lo split nel tempo.

**Dal Terminale:** con i CSV nella stessa cartella, prima la tabella con una riga per entità,

```bash
uv run python cli.py join cartella/clienti.csv cartella/ordini.csv
```

scrive `cartella/unione.yaml` con le chiavi e le date proposte e i loro motivi, e mostra l'anteprima; dove il
programma non è sicuro scrive `DA SCEGLIERE`. `--spec unione.yaml --preview` rifà l'anteprima dopo una modifica.
Oppure lo scrivi tu:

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

Il programma controlla che `id_cliente` sia unico in `clienti.csv`, che le chiavi abbiano lo stesso tipo, che
quasi tutti gli ordini trovino il loro cliente e che alla fine resti una riga per cliente; se qualcosa non torna
si ferma e dice cosa. Poi riassume gli ordini di ogni cliente: quanti, somma, media, minimo e massimo di ogni
colonna numerica, quanti valori diversi di ogni colonna di testo. Una tabella con al più una riga per cliente (un
profilo, un'anagrafica) arriva così com'è, testo compreso, con `<file>_n` = 0 o 1 per dire chi ha una riga. Scrive
`tabella.csv`, su cui lanci l'analisi di sempre, e `tabella.join.json`, il rapporto che il report cita.

**Perché il tempo conta.** Un ordine fatto *dopo* il momento della previsione (per esempio una disdetta) contiene
già la risposta: con `time` delle due tabelle resta fuori; senza, il report avverte che il risultato può essere
ottimistico. Più livelli (pagamenti → ordini → clienti) si fanno in due passaggi: prima i pagamenti negli ordini,
poi gli ordini nei clienti.

**Se hai già unito a mano** (una riga per ordine con il target del cliente), lo stesso cliente finisce sia nel
train sia nel test e il risultato è ottimistico. Il report lo segnala ("righe ripetute per la stessa entità"):
dichiara `group_column: id_cliente` oppure rifai l'unione con `join`.

## Leggere il risultato

- **La scheda finale** nell'app (o il riepilogo con `--no-live`): esito, metrica sul test con l'intervallo di
  confidenza, baseline, soglia, modello scelto.
- **Il report** `runs/<id>/artifacts/report.html`: risposta, risultati, "Come ho lavorato" (le scelte di metodo
  e il perché: modelli confrontati, classi sbilanciate, validazione ripetuta con pochi dati, valori lontanissimi),
  dati, colonne tolte e perché, verifiche fatte, limiti; con due classi anche "Come usarlo", il punto di decisione.
- **Tutto il lavoro** in `runs/<id>/`: gli script eseguiti (`scripts/`), i dati preparati con la colonna `split`
  (`artifacts/clean.parquet`), le metriche (`artifacts/metrics.json`), il registro di ogni passo
  (`events.jsonl`). Puoi rieseguire gli script per verificare i numeri.

Come leggere i numeri:

- **L'intervallo** (IC95%) dice quanto è incerto il risultato sul test. Se contiene la soglia, l'esito è "non
  conclusivo": con più dati potrebbe andare sopra o sotto.
- **La baseline** è il risultato di chi non guarda i dati (la classe più frequente, la media). Un modello che non
  la supera non serve.
- **Le avvertenze** nel report sono domande per te, non errori: per esempio "queste colonne reggono da sole gran
  parte del risultato: erano note prima dell'esito?".

Le verifiche automatiche, sempre attive: split tra train e test senza righe in comune, colonne che contengono
quasi la risposta (leakage, da sole o in coppia), baseline, modello scelto con la validazione incrociata e non sul
test, test coerente con la validazione, numeri del report uguali a quelli calcolati, validazione fatta come
l'ha scelta il codice e probabilità non falsate da pesi o ricampionamento.

## Dati personali

All'ingresso il codice cerca le colonne con dati personali e le toglie prima che le veda qualunque agente o
modello, locale o in cloud:

- **dai soli valori**: codice fiscale (anche omocodico), partita IVA, IBAN, numero di carta, con la cifra di
  controllo verificata; email;
- **dal nome della colonna e dai valori**: telefono, nome e cognome, indirizzo, targa (una colonna `telefono` con
  numeri di telefono viene tolta; gli stessi numeri in `misura` restano);
- **nomi di persona in colonne dal nome qualunque**, se nome e cognome sono tra i più comuni;
- **combinazioni riconoscibili**: se CAP ed età o sesso insieme isolano meno di 5 righe, età e CAP vengono
  generalizzati e, se non basta, tolti in quelle righe.

Se la colonna personale è quella dei gruppi (`group_column`), invece di toglierla ogni valore diventa uno
pseudonimo (`p_` e 16 caratteri), con una chiave creata per quel run e mai salvata: lo split per gruppi funziona,
il valore vero non c'è più. Il report ha la sezione "Dati personali": quali colonne, come sono state riconosciute
e cosa ne è stato fatto, mai i valori.

Con un modello in cloud, dopo l'ingresso il run si ferma e mostra cosa è stato tolto, generalizzato e cosa resta,
prima di inviare qualsiasi cosa. Confermi nell'app, con "Conferma e continua" nella pagina, oppure con
`cli.py resume --run runs/<id> --confirm-pii`. Con un modello in cloud `pii_keep` ferma il run prima che parta.

Limiti: i nomi rari, o scritti senza cognome, non vengono riconosciuti (usa `pii_mask`); senza un CAP età e sesso
restano, e il report li elenca; lo pseudonimo è pseudonimizzazione, non anonimizzazione, quindi per il GDPR i dati
restano personali. I file caricati dalla pagina restano in `runs/ui/` sul tuo computer.

## Usare un altro server o modello

Dall'app (**Modello** nel menu) o dalla pagina (**Cambia** accanto al nome del modello): scegli il fornitore
(Unsloth Studio, Ollama o LM Studio sul tuo computer; Anthropic, OpenAI, Google Gemini, DeepSeek, Qwen, Kimi, GLM o
NVIDIA con una chiave; oppure un altro server compatibile OpenAI, di cui scrivi l'indirizzo), il modello e la
chiave. Il programma scrive le righe `KDD_*` di `.env` e fa gli stessi controlli di `make doctor`. L'indirizzo del
servizio lo mette il programma; la chiave di un fornitore viene tolta se passi a un altro, così non arriva mai a un
servizio diverso. Claude usa l'API nativa di Anthropic, gli altri il formato compatibile OpenAI.

Oppure a mano: `cp .env.example .env` e togli il `#` dalle righe che ti servono.

- `KDD_BASE_URL`: indirizzo del server, es. `http://127.0.0.1:11434/v1` per Ollama;
- `KDD_MODEL`: nome esatto del modello come lo espone il server;
- `KDD_API_KEY`: solo se il server chiede una chiave;
- `KDD_PROVIDER=anthropic`: Claude con l'API di Anthropic (l'indirizzo non serve);
- `KDD_MAX_TOKENS_FIELD=max_completion_tokens` e `KDD_TEMPERATURE=none`: per i modelli recenti di OpenAI;
- `KDD_EXTRA_BODY`: opzioni extra della richiesta in JSON (quella di default spegne il ragionamento di Gemma, che
  altrimenti riempie il contesto); con un server che non la accetta metti `{}`.

Il programma legge da `.env` solo le righe `KDD_*`, e git lo ignora. **Le chiavi vanno solo in `.env`, mai in
`.env.example`**, che è versionato.

Il progetto è misurato con Gemma in locale e con Nemotron via API NVIDIA
(`KDD_BASE_URL=https://integrate.api.nvidia.com/v1`, `KDD_EXTRA_BODY={}`): stessi esiti sui benchmark. Con un
altro fornitore il collegamento è verificato, il comportamento degli agenti no: `make bench-pipeline` lo misura su
dati con difetti noti. Con un servizio remoto i dati escono dal computer: usalo solo con dati pubblici o
anonimizzati. I piani gratuiti hanno limiti di richieste: se il servizio smette di rispondere il run si ferma e si
riprende con `resume`.

## Sicurezza e privacy

- **Locale**: con un server locale i dati non escono dal computer; con un server remoto `make doctor`, l'app e
  ogni run lo dicono prima di partire.
- **Dati in sola lettura**: il tuo CSV non viene mai modificato; nel run entra la tabella canonica, senza i dati
  personali riconosciuti.
- **Codice generato in sandbox**: gli script degli agenti non hanno rete, leggono e scrivono solo dentro il run,
  non vedono le tue variabili d'ambiente né `.env`, non possono avviare altri programmi né usare i servizi di
  sistema (appunti, apertura di URL e app).
- **Pagina locale**: ascolta solo su 127.0.0.1 a una porta casuale, risponde solo con il token dell'indirizzo
  stampato all'avvio e solo se il browser la chiama con quell'indirizzo; un run alla volta; serve solo file sotto
  `runs/`; nessuna risorsa esterna nelle pagine.
- **Limiti della sandbox**: non è un container; nomi e dimensioni dei file restano visibili. Non usarla su dati o
  macchine in cui questo non è accettabile.

## Limiti da conoscere

- **Il leakage si controlla con la statistica, e la statistica non basta.** Una colonna che da sola contiene quasi
  la risposta ferma il passo; una o due colonne che reggono da sole gran parte del risultato (anche solo insieme,
  come un rapporto) danno un'avvertenza nel report. Il codice non distingue un leakage da un segnale vero e forte:
  lo sa solo chi conosce i dati. Per questo l'app chiede quali colonne si conoscono solo dopo l'esito, e per
  questo vale sempre la domanda: ogni colonna sarebbe nota al momento della decisione?
- **Il controllo combinato usa un campione.** Un leakage che emerge solo con tutte le righe può sfuggire.
- **Il punto di decisione** c'è solo con due classi. Con lo split nel tempo, una soglia scelta sul passato vale
  meno sul futuro se la prevalenza cambia: il report lo segnala quando cambia di oltre il 20%.
- **Un modello locale piccolo può sbagliare o fermarsi.** Per questo i numeri li produce il codice e le verifiche
  sono deterministiche. "Approvato" dice che il lavoro è corretto nei modi che il codice sa controllare, non che il
  modello sia adatto al tuo scopo.
- **Con poche righe l'intervallo sul test è largo:** leggilo sempre.
- **Solo macOS**, per la sandbox.
