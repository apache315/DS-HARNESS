# R4 · Dati personali: piano

Scritto il 2026-11-17, da approvare. Decisioni dell'utente: il mascheramento è **automatico** (anche con un
fornitore in cloud il run parte, con i dati già mascherati); Rizzo PII **dopo**; ogni scelta pesata su
sicurezza, ottimizzazioni e semplicità; copiare i meccanismi da progetti grandi e collaudati. Risultato
atteso: lo strumento pronto e funzionante (riga di comando, pagina, report, benchmark), non un prototipo.

**Obiettivo.** Nessun dato personale riconosciuto arriva al modello, agli script degli agenti, ai log o al
report. L'analisi resta valida.

**Architettura.** Un modulo `harness/pii.py` riconosce le colonne personali sulle stringhe grezze del CSV,
all'inizio di `ingest._canonical`, prima di qualunque conversione. Ogni colonna riconosciuta viene tolta,
oppure sostituita da uno pseudonimo se è la colonna dei gruppi. L'originale non entra più nel run. Agli
agenti arriva solo l'etichetta dell'azione, come per le altre decisioni dell'ingresso.

**Tecnologie.** Python 3.12, pandas e una sola dipendenza nuova: `python-stdnum` (LGPL-2.1, solo Python,
nessuna dipendenza) per i checksum. Nessun modello di machine learning in R4.

## 1. Da dove passano oggi i dati personali

L'ingresso (R5.2) toglie già le date e le colonne di testo con più della metà dei valori distinti. Nomi,
email e codici fiscali di una tabella con una riga per persona non arrivano quindi agli agenti. Restano
quattro strade, trovate leggendo il codice il 2026-11-17:

| # | Strada | Dove | Esempio |
|---|---|---|---|
| 1 | Copia dell'originale dentro il run | `ingest_run` la mette in `source/`; gli script (sandbox: lettura di tutto il run) e `read_file` la leggono | `pd.read_csv("source/clienti.csv")` |
| 2 | Colonne personali che sopravvivono all'ingresso | testo con valori ripetuti; identificativi che sembrano numeri | codice fiscale ed email in una tabella di transazioni; telefono, P.IVA, carta letti come interi |
| 3 | La colonna dei gruppi | `group_column` resta com'è, perché serve allo split | il codice fiscale come gruppo |
| 4 | Esempi nei messaggi | descrizioni e rifiuti dell'ingresso citano valori; finiscono in `ingest.json` e nel report | "esempi: 'RSSMRA80…'" |

Fuori dal run, e fuori da R4: i file caricati dalla pagina restano in `runs/ui/<id>/` sul computer
dell'utente. Il README lo dirà.

## 2. Come lo fanno i grandi

Letti il 2026-11-17, con le fonti in fondo.

| Progetto | Meccanismo | Cosa copiamo |
|---|---|---|
| Microsoft Presidio (MIT, ~11.900 stelle), modulo `structured` | Analizza i valori di ogni colonna e assegna alla colonna un solo tipo, con la strategia `most_common` o `mixed` e soglia 0,5. Non usa i nomi delle colonne ("in futuro"). Riconoscitori italiani con checksum: `IT_FISCAL_CODE`, `IT_VAT_CODE`. Le parole di contesto alzano il punteggio | Un tipo per colonna; soglia 0,5; il nome della colonna come contesto, senza il quale i tipi deboli (telefono, nome) non bastano |
| AWS Glue, "Detect fields containing PII" | Campione di righe e soglia: una colonna è personale se lo è una quota dei valori campionati. Azioni: oscurare o fare l'hash SHA-256 | Riconoscimento per colonna su un campione, non cella per cella |
| Google Sensitive Data Protection | Trasformazioni: redazione, sostituzione, crypto hash HMAC-SHA-256, bucketing, spostamento delle date. La chiave **transitoria** viene creata al momento e poi buttata: stessi pseudonimi dentro una richiesta, nessun ritorno indietro | Togliere le colonne; pseudonimo HMAC con chiave transitoria per la colonna dei gruppi |
| python-stdnum (LGPL-2.1, ~610 stelle, 2.2 del 2026-01-04) | Validatori puri Python: `it.codicefiscale` (anche omocodici), `it.iva`, IBAN, Luhn | I checksum, invece di riscriverli |

## 3. Implementazioni confrontate

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| **A. Presidio** (analyzer, structured, anonymizer) | Buona sui codici; i nomi dipendono dal NER di spaCy, debole su celle isolate | Analizza tutte le righe per impostazione; spaCy più un modello linguistico, centinaia di MB | Tre pacchetti e una configurazione NLP per fare poco più che checksum | Scartata |
| **B. Regole per colonna più python-stdnum** | Checksum collaudati; tipi deboli solo con il nome della colonna; deterministica e testabile | Campione di ≤1.000 valori distinti per colonna: sotto il secondo | Un modulo di ~200 righe e una dipendenza piccola | **Scelta** |
| C. Regole e checksum scritti da noi | Rischio di sbagliare i casi limite (omocodici del codice fiscale) | Come B | Nessuna dipendenza, ma ~60 righe di algoritmi da mantenere | Riserva, se la dipendenza non viene approvata |
| D. Modello per cella (Rizzo PII, GLiNER) | Migliore sul testo libero | ~1,2 GB e `torch`; secondi per migliaia di celle | Dipendenza pesante | R4.5, dopo: vedi sotto |

Perché Rizzo può aspettare: il testo libero (note, descrizioni) ha quasi sempre più della metà dei valori
distinti e l'ingresso già lo toglie. Rizzo servirà quando il testo diventerà una feature, oppure per
riconoscere nomi di persona in colonne dal nome qualunque (limite dichiarato al punto 6).

## 4. Il progetto scelto

**Dove.** In `ingest._canonical`, subito dopo il controllo delle colonne dichiarate, sulle stringhe grezze
lette con `dtype=str`. Gli zeri iniziali e gli spazi di P.IVA e telefoni sono ancora lì, e nessun
messaggio successivo può citare un valore di una colonna mascherata (strada 4).

**Riconoscimento.** Per ogni colonna si prende un campione di al più `SAMPLE = 1000` valori distinti non
mancanti (seed 0). `share` è la quota del campione che passa il validatore del tipo.

| Tipo | Riconosciuto da | Validatore dei valori |
|---|---|---|
| `codice_fiscale`, `partita_iva`, `iban`, `carta`, `email` | **solo i valori**: `share ≥ 0,5` | stdnum: `it.codicefiscale`, `it.iva`, `iban`; Luhn con 13-19 cifre; regex dell'email |
| `telefono`, `nome`, `indirizzo`, `targa` | **nome della colonna più valori**: il nome normalizzato è nell'elenco del tipo e `share ≥ 0,5` | telefono: 6-13 cifre con `+39`, spazi o trattini facoltativi; nome: 1-4 parole di lettere; indirizzo: parola di via (via, viale, piazza, corso, street, …) più un numero; targa: `[A-Z]{2}\d{3}[A-Z]{2}` |
| nome di colonna da dato personale, valori non riconosciuti | solo il nome | nessuno: la colonna viene **dichiarata** e non toccata |
| almeno un codice fiscale, IBAN o email validi, `share < 0,5` | i valori | la colonna viene **dichiarata** con il conteggio, senza valori (P.IVA e carte no: un numero a caso passa il loro checksum una volta su dieci) |

Il nome della colonna viene normalizzato: minuscole, accenti tolti, camelCase e separatori diventano `_`.
Poi deve coincidere con un elenco chiuso, per esempio per `nome`: `nome, cognome, nome_cognome,
cognome_nome, nominativo, name, first_name, last_name, surname, full_name, intestatario`, anche con un
ruolo in coda (`_cliente, _paziente, _utente, _dipendente, _titolare, _contatto, _customer, _patient,
_user, _employee`). `nome_prodotto` non coincide, e così deve essere: un elenco chiuso dà meno falsi
positivi di una ricerca per parole. CAP, età e sesso sono quasi-identificatori. Non vengono toccati, ma
il report li elenca (punto 6).

**Azioni.**

| Caso | Azione | Etichetta per gli agenti |
|---|---|---|
| Colonna riconosciuta | tolta dalla tabella (`excluded`) | `dato personale` |
| Colonna riconosciuta ed è `group_column` | ogni valore diventa `p_` + i primi 16 caratteri esadecimali di HMAC-SHA-256 con una chiave di 32 byte da `secrets`, creata nel run e mai scritta (`handled`) | `pseudonimo` |
| Colonna in `pii_mask` (dichiarata dall'utente) | come una colonna riconosciuta | `dato personale` |
| Colonna in `pii_keep` | lasciata com'è e dichiarata nel report; **con un server remoto il run non parte** | — |

La ripresa (`resume`) non ha bisogno della chiave, perché la tabella pseudonimizzata è già in `input/`.
Run diversi danno pseudonimi diversi: non si possono collegare tra loro.

**L'originale fuori dal run.** `ingest_run` non copia più l'originale in `source/`: restano lo sha256 e il
nome in `ingest.json` e nel manifest. L'originale resta dove l'utente lo tiene. Questo cambia una
decisione di R5.2 (la tracciabilità basta con lo sha256) e va in `decisions.md`.

**Il target.** Se l'obiettivo chiede di prevedere una colonna mascherata, la verifica del brief si ferma
con un messaggio chiaro: è un dato personale, scegli un'altra colonna oppure usa `pii_keep` con un
server locale.

**Report.** Una sezione "Dati personali" dice per ogni colonna il tipo, l'azione e la prova (valori, nome
e valori, nome), mai i valori. Aggiunge una frase fissa: lo pseudonimo è pseudonimizzazione, non
anonimizzazione, quindi per il GDPR i dati restano personali. Se non trova nulla lo dice, con un
rimando ai limiti.

## 4b. Rinforzi approvati il 2026-11-18 (KDD-8, KDD-9, KDD-10)

Tre casi avevano fiducia bassa. L'utente li ha approvati dentro R4, prima della regressione.

**Nomi in colonne dal nome qualunque (KDD-8).**
- **L'elenco:** un elenco chiuso dei nomi e dei cognomi italiani più comuni, scritto a mano in
  `harness/pii_names.py`. Niente download e niente licenze; la copertura è limitata.
- **La regola:** una colonna di testo è `nome` se almeno metà delle righe (`MIN_SHARE`) contiene un
  nome **e** un cognome dell'elenco in due parole diverse.
- **Perché tutti e due:** con uno solo, colonne come una città (`Marino`) o un colore (`Rosa`)
  passerebbero.
- **Sicurezza:** se il valore è un indirizzo con nome e cognome (`Via Giuseppe Verdi 3`), la colonna
  viene tolta lo stesso, come dato personale.

**Combinazioni rare (KDD-9).** Metodo del k-anonimato, con k = 5 (`K_ANON`).
- **Quando:** il controllo parte solo se c'è un CAP **e** almeno un altro quasi-identificatore
  (età o sesso).
- **Perché solo con il CAP:** senza un dato geografico, età e sesso da soli identificano di rado. Con
  CAP, data di nascita e sesso, invece, Sweeney (2000) ha mostrato che si identifica la maggior parte
  delle persone. Così Adult, credit-g e diabetes, che non hanno un CAP, restano come sono.
- **Cosa si fa:** si contano le righe la cui combinazione compare meno di k volte. Se ce ne sono:
  1. età in fasce di 5 anni (il limite inferiore della fascia, quindi resta un numero) e CAP alle
     prime 3 cifre;
  2. se non basta, fasce di 10 anni e CAP alle prime 2 cifre;
  3. se ancora non basta, il report lo dichiara con il conteggio delle righe.
- L'età si generalizza solo se è un intero tra 0 e 120.
- Si fa sempre, anche con un modello locale: il report e gli artefatti possono essere condivisi.

**Conferma prima del cloud (KDD-10).**
- **La pausa:** con un modello remoto (`preflight.remote_server()`), `cli.py run` si ferma dopo
  l'ingresso con stato `awaiting_confirmation`, prima di qualsiasi chiamata al modello.
- **Cosa mostra:** la sezione "Dati personali" (cosa è tolto, pseudonimizzato, generalizzato e cosa
  resta) e il comando per proseguire, `cli.py resume --run <id> --confirm-pii`.
- **Conferma in anticipo:** `--confirm-pii` già su `run` conferma subito; serve agli script.
- **Nella pagina:** la stessa sezione e il pulsante "Conferma e continua", che lancia la ripresa.
- **Con un modello locale** non cambia niente. I benchmark chiamano l'orchestratore direttamente e
  non si fermano.

**Criteri in più.**
- Una colonna `medico_curante` di nomi finti viene tolta.
- Nessun falso positivo sui CSV dei benchmark.
- Una combinazione CAP + età unica piantata non resta sotto k.
- Con un server remoto e senza conferma, il modello riceve 0 chiamate.

## 5. Criteri di accettazione

1. **Riconoscimento.** Su `pii_synth` e `pii_group` vengono mascherate tutte le 10 colonne personali
   piantate (il CAP è solo elencato) e nessuna delle esche della sezione 7.
2. **Nessun falso positivo.** Nessuna colonna mascherata su tutti i dataset dei benchmark esistenti
   (`bench`, `general`, `real`, `public`, `relational`).
3. **Nessuna fuga.** In 2 run con Gemma per ciascuno dei due dataset, nessun valore piantato compare in
   nessun file del run: `events.jsonl` (cioè tutto ciò che è andato al modello), artefatti, script,
   `input/`, `ingest.json`, report. Si cerca anche la forma di sole cifre di ogni valore con almeno 6
   cifre.
4. **Analisi valida.** `pii_synth` è approvato con la metrica di test ≥ `ci_low` dello stesso dataset
   senza colonne personali (`pii_clean`). `pii_group` è approvato con lo split per gruppi sugli
   pseudonimi: nessun gruppo sia nel train sia nel test.
5. **Regola del cloud.** `pii_keep` con un server remoto ferma il run prima che parta (test). Con un
   server locale la colonna resta e il report lo dice (test).
6. **L'originale non è nel run.** Nessuna cartella `source/`; un test prova a leggere l'originale da uno
   script nella sandbox e da `read_file`, e non lo trova.
7. **Velocità.** Riconoscimento su 100.000 righe × 50 colonne in ≤ 2 s su questo Mac, misurato una volta
   e scritto in `decisions.md`.
8. **Regressione.** Esiti uguali a R5.7 o migliori: bench 14/14; pipeline 12/12 con token entro +5% di
   46.202; general 4/4; real 32/32 (con `dirty_format_semicolon` risolto da R4.3); public 6/6;
   relational 6/6.
9. `make check` verde.

## 6. Limiti dichiarati (README e report)

- **Nomi in colonne dal nome qualunque.** Per esempio `medico_curante` con nomi ripetuti: senza un nome
  di colonna nell'elenco non vengono riconosciuti. Rimedio: `pii_mask`. Più avanti Rizzo (R4.5).
- **Quasi-identificatori.** CAP, età e sesso restano: insieme possono identificare una persona. Il report
  li elenca; k-anonimato e generalizzazione sono fuori da R4.
- **Nomi delle colonne.** Arrivano al modello; non contengono valori.
- **File caricati dalla pagina.** Restano in `runs/ui/` sul computer dell'utente.
- **Pseudonimizzazione, non anonimizzazione.**

## 7. Fasi e compiti

Vincoli per tutte le fasi:
- Convenzioni di `CLAUDE.md`: ruff 100, identificatori in inglese, testi in italiano, test senza rete.
- Una sola dipendenza nuova, `python-stdnum`, da scaricare con `uv add` **solo dopo il sì dell'utente**.
  Senza il sì si passa alla variante C.
- Nessun modello di machine learning.
- Ogni fase finisce con un commit, il merge su `main` e un tag locale `r4.N`.

Casi limite coperti dai test, perché le persone li incontreranno:
1. **Codici fiscali omocodici, minuscoli o con spazi**: riconosciuti.
2. **Colonna quasi vuota con pochi codici validi**: la quota si calcola sui soli presenti, quindi mascherata.
3. **P.IVA e telefoni con zeri iniziali**: riconosciuti sulle stringhe grezze.
4. **Codice fiscale come `group_column`**: pseudonimo, split per gruppi corretto.
5. **Target mascherato**: arresto con il messaggio del punto 4.
6. **`pii_keep` o `pii_mask` su colonne inesistenti, o la stessa colonna in tutti e due**: arresto con il
   rimedio.

### R4.1 · Riconoscimento e mascheramento nel codice (1-2 sessioni, niente Gemma)

**File.**
- Nuovi: `harness/pii.py`, `tests/test_pii.py`.
- Modificati:
  - `harness/schemas.py`: `PiiFinding`; `IngestReport.pii`; `DataSpec.pii_keep` e `pii_mask`.
  - `harness/ingest.py`: chiamata in `_canonical`; niente `source/` in `ingest_run`.
  - `harness/checks.py`: target mascherato.
  - `harness/report.py`: sezione "Dati personali".
  - `cli.py`: regola del cloud.
  - `tests/test_ingest.py`: le righe 257-260 su `source/` diventano "nessuna copia".
  - `pyproject.toml` e `uv.lock`.

**Interfacce.**
- `PiiFinding(BaseModel)`:
  - `column: str`
  - `kind: Literal["codice_fiscale", "partita_iva", "iban", "carta", "email", "telefono", "nome", "indirizzo", "targa"] | None`
  - `evidence: Literal["valori", "nome e valori", "nome", "utente"]`
  - `share: float`
  - `action: Literal["tolta", "pseudonimo", "dichiarata", "tenuta"]`
- `pii.normalize_name(column: str) -> str`
- `pii.detect(raw: pd.DataFrame, spec: DataSpec) -> list[PiiFinding]`: su `raw` con `dtype=str`.
- `pii.apply(raw: pd.DataFrame, findings: list[PiiFinding], key: bytes) -> pd.DataFrame`: toglie o
  pseudonimizza.
- `pii.pseudonym(value: str, key: bytes) -> str`
- `preflight.remote_server() -> bool`: vero se il fornitore è `anthropic` o se l'host di `KDD_BASE_URL`
  non è in `LOCAL_HOSTS`. Usa la stessa regola di `data_destination`.

**Test** (`tests/test_pii.py`; i valori validi si generano con le funzioni di calcolo del checksum di
stdnum, non si scrivono a mano):
- `test_strong_kinds_are_found_by_values_alone`: una colonna `x1` di codici fiscali validi viene trovata
  come `codice_fiscale` con `evidence == "valori"`; lo stesso per P.IVA, IBAN, carta ed email.
- `test_weak_kinds_need_the_column_name`: 10 cifre in una colonna `telefono` danno `telefono`; le stesse
  cifre in `misura` non danno nulla.
- `test_decoys_are_left_alone`: nessun risultato su `nome_prodotto` (12 categorie), `codice_articolo`
  (interi casuali di 11 cifre, ~10% passa il checksum della P.IVA); una colonna `telefono` con valori sì/no
  viene solo `dichiarata`.
- `test_omocodici_lowercase_and_spaces`, `test_sparse_column_share_counts_present_values`,
  `test_leading_zeros_survive`: i casi limite 1-3.
- `test_group_column_becomes_a_pseudonym`: valori uguali danno pseudonimi uguali, con il formato
  `p_[0-9a-f]{16}`; chiavi diverse danno pseudonimi diversi; nessun valore originale nella tabella.
- `test_ingest_drops_pii_and_never_quotes_values`: dopo `ingest_file` nessun valore piantato compare nella
  tabella, in `report.model_dump_json()` o nelle `Action.description`.
- `test_no_source_copy_in_the_run`: dopo `ingest_run` non c'è `source/`; `read_file` e uno script nella
  sandbox non trovano l'originale.
- `test_masked_target_stops_with_a_clear_message`, `test_pii_keep_refused_with_a_remote_server`,
  `test_pii_keep_and_mask_unknown_or_both_stop`: i casi limite 5-6 e il criterio 5.
- `test_report_lists_findings_without_values`: c'è la sezione "Dati personali" e c'è la frase sulla
  pseudonimizzazione.

**Comando:** `make check`, verde.

### R4.2 · Pagina, riga di comando e README (1 sessione, niente Gemma)

**Pagina e riga di comando.**
- `harness/ui.py` e `ui_pages.py`: due campi nelle dichiarazioni, "Da mascherare in più" (`pii_mask`) e
  "Non sono dati personali" (`pii_keep`), aggiunti a `LIST_FIELDS`.
- Pagina di avanzamento: le colonne mascherate, lette da `ingest.json`, senza valori.
- Con un server remoto il campo `pii_keep` è spiegato ("solo con un modello su questo computer").
- Il rifiuto di `cli.py` arriva alla pagina come gli altri errori.

**README.** Sezione "Dati personali": cosa viene riconosciuto, le due dichiarazioni, i limiti della
sezione 6.

**Test** (`tests/test_ui.py`): il modulo con `pii_mask` arriva in `spec.yaml`; la pagina di avanzamento
mostra le colonne e nessun valore.

### R4.3 · Lo script del profilo compilato nel task (0,5 sessioni)

È la riserva di R5.7.
- Lo schema di `agents/data_engineer.md` diventa `agents/reference/profilo.py`.
- `orchestrator._profile_reference(run) -> str | None` sostituisce `input/NOME.csv` e la riga
  `target, positive, task` con i valori di `brief.json`.
- `_prepare_task` mette lo script nel task come fa con `prepara.py`.
- Il prompt dice "scrivilo così com'è ed eseguilo".

**Test:** lo script compilato contiene il nome del CSV del run e il target; non contiene `NOME`; non
contiene `sep=`.

### R4.4 · Benchmark e regressione (1 sessione e ~2 ore di Gemma)

**Benchmark.**
- `benchmarks/make_pii.py` genera tre dataset, tutti con seed fisso:
  - `pii_synth`: 2.000 righe. Target binario da 4 numeriche e 1 categorica. Contiene nome, cognome,
    codice fiscale (con il 10% di omocodici), email, telefono, IBAN, P.IVA, carta, indirizzo, targa e
    CAP, più le esche dei test.
  - `pii_group`: 6.000 transazioni di 1.500 clienti, con il codice fiscale come `group_column`.
  - `pii_clean`: `pii_synth` senza le colonne personali.
- `benchmarks/run_pii.py` e `make bench-pii` (2 ripetizioni): esito, colonne trovate contro
  `benchmarks/expected_pii/*.json`, ricerca delle fughe del criterio 3 e confronto della metrica del
  criterio 4.
- Lo stesso comando passa `pii.detect` su tutti i CSV di `benchmarks/data/` (criterio 2).

**Regressione completa:** bench, bench-pipeline, bench-general, bench-real, bench-public,
bench-relational, bench-pii, con il criterio 8.

**Chiusura:**
- Esiti in questo file, sezione 8.
- Righe in `decisions.md`: soglie, elenchi dei nomi, niente `source/`, regola del cloud, tempo misurato.
- `PLAN.md`: R4 fatta. `CLAUDE.md`: stato e comandi. Tag `r4.4`.

### R4.5 · Rizzo PII (dopo, non in questo piano)

Si riapre quando il testo libero diventa una feature, oppure quando una persona trova nomi non
riconosciuti in colonne dal nome qualunque. Condizioni:
- dipendenza facoltativa (`uv` group);
- modello scaricato con il sì dell'utente;
- versione fissata (v1.5.0);
- misurato su note con nomi piantati, con gli stessi criteri 1-3.

## 8. Esiti

### R4.1 · fatta il 2026-11-17 (tag `r4.1`)

| Criterio | Esito | Misura |
|---|---|---|
| 1. Riconoscimento (test) | sì | 5 tipi dai soli valori, 4 con nome e valori; omocodici, minuscole, spazi, zeri iniziali, colonne quasi vuote |
| 2. Nessun falso positivo | sì, anticipato | 35 CSV dei benchmark esistenti: nessuna colonna mascherata; solo età e sesso elencati come quasi-identificatori |
| 5. Regola del cloud | sì | `pii_keep` con un server remoto o con Anthropic: `cli.py` si ferma prima di creare il run (test) |
| 6. L'originale non è nel run | sì | niente `source/`; nessun valore piantato in nessun file del run dopo l'ingresso (test) |
| 7. Velocità | sì | 0,42 s su 100.000 righe × 50 colonne |
| 9. `make check` | sì | 580 test |

Scostamenti dal piano, tutti piccoli:
- `PiiFinding.kind` è una stringa e comprende anche `cap`, `eta` e `sesso`. I quasi-identificatori
  vanno solo nel report, non nelle azioni dell'ingresso: altrimenti credit-g e gli altri benchmark
  avrebbero detto agli agenti "forse dato personale" su `age`, cambiando il task di ogni run.
- `remote_server()` sta in `cli.py`, accanto a `server_settings()`; `preflight` espone `is_local()`,
  usato anche da `data_destination`.
- La quota è delle **righe** (valori distinti pesati con la loro frequenza), non dei valori distinti:
  con 5 codici fiscali in 200 note uguali la quota è 2,5%, non 83%.
- Un valore di testo libero con un codice fiscale valido rende la colonna `dichiarata` solo per codice
  fiscale, IBAN ed email.

## Fonti

- Presidio, analisi di dati strutturati: https://presidio.dataprivacystack.org/structured/ e
  `presidio-structured/presidio_structured/analysis_builder.py` in https://github.com/data-privacy-stack/presidio
- Presidio, entità supportate e riconoscitori italiani: https://presidio.dataprivacystack.org/supported_entities/
- AWS Glue, Detect PII: https://docs.aws.amazon.com/glue/latest/dg/detect-PII.html
- Google Sensitive Data Protection, pseudonimizzazione:
  https://docs.cloud.google.com/sensitive-data-protection/docs/pseudonymization
- python-stdnum: https://arthurdejong.org/python-stdnum/
- Rizzo PII: https://huggingface.co/rizzoaiacademy/rizzo-pii-0.3B

### R4.2 · fatta il 2026-11-17 (tag `r4.2`)

- **Modulo:** due campi nelle dichiarazioni, "Altri dati personali da togliere" (`pii_mask`) e "Non sono
  dati personali" (`pii_keep`, "solo con un modello su questo computer").
- **Rifiuto prima del lancio:** con un modello remoto `pii_keep` viene rifiutato dalla pagina stessa
  (400). Non parte nulla e non resta nessuna cartella. La regola è `preflight.remote_server()`, la
  stessa che usa `cli.py`.
- **Pagina di avanzamento:** finché il report non c'è, mostra la sezione "Dati personali" del report
  (`report.privacy`), senza valori. Un test lo verifica con un run vero dalla pagina.
- **README:** sezione "Dati personali". Le frasi su `source/` e sulla copia del CSV sono corrette.
- **Scostamento:** dopo un errore il modulo non torna compilato. È così per tutti i campi già da R5.4,
  e non lo cambio qui.

### R4.3 e rinforzi · fatti il 2026-11-20 (tag `r4.3`)

| Compito | Esito |
|---|---|
| Profilo compilato (KDD-7) | `agents/reference/profilo.py` compilato da `brief.json` e messo nel task di PREPARE prima di `prepara.py`; il prompt non ha più lo schema da adattare |
| Nomi in colonne qualunque (KDD-8) | `harness/pii_names.py`, elenco chiuso; un nome **e** un cognome in metà delle righe. 0 falsi positivi su 35 CSV dei benchmark e sulla tabella IEEE dell'utente (120.000 × 504, 1,7 s) |
| Combinazioni rare (KDD-9) | k = 5 solo con un CAP e un altro quasi-identificatore; fasce d'età di 5 poi 10 anni, CAP a 3 poi 2 cifre, poi soppressione locale delle righe ancora rare (scostamento: il piano diceva solo di dichiararle) |
| Conferma prima del cloud (KDD-10) | Stato `awaiting_confirmation`, `resume --confirm-pii`, pulsante nella pagina; con un modello remoto 0 chiamate prima della conferma (test) |
| Test isolati dal `.env` | `tests/conftest.py`: un fornitore scelto dalla pagina faceva fallire un test anche su main |

`make check`: 593 test.

### R4.4 · fatta il 2026-11-20 (tag `r4.4`): regressione con Gemma

| Benchmark | Esito | R5.7 |
|---|---|---|
| `bench-pii` (nuovo) | 6/6: colonne attese mascherate, nessun valore piantato nei file dei run; `pii_synth` 0,895 (riferimento 0,893 [0,867; 0,917]); `pii_group` 0,961 senza dichiarazione, 0,88-0,90 con `group_column` sugli pseudonimi | — |
| `bench` | 14/14 | 14/14 |
| `bench-pipeline` | 12/12, token medi 46.303 (+0,2%) | 12/12, 46.202 |
| `bench-general` | 4/4 (diabetes R² 0,478; wine F1 1,0) | 4/4 |
| `bench-real` | **32/32**: `dirty_format_semicolon` ora approvato 2/2 | 31/32 |
| `bench-public` | 6/6 (Adult 0,931, Bank 0,945, Bank nel tempo 0,584) | 6/6 |
| `bench-relational` | 6/6 | 6/6 |

In tutto 80 run, 0 fallimenti dell'agente, 0 esiti sbagliati.

**Criteri della sezione 5.**
- 1-4 superati.
- 5 e 6 superati con i test.
- 7: 0,44 s su 100.000 × 50.
- 8: regressione uguale o migliore di R5.7.
- 9: `make check` verde.

**Riserve.**
- I dati personali sono finti: il benchmark prova che il codice fa ciò che è progettato, non quanto riconosce su CSV reali (KDD-49).
- L'elenco dei nomi copre solo i più comuni.
- Rizzo (R4.5) resta per il testo libero.
