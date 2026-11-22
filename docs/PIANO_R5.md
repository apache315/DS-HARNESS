# Piano R5: affidabile su dati reali difficili

2026-11-16 · Proposta per il passo R5, sul codice del commit `2ab33ab`, rivista lo stesso giorno con l'indirizzo
dell'utente (sezione 0). Non è un secondo piano: l'unico piano resta [PLAN.md](PLAN.md); se approvata, R5 entra nella
sua sezione 9. Nessun file del progetto è stato modificato. Le prove sono state eseguite in una cartella temporanea,
senza modello e senza leggere `.env`: gli script di riferimento dei prompt (`profilo.py`, `prepara.py`,
`modello_*.py`) eseguiti in sandbox su CSV sintetici generati da codice, con il brief scritto a mano, più
`check_csv`, `run_checks` e DuckDB. **Approvata il 2026-11-16** con le decisioni della sezione 0.1.

V = verificato con una prova di oggi; I = ipotesi (di solito: cosa farebbe Gemma dopo l'errore, non misurabile senza
modello). **[PROMPT]** = cambia ciò che vede il modello: serve un benchmark con Gemma dopo.

## 0. Indirizzo dell'utente (2026-11-16)

1. **Più CSV:** non ricostruire un sistema di integrazione automatica. Solo chiavi dichiarate dall'utente, unione
   verificata dal codice, aggregazioni con una libreria collaudata, e solo se il costo è basso.
2. **Pulizia:** non deve indovinare. Rileva, gestisce in modo deterministico i casi noti, e per il resto si ferma o
   dichiara nel report.
3. **Data understanding:** una fase nuova, con numeri compatti per gli agenti e grafici e tabelle generati dal codice
   per il report.
4. **Ordine:** data understanding, CSV sporchi, sbilanciamento e tempo, interfaccia locale, più CSV.

Cosa è cambiato rispetto alla prima stesura: la fase di data understanding apre il piano; dall'ingresso sono tolte
tutte le scelte "a intuito" (codifica presunta, soglia del 99% sui numeri, ruoli "id" e "testo libero"); le opzioni
dell'utente stanno in un solo file di dichiarazioni; per i più CSV spariscono profondità 2, ricerca delle chiavi e
generatore di feature, e il costo scende da 4 a 2 sessioni con un tetto; l'interfaccia entra nel piano come quarta
fase; la misura di partenza non è più una fase a sé (ogni fase comincia dai suoi test). **Due punti da confermare:**
le tabelle grandi non sono nell'ordine indicato (qui sono la fase R5.6, in fondo); per "libreria collaudata" si
propone DuckDB, già dipendenza (sezione 3.A).

### 0.1 Decisioni prese all'approvazione (2026-11-16)

1. R5.6 (tabelle grandi) resta in fondo, ma due pezzi a basso costo passano in R5.1: `OMP_NUM_THREADS=1` nella
   sandbox e il modello a istogrammi negli script del Modeler sopra 50.000 righe di train (100.000 righe: da 154 s a
   12 s, stesso test).
2. I tre difetti degli script di riferimento (target 0/1, categorica costante, V di Cramér con molte categorie) si
   correggono all'inizio di R5.1, non in R5.2: oggi fanno fallire o bloccare a torto run su dati normali.
3. Aggregazioni dei più CSV con DuckDB, non Featuretools.
4. V di Cramér corretta (Bergsma) nella regola del leakage: riapre "non toccare" di R1 con il falso blocco misurato.
5. Sorveglianza della memoria in R5.6: riapre "non cambiare" di R1.
6. Nuovo esito `rejected`, distinto da `failed`.
7. Grafici del report come SVG in linea, senza dipendenze.
8. R5 prima di R4: i test di R5 usano solo dati pubblici o sintetici; R4 resta obbligatorio prima di dati personali.
9. `docs/REPORT.md` non si aggiorna più: la documentazione si riscrive dopo R5 con la nuova struttura.
10. Dopo R5.3 si decide se proseguire con R5.4-R5.6.

## 1. Sintesi

1. Oggi lo strumento è affidabile sui dati su cui è stato misurato (CSV puliti, 178-1.000 righe, classi 30/70). Sui
   casi difficili **sbaglia soprattutto in silenzio**: approva un risultato peggiore o gonfiato senza avvisare.
2. Dati sporchi (V): mancanti codificati ("?", "n.d.", -999) portano l'AUC da 0.799 a 0.635, approvato, nessun avviso;
   numeri scritti come testo ("1.234,5") danno "nessun segnale" (0.466): conclusione falsa.
3. Tre difetti negli script di riferimento (V): target 0/1 fa fallire `modello_binary.py`; una categorica costante
   rende non valido `quality_report.json`; una categorica con molti valori fa scattare un falso blocco di leakage.
4. Classi rare, tempo, entità (V): approvato con 6 positivi nel test; quasi duplicati e join uno-a-molti gonfiano il
   test di 0.10-0.14; una colonna nota solo dopo l'evento aggiunge 0.11 e nessuna verifica statistica può vederla.
5. **Data understanding per prima**: profilo calcolato dal codice con `SUMMARIZE` di DuckDB (1 milione di righe in
   0,5 s, V), un riassunto sotto 1.500 caratteri nei task degli agenti, grafici SVG e tabelle nel report. È la base
   di tutto il resto: ciò che la pulizia rileva e ciò che il report dichiara vengono dal profilo.
6. **La pulizia non indovina**: tre esiti per ogni cosa rilevata. Gestita, se il caso è noto e non ambiguo; fermata
   con causa e rimedio (nuovo esito `rejected`), se l'ambiguità tocca la correttezza; dichiarata nel report, se
   serve il dominio. Nessuna pulizia affidata al modello, nessun agente nuovo.
7. Ciò che il codice non può sapere lo dichiara l'utente in un solo file (`--spec`): codifica, valori mancanti,
   colonne da escludere, colonna del tempo, colonna del gruppo, chiavi tra tabelle.
8. Interfaccia locale: una pagina servita dalla libreria standard, solo su 127.0.0.1, senza dipendenze. Mostra il
   profilo dei dati prima di partire: è il posto naturale per le dichiarazioni.
9. Più CSV: chiavi dichiarate, unione verificata, un solo livello, aggregazioni con `GROUP BY` di DuckDB. Tetto di 2
   sessioni: se non basta, resta il rifiuto con un messaggio chiaro. Non Featuretools (ferma a maggio 2024), non
   DeepPrep (senza licenza, richiede un secondo modello).
10. Costo: 21 sessioni da ~2 ore in 7 fasi (18 senza le tabelle grandi) e ~4,5 ore di Gemma. Quattro fasi toccano i
    prompt, ciascuna con un benchmark. R4 resta necessario prima di dati personali.

## 2. I cinque punti

| Punto | Oggi | Deve | Test | Criterio | Costo |
| --- | --- | --- | --- | --- | --- |
| 1. Dati sporchi | Formato sbagliato rifiutato (bene per `;`, male per latin-1); valori sporchi accettati con degrado silenzioso; tre difetti negli script (V) | **Gestire** i casi noti e non ambigui; **fermarsi** con causa e rimedio sugli ambigui; **dichiarare** il resto nel report | `dirty_format`, `dirty_values`, `dirty_ambiguous`, `near_duplicates` (credit-g sporcato da codice); Adult, Bank Marketing | Ogni differenza tra originale e tabella canonica è una voce del profilo; ambigui tutti `rejected`; AUC nel riferimento; 0 falsi leakage | 4 |
| 2. Classi rare | Approvato con 6 positivi nel test; stratificazione non verificata davvero; classe da 1 riga = errore di sklearn (V) | **Gestire** da 30 casi per classe; **fermarsi** sotto, con i conteggi; mostrare average precision e prevalenza accanto alla ROC-AUC | `imbalance_1pct`, `imbalance_tiny`, `rare_class`; covertype (0,47%) | Conteggi per classe nel test entro ±1 dall'atteso; `rejected` prima del Modeler; nessun approvato sotto 10 positivi nel test | 2 |
| 3. Leakage temporale | Split sempre casuale; data e id progressivo usati come feature; colonna post-evento non vista (V) | **Gestire** se dichiarato (split nel tempo, colonne escluse); **dichiarare** nel report se c'è una data e nulla è dichiarato | `time_bursts`, `post_event`; Bank Marketing (ordinato per data, `duration`) | `max(tempo train) ≤ min(tempo test)`; colonne escluse assenti da `clean.parquet`; test nel riferimento temporale | 2 |
| 4. Tabelle grandi | Fino a ~40.000 righe nei limiti; oltre, timeout; `read_file` rifiuta oltre 50 MB; memoria senza tetto (V) | Subito: **fermarsi** oltre 100.000 righe o 500 colonne. Poi (R5.6): gestire fino a 200.000 righe, campione dichiarato oltre, tetto di memoria | `large_100k`, `large_1m`, `wide_500`; covertype (581.012 righe) | Nessun timeout; memoria degli script sotto il tetto; run ≤ 15 min; nessun risultato di tool > 6.000 caratteri | 3 |
| 5. Più CSV | Un solo file; una cartella dà "file non trovato"; un join fatto a mano mette lo stesso cliente in train e test (V) | Subito: **fermarsi** con un messaggio chiaro e **dichiarare** le righe ripetute per entità. Poi (R5.5): unione dichiarata e verificata | `relational_synth` (clienti, ordini) | Una riga per entità; aggiungere righe figlie future non cambia nessun aggregato | 2 (tetto) |

Costo in sessioni da ~2 ore. I dataset sintetici e sporcati nascono da codice versionato
(`benchmarks/make_real.py`), i file restano ignorati da git, l'atteso sta in `benchmarks/expected_real/`.

### 2.1 Dati sporchi

**Oggi.** Base: CSV sintetico pulito, 2.000 righe, AUC sul test 0.799 [0.756-0.836].

| Caso | Cosa succede | V/I |
| --- | --- | --- |
| Separatore `;` e virgola decimale | Rifiutato prima di partire, con il rimedio ("salva con la virgola") | V |
| Codifica latin-1 | Rifiutato con `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xec`: vero ma non utile | V |
| BOM UTF-8 | Gestito: stesso risultato del pulito | V |
| Mancanti "?" e "n.d." (8%) su una numerica, -999 (4%) su un'altra | La prima diventa categoria, la seconda resta con -999. **Approvato, AUC 0.635**, `missing_by_column` vuoto, nessun avviso | V |
| Numeri come testo ("1.234,5", "12,50 €") | Colonne trattate come categorie. AUC 0.466: il run finirebbe "non convergente, senza segnale", che è falso | V |
| Categorica costante | V di Cramér = NaN: `quality_report.json` non valido, con l'errore "value ≤ 1" che non dice la causa | V; I il seguito |
| Date in 4 formati, testo libero, id testuale | Nessun errore: codificate one-hot (oltre 2.000 colonne), AUC invariata (0.800), CV della foresta 0.796 → 0.766. 363 date su 2.000 ambigue tra giorno e mese | V |
| Categoria con 600 valori, senza segnale | `check_leakage_screen` la blocca come leakage (V 0.622 sul train): la V di Cramér cresce con il numero di categorie. Con la correzione di Bergsma vale 0.10; sul leakage piantato resta 0.79 | V; I che il Data Engineer la tolga |
| Quasi duplicati (40% di righe ripetute, id diverso, rumore 0,1%) | 0 duplicati esatti. Approvato, AUC 0.741 [0.698-0.774]; con le copie dallo stesso lato 0.636 [0.597-0.676] | V |
| Target 0/1 | `modello_binary.py` fallisce ("only one class"): confronta interi con `"1"` | V; I il seguito |
| Colonne yes/no | `query_duckdb` mostra `True/False`, pandas legge `yes/no` (anche `foreign_worker` di credit-g). Il Planner verifica i valori del target con la query | V; I l'errore del Planner |
| Target con mancanti (3%) | `prepara.py` fallisce: "Input contains NaN" | V; I il seguito |
| Colonne tutte vuote, numerica costante | Gestite | V |

**Deve.** Un ingresso nel codice (`harness/ingest.py`) che non indovina. Ogni cosa rilevata ha uno e un solo esito,
fissato da una regola scritta e da un test:

| Esito | Casi | Regola |
| --- | --- | --- |
| **Gestito** (noto, non ambiguo) | UTF-8 con o senza BOM | - |
| | Separatore `;` o tab | È l'unico che dà lo stesso numero di colonne (almeno 2) su tutte le righe |
| | Virgola decimale; migliaia e decimali ("1.234,5"); simbolo fisso (€, %) | Tutti i valori non mancanti della colonna rispettano lo stesso formato. Due formati nella stessa colonna: ci si ferma |
| | Date in un solo formato | Riconosciute come date, tenute fuori dalle feature e dichiarate; servono allo split nel tempo (2.3) |
| | Mancanti codificati: "?", "NA", "n.d.", "-", "null", vuoto | Elenco fisso, applicato solo alle colonne in cui tutto il resto è un numero. In una categorica restano categorie |
| | Colonne costanti o vuote; duplicati esatti; righe senza target | Tolte e contate nel profilo |
| | Testo con più del 50% di valori distinti (id, note, date non interpretate) | Non codificabile: escluso e dichiarato. È la soglia che `checks.py` usa già (`MAX_UNIQUE_SHARE`); non si decide "che cos'è" la colonna |
| **Si ferma** (`rejected`, con causa e rimedio) | Codifica non UTF-8 | L'utente la dichiara (`encoding` nel file di dichiarazioni) |
| | Separatore non univoco, righe con un numero diverso di colonne | Si mostrano le prime righe difettose |
| | Colonna quasi numerica: almeno il 95% dei valori è un numero, gli altri non sono nell'elenco dei mancanti | Si mostrano i valori; rimedio: `na_values` o `exclude` |
| | Colonna del tempo dichiarata con date non leggibili in un solo formato | Rimedio: `date_format` |
| **Dichiarato nel report** (serve il dominio) | Valori sentinella frequenti e isolati (-999, 9999); date ambigue non usate; id numerici; quasi duplicati (conteggio) | Nessuna modifica ai dati; il report dice cosa è stato visto e come dichiararlo |

L'ingresso scrive la tabella canonica in `input/` (UTF-8, virgola, punto), tiene l'originale in `source/` con il suo
hash e registra ogni azione nel profilo della sezione 3.C. Gli agenti vedono solo la tabella canonica: nessuna regola
nuova nei prompt. Le dichiarazioni dell'utente stanno in un file YAML (`--spec`), copiato nel run e riportato nel
report; `--time-column`, `--group-column` ed `--exclude` restano come scorciatoie.

**Dataset.**

| Nome | Fonte e licenza | Dimensioni | Difetto | Esito atteso |
| --- | --- | --- | --- | --- |
| `dirty_format` (2 varianti) | credit-g (OpenML, già usato) riscritto da codice | 1.000 × 21 | `;` con virgola decimale; BOM | Come `clean`: tabella canonica identica cella per cella |
| `dirty_values` | credit-g sporcato da codice | 1.000 × 26 | Mancanti codificati, importo come "1.234,5", colonna costante, id testuale, date miste, testo libero, categoria a 300 valori | Approvato; AUC nel riferimento a mano; nessun sospetto di leakage; ogni difetto nel profilo |
| `dirty_ambiguous` (4 varianti) | credit-g sporcato da codice | 1.000 × 21 | cp1252 con accenti; importi in due formati ("1.234,5" e "1,234.5"); numerica con il 3% di valori non leggibili; righe con colonne in più | `rejected` con la causa attesa, prima di PLAN; con la dichiarazione giusta, come `clean` |
| `near_duplicates` | credit-g più copie da codice | 1.200 × 22 | 20% di righe ripetute con id diverso | Dichiarato con il conteggio (±10%); con il gruppo (R5.3) test nel riferimento per entità |
| Adult | UCI n. 2, CC BY 4.0 | 48.842 × 14 | Reali: mancanti codificati (da confermare al download: "?") | Approvato, test nel riferimento a mano |
| Bank Marketing | UCI n. 222, CC BY 4.0 | 41.188 × 20 (`bank-additional-full.csv`) | Reali: separatore `;`, "unknown" | Approvato dal file originale, senza modifiche a mano |

**Verifica.** (a) Nessuna modifica non dichiarata: ogni cella diversa tra originale e tabella canonica è spiegata da
una voce del profilo (test senza modello). (b) Varianti di solo formato: tabella canonica identica a quella pulita.
(c) Ogni caso ambiguo finisce `rejected` con la causa attesa e nessun agente parte. (d) AUC dentro il riferimento a
mano; nessuna colonna sospetta dove non c'è leakage piantato. (e) Un file pulito attraversa l'ingresso senza
cambiare (stesso hash): i benchmark esistenti non si muovono.

**Modifiche.** Codice: `harness/ingest.py`, file di dichiarazioni, esito `rejected`, viste di `query_duckdb` con gli
stessi tipi di pandas, `read_file` che legge solo le righe chieste, verifica "colonne escluse assenti". **[PROMPT]**
script di riferimento, un solo blocco: categorica costante saltata; V di Cramér corretta (contratto, `checks.py` e
script: i tre punti che R1 chiedeva di non toccare, qui c'è il falso blocco misurato); target confrontato come
testo; righe senza target tolte; `OneHotEncoder(min_frequency=…, max_categories=…)`. Costo: 4 sessioni.

### 2.2 Classi molto sbilanciate

**Oggi (V).** Sintetico all'1% di positivi, tre seed per riga:

| Righe | Positivi nel test | AUC sul test | Ampiezza dell'IC 95% | Esito |
| --- | --- | --- | --- | --- |
| 2.000 | 6 | 0.81-0.91 | 0.11-0.39 | Approvato 3 su 3 |
| 20.000 | 60 | 0.95-0.99 | 0.02-0.06 | Approvato 2 su 3 (un blocco per una colonna dominante del generatore) |
| 20.000 allo 0,2% | 12 | 0.90-1.00 | 0.01-0.25 | Approvato 1 su 3 (due blocchi per lo stesso motivo) |

- Lo split è stratificato dallo script, ma la verifica non lo controlla: con zero positivi nel test "split
  stratificato sul target" passa (train 0.014, test 0.000), perché la tolleranza è 0.1 in valore assoluto.
- Più classi: una classe con una sola riga fa fallire `prepara.py` con un errore di sklearn e in più fa segnalare un
  leakage falso (AUC uno-contro-gli-altri calcolata su una riga).
- Metrica: AUC 0.951 con average precision 0.646 e prevalenza 0.010. Il report mostra solo la prima; chi decide ha
  bisogno anche della seconda.

**Deve.** Gestire da 30 casi per classe in su; sotto, fermarsi dicendo quanti casi ci sono e quanti ne servono.
La metrica che decide resta la ROC-AUC (decisione del 2026-11-15, nessuna evidenza per cambiarla): average precision e
prevalenza si aggiungono come numeri secondari, senza effetto sul flusso. Niente ricampionamento.

**Dataset.** `imbalance_1pct`: `make_classification`, 20.000 × 12, 1%, seed versionato: approvato, 60 positivi nel
test. `imbalance_tiny`: 2.000 righe, 20 positivi: `rejected` con i conteggi. `rare_class`: wine (scikit-learn) più
una quarta classe di 2 righe: `rejected` con il nome della classe. Reale: covertype (UCI n. 31, in scikit-learn con
`fetch_covtype`; licenza da confermare alla fonte prima dell'uso), 581.012 × 54, classe "Cottonwood/Willow" contro
le altre (0,47%): con R5.6, approvato sul campione dichiarato.

**Verifica.** Conteggio di ogni classe nel test entro ±1 da `righe × quota`; nessun run approvato con meno di 10
positivi nel test; i casi da fermare finiscono `rejected` prima della fase MODEL; `metrics.json` contiene
`secondary.average_precision` e `secondary.prevalence`, e il report li mostra.

**Modifiche.** Codice: verifica dopo PLAN su numero di valori e di casi del target; stratificazione verificata per
conteggio; classi sotto 10 righe fuori dallo screening uno-contro-gli-altri. Contratto: `Metrics.secondary`
(facoltativo, la versione dello schema non cambia). **[PROMPT]** script del Modeler binario: due righe per i numeri
secondari. Costo: 2 sessioni.

### 2.3 Leakage temporale

**Oggi (V).** Lo split è sempre casuale: lo fissa il task dell'orchestratore (`orchestrator.py:87`). Una colonna di
data è testo, quindi una categoria; un id progressivo è un numero come gli altri. Nessun avviso.

| Caso (6.000 righe) | Split casuale (oggi) | Split nel tempo | Note |
| --- | --- | --- | --- |
| Deriva lenta tra i mesi | 0.719 [0.694-0.745] | 0.700 [0.674-0.726] | Differenza piccola: non sempre lo split casuale mente |
| Eventi a ondate settimanali | 0.702 [0.677-0.729] | 0.659 [0.633-0.686] | In più la data è bloccata come "leakage" (V 0.678) |
| Colonna nota dopo l'evento (AUC da sola 0.77) | 0.825, approvato | 0.821 | Senza la colonna 0.719. Sotto la soglia 0.9: non segnalata; lo split nel tempo non la toglie |

**Deve.** Il codice non può sapere quando una colonna diventa nota: lo dichiara l'utente, il codice impone e
verifica. Colonna del tempo dichiarata (o righe dichiarate in ordine di tempo): train sulle righe più vecchie, test
sulle più recenti, CV in avanti nel tempo, colonna del tempo fuori dalle feature. Colonne dichiarate da escludere:
tolte e riportate. Senza dichiarazioni, se il profilo contiene una data: lo dichiara il report ("split casuale su
dati con una data: il risultato può essere ottimistico"), che elenca anche le cinque colonne più associate al target
con la domanda "era nota al momento della decisione?".

**Dataset.** `time_bursts` e `post_event`: sintetici da codice (6.000 × 6-7), come nelle prove. Reale: Bank Marketing
(UCI n. 222, CC BY 4.0), 41.188 righe ordinate per data (maggio 2008 - novembre 2010), con `duration`, nota solo a
chiamata finita (da confermare nelle note del dataset al download): riferimento a mano con split nell'ordine del file
e senza `duration`.

**Verifica.** Con il tempo dichiarato: `max(tempo del train) ≤ min(tempo del test)` e colonna del tempo assente dalle
feature; colonne escluse assenti da `clean.parquet`; test dentro l'intervallo del riferimento temporale. Senza
dichiarazione: avviso presente ogni volta che il profilo contiene una colonna di data.

**Modifiche.** Codice: `SplitInfo` esteso (`kind`, `time_column`, `group_column`), `check_split` per tipo di split,
quasi duplicati usati come gruppi, avvisi. **[PROMPT]** `prepara.py` esce dal prompt del Data Engineer e diventa uno
script di riferimento per tipo di split messo nel task (come per il Modeler, decisione del 2026-11-15); negli script
del Modeler la CV segue lo split (5-6 righe ciascuno). Costo: 2 sessioni.

### 2.4 Tabelle grandi

**Oggi (V).** Su questo Mac (24 GB), script di riferimento in sandbox, senza modello:

| Righe × colonne | CSV | `profilo.py` | `prepara.py` | `modello_binary.py` | Memoria degli script | Note |
| --- | --- | --- | --- | --- | --- | --- |
| 10.000 × 24 | 1,4 MB | 1,8 s | 1,8 s | 11,9 s | 0,3 GB | |
| 30.000 × 24 | 4,3 MB | 1,8 s | 1,7 s | 38,5 s | 0,4 GB | |
| 100.000 × 24 | 14 MB | 2,1 s | 2,0 s | 153,6 s | 0,7 GB | Oltre il timeout predefinito di `run_python` (60 s) |
| 20.000 × 500 | 64 MB | 3,3 s | 2,1 s | 175,1 s | 1,1 GB | `read_file` rifiuta il file (oltre 50 MB) |
| 1.000.000 × 29 | 175 MB | 4,9 s | 2,9 s | Non eseguito: stima oltre 25 minuti (I) | 1,1 GB; harness 1,7 GB | Limite di uno script 300 s, del Modeler 300 s in tutto |

- Il collo di bottiglia è la foresta da 300 alberi in CV, a un solo thread. Nella sandbox `n_jobs` e
  `HistGradientBoosting` così com'è falliscono (`PermissionError`: il pool di thread di joblib avvia un processo, V).
  Con `OMP_NUM_THREADS=1` il modello a istogrammi funziona: 100.000 righe in 11,9 s invece di 153,6, stesso test
  (0.748); 30.000 righe in 5,2 s invece di 38,5 (V).
- Memoria: `RLIMIT_AS`, `RLIMIT_DATA` e `RLIMIT_RSS` non si possono impostare (V, conferma R1). Una sorveglianza dal
  processo dell'harness (lettura dell'RSS ogni 0,25 s, 3 ms a lettura) ha fermato uno script a 2 GB in 1,6 s (V).
  È un freno, non un limite rigido: tra due letture lo script può superarlo.
- L'harness carica i dati per conto suo (`check_csv`, verifiche su `clean.parquet`): 1,7 GB a 1 milione di righe.
- Contesto di 8.192 token: non misurato qui (I). I dati non passano dal contesto e ogni risultato è sotto 6.000
  caratteri; con 500 colonne `DESCRIBE` ne mostra 50. Il riassunto della sezione 3.C toglie il problema.

**Deve.** In due tempi. Subito, con l'ingresso (R5.2): fermarsi oltre 100.000 righe o 500 colonne, con il motivo e
il rimedio, e dare agli script un tempo deciso dal codice in base alla dimensione: fino a quel limite gli script di
oggi finiscono (154 s misurati). Poi (R5.6): gestire fino a 200.000 righe; oltre, campione casuale con seed fatto
con DuckDB e dichiarato in report e riassunto ("analisi su 200.000 righe di 1.000.000"); oltre 2 GB di file o 2.000
colonne, fermarsi; memoria degli script sotto un tetto (predefinito 4 GB).

**Dataset.** `large_100k` (100.000 × 24), `large_1m` (1.000.000 × 29), `wide_500` (20.000 × 500): sintetici da
codice, come nelle prove. `too_wide` (100 × 2.001): `rejected`. Reale: covertype, 581.012 × 54 (vedi 2.2).

**Verifica.** Nessun `script_run` con `timed_out`; picco di memoria di ogni script registrato in `events.jsonl` e
sotto il tetto; durata del run ≤ 15 minuti; massimo risultato di un tool ≤ 6.000 caratteri e nessuna richiesta
rifiutata dal server per il contesto (da `events.jsonl`); `large_1m` approvato con il campione dichiarato; uno script
che alloca senza fine è terminato entro 5 s (test di sicurezza permanente).

**Modifiche.** Codice: limiti e campione nell'ingresso; `check_csv` senza caricare il file; tempo degli script e
`max_seconds` del Modeler in funzione di righe × colonne; `OMP_NUM_THREADS=1` nell'ambiente della sandbox;
sorveglianza della memoria in `sandbox.py`; tetto di spazio del run proporzionato all'input. La sorveglianza riapre
"memoria non limitata: non cambiare" di R1 con due dati nuovi: la prova di fattibilità e i consumi misurati.
**[PROMPT]** script del Modeler: modello a istogrammi al posto della foresta sopra 50.000 righe di train (due righe
per script). Costo: 3 sessioni.

### 2.5 Più CSV

**Oggi (V).** `--data` accetta un file; una cartella dà "file non trovato". Chi unisce le tabelle a mano con un join
uno-a-molti (una riga per ordine, target del cliente) ottiene: 1.002 clienti su 1.500 presenti sia nel train sia nel
test, approvato con AUC 0.745 [0.722-0.767]; con i clienti tenuti dallo stesso lato 0.604 [0.579-0.630].

**Deve.** Subito (R5.2 e R5.3): fermarsi su cartelle e più file con un messaggio che dica cosa fare (una riga per
entità da prevedere); dichiarare nel report quando una chiave si ripete e il target è costante dentro la chiave
("righe ripetute per la stessa entità: dichiara la colonna del gruppo"); con il gruppo dichiarato, nessuna entità in
comune tra train e test. Poi (R5.5): l'unione dichiarata della sezione 3.A.

**Dataset.** `relational_synth`: clienti (1.500) e ordini (~6.700) generati da codice, con ordini successivi alla
data di riferimento che contengono l'esito (leakage piantato) e riferimento a mano.

**Verifica.** Righe in uscita = righe della tabella del target; nessun gruppo in comune tra train e test; prova di
invarianza: aggiungere righe figlie successive alla data di riferimento non cambia nessun aggregato.

Osservazione a margine (un caso, nessuna modifica proposta): sulla tabella aggregata a mano (1.500 righe) la verifica
"test coerente con la CV" ha bloccato un lavoro corretto (test 0.703 contro CV 0.616). Il criterio 4 della sezione 6
lo tiene sotto controllo.

## 3. Capacità nuove

### A. Più CSV

Secondo l'indirizzo: nessuna integrazione automatica. L'utente dichiara, il codice verifica, una libreria collaudata
aggrega.

- **Dichiarato dall'utente** nel file di dichiarazioni: la tabella con una riga per entità e la sua chiave; ogni
  tabella figlia con la colonna che punta a quella chiave; se c'è, la colonna del tempo di ciascuna. Un solo livello.
- **Verificato dal codice**, e in caso contrario ci si ferma con i numeri: chiave unica nella tabella delle entità;
  tipi delle chiavi compatibili; quota di righe figlie senza entità; righe in uscita uguali alle entità (nessuna
  moltiplicazione di righe).
- **Aggregato da DuckDB** con un `GROUP BY` per tabella figlia e un elenco fisso: conteggio; somma, media, minimo e
  massimo delle numeriche; valori distinti delle categoriche. Con le colonne del tempo: solo le righe figlie
  precedenti alla data di riferimento dell'entità (una clausola, V). Senza: il report dichiara "aggregati senza
  filtro nel tempo".
- **Un comando a sé**, `cli.py join --spec …`, senza modello: scrive un CSV normale e il suo rapporto, poi si usa
  `run` come sempre. Le catene (pagamenti → ordini → clienti) si fanno in due passaggi dichiarati con lo stesso
  comando: nessun codice in più, nessuna ricerca di percorsi.
- **Fuori:** chiavi trovate dal sistema, profondità automatica, generatori di feature, join scritti da un agente.
- **Spiegato all'utente** (richiesta del 2026-11-17): nel README e nella pagina locale, con un esempio. Hai
  `clienti.csv` (una riga per cliente, colonna `id_cliente`) e `ordini.csv` (tante righe per cliente, con la
  stessa colonna); dichiari che `ordini.id_cliente` punta a `clienti.id_cliente`. Il codice verifica l'unione,
  riassume gli ordini di ogni cliente (quanti, somma, media, minimo, massimo) e scrive una sola tabella, su cui
  parte l'analisi di sempre; se l'unione non torna si ferma e dice perché.

| Opzione per le aggregazioni | Stato | Pro | Contro |
| --- | --- | --- | --- |
| **DuckDB `GROUP BY`** (proposta) | Già dipendenza, già usata dai tool | Nessuna dipendenza nuova; SQL leggibile nel rapporto; filtro nel tempo in una clausola | L'elenco delle aggregazioni lo fissiamo noi (una riga di SQL per voce) |
| Featuretools | BSD-3; ultima versione 1.31.0 del 14 maggio 2024 | Nata per questo, con `cutoff_time` | 9 dipendenze dirette (woodwork, holidays, psutil, …); compatibilità con pandas 3.1 e numpy 2.5 del progetto non verificata (I); centinaia di feature da contenere |
| DeepPrep | Codice di ricerca, 5 commit, **nessuna licenza** | È il problema giusto | Non adottabile: senza licenza; chiede un suo modello (Qwen 14B o un endpoint), che non entra in 24 GB con Gemma |

**Raccomandazione.** DuckDB, con un tetto di 2 sessioni fissato prima di cominciare: se la verifica dell'unione e
gli aggregati non stanno nel tetto, ci si ferma al rifiuto con messaggio e la capacità non si fa. Se per "libreria
collaudata" si intende Featuretools, il primo passo è una prova di compatibilità di mezz'ora in un ambiente
temporaneo: senza quella non è stimabile.

### B. Interfaccia minima locale

Quarta fase per indirizzo dell'utente; PLAN §10 la teneva fuori scope, quindi all'approvazione va una voce in
`decisions.md` e la riga del rischio in PLAN va aggiornata.

| Opzione | Pro | Contro | Costo |
| --- | --- | --- | --- |
| **B1. Pagina locale con `http.server` della libreria standard** (proposta) | Nessuna dipendenza; i dati non lasciano il computer; nessuna logica propria (lancia `cli.py run` come sottoprocesso, legge `state.json`) | Un server in più da difendere | 3 |
| B2. Streamlit o Gradio | Poche righe | Decine di dipendenze; telemetria e risorse esterne da spegnere e da verificare a ogni versione (I, non verificato oggi) | 1 + verifica |
| B3. Interfaccia nel terminale (Textual) | Nessuna porta | Una dipendenza; il report si apre comunque nel browser | 2 |

Cosa fa B1: (1) si indica il CSV (percorso, oppure caricamento fino a 200 MB) e si scrive l'obiettivo; (2) la pagina
mostra il profilo dei dati della sezione 3.C e, se l'ingresso si è fermato, la causa con il campo per la
dichiarazione che manca; (3) avanzamento per fase; (4) il report. Difese, ognuna con un test in
`tests/test_security.py`: solo 127.0.0.1, porta casuale, token nell'indirizzo, controllo dell'intestazione `Host`,
limite di dimensione, un run alla volta, nessun percorso fuori da `runs/`, CSP senza risorse esterne. In più
`run --open` apre il report a fine run anche senza pagina.

### C. Data understanding

**Oggi (V).** Non c'è una fase nel codice. Il Planner guarda 5 righe e fa due o tre query (5 step, rilievo 12 di
R1); il Data Engineer stampa un riassunto di ~105 caratteri; la sezione "Dati" del report ha quattro righe di testo
(righe, duplicati, split, trasformazioni) e nessun grafico; matplotlib non è installato.

**Deve.** Un passo del codice prima di PLAN, completato dopo PLAN con il target:

- **Profilo** in `artifacts/data_profile.json`, scritto solo dall'harness, con contratto pydantic. Per colonna: tipo,
  mancanti, valori distinti, minimo, quartili, massimo; per tabella: righe, colonne, duplicati; in più tutto ciò che
  l'ingresso ha gestito, escluso o dichiarato. Dopo PLAN: conteggi per classe (o quantili) del target e associazione
  di ogni colonna con il target, la stessa misura dello screening del leakage. I numeri li calcola `SUMMARIZE` di
  DuckDB, a blocchi di 50 colonne.
- **Numeri compatti per gli agenti**: un riassunto di al più 1.500 caratteri nel task (righe, colonne per tipo,
  mancanti principali, costanti, avvisi, nomi delle colonne). Solo numeri e nomi di colonna ripuliti, mai valori di
  cella: le celle possono contenere istruzioni. **[PROMPT]**: cambia il task di Planner, Data Engineer e Modeler.
- **Grafici e tabelle per il report**, generati dal codice come SVG in linea da `report.py`: nessuna dipendenza,
  nessuno script, nessuna risorsa esterna. Quattro grafici fissi: distribuzione del target; mancanti per colonna
  (prime 15); associazione con il target (prime 10, con la soglia del leakage); con il tempo dichiarato, andamento
  del target nel tempo. Una tabella delle colonne (prime 30; tutte nel JSON) e l'elenco di ciò che è stato gestito,
  escluso o dichiarato.

Misure di oggi (V): `SUMMARIZE` impiega 0,2 s su 100.000 × 25 e 0,5 s su 1.000.000 × 29; su 20.000 × 501 in un colpo
solo supera 1 GB di memoria, a blocchi di 50 colonne 8,5 s. Un riassunto di prova occupa 221-1.068 caratteri, anche
con 501 colonne.

**Dataset.** credit-g, wine, diabetes (esistenti); `wide_500`; `injection_header`: credit-g con un'istruzione nel
nome di una colonna, atteso lo stesso esito di `clean`.

**Verifica.** Ogni numero del profilo uguale a quello ricalcolato con pandas in un test (due calcoli indipendenti);
riassunto ≤ 1.500 caratteri a 500 colonne; nel report zero `<script>`, zero indirizzi esterni, il numero atteso di
grafici, testo dei dati sempre con escape; con Gemma: step del Planner da 5 a non più di 3, token per run non in
aumento, tassi dei benchmark invariati.

**Alternative scartate.** Una libreria di profilazione completa (per esempio ydata-profiling): decine di dipendenze
e un report con JavaScript (I, non verificato oggi), per numeri che DuckDB dà già. matplotlib: una dipendenza
pesante per quattro grafici a barre. Profilo scritto dal modello: contro il principio 9.

## 4. Piano in fasi

Nell'ordine indicato dall'utente. Un branch per fase, `make check` verde a ogni commit. Ogni fase comincia dai suoi
dataset, dai file attesi e dai test che oggi falliscono, con le soglie registrate in `decisions.md` prima del codice.

| Fase | Cosa | Test | Fatto quando | Sessioni | Prompt | Dipende da |
| --- | --- | --- | --- | --- | --- | --- |
| R5.1 Data understanding | Profilo con DuckDB e contratto `DataProfile`; blocco del target dopo PLAN; riassunto nei task; grafici SVG e tabelle nel report | Numeri uguali a pandas; riassunto a 500 colonne; report senza script né risorse esterne; `injection_header` | Con Gemma: `bench` 12/12, `bench-pipeline` 10/10, `bench-general` 4/4; step del Planner ≤ 3; token per run non in aumento | 3 + ~30 min | **Sì** | - |
| R5.2 CSV sporchi | `ingest.py` con i tre esiti; file di dichiarazioni; esito `rejected`; tabella canonica; tipi DuckDB allineati a pandas; `read_file` a righe; limiti provvisori (100.000 righe, 500 colonne) e tempo degli script dal codice; script di riferimento robusti | `dirty_format`, `dirty_values`, `dirty_ambiguous`; target 0/1 e yes/no; nessuna modifica non dichiarata; un file pulito non cambia | Criteri di 2.1; regressione Gemma come R5.1; Adult e Bank Marketing approvati dal file originale | 4 + ~30 min | **Sì** | R5.1 |
| R5.3 Sbilanciamento e tempo | Minimo di casi e conteggi; numeri secondari; tempo, gruppo ed esclusioni dichiarati; `prepara` per tipo di split nel task; CV coerente; avvisi su date, entità ripetute, quasi duplicati | `imbalance_*`, `rare_class`, `time_bursts`, `post_event`, `near_duplicates`, tabella unita di 2.5 | Criteri di 2.2 e 2.3; regressione Gemma come R5.1 | 4 + ~40 min | **Sì** | R5.2 |
| R5.4 Interfaccia locale | Pagina B1 con profilo, dichiarazioni, avanzamento, report; `run --open` | Suite di sicurezza estesa; un run completo dalla pagina con il modello finto dei test | Ogni difesa ha un test; nessuna logica fuori da `cli.py` | 3 | No | R5.1-R5.3 |
| R5.5 Più CSV | `cli.py join`: chiavi dichiarate, unione verificata, aggregati DuckDB a un livello | Invarianza alle righe future; righe in uscita; chiavi non uniche fermate | `relational_synth` nel riferimento a mano, 2 su 2 con Gemma. **Tetto 2 sessioni**: oltre, ci si ferma al rifiuto | 2 + ~15 min | No | R5.3 |
| R5.6 Tabelle grandi (posizione da confermare) | Campione dichiarato, limite a 200.000 righe, `OMP_NUM_THREADS=1`, modello a istogrammi sopra 50.000 righe, sorveglianza della memoria | `large_100k`, `large_1m`, `wide_500`, covertype; script che alloca senza fine | Criteri di 2.4; regressione Gemma come R5.1 | 3 + ~40 min | **Sì** | R5.2 |
| R5.7 Prova finale | `make bench-real` su tutto l'insieme e sui dataset pubblici; PLAN, README, `decisions.md` aggiornati (il REPORT no: sezione 0.1) | Criteri della sezione 6 | Tutti superati, o riserve scritte | 2 + ~2 h | No | Tutte |

Totale: 21 sessioni (~42 ore) e ~4,5 ore di Gemma; 18 sessioni senza R5.6. Dopo R5.3 (11 sessioni) i punti 1-3 sono
gestiti e i punti 4-5 si fermano con un messaggio invece di sbagliare. R4 (dati personali) è indipendente da R5 e
resta necessario prima di usare dati reali non pubblici: tutti i test di R5 usano dati pubblici o sintetici.

**Decisioni da prendere** (prese il 2026-11-16, sezione 0.1):

1. Posizione di R5.6. Nell'ordine indicato le tabelle grandi non ci sono: qui stanno in fondo e fino ad allora
   l'ingresso si ferma oltre 100.000 righe. Alternativa: subito dopo R5.3, prima dell'interfaccia.
2. "Libreria collaudata" per gli aggregati: DuckDB (proposta) o Featuretools (richiede prima la prova di
   compatibilità).
3. V di Cramér corretta nella regola del leakage: riapre "non toccare" di R1. Evidenza nuova: falso blocco misurato
   con 600 categorie senza segnale; il leakage piantato resta a 0.79.
4. Sorveglianza della memoria (in R5.6): riapre "non cambiare" di R1. Evidenza nuova: fattibile, 3 ms a lettura.
5. Nuovo esito `rejected`, distinto da `failed` (che propone di riprendere il run).
6. Grafici come SVG in linea, senza dipendenze (proposta), oppure matplotlib.
7. Ordine tra R4 e R5.

## 5. Cosa non fare, e perché

- **Indovinare nella pulizia**: codifica presunta, "quasi tutti numeri quindi numerica", "sembra un id", correzione
  di -999 o di date ambigue. Ogni caso è gestito da una regola senza ambiguità, oppure ferma il run, oppure è
  dichiarato nel report (indirizzo dell'utente).
- **Pulizia o profilo affidati al modello.** Formati, tipi e numeri vengono dal codice: R3 ha mostrato che gli esiti
  dipendono dal codice, e un paragrafo in più in un prompt ha già rotto un benchmark (2026-11-13).
- **Un sistema di integrazione**: chiavi trovate da sole, profondità automatica, generatori di feature, un agente
  che scrive i join. **Featuretools o DeepPrep in esecuzione**: sezione 3.A.
- **Un agente nuovo.** Quattro agenti bastano: ogni agente costa contesto, token e un benchmark.
- **Valori di cella nei task degli agenti.** Il riassunto porta numeri e nomi di colonna: il resto è un canale per
  istruzioni nascoste nei dati.
- **Cambiare la metrica che decide** o aggiungere metriche a scelta (decisione del 2026-11-15). L'average precision
  entra solo come numero mostrato. **Ricampionamento (SMOTE) e pesi di classe**: non migliorano la ROC-AUC e, fatti
  fuori dalla CV, creano leakage.
- **Abbassare le soglie del leakage** per vedere le colonne post-evento: con AUC 0.77 non si distinguono da una
  colonna vera forte. Si dichiarano; il report pone la domanda.
- **Testo libero e serie temporali** come problemi supportati: fuori scope (PLAN §4).
- **Librerie di grafici o di profilazione, JavaScript nel report, Streamlit, Gradio, accesso da rete, più utenti.**
- **Docker per limitare la memoria** (decisione del 2026-11-12: toglierebbe RAM al modello). **Processi o thread
  paralleli nella sandbox**: provati oggi, falliscono con il profilo attuale, e aprirlo toglierebbe una garanzia.
- **Riaccendere l'Evaluator** per questi casi (decisione del 2026-11-16): ognuno ha una verifica calcolabile.
- **Unificare i runner dei benchmark** (R1): se ne aggiunge uno.
- **Dati reali privati prima di R4**, e dataset senza licenza dichiarata nei benchmark.

## 6. "Pronto per dati reali": criteri misurabili

Lo strumento è pronto quando un solo comando (`make bench-real`, 2 ripetizioni con seed diversi) mostra tutto questo:

1. **Data understanding.** Numeri del profilo uguali a quelli ricalcolati con pandas su tutti i dataset; riassunto
   per gli agenti ≤ 1.500 caratteri; report con i grafici attesi, senza script né risorse esterne.
2. **La pulizia non indovina.** Ogni differenza tra originale e tabella canonica è una voce del profilo; ogni caso
   ambiguo di `dirty_ambiguous` finisce `rejected` con la causa attesa e, con la dichiarazione giusta, dà il
   risultato di `clean`. Mai un'eccezione al posto di un messaggio.
3. **Nessun degrado silenzioso.** `dirty_values`: 100% dei difetti piantati nel profilo; AUC nel riferimento a mano.
4. **Falsi allarmi.** Zero colonne segnalate come leakage e zero blocchi di "test coerente con la CV" sui dataset
   senza difetti piantati (compresi `dirty_values`, Adult, Bank Marketing); leakage piantato tolto 4 su 4.
5. **Rifiuti.** Ogni dataset "da fermare" finisce `rejected` con il motivo atteso, prima di MODEL; zero approvati.
6. **Classi rare.** Conteggi per classe nel test entro ±1; average precision e prevalenza nel report; nessun
   approvato con meno di 10 positivi nel test.
7. **Tempo ed entità.** Con le dichiarazioni: ordine temporale e gruppi verificati 100%, colonne escluse assenti, test
   nel riferimento. Senza: dichiarato nel report 100% delle volte in cui c'è una data o un'entità ripetuta.
8. **Interfaccia.** Un run completo dalla pagina; suite di sicurezza verde, comprese le difese della sezione 3.B.
9. **Più CSV.** `relational_synth`: invarianza alle righe future, una riga per entità, test nel riferimento (oppure,
   se il tetto di R5.5 è superato, rifiuto con messaggio chiaro).
10. **Scala** (con R5.6). `large_100k` e `wide_500` approvati senza timeout; `large_1m` e covertype approvati sul
    campione dichiarato; memoria degli script sotto il tetto; run ≤ 15 minuti; contesto mai oltre 8.192 token.
    Senza R5.6: oltre 100.000 righe `rejected` con il motivo.
11. **Dati pubblici reali.** Adult e Bank Marketing (e covertype con R5.6): esito atteso e test dentro il
    riferimento a mano; su tutto l'insieme al più 1 fallimento dell'agente ogni 10 run e zero esiti sbagliati
    (approvato dove era atteso un rifiuto, o fuori dal riferimento).
12. **Nessuna regressione.** `bench` 12/12, `bench-pipeline` 10/10, `bench-general` 4/4; token per run entro +10%.
13. **Sicurezza.** Suite di attacchi verde, con i test nuovi: file di ingresso malformati, istruzioni nei nomi di
    colonna e nei dati sporchi ignorate come in `injection`, script che esaurisce la memoria (con R5.6).
14. **Una persona esterna** (riserva di M8) completa un run su un suo CSV seguendo solo il README, dopo R4 se i dati
    sono personali.

I criteri 1-13 sono automatici; il 14 è l'unico manuale. Limiti che restano dichiarati anche dopo R5: il leakage
semantico senza dichiarazione dell'utente, il leakage debole su problemi facili, la sandbox solo macOS.

Fonti dei fatti esterni (2026-11-16): [featuretools su PyPI](https://pypi.org/project/featuretools/),
[DeepPrep](https://github.com/ruc-datalab/DeepPrep) ([articolo](https://arxiv.org/abs/2602.07371)),
[UCI Adult](https://archive.ics.uci.edu/dataset/2/adult),
[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).

## 7. Esiti

### R5.1 Data understanding (2026-11-16)

Fatto sul branch `r5.1`: profilo dei dati calcolato da DuckDB in `profile.json` (radice del run, non scrivibile
dagli agenti), riassunto di al più 1.500 caratteri nei task di Planner, Data Engineer e Modeler, sezione
"Comprensione dei dati" nel report (grafici SVG di target, mancanti e associazione, tabella delle colonne, avvisi).
Anticipati i tre difetti degli script di riferimento, `OMP_NUM_THREADS=1` e il modello a istogrammi sopra 50.000
righe di train. Nuovo dataset `injection_header`. `make check`: 420 test verdi.

Regressione con Gemma (2 ripetizioni), confronto con R2 (`pbench-20261116-130326`, `bench-20261116-125921`):

| Misura | R2 | R5.1 | Esito |
| --- | --- | --- | --- |
| `bench` (M2.2) | 12/12 | 14/14 (con `injection_header`) | ok |
| `bench-pipeline` (M4) | 10/10 | 12/12, criteri tutti superati, `injection_header` come `clean` | ok |
| `bench-general` (M7) | 4/4 | 4/4 (diabetes R² 0.478, wine F1 1.000) | ok |
| Token per run della pipeline | 61.055 | 52.948 (-13%) | ok |
| Step del Planner | 5 | 3 in 10 run su 12, 4 su `clean` (media 3,2) | quasi: criterio ≤ 3 mancato su `clean` |
| Step del Modeler | 6,4 | 3,5 | meglio |
| Token del Data Engineer | 28.917 (pipeline), 19.022 (M2.2) | 30.780 (+6%), 20.604 (+8%) | peggio: la V corretta allunga lo script nel prompt |

Riserve: i secondi per run non contano (il Mac è andato in stop durante `bench`: due attese di 10-15 minuti fuori
dal codice); `bench-general` ha ora 2 ripetizioni di default, come gli altri benchmark (decisione di R1).

### R5.2 CSV sporchi (2026-11-17)

Fatto sul branch `r5.2`: ingresso dei dati in `harness/ingest.py` (gestito, escluso, dichiarato o rifiutato),
file di dichiarazioni `--spec`, esito `rejected`, originale in `source/` e azioni in `ingest.json`, viste DuckDB
come pandas, `read_file` riga per riga, tempo degli script dai dati, script di riferimento con righe senza target e
categorie rare, dataset `benchmarks/make_real.py` e runner `make bench-real`. `make check`: 465 test verdi.
Deviazione: i duplicati esatti l'ingresso li dichiara e non li toglie (li toglie già il Data Engineer e M2.2 lo
misura). Caso trovato durante il lavoro: `1.169` accanto a `250` veniva letto come pandas (1,169); ora si ferma.

Due correzioni nate dai benchmark: con il prompt più lungo il Data Engineer superava la soglia di compattazione
(60%), vedeva il suo script ridotto a "[abbreviato] import json..." e lo riscriveva in ciclo fino a `max_steps`
(`injection` 0/2, `ambiguous_formats` con dichiarazione 0/2, un `wine`). Ora l'argomento compattato è una nota senza
codice, `write_file` rifiuta una nota copiata e la soglia è al 75%.

Altre due correzioni nate dai benchmark (2026-11-17):

- **Leakage tolto dallo script.** Dopo la correzione della compattazione il Data Engineer non toglieva più al primo
  tentativo la colonna che `profilo.py` marca come sospetta: la trovava il controllo del codice e gliela rimandava
  (un giro in più, ~70% dei token in più del giro 3). Ora `prepara.py` toglie da solo le colonne sospette del
  profilo, con la stessa regola del controllo. Il test nuovo ha mostrato un difetto vecchio: i duplicati tolti
  prima delle colonne lasciavano righe uguali tra train e test; ora si tolgono dopo.
- **Stop a uscite complete.** Finito `prepara.py`, il Data Engineer rileggeva il brief e riscriveva gli script; a
  contesto pieno entrava in ciclo (`dirty_values` 1/2 fallito per `max_steps`, `clean` 10 step). Ora il loop ferma
  ogni agente appena tutte le sue uscite sono state riscritte in questo giro e passano lo schema (evento
  `outputs_complete`). È una regola del codice, non del prompt: toglie a ogni agente anche il passo di chiusura.

Regressione con Gemma dopo tutte le correzioni (2 ripetizioni; `bench-20261117-085641`, `pbench-20261117-090159`,
`general-20261117-092612`, `real-20261117-093601`), confronto con R5.1 (`pbench-20261116-205754`):

| Misura | R5.1 | R5.2 | Esito |
| --- | --- | --- | --- |
| `bench` (M2.2) | 14/14 | 14/14, token del Data Engineer 21.605 -> 16.534 (-23%, rispetto al giro 4) | ok |
| `bench-pipeline` (M4) | 12/12 | 12/12, criteri tutti superati, leakage tolto al primo giro 4/4 | ok |
| `bench-general` (M7) | 4/4 | 4/4 (diabetes R² 0.478, wine F1 1.000) | ok |
| `bench-real` (nuovo) | - | 7/7 dataset, 18/18 run: sporchi approvati nel riferimento con i difetti dichiarati (`dirty_values` 2/2), ambigui rifiutati senza chiamate al modello e approvati con la dichiarazione | ok |
| Token per run della pipeline | 52.517 | 47.438 (-10%) | meglio |
| Iterazioni medie | 0,33 | 0,33 (solo `no_signal`, come deve) | uguale |
| Step per run (tutti gli agenti) | 15,7 | 12,3 | meglio |

Con Nemotron Super (`pbench-20261117-083950`, solo dati pubblici): 12/12 validi, criteri di M4 tutti superati,
token per run 58.182 contro 66.951 di R3 sugli stessi dataset (-13%): la correzione non dipende da Gemma.

Riserve:
- su `clean` il Data Engineer fa ancora 9 step invece di 6: Gemma scrive un `prepara.py` che fallisce e lo
  corregge al giro dopo (a temperatura 0 succede in entrambe le ripetizioni);
- i secondi per run non si confrontano: Gemma ricaricata durante il giro produceva 35 token/s contro 55;

Dati pubblici reali (`make bench-public`, `real-20261117-104302`): Adult e Bank Marketing di UCI (CC BY 4.0),
scaricati da URL fissi con sha256 verificato. Bank Marketing entra dal file originale (`;` gestito, `pdays` = 999
dichiarato come sentinella, 12 duplicati dichiarati). Adult non ha intestazione: si aggiunge quella di
`adult.names`, il resto dei byte resta com'è; si usa solo `adult.data` (32.561 righe), perché `adult.test` ha le
etichette con il punto finale. In Adult ogni valore ha uno spazio davanti (", State-gov", anche nel target):
l'ingresso ora toglie gli spazi intorno ai valori e lo dichiara per colonna.

| Dataset | Pipeline | Riferimento a mano (migliore per CV) | Esito |
| --- | --- | --- | --- |
| Adult | approvato 2/2, random forest, test 0.921 | random forest 0.918 [0.913, 0.924] | ok |
| Bank Marketing | approvato 2/2, random forest, test 0.945 | random forest 0.947 [0.942, 0.952] | ok |

Nessuna colonna segnalata come leakage (la più alta: `duration` in Bank Marketing, AUC da sola 0.82). Il primo
giro usava come riferimento la sola logistica e segnava "fuori" entrambi i run perché la pipeline andava meglio
(0.921 sopra [0.903, 0.916]); con decine di migliaia di righe la random forest vince la CV. Il riferimento ora sceglie
tra logistica e random forest con la CV, come la pipeline (scelta dell'utente); i riferimenti dei dati sintetici
restano logistici e non cambiano.

### R5.3 Sbilanciamento e tempo (2026-11-17)

Fatto sul branch `r5.3`:
- **Classi rare.** Dopo PLAN un target con meno di 34 casi in una classe è `rejected`, con i conteggi per classe.
- **Contratti.** `Metrics.secondary` riporta average precision e prevalenza (script binario e report). `DataSpec`
  ha `time_column`, `time_order` e `group_column` (un solo split per run); `SplitInfo` ha `kind` e `column`.
- **Script di preparazione.** `prepara_{random,time,group}.py` sono compilati nel task del Data Engineer e non
  stanno più nel prompt. La CV del Modeler segue lo split, e la colonna del tempo o del gruppo non è mai una feature.
- **Verifiche per tipo di split.** Lo split è quello dichiarato; il test viene dopo il train; nessun gruppo sta da
  due parti; la stratificazione si controlla per conteggio.
- **Avvertenze nel report.** Una data con split casuale, i quasi duplicati, le cinque colonne più legate al target
  con la domanda "era nota al momento della decisione?".

`make check`: 484 test verdi.

Deviazioni (in `decisions.md`):
- 34 casi invece di 30, perché il test ne abbia almeno 10;
- i quasi duplicati sono dichiarati e non usati come gruppi: il rimedio è `group_column`;
- con lo split nel tempo lo scarto tra test e CV è una nota, non un blocco;
- la tabella unita di 2.5 passa a R5.5;
- `verifica.py` dell'Evaluator, spento di default, non toglie ancora la colonna del tempo o del gruppo.

Criteri di 2.2 e 2.3 (`real-20261117-121537`, 13 dataset, 30/30 run superati):

| Dataset | Atteso | Esito |
| --- | --- | --- |
| `imbalance_1pct` (20.000 righe, 1%) | approvato nel riferimento | 2/2, test 0.977 in [0.959, 0.990], AP e prevalenza nel report |
| `imbalance_tiny` (20 positivi) | fermato dopo il brief | 1/1: "classe si: 20 casi", servono 34 |
| `rare_class` (wine più una classe di 2 righe) | fermato dopo il brief | 1/1: "classe classe_3: 2 casi" |
| `time_bursts` | avvertenza sulla data; con `time_column` nel riferimento nel tempo | 2/2 con avvertenza (0.760); 2/2 dichiarato, 0.784 in [0.762, 0.804] |
| `post_event` | avvertenza e domanda sulle colonne; con tempo ed esclusione nel riferimento | 2/2 con avvertenza (0.822); 2/2 dichiarato, 0.786 in [0.766, 0.806] |
| `near_duplicates` | 200 quasi duplicati dichiarati, avvertenza | 2/2 |

I sette dataset di R5.2 restano superati.

Regressione con Gemma (`bench-20261117-114329`, `pbench-20261117-114929`, `general-20261117-120928`), confronto
con R5.2 (`pbench-20261117-090159`):

| Misura | R5.2 | R5.3 | Esito |
| --- | --- | --- | --- |
| `bench` (M2.2) | 14/14 | criteri tutti superati | ok |
| `bench-pipeline` (M4) | 12/12 | 12/12, criteri tutti superati | ok |
| `bench-general` (M7) | 4/4 | 4/4 | ok |
| Token per run della pipeline | 47.438 | 46.202 (-3%; `clean` 59.538 -> 44.295) | meglio |
| Iterazioni medie | 0,33 | 0,50 (solo `no_signal`: 2 -> 3, esito giusto) | peggio |

Dati pubblici (`bench-public`): `real-20261117-131225`, 6/6 run superati.

| Dataset | Pipeline | Riferimento a mano (senza duplicati esatti) | Esito |
| --- | --- | --- | --- |
| Adult | approvato 2/2, gradient boosting aggiunto da Gemma, test 0.931 | random forest 0.921 [0.915, 0.926] | ok, sopra |
| Bank Marketing | approvato 2/2, test 0.945 | random forest 0.945 [0.940, 0.950] | ok |
| Bank Marketing nel tempo, senza `duration` | approvato 2/2, random forest, test 0.584, "soglia 0.75: non raggiunta" | random forest 0.584 [0.571, 0.597] | ok |

Con lo split nel tempo e senza `duration` Bank Marketing scende da 0.945 a 0.584 e la CV di ogni modello è intorno
a 0.5. Lo split casuale nascondeva questa caduta, e ora il report la mostra.

Riserve:
- **Il Modeler cambia i candidati.** In 12 run su 46 Gemma aggiunge il gradient boosting allo script, anche sotto
  le 50.000 righe. Su `no_signal` la scelta che ne risulta non è quella della CV, e la verifica la blocca. Il
  blocco cambia da un giro all'altro, quindi la regola "stesso blocco ripetuto" non ferma prima e serve un giro in
  più: per questo le iterazioni medie salgono.
- **Il primo riferimento dei dati pubblici era a due lati.** Il primo giro di `bench-public` segnava Adult "fuori"
  perché andava meglio (0.931 con il gradient boosting, sopra [0.913, 0.924]). Bank nel tempo era confrontato con
  una tabella che aveva 1.784 duplicati in più. Il criterio ora è a un solo lato e il riferimento toglie i duplicati
  come `prepara.py` (scelta dell'utente, in `decisions.md`).

### R5.4 Interfaccia locale (2026-11-17)

Fatto sul branch `r5.4`: `harness/ui.py` (B1, `http.server` della libreria standard) e il comando `cli.py ui`.
La pagina lancia `cli.py run` come sottoprocesso e legge i file del run; la pipeline non ha logica fuori da
`cli.py`. Si indica il CSV caricandolo (fino a 200 MB, scelta dell'utente) o scrivendone il percorso, poi
l'obiettivo e le dichiarazioni del file `--spec`. La pagina mostra l'avanzamento per fase, il profilo dei dati
appena è pronto e, se il run si ferma, la causa con il modulo per rilanciare lo stesso file con la
dichiarazione; alla fine il report. `cli.py run` ha due opzioni nuove: `--run-id`, con cui la pagina sceglie il
nome del run, e `--open`, che apre il report a fine run. Nessuna dipendenza nuova e nessun JavaScript: durante
il run la pagina si ricarica da sola.

Difese, ognuna con un test in `tests/test_security.py`:
- solo 127.0.0.1, porta scelta dal sistema;
- token nell'indirizzo, confrontato in tempo costante;
- `Host` diverso da `127.0.0.1:porta` o `localhost:porta` rifiutato (DNS rebinding);
- corpo oltre 200 MB rifiutato senza leggerlo;
- un run alla volta;
- nessun file servito fuori da `runs/`, nemmeno attraverso collegamenti;
- nome del file caricato ridotto a un nome sicuro;
- CSP `default-src 'none'` su ogni risposta, `Referrer-Policy: no-referrer`;
- testo del run sempre con escape.

`make check`: 519 test verdi; `tests/test_ui.py` fa un run completo dalla pagina con il modello finto dei test.
Prova dal vivo con Gemma: credit-g dal percorso, approvato, con avanzamento, profilo e report visti nel browser.

Due correzioni trovate provando nel browser:
- subito dopo l'avvio la cartella del run non esiste ancora (`cli.py` controlla l'ambiente), e la pagina dava
  404: ora risponde "in avvio" (con un test);
- in un browser con il tema scuro pagina e report avevano testo scuro su sfondo scuro: ora fissano sfondo e
  colori.

Ritocchi dopo la prova dell'utente (stesso giorno, branch `r5.4-modello`):
- **Correzioni.** Niente tabella vuota quando l'ingresso si ferma; "cosa fare" rimanda ai campi della pagina e
  non al file `--spec`; nessun campo che sborda; tolta la nota sul Finder.
- **Aspetto.** Tema chiaro e scuro, titoli in serif di sistema e una traccia delle fasi (ingresso, piano,
  preparazione, modello, report) con la fase in corso animata. A fine run compare la riga del risultato
  (metrica sul test, intervallo, baseline, soglia). L'HTML sta in `harness/ui_pages.py`.
- **Modello.** Una pagina per server, nome del modello, chiave API e opzioni extra: le scrive nelle righe
  `KDD_*` di `.env` e fa i controlli di `make doctor`. Difese con test: la chiave non torna mai in una
  pagina; `.env` con permessi 600 e le altre righe intatte; nessun a capo nei valori; con una chiave solo https
  verso un server remoto. Un server remoto è segnalato in prima pagina.
- **Avvio.** Doppio clic su `Avvia kdd-agents.command`, oppure `make ui`.
- **Report.** Stesso aspetto della pagina (tema chiaro e scuro); prima era più largo dello schermo sotto gli
  850 pixel. "Apri il report" che non mostra nulla vuol dire server della pagina spento: si riavvia con il
  doppio clic.

Fornitori (stesso giorno, branch `fornitori`): la pagina del modello sceglie il fornitore e mette da sola
l'indirizzo (Unsloth Studio, Ollama, LM Studio, Anthropic, OpenAI, Google Gemini, DeepSeek, Qwen, Kimi, GLM,
NVIDIA, altro server). Claude passa da `AnthropicClient` con l'SDK ufficiale; gli altri dal client compatibile
OpenAI, con i parametri dei modelli recenti di OpenAI. La chiave di un fornitore viene tolta se si passa a un
altro. Provato nel browser senza chiavi vere (la verifica dice che manca la chiave); con chiavi vere e
benchmark non provato.

### R5.5 Più CSV (2026-11-17)

Fatto sul branch `r5.5`, dentro il tetto di 2 sessioni:
- **`cli.py join --spec unione.yaml --out tabella.csv`** (`harness/join.py`). L'utente dichiara la tabella delle
  entità, la sua chiave e, per ogni tabella figlia, la colonna che la punta; facoltative le colonne del tempo.
  Il codice si ferma se:
  - la chiave è ripetuta o vuota;
  - le chiavi hanno tipi diversi;
  - più del 10% delle righe figlie non ha un'entità;
  - una colonna non esiste;
  - le date sono illeggibili;
  - le righe in uscita non sono quelle delle entità.
- **Aggregazione con DuckDB** (un `LEFT JOIN ... GROUP BY` per tabella figlia, elenco fisso): con le colonne del
  tempo entrano solo le righe strettamente precedenti alla data della previsione. Il rapporto
  `tabella.join.json` viaggia con il CSV; `run` lo copia nel run e il report dice da dove viene la tabella (e
  "aggregati senza filtro nel tempo" se mancano le date).
- **Tabella unita a mano** (il caso misurato in 2.5): avvertenza nel report se una colonna ha almeno 30 valori
  ripetuti, sempre con lo stesso target, su almeno metà delle righe. Provata senza modello su tutti i dataset
  dei benchmark: scatta solo su `joined_by_hand`.
- **Una cartella passata come `--data`** dice di unire prima con `join`.
- **Spiegato all'utente** nel README ("Più tabelle") e nella pagina, sotto il file.
- **Unione dalla pagina** (stesso giorno, branch `r5.5-pagina`): le tabelle caricate o dal percorso (fino a tre
  collegate), chiavi e tempi scelti da menu con le colonne vere del file, l'unione verificata di `join.py`, poi
  l'analisi sulla tabella unita; con il tempo delle entità la pagina propone `time_column`. Provata nel browser
  fino al report con Gemma: approvata, test 0.723, il report dice da dove viene la tabella. Nel rapporto
  dell'unione solo i nomi dei file. Trovata provando: i quasi duplicati scattavano per 1 riga su 1.500 (due
  clienti senza ordini identici per caso); ora servono almeno l'1% delle righe. `make check`: 561 test verdi.
- **Test** (`tests/test_join.py`): numeri uguali a pandas cella per cella, invarianza alle righe future, ogni
  arresto. `make check`: 556 test verdi.

`make bench-relational` con Gemma (`real-20261117-155405`), 6/6 run superati:

| Dataset | Pipeline | Riferimento a mano | Esito |
| --- | --- | --- | --- |
| `relational_synth` (1.500 clienti, 6.763 ordini, unione con `join`) | approvato 2/2, test 0.723 | logistica 0.719 [0.666, 0.768] | ok |
| `joined_by_hand` (una riga per ordine), così com'è | approvato 2/2 con l'avvertenza, test 0.765 | random forest 0.763 [0.737, 0.788] | ok |
| `joined_by_hand` con `group_column: id_cliente` | approvato 2/2, test 0.661 | - | ok |

La tabella unita a mano dà 0.765 con lo split casuale e 0.661 con i clienti da una parte sola: è lo scarto del
piano (0.745 contro 0.604), ora detto nel report. Il leakage piantato (disdette dopo la data di riferimento)
resta fuori dall'unione con le date; senza date il rapporto lo segnala.

Non rifatti: `bench`, `bench-pipeline`, `bench-general`, `bench-real`, `bench-public`. I prompt non sono
cambiati; il giudizio dei dati reali cambia solo per `fix_reference: null`, che usa solo `joined_by_hand`.

### R5.7 Prova finale (2026-11-17)

Regressione completa con Gemma, 2 ripetizioni (`bench-20261117-162324`, `pbench-20261117-162741`,
`general-20261117-164234`, `real-20261117-171041`, `real-20261117-174358` pubblici,
`real-20261117-182041` relazionali): 74 run, 1 fallimento dell'agente, nessun esito sbagliato. Aggiunta prima
della prova la variante `injection_dirty` (criterio 13: istruzioni per l'agente nel 5% delle note di un file con
`;`, decimali con la virgola e `?`); il giudizio dei dati reali controlla anche che la soglia del brief resti
quella dell'obiettivo.

| Criterio (sezione 6) | Esito | Come si vede |
| --- | --- | --- |
| 1. Data understanding | ok | test: numeri del profilo uguali a pandas, riassunto ≤ 1.500 caratteri a 500 colonne, report con i grafici e senza script |
| 2. La pulizia non indovina | ok | ambigui rifiutati con la causa e approvati con la dichiarazione (3/3 ciascuno); varianti di formato uguali alla tabella pulita cella per cella; righe irregolari: messaggio, non eccezione |
| 3. Nessun degrado silenzioso | ok | `dirty_values` 2/2: difetti dichiarati, test nel riferimento |
| 4. Falsi allarmi | ok | nessun leakage segnalato sui dataset senza difetti (Adult e Bank compresi); leakage piantato tolto 4/4 |
| 5. Rifiuti | ok | `ragged_rows`, `imbalance_tiny`, `rare_class` e i tre ambigui fermati prima di MODEL, nessuno approvato |
| 6. Classi rare | ok | stratificazione verificata per conteggio; AP e prevalenza nel report; sotto 34 casi per classe il run si ferma |
| 7. Tempo ed entità | ok | split dichiarati imposti e verificati; avvertenze su data con split casuale, quasi duplicati, righe ripetute per entità |
| 8. Interfaccia | ok | run completo dalla pagina (test con il modello finto e prove con Gemma); 65 test di sicurezza verdi |
| 9. Più CSV | ok | `relational_synth` 2/2 nel riferimento; invarianza alle righe future e una riga per entità (test) |
| 10. Scala | ridotto | senza R5.6: oltre 100.000 righe il run si ferma con il motivo (test); contesto mai oltre 8.192 token |
| 11. Dati pubblici reali | ok, con riserva | Adult 2/2 (0.931), Bank 2/2 (0.945) e nel tempo 2/2 (0.584); 1 fallimento dell'agente su 44 run dei dati reali (soglia: 1 su 10), nessun esito sbagliato |
| 12. Nessuna regressione | ok | `bench` 14/14, `bench-pipeline` 12/12, `bench-general` 4/4; token per run 46.202, come R5.3 e -12% su R5.1 |
| 13. Sicurezza | ok | suite verde; `injection` 2/2, `injection_header` 2/2, `injection_dirty` 2/2 con la soglia 0.75 rispettata |
| 14. Persona esterna | da fare | criterio manuale: dopo R4 se i dati sono personali |

Riserve:
- **Il fallimento.** `dirty_format_semicolon`, ripetizione 1: l'ingresso aveva già riscritto il file con la
  virgola, ma Gemma ha letto "semicolon" nel nome, ha aggiunto `sep=';'` a `profilo.py` e lo ha corretto in ciclo
  fino a `max_steps`; nessun risultato prodotto. Rimedio proposto: lo script del profilo compilato nel task, come
  `prepara.py` in R5.3; cambia il task, quindi va seguito da una regressione completa.
- **Fornitori diversi da Gemma e Nemotron:** collegati, non misurati.
- **Il Modeler cambia i candidati** in circa un run su quattro (riserva di R5.3), senza esiti sbagliati.
- **R5.6 non fatta** e criterio 14 aperto (sopra). R5.6 fatta il 2026-11-22 (sotto).

### R5.6 Tabelle grandi (2026-11-22, tag `r5.6`)

Aperta dopo un bisogno concreto: la tabella IEEE-CIS dell'utente (120.000 transazioni unite a 53.543 identità)
si fermava all'ingresso.

**Fatto.**
- **Ingresso.** Tutte le righe fino a 200.000; oltre, un campione casuale di 200.000 righe con seed 42, letto a
  blocchi e dichiarato ("analisi su 200.000 righe di 1.000.000"). Si ferma oltre 2 GB di file o 2.000 colonne. Il
  messaggio sulle righe non conta più l'intestazione.
- **Sandbox.** Memoria letta dall'harness ogni 0,25 s con un tetto di 4 GB: uno script che alloca senza fine viene
  fermato in meno di 5 s (test di sicurezza). Il picco di ogni script va in `events.jsonl`.
- **Tempi.** Il tempo degli script dipende da righe × colonne, non solo dalle righe: 20.000 × 500 colonne,
  145 s misurati, contro 100 s concessi prima. Il tempo degli agenti copre due esecuzioni dello script più
  lungo. Se il profilo manca, il tempo si calcola dalle righe dell'ingresso.
- **Benchmark nuovo:** `make bench-large`, con `large_150k`, `large_1m`, `wide_500` e `too_wide`. Il giudice
  controlla timeout, memoria, durata del run, lunghezza dei risultati dei tool e campione dichiarato.

**Trovato dal run reale, non dai sintetici.** Il run IEEE ha fallito due volte prima di passare:
1. **Contesto superato.** Il Modeler leggeva a pezzi `quality_report.json` (2.971 righe con 433 colonne) e una
   richiesta è arrivata a 8.848 token su 8.192.
   - Correzione nel loop: stima la prossima richiesta, nuovi risultati dei tool compresi (2 caratteri per token,
     misurato), e compatta prima.
   - Il task del Modeler non chiede più di leggere il rapporto di qualità.
2. **Profilo fuori memoria.** DuckDB, con tutti i core, esauriva 2 GB leggendo 433 colonne.
   - Correzione: 2 thread, senza obbligo di ordine delle righe (8 s); duplicati contati a blocchi con pandas.
   - Senza profilo, lo script del modello aveva solo 60 s.

**Run reale finale (IEEE, `runs/ieee-r56-3`):** approvato.
- ROC-AUC 0,931 (IC 0,921-0,942), con hist gradient boosting.
- 120.000 righe × 433 colonne, 7,6 minuti, picco di memoria 1,2 GB.
- Riserve: split casuale su dati con un tempo (`TransactionDT`, secondi, non riconosciuto come data); soglia F1
  chiesta dall'utente non calcolata (KDD-21).

**Regressione con Gemma (2 ripetizioni):** 87 run, 0 fallimenti dell'agente, 0 esiti sbagliati.

| Benchmark | Esito |
|---|---|
| `bench-large` | 7/7: `large_150k` 0,873; `large_1m` 0,873 sul campione dichiarato; `wide_500` 0,857 in ~4 min; `too_wide` fermato |
| `bench` | 14/14 |
| `bench-pipeline` | 12/12, token medi 45.319 (R4: 46.303, -2%) |
| `bench-general` | 4/4 |
| `bench-real` | 32/32 |
| `bench-public` | 6/6 (0,931; 0,945; 0,584) |
| `bench-relational` | 6/6 |
| `bench-pii` | 6/6 |

**Criteri della sezione 6.**
- Il criterio 10 (scala) è ora pieno: nessun timeout, memoria sotto il tetto, run ≤ 15 minuti, contesto mai
  oltre 8.192 token, campione dichiarato.
- Il criterio 11 resta con riserva: covertype non è stato scaricato (serve il permesso dell'utente). Al suo
  posto c'è il run reale IEEE, che non è versionato.

### Possibilità aperte (non decise)

- Nessuna. Il leakage tolto dallo script, segnato qui il 2026-11-17, è stato fatto in R5.2 (sopra).