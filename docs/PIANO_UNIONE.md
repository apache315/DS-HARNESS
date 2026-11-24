# Piano · Unione semplice (KDD-28)

Scritto il 2026-11-24, da approvare. Progetto Linear "Unione semplice" (P-KDD-2): KDD-29 proposta delle
chiavi, KDD-30 anteprima, KDD-31 prova d'uso; KDD-32 (catene e finestre di tempo) resta fuori.

## 1. Il problema

L'unione di R5.5 calcola bene: i test confrontano ogni numero con pandas, bench-relational dà 6 su 6,
e l'unione 1 a 1 di KDD-45 porta le colonne così come sono. Ma si usa male. Il giudizio dell'utente è
stato "complicatissima, non si capisce niente":
- al passo 2 della pagina ci sono quattro menu per tabella (chiave e data), tutti vuoti, con nomi di
  colonne che bisogna già conoscere;
- non si vede niente prima di unire: righe scartate, colonne create e il risultato si scoprono dopo;
- un errore (chiave sbagliata, tipo diverso) arriva solo come messaggio, dopo aver premuto Unisci.

## 2. Cosa resta uguale

Le verifiche di `run_join` non cambiano e girano sempre, anche dopo la proposta:
- chiave delle entità unica e mai vuota;
- chiavi dello stesso tipo;
- al massimo il 10% di righe figlie senza entità;
- una riga per entità;
- filtro nel tempo.

Anche il file `unione.yaml`, il comando `cli.py join --spec` e il rapporto `tabella.join.json` restano
come sono. La proposta scrive una `JoinSpec` normale: chi la vuole cambiare la cambia, e da lì in poi
il percorso è quello di oggi.

## 3. Le scelte

### U.1 · Proposta delle chiavi e delle date (KDD-29)

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| **A. Regola deterministica nel codice** (DuckDB, nessun modello) | Nessun dato esce; la proposta è solo un default, le verifiche restano | Poche query aggregate | Una funzione, con il motivo di ogni scelta | **Scelta** |
| B. Un modello linguistico propone `unione.yaml` | Nomi e valori delle colonne al modello | Una chiamata, lenta in locale | Meno prevedibile | Scartata (revisione del 2026-11-18, voto 6/10) |
| C. Featuretools | Nessun problema | Genera centinaia di colonne | Dipendenza grossa | Scartata (5/10) |

**La regola** (`join.suggest(entities, children) -> Suggestion`):

1. **Tabella principale:** la sceglie l'utente, come oggi (al passo 1 la pagina chiede "la tabella con una
   riga per ciò che prevedi"; da riga di comando è il primo file). Il piano iniziale la deduceva dalla
   colonna da prevedere, ma l'obiettivo si scrive dopo l'unione. Se i dati dicono il contrario (la figlia
   ha la chiave unica e la principale no) la proposta lo scrive come avvertenza.
2. **Chiave delle entità:** una colonna intera o di testo della principale, con valori tutti diversi e mai
   vuoti. Decimali e date non sono candidate: sono uniche per caso.
3. **Collegamento:** per ogni tabella figlia, una colonna dello stesso tipo con almeno il 90% dei valori
   non vuoti presenti nella chiave. Le candidate si ordinano così:
   - stesso nome della chiave (`id_cliente` e `id_cliente`);
   - nome che contiene quello della chiave o finisce con `id` (`cliente_id`, `idcliente`);
   - solo per i valori: proposta ma marcata "da controllare". Un'età tra 18 e 80 è "contenuta" in
     qualunque chiave da 1 a 1.500.
   - Due candidate allo stesso livello: nessuna proposta, e si chiede. Meglio un menu vuoto che una chiave
     sbagliata.
4. **Date:** se una tabella ha esattamente una colonna di date, è proposta. Nella principale è il momento
   della previsione, nella figlia quando è avvenuta la riga, quindi contano solo le righe precedenti. Con
   più colonne di date non si propone niente e si dice quali sono: scegliere quella sbagliata sposta il
   leakage invece di toglierlo.
5. **Motivi:** ogni scelta porta la sua frase ("valori tutti diversi in 1.500 righe", "il 100% dei
   valori di ordini.id_cliente è in clienti.id_cliente"). La pagina e la CLI la mostrano accanto al menu.

**Costo:** l'unicità di tutte le colonne candidate si conta in una sola query. Poi c'è una query di
copertura per ogni coppia candidata, al massimo 20 per figlia, prese nell'ordine dei nomi. Su IEEE
(120.000 × 394 e 53.543 × 41) l'obiettivo è stare sotto i 5 secondi.

### U.2 · Anteprima prima di unire (KDD-30)

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| **A. Stesse viste SQL di `run_join`, senza scrivere** | Nessun file prima della conferma | Conteggi aggregati e solo 5 righe materializzate | Un parametro, non una seconda implementazione | **Scelta** |
| B. Unire in un file temporaneo e mostrarlo | Un file con dati personali ancora non mascherati in più | Unione completa due volte | Semplice | Scartata |
| C. Anteprima calcolata a parte (pandas) | Nessun problema | Doppio codice | Due conti che possono divergere | Scartata |

`run_join` si divide in due parti:
- `plan_join(spec, base) -> JoinPlan`: verifiche, viste DuckDB, conteggi e nomi delle colonne;
- la scrittura del CSV.

L'anteprima chiama solo `plan_join` e aggiunge `SELECT … LIMIT 5`. I numeri dell'anteprima sono quindi
per costruzione quelli del rapporto finale (criterio 3). Un `JoinError` (chiave non unica, troppe righe
orfane) compare nell'anteprima, con il rimedio, prima che si possa confermare.

**Cosa mostra:**
- righe per tabella;
- righe figlie senza entità, in numero e percentuale;
- righe scartate dal filtro nel tempo;
- unione 1 a 1 o aggregati;
- le colonne che verranno create, raggruppate per tabella;
- le prime 5 righe del risultato;
- le avvertenze di oggi (nessun filtro nel tempo, principale forse invertita).

### U.3 · Prova d'uso (KDD-31)

Una persona che non ha mai visto lo strumento parte dai due CSV di `relational_synth` e arriva al
report, senza aiuto. Si annotano i punti in cui esita o sbaglia, si correggono e si rifà la prova con
un'altra persona. È il criterio vero del progetto.

## 4. Le schermate

I numeri sono quelli veri di `relational_synth` (`tabella.join.json` del benchmark).

### Pagina, passo 1 (invariato nei campi, testo più breve)

```
┌─ Unisci più tabelle ───────────────────────────────────────────────┐
│ La tabella con una riga per ciò che prevedi (es. clienti)          │
│   [ Scegli file ]  clienti.csv                                     │
│ Le tabelle collegate (es. ordini) — fino a tre                     │
│   [ Scegli file ]  ordini.csv                                      │
│                                                                    │
│                                   [ Avanti: proponi l'unione ]     │
└────────────────────────────────────────────────────────────────────┘
```

### Pagina, passo 2: proposta e anteprima nella stessa pagina

```
┌─ Come si collegano ────────────────────────────────────────────────┐
│ clienti.csv · 1.500 righe                                          │
│   Chiave           [ id_cliente ▾ ]  valori tutti diversi           │
│   Data previsione  [ data_rif   ▾ ]  l'unica colonna di date        │
│ ordini.csv · 6.763 righe                                           │
│   Punta a clienti  [ id_cliente ▾ ]  stesso nome; 100% dei valori   │
│                                      in clienti.id_cliente          │
│   Data della riga  [ data_ordine ▾ ] l'unica colonna di date        │
│                                                [ Aggiorna ]        │
├─ Anteprima (nessun file scritto) ──────────────────────────────────┤
│ ✓ 1.500 righe, una per cliente                                     │
│ ✓ ordini: 0 senza cliente · 471 dopo data_rif, esclusi             │
│   → 6 colonne: ordini_n, ordini_importo_sum/avg/min/max,           │
│     ordini_categoria_distinct                                      │
│ ┌────────────┬─────┬─────────┬──────────┬──────────┬─────┐         │
│ │ id_cliente │ eta │ regione │ data_rif │ ordini_n │ …   │         │
│ │ 1          │ 47  │ nord    │ 2024-07… │ 3        │ …   │  5 righe│
│ └────────────┴─────┴─────────┴──────────┴──────────┴─────┘         │
│                                        [ Usa questa tabella ]      │
└────────────────────────────────────────────────────────────────────┘
```

- Senza proposta, il menu resta vuoto e il motivo dice perché ("due colonne possibili: cliente, id_cli").
- Con un errore, l'anteprima mostra il messaggio e il pulsante "Usa questa tabella" non c'è.
- Dopo la conferma resta la pagina di oggi: "Tabella unita · Pronta" e "Avvia l'analisi".

### Terminale

```
$ uv run python cli.py join clienti.csv ordini.csv
Proposta (controlla i motivi):
  entities: clienti.csv   key: id_cliente   time: data_rif
    id_cliente   valori tutti diversi in 1.500 righe
    data_rif     l'unica colonna di date
  ordini.csv   key: id_cliente   time: data_ordine
    id_cliente   stesso nome; 100% dei valori in clienti.id_cliente
Anteprima: 1.500 righe; ordini 0 senza cliente, 471 dopo data_rif esclusi; 6 colonne nuove
  id_cliente  eta  regione  data_rif    ordini_n  ordini_importo_sum …
  1           47   nord     2024-07-25  3         52.23
  …
Scritto unione.yaml (da cambiare a mano, se serve). Per unire:
  uv run python cli.py join --spec unione.yaml --out tabella.csv
```

Il comando con due file propone, mostra l'anteprima e scrive solo `unione.yaml`, che è testo, non dati.
L'unione la fa il comando di sempre, con `--spec`. `--spec … --preview` mostra l'anteprima di un file
già scritto, senza unire.

## 5. Criteri di accettazione

Scritti prima di misurare.

| # | Criterio | Come si verifica |
|---|---|---|
| 1 | La proposta ritrova la spec del benchmark | Su `relational_synth` la `JoinSpec` proposta è uguale a `unione.yaml` del benchmark (test) |
| 2 | Niente proposta se non è plausibile | Tabelle senza colonne comuni, due candidate pari, più colonne di date: menu vuoto e il motivo (test) |
| 3 | L'anteprima dice il vero | I suoi numeri coincidono con `tabella.join.json` dopo l'unione (test) |
| 4 | Nessun file di dati prima della conferma | Dopo l'anteprima, nella cartella non c'è nessun CSV nuovo (test) |
| 5 | Verifiche invariate | I test di `run_join` di oggi passano senza modifiche; bench-relational 6/6 |
| 6 | Caso reale 1 a 1 | IEEE transaction + identity: propone `TransactionID` e l'unione 1 a 1, in ≤ 5 s |
| 7 | Una persona ce la fa da sola | Prova d'uso di KDD-31, con i punti di blocco annotati e corretti |

## 6. Limiti dichiarati

- La proposta guarda nomi, tipi e valori, non il significato: una chiave giusta per i numeri può essere
  sbagliata per il senso. Per questo è un default da confermare, con il motivo in vista.
- Un solo livello, come oggi; le catene si fanno in due passaggi (KDD-32).
- Con più colonne di date la scelta resta all'utente.

## 7. Fasi

| Fase | Cosa | Gemma |
|---|---|---|
| U.1 · 1 sessione | `suggest`, test sui casi dei criteri 1, 2 e 6; `cli.py join A.csv B.csv` | No |
| U.2 · 1 sessione | `plan_join` e anteprima nella CLI e nella pagina (menu già compilati, motivi accanto) | No |
| U.3 · mezza sessione | Prova d'uso con una persona; correzioni; bench-relational per finire | Solo bench-relational (~7 min) |

## 8. Screening (sicurezza, ottimizzazioni, semplicità)

Cosa cambia rispetto alle bozze su Linear (KDD-29, KDD-30, progetto P-KDD-2):

- **Tabella principale scelta dall'utente, non dedotta dal target** (semplicità). Il target si scrive dopo
  l'unione, nella pagina e nella CLI: dedurlo prima voleva dire chiederlo due volte. I dati servono solo
  come controllo ("principale forse invertita").
- **Il solo criterio del 90% non basta** (sicurezza dei risultati). Una colonna piccola, come un'età, è
  "contenuta" in qualunque chiave numerica. Prima viene il nome; i soli valori danno una proposta marcata
  "da controllare"; due candidate pari non danno nessuna proposta.
- **Niente data proposta se le date sono più di una** (sicurezza): la data sbagliata non toglie il leakage
  nel tempo, lo sposta.
- **Anteprima dalle stesse viste SQL, senza file temporanei** (ottimizzazioni e sicurezza). Nessuna copia
  dei dati ancora non mascherati, nessuna unione fatta due volte, numeri uguali per costruzione.
- **La CLI scrive solo `unione.yaml`** (semplicità): un file che si legge e si corregge. L'unione resta un
  comando a parte, quello di oggi.
- **Una sola pagina in più? No** (semplicità): proposta e anteprima stanno nel passo 2 che c'è già. Se la
  pagina locale verrà tolta (KDD-37), la logica resta in `join.py` e la CLI la usa uguale.

## 9. Esiti

### U.1 · fatta il 2026-11-24 (piano approvato lo stesso giorno, tag `u.1`)

- **`join.suggest(entities, children) -> Suggestion`** con la regola della sezione 3. `Suggestion.spec()`
  dà la `JoinSpec`, oppure None se manca una chiave.
- **`cli.py join A.csv B.csv`** scrive solo `unione.yaml`, con i motivi come commenti e `DA SCEGLIERE`
  dove non propone. Non sovrascrive un `unione.yaml` che c'è già. L'unione resta `--spec … --out`.
- **Criterio 1:** su `relational_synth` la proposta è uguale a `unione.yaml` del benchmark (test, anche
  dal comando).
- **Criterio 2:** nessuna proposta, con il motivo, in quattro casi (test):
  - due candidate pari;
  - nessun collegamento;
  - più colonne di date;
  - principale forse invertita.
- **Criterio 6:** sulle tabelle IEEE dell'utente (120.000 e 53.543 righe) propone `TransactionID` per
  entrambe, in 1,3 s. Le date mancano: `TransactionDT` è un numero di secondi, non una data.
- **Criterio 5:** `make check` 638 test, quelli di `run_join` invariati.
- **Da fare in U.2:** anteprima nella CLI e nella pagina, e menu della pagina già compilati con i motivi.

### U.2 · fatta il 2026-11-24 (tag `u.2`)

- **`plan_join(spec, base) -> JoinPlan`** fa verifiche, viste e conti senza scrivere niente. `run_join`
  è `plan_join` più la scrittura del CSV e del rapporto. `JoinPlan.rows(5)` materializza solo le righe
  dell'anteprima. `ChildReport.after_time` conta le righe successive al momento della previsione.
- **CLI:**
  - `cli.py join A.csv B.csv` mostra l'anteprima subito dopo la proposta;
  - `cli.py join --spec unione.yaml --preview` la mostra per un file già scritto;
  - i valori che vengono dai dati sono ripuliti dai caratteri di controllo prima di essere impaginati.
- **Pagina:**
  - il passo 2 si apre con i menu già compilati dalla proposta e il motivo sotto ogni menu (in colore se
    "da controllare");
  - sotto c'è l'anteprima (righe per tabella, senza entità, escluse per il tempo, colonne nuove, 5 righe
    con i valori come nel CSV), con i pulsanti "Aggiorna l'anteprima" e "Usa questa tabella";
  - se una verifica non passa l'anteprima lo dice e non si può confermare;
  - cambiare le scelte toglie la tabella unita precedente.
- **Criterio 3:** il rapporto dell'anteprima è uguale a quello dell'unione, e le prime righe coincidono
  (test). Nel browser, su `relational_synth`: 6.763 ordini, 0 senza entità, 471 esclusi per il tempo,
  6.292 usati, prima e dopo la conferma.
- **Criterio 4:** prima della conferma nella cartella del lavoro ci sono solo `tables.json`,
  `choices.json` e `reasons.json` (nomi di colonne e motivi), mai dati (test della CLI, della pagina e
  prova nel browser).
- **Criterio 5:** `make check` 641 test; quelli di `run_join` invariati.
- **Resta U.3:** la prova d'uso con una persona che non conosce lo strumento (KDD-31), poi
  bench-relational.
