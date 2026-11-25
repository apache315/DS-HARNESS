# Affidabilità dei risultati: piano

Scritto il 2026-11-22, da approvare ([KDD-18](https://linear.app/kdd-agents/issue/KDD-18)). Niente codice
prima del sì. Ogni scelta pesata su sicurezza, ottimizzazioni e semplicità; dove esiste un meccanismo
collaudato (scikit-learn) si copia quello.

**Obiettivo.** Il report dice tre cose che oggi non dice, e le dice con numeri calcolati dal codice:
- quale risultato minimo l'utente aveva chiesto, senza soglie inventate dal Planner;
- come usare il modello: a che probabilità segnalare un caso, e cosa succede sul test;
- quando un risultato è forte perché una o due colonne contengono l'esito, anche se nessuna, da sola,
  lo rivela.

**Tecnologie.** Nessuna dipendenza nuova: scikit-learn 1.9.1 (già presente) per
`permutation_importance` e per i calcoli di precisione e richiamo. Nessun nuovo agente, nessun nuovo
prompt oltre al Planner.

## 1. Cosa ha mostrato il run IEEE (2026-11-21)

L'obiettivo dei due run era lo stesso: *"Ottimizza per AUC-ROC e scegli una soglia che massimizzi F1."*

| # | Problema | Dove | Cosa è successo |
|---|---|---|---|
| 1 | Due "soglie" confuse | `brief.json` | Il Planner ha scritto `threshold` 0,75 in un run e 0,5 nell'altro. Nessuna delle due l'ha detta l'utente. Con 0,5 una ROC-AUC "raggiunge la soglia" anche tirando a caso |
| 2 | La soglia che l'utente chiedeva non c'è | report | "Una soglia che massimizzi F1" è un **punto di decisione** (a che probabilità segnalo una transazione). Nessuno lo calcola: il campo `costs` del brief esiste ma nessuno lo usa |
| 3 | Leakage che sfugge | `check_leakage_screen` | I controlli guardano una colonna alla volta. Su Bank Marketing senza dichiarazione `duration` (nota solo a telefonata finita, lo dice UCI) passa: da sola ha un'AUC sotto 0,9, ma il modello arriva a 0,945 grazie a lei |

Il punto 3 vale anche per le combinazioni (`totale − netto` che rivela una tassa applicata dopo l'esito):
oggi nessun benchmark le contiene, quindi nessuno sa se sfuggono.

## 2. Come lo fanno i grandi

| Fonte | Meccanismo | Cosa copiamo |
|---|---|---|
| scikit-learn `TunedThresholdClassifierCV` (dalla 1.5) | Sceglie la soglia di decisione sulle previsioni di una validazione incrociata interna, massimizzando una metrica (F1) o minimizzando un costo dato come matrice di guadagni | La regola: la soglia si sceglie su previsioni fuori dal fold, mai sul test. Non la classe: rifà la CV (tempo doppio) e i numeri resterebbero dentro lo script del Modeler |
| scikit-learn `permutation_importance` | Mescola una colonna alla volta su dati di validazione e misura quanto peggiora il risultato. Funziona con qualunque modello | Il calcolo, così com'è. Una coppia che rivela l'esito solo insieme risulta importante in **entrambe** le colonne: mescolarne una rompe la combinazione |
| Kaufman, Rosset, Perlich, *Leakage in data mining* (KDD 2011) | Il leakage si previene separando ciò che era noto al momento della previsione; un risultato "troppo bello" è il segnale tipico | L'avvertenza chiede all'utente "queste colonne erano note prima dell'esito?" e non blocca: un segnale forte può essere vero |

## 3. Le scelte, compito per compito

### AF.1 · La soglia di successo solo se l'utente la indica (KDD-22)

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| A. Solo prompt e pagina più chiari | Gemma può ancora inventare | Nessun costo | Due righe | Insufficiente da sola |
| **B. Il codice accetta `threshold` solo se il numero compare nell'obiettivo** | Nessuna soglia inventata, per costruzione | Una regex | ~20 righe in `checks.py`/`orchestrator.py` | **Scelta, insieme ad A** |
| C. Campo separato nella pagina e `--min-score` nella CLI, il Planner non scrive più la soglia | La più robusta | Nessun costo | Cambia l'interfaccia e tutti gli obiettivi dei benchmark | Scartata: B dà la stessa garanzia senza cambiare l'uso |

Come funziona B:
- Dopo PLAN il codice cerca i numeri nell'obiettivo (anche `0,75` e `75%`). Se `threshold` non è tra
  questi, diventa `null` e il brief riceve il vincolo "soglia non indicata dall'utente: tolta".
- Senza soglia il risultato si giudica contro la baseline (la verifica di utilità c'è già). La
  verifica "soglia di successo fissata" smette di essere `major`: dice solo "nessun risultato minimo
  indicato".
- Una soglia indicata ma pari al caso (ROC-AUC ≤ 0,5, R² ≤ 0) resta, con un'avvertenza nel report. Per
  F1 macro il caso dipende dal numero di classi, che al momento del brief non è ancora contato: niente
  avvertenza.
- Prompt del Planner: `threshold` è "il risultato minimo che l'utente indica per considerare utile il
  modello; se non lo indica, `null`". Una "soglia che massimizzi F1" non va in `threshold`: va in
  `decision` (AF.2).
- Pagina: "Risultato minimo per considerarlo utile (facoltativo), per esempio ROC-AUC 0,75".

### AF.2 · Il punto di decisione nel report (KDD-21)

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| **A. Lo script del Modeler salva le previsioni; il codice dell'harness fa i conti** | I numeri li calcola l'harness, sullo stesso modello del report | Le previsioni fuori dal fold nascono dalla CV che lo script fa già | Script di riferimento: ~10 righe; harness: un modulo `decision.py` di ~80 righe | **Scelta** |
| B. L'harness riaddestra un suo modello | Indipendente dallo script | Un addestramento in più | Media | Scartata: il punto di decisione sarebbe di un altro modello |
| C. `TunedThresholdClassifierCV` nello script | Numeri dentro uno script adattato da Gemma | Una seconda CV | Lo script cresce | Scartata |

Come funziona A, solo per la classificazione a due classi:
- **Brief.** Nuovo campo `decision`: `"f1"`, `"costs"` o `null`. `costs` diventa
  `{"false_positive": x, "false_negative": y}`. Il Planner li scrive solo se l'obiettivo li chiede; i
  numeri dei costi seguono la regola di AF.1 (devono comparire nell'obiettivo).
- **Script di riferimento** (`modello_binary.py`). La CV del modello scelto conserva le probabilità fuori
  dal fold e lo script scrive `artifacts/predictions.parquet`: righe di train con previsione fuori dal
  fold, righe di test con la previsione già calcolata. Colonne `split`, `y`, `p`. Con lo split nel tempo
  le prime righe del train non hanno previsione e non ci sono. Il test resta usato una volta: sono le
  stesse probabilità che danno la ROC-AUC.
- **Harness** (`harness/decision.py`, fase EVALUATE):
  - controlla il file: righe di test pari a quelle di `clean.parquet`, probabilità tra 0 e 1;
  - **ricalcola la ROC-AUC del test** dalle previsioni e la confronta con `metrics.json` (tolleranza
    1e-6). È una verifica nuova, che vale da sola: il numero del report non è più solo quello dichiarato
    dallo script;
  - tabella dei punti di lavoro sulle previsioni fuori dal fold: per il 1, 2, 5, 10, 20 e 50% dei casi
    segnalati, la probabilità corrispondente, la precisione e il richiamo;
  - con `decision`: la soglia che massimizza F1, oppure quella che minimizza il costo atteso, scelta
    sulle previsioni fuori dal fold e applicata **una volta** al test, con precisione, richiamo e
    intervallo bootstrap (1.000 ricampionamenti, seed del run);
  - scrive `artifacts/decision.json` (schema `DecisionReport` in `schemas.py`).
- **Report.** Nuova sezione "Come usarlo": la tabella e, se chiesto, il punto scelto. Con lo split nel
  tempo una riga avverte che la prevalenza del test può essere diversa (IEEE: 2,4% nel train, 1,8% nel
  test). Il Reporter cita questi numeri, che entrano tra quelli ammessi da `check_narrative`.
- **Senza file** (uno script scritto senza seguire il riferimento): verifica `major`, il report dice che
  il punto di decisione manca. Nessun blocco: il resto del risultato è valido.

### AF.3 · Leakage combinato: importanza per permutazione (KDD-19)

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| A. Importanza calcolata nello script del Modeler | Numeri dentro uno script adattato da Gemma | Lenta sul modello vero (foresta) | Lo script cresce | Scartata |
| **B. Script fisso dell'harness, eseguito in sandbox** | Scritto da noi, mai da un agente; limiti di tempo e memoria della sandbox | Un modello a istogrammi su un campione: secondi | Un file di riferimento e un controllo | **Scelta** |
| C. Tutte le coppie di colonne (differenze, rapporti) | Trova solo le combinazioni aritmetiche | 433 colonne di IEEE = 93.000 coppie | Media | Scartata |
| D. L'Evaluator (modello linguistico) | Misurato in R3: nulla in più delle verifiche del codice | Una chiamata in più | — | Scartata |

Come funziona B:
- **Script** `agents/reference/verifica.py` (scritto in AF.0), copiato dall'harness in `scripts/` ed
  eseguito in EVALUATE con `sandbox.run_python` (stessi limiti di tempo e memoria degli altri script).
  - Dalle sole righe di train, 5 fold che seguono lo split: nel tempo (`TimeSeriesSplit`), per gruppo,
    altrimenti stratificati;
  - in ogni fold `HistGradientBoosting` con seed fisso e `permutation_importance` (3 ripetizioni, stessa
    metrica del brief); le importanze sono la media dei fold;
  - le categorie diventano codici una volta sola, prima dei fold; addestramento su al massimo 50.000
    righe e 5 milioni di celle, validazione su al massimo 10.000 righe in tutto;
  - scrive `artifacts/verifica.json`: importanze (media e deviazione tra i fold), risultato della
    validazione, tempi.
- **Regola** (in `schemas.py`, accanto a `expected_suspects`), fissata in AF.0 sulle misure della
  sezione 7:
  - **una colonna:** mescolarla fa perdere almeno **0,17** di metrica, ed è almeno **3 volte** la
    seconda;
  - **una coppia:** le due colonne pesano in modo simile (la più debole è almeno il **70%** della più
    forte), insieme fanno perdere almeno 0,17, e la più debole è almeno **6 volte** la terza. Una
    combinazione che funziona solo insieme rende le due colonne ugualmente importanti: mescolarne una
    qualunque la rompe.
- **"Troppo bello"** (risultato ≥ 0,97) tolto: da solo non distingue (wine fa 0,96-1,00 ed è pulito,
  tumori al seno 0,99) e la regola sopra trova già i casi piantati senza.
- **Esito.** Avvertenza nel report, non blocco. Nomina le colonne, chiede "erano note prima dell'esito?" e
  dà il comando per rifare il run senza: `exclude` di `--spec` c'è già (R5.3). La conferma interattiva
  prima del modello (KDD-20) va nel progetto CLI dal vivo, che userà la stessa pausa di R4
  (`awaiting_confirmation`).
- **Costo** (misurato in AF.0): sotto i 5 secondi fino a 1 milione di righe con 29 colonne; 45 secondi
  con 500 colonne; 47-57 secondi su IEEE (433 colonne), con un picco di 1,6 GB.

## 4. Criteri di accettazione

Scritti prima di misurare.

| # | Criterio | Come si verifica |
|---|---|---|
| 1 | Nessuna soglia inventata | Test: obiettivo senza numeri → `threshold` `null`. IEEE: `threshold` `null`, `decision` `"f1"` |
| 2 | Le soglie indicate restano | Tutti i benchmark (obiettivi con "soglia 0.7/0.75"): stesso `threshold` di oggi |
| 3 | Tabella dei punti di lavoro in ogni run binario | `decision.json` presente; bench-pipeline, bench-real, bench-public |
| 4 | Con `costs` la soglia minimizza il costo atteso fuori dal fold | Test con previsioni note e la soglia calcolata a mano |
| 5 | Test usato una volta | `test_evaluations` = 1; il punto scelto si applica alle probabilità già calcolate |
| 6 | ROC-AUC del test ricalcolata dal codice | Uguale a `metrics.json` in tutti i run binari; test con un `metrics.json` alterato → verifica fallita |
| 7 | Leakage combinato trovato | `leak_pair` (`totale`, `netto`): avvertenza con le due colonne nominate. Bank senza dichiarazione: avvertenza su `duration` |
| 8 | Nessun falso allarme | Nessuna avvertenza nuova su clean, credit-g, Adult, Bank dichiarata (senza `duration`), diabetes, wine, IEEE, tabelle grandi, tumori al seno (M8) |
| 9 | Costi sotto controllo | verifica.py: ≤ 2 minuti e ≤ tetto di memoria su IEEE e `large_1m`; token di bench-pipeline ≤ +5% |
| 10 | Nessun peggioramento | Regressione completa con criteri uguali o migliori di R5.6 (87 run, 0 fallimenti) |
| 11 | Ripetizioni vere sui casi nuovi | `leak_pair` e IEEE con 5 ripetizioni (KDD-50), non a temperatura 0 per tutte |

## 5. Limiti dichiarati (README e report)

- Il punto di decisione c'è solo per la classificazione a due classi.
- L'importanza per permutazione vede ciò che un modello a istogrammi impara su un campione: un leakage che
  emerge solo con tutte le righe può sfuggire.
- L'avvertenza non distingue un leakage da un segnale vero e forte: lo può dire solo chi conosce i dati.
- Con lo split nel tempo la soglia scelta sul passato può valere meno sul futuro se la prevalenza cambia.

## 6. Fasi e compiti

Lezione di R5.6: prima il caso reale, poi la regressione, e nessuna modifica al codice mentre la
regressione gira.

### AF.0 · Misurare prima (0,5 sessioni, niente Gemma per le misure)

- Varianti nuove in `make_hidden` (parte di KDD-49; non in `make_benchmarks`, che alimenta la misura
  del solo Data Engineer di M2.2), con l'esito atteso scritto prima:
  - `leak_pair`: `totale` e `netto` innocue da sole, la differenza rivela l'esito;
  - `leak_late`: una colonna aggiornata dopo l'esito solo per il 30% delle righe.
- `verifica.py` lanciato a mano (senza agenti) su tutti i dataset del criterio 8, su `leak_pair`,
  `leak_late` e Bank grezza: importanze, tempi, memoria. Da qui i due numeri della regola.
- Un run di `leak_pair` con Gemma, così com'è oggi: il punto di partenza (atteso: approvato senza
  avvertenze).

### AF.1 · Soglia (0,5 sessioni)

Codice, prompt del Planner e pagina; test. Poi IEEE una volta (criterio 1) e bench-pipeline (prompt
cambiato).

### AF.2 · Punto di decisione (1 sessione)

Schema, script di riferimento, `decision.py`, report, `check_narrative`; test con previsioni note
(criteri 4-6). Poi IEEE con l'obiettivo originale e bench-pipeline.

### AF.3 · Leakage combinato (1 sessione)

`verifica.py`, regola, avvertenza nel report; test (criteri 7-8 sui dati generati). Poi `leak_pair` con
Gemma e IEEE.

### AF.4 · Regressione (KDD-27, ~4 ore di Gemma)

Tutti i benchmark, più le 5 ripetizioni del criterio 11. Esiti nella sezione 7, merge in main, tag
`af.1`-`af.4`, Linear aggiornato.

**Fuori da questo piano**, su Linear: KDD-20 (conferma delle colonne, con la CLI dal vivo), KDD-23
(iperparametri), KDD-24 (CV ripetuta), KDD-25 (spiegazioni nel report: userà le importanze di AF.3),
KDD-26 (suggerimenti tra fasi), punto di decisione per regressione e più classi.

## 7. Esiti

### AF.0 · fatta il 2026-11-22

**Benchmark nuovi** (`make bench-hidden`, `benchmarks/make_hidden.py`, `expected_hidden/`):
- **`leak_pair`:** `totale` e `netto` hanno da sole un'AUC di 0,53 e 0,62; il loro rapporto ha 0,98. Il
  riferimento a mano (logistica) passa da 0,81 a 0,90.
- **`leak_late`:** `giorni_ritardo` ha da sola un'AUC di 0,78, sotto lo screening; il riferimento passa
  a 0,86.
- **Punto di partenza con Gemma:** 4 run su 4 approvati e **nessuna avvertenza**. Lo screening di oggi
  non vede né l'una né l'altra.

**Misure di `verifica.py`:**
- **Dove:** in sandbox, sui file di run già fatti nella regressione di R5.6 (`clean.parquet`, brief,
  split).
- **Run costruiti per l'occasione:** `leak_pair` e `leak_late` (split casuale 70/30) e tumori al seno
  di scikit-learn.
- **Ripetizioni:** 5 seed (42, 1, 2, 3, 4) sui dataset piccoli; seed 42 sui grandi.
- **I numeri:** "prima" è quanto si perde mescolando la colonna più importante. "1/2" e "2/3" sono i
  rapporti tra prima e seconda, e tra seconda e terza.

| Dataset | Atteso | Prima | 1/2 | 2/3 | Esito (5 seed) |
|---|---|---|---|---|---|
| `leak_pair` | coppia | 0,33-0,35 | 1,1 | 12,8-21,8 | `totale`, `netto` 5/5 |
| `leak_late` | colonna | 0,21-0,23 | 3,6-5,1 | — | `giorni_ritardo` 5/5 |
| Bank grezza | colonna | 0,24-0,26 | 5,7-7,0 | — | `duration` 5/5 |
| relational_synth | niente | 0,11-0,14 | 4,4-8,6 | — | niente 5/5 |
| pii_group | niente | 0,23-0,24 | 2,2-2,5 | 3,9-4,2 | niente 5/5 |
| diabetes | niente | 0,20-0,25 | 1,1-2,0 | 1,2-3,9 | niente 5/5 |
| imbalance_1pct | niente | 0,17-0,19 | 1,3-1,7 | 2,2-2,5 | niente 5/5 |
| time_bursts, post_event dichiarata | niente | 0,13-0,16 | 2,1-2,2 | 11,1-17,9 (coppia sbilanciata: 0,46) | niente |
| clean, Bank dichiarata, Adult, wine, tumori al seno | niente | ≤ 0,14 | — | — | niente 5/5 |
| injection, dirty_values, post_event grezza, large_150k, large_1m, wide_500, IEEE (casuale e nel tempo) | niente | ≤ 0,22 | ≤ 4,4 con prima ≤ 0,03 | ≤ 2,8 | niente |

**Come sono stati scelti i numeri della regola.** Ognuno sta a metà tra il caso pulito più vicino e il
caso piantato più debole:
- **perdita minima 0,17:** tra 0,14 (relational) e 0,21 (`leak_late`);
- **colonna 3 volte la seconda:** tra 2,5 (pii_group) e 3,6 (`leak_late`);
- **coppia simile al 70%:** tra 0,47 (post_event dichiarata) e 0,89 (`leak_pair`);
- **coppia 6 volte la terza:** tra 3,9 (diabetes) e 12,8 (`leak_pair`).

Risultato: 22 dataset con il seed 42 e 60 run con gli altri 4 seed, tutti con l'esito atteso.

**Cambiato rispetto al piano dopo le misure:**
- **5 fold invece di una sola validazione.** Con una validazione del 20% (140 righe su credit-g) l'esito
  cambiava con il seed:
  - falsi allarmi su diabetes, imbalance e pii_group (1 seed su 5 ciascuno);
  - casi piantati mancati 1 volta su 5.
  Con la media su 5 fold, 5 seed su 5 danno lo stesso esito.
- **Solo il modello ad alberi.** Su `leak_pair` impara la combinazione meglio della logistica (0,96
  contro 0,87 in validazione); la logistica dava anche un falso allarme su Bank dichiarata (`euribor3m`
  con lo split nel tempo).
- **La regola "prime due ≥ 80% dell'importanza" scartata:** è al 98% su post_event dichiarata e all'85%
  su large_150k, entrambi puliti.
- **Tempi.** La prima versione impiegava 210 secondi su IEEE. Due ottimizzazioni li hanno portati a 47-57:
  - le categorie si codificano una volta sola;
  - l'addestramento usa al massimo 5 milioni di celle.

**Limite misurato.** Su tabelle generate con due sole colonne utili (time_bursts, post_event dichiarata)
la coppia "spicca" sulle altre (2/3 fino a 17,9). Non scatta solo perché è sbilanciata (0,46): con due
segnali veri di forza simile, l'avvertenza scatterebbe. È il limite già dichiarato nella sezione 5: solo
chi conosce i dati distingue un segnale vero da un leakage.

## Fonti

- scikit-learn 1.9, *Tuning the decision threshold for class prediction* (`TunedThresholdClassifierCV`).
- scikit-learn 1.9, *Permutation feature importance* (`sklearn.inspection.permutation_importance`).
- S. Kaufman, S. Rosset, C. Perlich, *Leakage in data mining: formulation, detection, and avoidance*,
  KDD 2011.
- UCI, Bank Marketing: nota su `duration`, nota solo dopo la telefonata.
- Run `runs/ieee-r56-3` e `runs/ieee-tempo` (2026-11-21): brief e report.

### AF.1 · fatta il 2026-11-22

**Cosa è cambiato:**
- **Nuova funzione `keep_user_numbers`** (`schemas.py`), chiamata dall'orchestratore subito dopo PLAN. Nel
  brief restano la soglia e i costi solo se i loro numeri compaiono nell'obiettivo (`0,75` e `75%`
  valgono anche 0.75), e `decision: "f1"` solo se l'obiettivo dice "F1". Se toglie qualcosa, lo scrive
  nei vincoli e nell'evento `brief_corrected`.
- **Brief:** campo nuovo `decision` (`"f1"`, `"costs"` o `null`); `costs` vale
  `{"false_positive", "false_negative"}`, con numeri positivi.
- **Verifiche:** "soglia di successo fissata" (`major`) è tolta. Al suo posto c'è "risultato minimo sopra
  il caso" (`minor`), che segnala ROC-AUC ≤ 0,5 o R² ≤ 0.
- **Report:** senza soglia scrive "nessun risultato minimo indicato: si giudica rispetto alla baseline".
- **Testi:** prompt del Planner, pagina, aiuto di `--goal` e README.

**Misure:**
- **IEEE** (`runs/ieee-af1`, split nel tempo, obiettivo originale):
  - Il brief dice `threshold: null` e `decision: "f1"`, scritti così dal Planner stesso: il codice non ha
    dovuto correggere niente (criterio 1).
  - ROC-AUC 0,899 [0,884-0,914], come prima.
- **bench-pipeline:** 12 run validi su 12, criterio M4 soddisfatto. La soglia 0,75 dell'obiettivo resta
  in tutti i 12 brief (criterio 2). Token medi per run da 45.319 a 45.282, criterio M5 soddisfatto.

**Trovato su IEEE, da correggere in AF.2.** Letto "F1" nell'obiettivo, lo script del Modeler ha scelto da
solo la soglia (0,2, F1 0,51) **sul test**, provando 101 soglie, e l'ha messa in `secondary`. È un numero
ottimista: la soglia va scelta fuori dal fold e il test va usato una volta per verificarla. È proprio il
compito di AF.2, che dovrà anche impedire allo script del Modeler di farlo da sé.

### AF.2 · fatta il 2026-11-23

**Cosa è cambiato:**
- **Script di riferimento binario.** La CV si fa con un ciclo proprio invece di `cross_val_score`: stessi
  fold e stessi numeri, ma conserva le probabilità fuori dal fold. Lo script scrive
  `artifacts/predictions.parquet` (righe di train con previsione fuori dal fold, righe di test con la
  previsione della ROC-AUC). Nessun addestramento in più.
- **`harness/decision.py`.** Dopo il Modeler (`post` della fase MODEL) scrive `decision.json`:
  - i punti di lavoro all'1, 2, 5, 10, 20 e 50% dei casi;
  - con `decision`, la soglia del massimo F1 o del costo minimo, scelta fuori dal fold e applicata una
    volta al test, con IC bootstrap (1.000 ricampionamenti, seed del run).
- **Verifiche nuove della fase MODEL:**
  - previsioni del test allineate a `clean.parquet` (`blocker`);
  - ROC-AUC del test ricalcolata dalle previsioni, uguale a `metrics.json` a meno di 1e-6 (`blocker`);
  - previsioni assenti: `major`, nessun punto di decisione;
  - soglie o F1 calcolati dallo script in `secondary`: `minor`, e il report non li mostra.
- **Report:** sezione "Come usarlo", con un'avvertenza se la prevalenza cambia di oltre il 20% tra le
  righe della soglia e il test. I numeri di `decision.json` sono ammessi nella narrativa.
- **Prompt del Modeler:** regola 7, niente soglie né F1 scelti dallo script.

**Misure:**
- **IEEE** (`runs/ieee-af2b`, split nel tempo, obiettivo originale): approvato.
  - **Soglia per il massimo F1:** 0,183, scelta su 70.000 previsioni fuori dal fold.
  - **Sul test, usato una volta:** segnala l'1,3% dei casi, con precisione 0,59 [0,55-0,64], richiamo
    0,44 [0,41-0,48] e F1 0,51.
  - **ROC-AUC:** ricalcolata 0,8991, uguale a quella dello script.
  - **Prevalenza:** 2,6% contro 1,8%, e il report lo dice.
  - **Il Modeler** non ha messo soglie in `secondary` e ha usato 10.574 token (34.108 in AF.1).
- **bench-pipeline:** 12 run validi su 12, criterio M4 soddisfatto; `decision.json` presente in tutti i
  12 run.
  - **Token medi:** da 45.282 a 45.909 (+1,4%): lo script di riferimento è più lungo e c'è la regola 7.
  - **Criterio M5** ("token giù") non soddisfatto. Il criterio 9 di questo piano (≤ +5%) sì.

**Trovato durante AF.2: il ragionamento di Gemma era acceso nei run da riga di comando** (KDD-52).
- **Prova:** il primo run (`runs/ieee-af2`) si è fermato al primo passo del Modeler. Tutta la risposta
  era ragionamento (13.000 caratteri), che ripeteva le stesse due righe fino a riempire il contesto.
- **Causa:** `KDD_EXTRA_BODY={}` nel `.env`, lasciato dalla pagina del modello. I benchmark non leggono
  `.env` e girano con il ragionamento spento.
- **Chi lo aveva:** anche `ieee-r56-3`, `ieee-tempo` e `ieee-af1` avevano il ragionamento acceso, come
  risulta dai loro manifest.
- **Come è stato misurato AF.2:** con il ragionamento spento passato solo al comando, come nei benchmark.

### AF.3 · fatta il 2026-11-24 (tag `af.3`)

**Cosa è cambiato:**
- **Script** `agents/reference/importanza.py`: è `verifica.py` di AF.0, rinominato perché l'Evaluator scrive
  già un suo `scripts/verifica.py`. Scrive `artifacts/importance.json`.
- **`harness/importance.py`.** Dopo il Data Engineer (`post` della fase PREPARE) copia lo script in
  `scripts/`, sempre dalla versione dell'harness, e lo esegue in sandbox con il tempo degli altri script
  (`script_seconds`, almeno 120 s). Se non arriva in fondo il run prosegue.
- **Regola** `schemas.combined_suspects`, con i numeri di AF.0.
- **Verifica nuova della fase PREPARE** "nessuna colonna che regge da sola il risultato" (`minor`): nomina
  le colonne e quanto si perde mescolandole; se lo script non è arrivato in fondo lo dice.
- **Report:** la prima delle Avvertenze nomina le colonne, chiede "le informazioni di … erano note prima
  dell'esito?" e dà la riga `exclude: [...]` per il file `--spec`. Il Reporter riceve la stessa avvertenza
  nei FATTI.
- **Sicurezza:** `importance.json` e `decision.json` li scrive solo l'harness (`write_file` li rifiuta).
- **Benchmark:** bench-real, bench-public e bench-hidden confrontano il testo del report senza le entità
  HTML (l'apostrofo di "dell'esito" diventava `&#x27;`) e falliscono se l'avvertenza compare dove non è
  attesa (criterio 8). Bank grezza ora la attende su `duration` (criterio 7).
- **Test:** i dati sintetici dei test end-to-end hanno tre colonne utili invece di una. Con una o due sole
  colonne utili l'avvertenza scattava: è il limite dichiarato nella sezione 5, visto anche qui.

**Prove senza Gemma**, sulle copie dei run già fatti (stessi `clean.parquet`, brief e split):

| Run | Atteso | Trovato | Tempo |
|---|---|---|---|
| `leak_pair` (AF.0) | coppia | `netto` 0,33, `totale` 0,31; avvertenza nel report | 0,6 s |
| `leak_late` (AF.0) | colonna | `giorni_ritardo` 0,21 (la seconda 0,06) | 0,6 s |
| Bank grezza (R5) | colonna | `duration` 0,26 (la seconda 0,04) | 2,0 s |
| Bank dichiarata, credit-g pulito, leak_numeric dopo la preparazione, pii_group | niente | niente | ≤ 1,3 s |
| IEEE (`ieee-af2b`, split nel tempo) | niente | niente (la prima 0,014) | 54-56 s, picco 1,7 GB |

**Prove con Gemma** (2026-11-24, sul ramo `af3`, Gemma locale con il ragionamento spento):

| Prova | Criterio | Esito |
|---|---|---|
| bench-hidden, 2 ripetizioni | 7: l'avvertenza compare nei run veri | `leak_pair` approvato con l'avvertenza 2/2 (test 0,904); `leak_late` 2/2 (test 0,863) |
| IEEE, split nel tempo, obiettivo originale (`runs/ieee-af3`, dalla copia d'ingresso di `ieee-af2b`) | 8: nessun falso allarme | approvato, ROC-AUC 0,899 [0,884-0,914], hist_gradient_boosting; importanze in 61 s, la più alta M4 0,014 (soglia 0,17): nessuna avvertenza |
| bench-pipeline, 2 ripetizioni | 9: token ≤ +5% e criteri di M4 | tutti i criteri di M4 ok; token per run 45.908,5 prima e dopo (0%); secondi per run 73,7 → 85,1 (lo script in più, e la macchina occupata dai test nello stesso momento) |

**Unione con il codice di oggi** (app nel terminale A.1-A.3):
- conflitti solo in `CLAUDE.md` e `docs/decisions.md`;
- lo script di importanza scrive `script_start`, e l'app lo mostra mentre gira. Un `script_run` dell'harness avrebbe confuso le verifiche, che leggono quegli eventi come script dell'agente: provato, 43 test rossi. La fine viene dall'evento `importance`, e lo storico mostra "⏺ sandbox · scripts/importanza.py ⎿ ok · 61 s";
- `make check`: 754 test.

### AF.4 · fatta il 2026-11-25 (tag `af.4`)

La regressione completa, con il codice di main al tag `af.3`, Gemma locale con il ragionamento spento. Partita
il 2026-11-24 alle 23:03; la prima parte si è fermata durante bench-real perché il processo era legato alla
sessione che lo aveva lanciato, non per un errore. È ripartita da bench-real alle 23:53 ed è finita alle 01:52.

| Benchmark | Run | Esito |
|---|---|---|
| bench (Data Engineer) | 14 | criteri di M2.2 tutti ok: leakage numerico e duplicati 2/2, 0 falsi allarmi |
| bench-pipeline | 12 | criteri di M4 tutti ok; token per run 45.908,5, uguali ad AF.3 |
| bench-general | 4 | diabetes R² 0,478 e wine F1 1,000, dentro i riferimenti |
| bench-real | 32 | tutti i casi come attesi (gestiti, rifiutati, dichiarati) |
| bench-public | 6 | Adult approvato; Bank grezza con l'avvertenza su `duration`, poi dichiarata senza |
| bench-relational | 6 | unione con `join` e unione a mano come attese |
| bench-pii | 6 | dati personali mascherati, approvati |
| bench-hidden | 4 | `leak_pair` e `leak_late` con l'avvertenza, 2/2 ciascuno |
| bench-large | 7 | 150.000 righe, 1 milione (campione), 500 colonne approvati; 2.001 colonne rifiutato |
| `leak_pair`, 5 ripetizioni vere | 5 | 5/5 approvati con l'avvertenza (test 0,904) |
| IEEE, 5 ripetizioni vere | 5 | 5/5 approvati, ROC-AUC 0,899 [0,884-0,914], nessuna avvertenza (importanze in 57-59 s) |

**101 run, 0 fallimenti di agente, 0 errori di infrastruttura.** Le ripetizioni vere hanno
`KDD_TEMPERATURE=0.7` e un `KDD_SEED` diverso per run: gli agenti si comportano davvero in modo diverso
(su IEEE da 11 a 14 step e da 47.000 a 52.000 token per run, con la domanda scritta in quattro modi diversi), ma i numeri
sono uguali perché li produce il codice di riferimento con il seed del run fissato.

| # | Criterio | Esito |
|---|---|---|
| 7 | Leakage combinato trovato | ok: `leak_pair` 2/2 in bench-hidden e 5/5 nelle ripetizioni; Bank grezza con l'avvertenza su `duration` |
| 8 | Nessun falso allarme | ok: nessuna avvertenza nuova su clean, credit-g, Adult, Bank dichiarata, diabetes, wine, IEEE (5/5), tabelle grandi. I benchmark falliscono se l'avvertenza compare dove non è attesa |
| 9 | Costi sotto controllo | ok: token di bench-pipeline +0%; importanze su IEEE sotto un minuto |
| 10 | Nessun peggioramento | ok: 101 run e 0 fallimenti, contro 87 e 0 di R5.6 |
| 11 | Ripetizioni vere | ok: `leak_pair` e IEEE con 5 ripetizioni a temperatura 0,7 e seed diversi (KDD-50) |

I criteri 1-6 erano chiusi con AF.1-AF.2. Nei cinque run IEEE di oggi restano veri: `decision.json` c'è,
`threshold` è `null` e `decision` è `"f1"`.

**Affidabilità è chiusa.** Restano fuori da questo piano, su Linear, i compiti elencati in AF.4 della sezione 6;
KDD-20 è fatto a parte, il 2026-11-25.