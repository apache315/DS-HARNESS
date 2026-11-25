# Piano · Da valutatore attento a prodotto (la via di mezzo)

Stato: **approvato** dall'utente il 2026-11-25; PLAN.md lo cita nella roadmap. P.1 in corso.
Lavoro tracciato su Linear (progetto da creare: "Prodotto").

Rivista lo stesso giorno dopo una revisione esterna, quattro correzioni accolte:
- niente `class_weight="balanced"` di default, perché falsa la calibrazione come SMOTE (5.1);
- più tabelle unite dentro il passo 1 (5.4);
- le risposte confermate al passo 2 diventano `spec.yaml` canonico prima di qualunque agente (5.4);
- `explore.py` come funzione pura e veloce di tabella e dichiarazione, che invalida ciò che viene dopo (5.2).

## 1. Perché

Il giudizio dell'utente, dopo averlo usato su un caso vero (IEEE, frodi): "difficile anche per me che so cosa fa",
"la schermata fa un po' cagare", "sembra un giocattolo", "non fa quello che fa un data scientist".

Cosa c'è di vero, misurato sul codice:

- **Il mestiere è sottile.** Gli script di riferimento sono 457 righe in tutto: tre modelli candidati (logistica,
  gradient boosting, random forest) con iperparametri fissi; mediana, standardizzazione, one-hot. Niente
  esplorazione con grafici, niente feature engineering, niente ricerca degli iperparametri, outlier non guardati.
- **Il ragionamento non si vede.** Su un dataset sbilanciato lo strumento fa già la cosa giusta in parte (precisione
  media, soglia scelta fuori dal fold), ma non dice né cosa ha fatto né perché non ha ribilanciato le classi.
- **Le domande sono da esperto, nel gergo dell'harness:** `time_order`, `group_column`, `after_outcome`. È la persona
  che si adatta allo strumento.
- **Due interfacce** (app nel terminale e pagina) con funzioni diverse; attese di minuti poco leggibili; un verdetto
  ("non convergente", "non conclusivo") da cui non si capisce cosa fare.

Cosa resta, ed è il valore da non perdere: l'ingresso che non indovina, le verifiche nel codice (leakage, split,
test usato una volta, intervalli di confidenza, punto di decisione), l'esecuzione in sandbox, i dati in sola lettura.
Su questo lo strumento è più rigoroso di molti notebook scritti a mano.

## 2. Per chi

Due persone, una sola interfaccia con due livelli (si vede di più solo se lo chiedi).

| | **Giulia, non sa fare data science** | **Marco, data scientist con fretta** |
|---|---|---|
| Ha | un CSV e una domanda di lavoro ("quali clienti se ne vanno?") | un CSV, sa cos'è un leakage, non ha tempo |
| Vuole | una risposta di cui fidarsi, in parole normali, e cosa fare dopo | una base solida in 10 minuti, gli script, poter correggere le scelte |
| Teme | sbagliare senza accorgersene | che lo strumento decida al posto suo senza dirlo |
| Gli serve | domande in parole normali con una risposta consigliata; il "perché" sempre a un clic | ogni scelta visibile e modificabile; la dichiarazione YAML e il comando equivalente; gli script scaricabili |

Regola che ne deriva: **ogni scelta è proposta dal codice con il motivo, accettata con un clic, modificabile da chi
vuole.** Nessuna parola del gergo dell'harness nel livello base.

## 3. Obiettivi, non obiettivi

**Obiettivi**

1. Il mestiere che manca, come cassetta di tecniche standard: **le sceglie il codice con regole scritte, le
   verificano le verifiche, il report le spiega** (cosa, perché, cosa sarebbe cambiato).
2. Un'esplorazione dei dati con grafici, prima del modello, letta in parole normali.
3. Un risultato che dice cosa significa e cosa fare dopo, non solo un verdetto.
4. Un'interfaccia sola, guidata, in parole normali, con il livello esperto a un clic.
5. Documentazione secondo Diátaxis (tutorial, guide pratiche, riferimento, spiegazione) e una scheda del modello
   per ogni risultato.

**Non obiettivi (per ora)**

- Apprendimento non supervisionato, serie storiche (previsione nel futuro di una serie), testo libero, immagini.
- Messa in produzione del modello, monitoraggio.
- Un agente libero di inventare la pipeline: con Gemma a 8.192 token la libertà ha prodotto errori misurati (R2, R5).

**Cose da evitare**

- Tecniche aggiunte "perché le fa un data scientist" senza un dato che dica che migliorano o proteggono il risultato:
  ogni tecnica entra con un benchmark che lo mostra.
- Togliere una verifica per far passare una tecnica nuova.
- Correggere lo sbilanciamento cambiando i dati o i pesi come scelta di default: SMOTE e simili, ma anche
  `class_weight="balanced"`. Con modelli ad alberi e metriche adatte di solito non migliorano la discriminazione e
  spingono le probabilità verso l'alto (un evento al 3% previsto al 45%): van den Goorbergh et al., JAMIA 2022.
  Si offrono solo nel livello esperto, con l'avvertenza e la calibrazione rifatta dentro la CV.

## 4. Il modello: serve un modello diverso?

**No, per la via di mezzo non serve.** Le scelte di mestiere le fa il codice; agli agenti restano compiti stretti
(capire la domanda, adattare gli schemi, scrivere le spiegazioni), che Gemma regge già. R3 ha mostrato che Gemma,
Nemotron Ultra e Nemotron Super danno gli stessi esiti sui benchmark.

Un modello più forte aiuta in tre punti, e solo lì conviene:

1. **Capire la domanda scritta come viene** ("voglio sapere chi non pagherà") e proporre target e classe.
2. **Scrivere le spiegazioni** dell'esplorazione e del risultato con più naturalezza.
3. **Le domande libere sui risultati** (A.5): "perché questa transazione è sospetta?", "cosa succede se alzo la
   soglia?". Qui 8.192 token stanno stretti.

La regola resta quella di oggi, ed è una regola di sicurezza, non di comodità:

| Dati | Modello | Perché |
|---|---|---|
| Privati o personali (IEEE, clienti veri) | Gemma locale | non lasciano mai il computer |
| Pubblici, oppure con i dati personali mascherati e confermati | NVIDIA (Nemotron) o altro remoto, a scelta | più naturalezza, contesto più grande |

L'interfaccia lo dice in chiaro accanto al file ("Locale · i dati restano qui" / "Remoto · solo dati pubblici") e
non manda niente fuori senza conferma, come oggi. Ogni fase misura gli esiti con Gemma e, sui dati pubblici, con
Nemotron: se un compito riesce solo con il modello remoto, lo si scrive, e in locale quel pezzo resta più semplice.

## 5. Cosa cambia, pezzo per pezzo

### 5.1 La cassetta degli attrezzi (`harness/toolbox.py`)

Ogni tecnica è una regola con quattro parti: **quando** (condizione misurata sui dati), **cosa** (pezzo di script di
riferimento), **verifica** (cosa controlla il codice), **frase** (cosa scrive il report, con il motivo).

| Tecnica | Quando | Cosa fa | Verifica | Nel report |
|---|---|---|---|---|
| Classi sbilanciate | classe positiva sotto il 10% | probabilità naturali (nessun peso, nessun caso finto); metrica principale PR-AUC accanto a ROC-AUC; soglia scelta fuori dal fold sui costi (o sull'F1 se non ci sono) | la soglia viene da fuori del fold; la prevalenza nel test è quella vera; nessun peso attivo senza calibrazione | "Le frodi sono il 3,5%: ho scelto la soglia sui costi. Non ho pesato le classi né creato casi finti (SMOTE): falsano le probabilità…" |
| Valori lontanissimi | più dello 0,5% dei valori di una colonna numerica oltre 10 scarti interquartili (misurato in P.1: 3 IQR scattava anche su code vere, come `hours-per-week` di Adult al 13%) | quantili al posto della standardizzazione | nessuna riga tolta; `procedure.robust_scaling` in `metrics.json` | "Valori lontanissimi in credit_amount (2,0%): i numeri sono trasformati in quantili…" |
| ~~Iperparametri (KDD-23)~~ | tolta in P.1: misurata senza guadagno | ricerca casuale annidata (8 combinazioni, CV interna a 3): Adult −0,002, Bank Marketing +0,0003, credit-g nessun cambio del modello scelto, tempo ×20 | — | "Modelli … con le impostazioni standard: una ricerca … non migliorava" |
| Gradient boosting tra i candidati | sempre (prima solo oltre 50.000 righe) | logistica, gradient boosting e foresta (la foresta solo fino a 50.000 righe) | i candidati sono quelli di `toolbox.json` | Adult +0,011 sulla foresta, Bank +0,007, e più veloce |
| CV ripetuta (KDD-24) | meno di 2.000 righe di train e split casuale | 5×5 fold invece di 5 | `procedure.cv_repeats` in `metrics.json` | "Pochi dati (700 righe di train): la validazione incrociata è ripetuta 5 volte…" |
| Categorie con molti valori | più di 50 valori distinti | codifica con la media del target calcolata dentro il fold | nessuna media calcolata sul test | "card4 ha 300 valori: li ho codificati senza guardare il test" |
| Date | colonna data dichiarata o trovata | giorno della settimana, ora, mese come feature (non la data in sé) | mai feature dopo l'esito | "Dalla data ho ricavato giorno e ora" |
| Calibrazione (KDD-25) | classificazione | curva di calibrazione e Brier; se storta, calibrazione dentro la CV | calibrazione fuori dal test | "Le probabilità sono affidabili: quando dico 20%, succede il 19%" |
| Errori per segmento (KDD-25) | sempre | metrica per i 3 segmenti più grandi delle colonne principali | segmenti con almeno 100 casi | "Il modello va peggio sulle transazioni da mobile (0,84 contro 0,91)" |

Sbilanciamento e calibrazione si pestano i piedi: i pesi delle classi spostano le probabilità e la calibrazione le
troverebbe storte. Per questo il default lascia le probabilità naturali; `class_weight="balanced"` resta un'opzione
del livello esperto (e allora la calibrazione dentro la CV si accende da sola), oppure diventa default per la sola
logistica se un benchmark mostra un guadagno vero.

Il Modeler riceve lo script già compilato con le tecniche scelte (come oggi con la colonna dello split, KDD-54):
adatta, non decide. Nel livello esperto si accende o spegne una tecnica; la scelta finisce in `spec.yaml`.

### 5.2 L'esplorazione (`harness/explore.py`)

Una funzione pura e veloce di due cose: la tabella canonica e `spec.yaml`. Gira prima del modello e ogni volta che
`spec.yaml` cambia: deve rispondere in pochi secondi, quindi sulle tabelle grandi usa lo stesso campione fisso
dell'ingresso. Scrive in `explore.json` l'impronta (sha256) di `spec.yaml` da cui è nata: se la dichiarazione cambia,
esplorazione, piano e run già fatti risultano "da rifare" e l'interfaccia lo dice. Così si torna dal passo 3 al
passo 2 (per esempio per escludere una colonna dall'associazione sospetta) senza rifare niente a mano.

Produce `artifacts/explore.json` e i grafici (SVG, senza dipendenze nuove se basta scriverli a mano; altrimenti
matplotlib, da approvare):

- l'esito: quanti per classe (o la distribuzione), con la prevalenza in chiaro;
- i vuoti per colonna e se sono legati all'esito ("quando manca `id_30` la frode è il doppio");
- le 8 colonne più legate all'esito (la misura di KDD-20), con un grafico ciascuna;
- outlier e colonne strane (dall'ingresso);
- l'andamento nel tempo se c'è una colonna del tempo (l'esito cambia nel tempo?).

Il Reporter scrive tre-cinque frasi su questi FATTI; ogni numero viene dal file, come oggi per il report.

### 5.3 Il risultato che dice cosa fare

- **Una frase in parole di lavoro**, dal punto di decisione: "Controllando il 5% delle transazioni più sospette trovi
  il 62% delle frodi" (o, per la regressione, "l'errore tipico è di 1.200 €").
- **Quanto fidarsi**, in una riga, dagli intervalli e dalle verifiche: affidabile / da prendere con cautela / non
  affidabile, con il motivo principale.
- **Cosa fare dopo**, da regole: "dichiara la colonna del tempo e rilancia", "servono più casi della classe rara",
  "questa colonna sembra nota dopo l'esito: controllala".
- **Scheda del modello** (Mitchell et al., 2019): uso previsto, dati, metriche per segmento, limiti. Generata dal
  codice, nel report e come file.

### 5.4 L'interfaccia unica

La pagina nel browser diventa l'interfaccia principale: i grafici e la lettura per chi non usa il terminale stanno
lì. L'app nel terminale resta per chi la preferisce, ridotta ad avvio e seguito del run, con un rimando alla pagina
per esplorazione e risultato (da decidere con l'utente: vedi le domande).

Cinque passi, uno per schermata, con la barra in alto:

1. **Dati e domanda.** Trascini uno o più CSV, scrivi la domanda come viene. Accanto: dove gira il modello e cosa
   significa per i dati. Con più file, nello stesso passo compare il blocco di collegamento: tabella principale
   (una riga per cosa da prevedere), chiavi proposte con il motivo, tipo di legame (1:1 o 1:N, con le aggregazioni),
   anteprima della tabella unita. La pagina `/join` di oggi sparisce: su IEEE è stato il primo attrito, uscire
   dalla pagina e rientrare.
2. **Ho capito così.** Il codice e il Planner propongono: cosa prevedere, quale classe, che tipo di problema; poi
   le domande che contano, ciascuna con una risposta consigliata e il perché ("Le righe sono in ordine di
   TransactionDT. È il tempo? Sì, consigliato: il test saranno i casi più recenti"). Qui finiscono le dichiarazioni
   di oggi (tempo, gruppo, colonne note dopo l'esito, dati personali), senza nomi tecnici.
   **Proporre non è indovinare:** finché la persona non conferma, una proposta non vale niente. Con "Avanti" ogni
   risposta confermata viene scritta in `spec.yaml` nella forma canonica e non ambigua (`time_column: TransactionDT`,
   non `time_order` più una colonna intuita), prima che partano esplorazione e agenti. Da lì in poi esiste una
   sola rappresentazione: interfaccia, script compilati e verifiche leggono lo stesso file. È la lezione di KDD-54,
   dove pagina e agente avevano due idee diverse dello split.
3. **Esplorazione.** I grafici di 5.2 e le frasi; si può tornare indietro e cambiare una risposta.
4. **Il piano.** Le tecniche scelte (5.1), una riga ciascuna con il perché; tempo stimato; **Avvia**.
   Nel livello esperto: interruttori, la dichiarazione YAML, il comando equivalente.
5. **Risultato.** La frase di lavoro, quanto fidarsi, cosa fare dopo; sotto, a schede: grafici, segmenti,
   calibrazione, scheda del modello, file (script, dati preparati, report).

Durante il run, il passo 5 mostra l'avanzamento in parole ("sto cercando i parametri migliori, 2 di 5") con il
tempo che resta; l'ufficio con gli omini diventa una vista facoltativa.

Testi: ogni etichetta e messaggio rivisti con `design:ux-copy`; il gergo resta solo nel livello esperto e nel
glossario.

### 5.5 Documentazione (Diátaxis)

| Tipo | Documento | Contenuto |
|---|---|---|
| Tutorial | `docs/TUTORIAL.md` | un caso di frodi dall'inizio alla fine, con le schermate, su un dataset pubblico |
| Guide pratiche | `docs/GUIDA.md` (riordinata) | "unire due tabelle", "dichiarare il tempo", "usare un modello remoto", "rilanciare dopo un rifiuto" |
| Riferimento | `docs/RIFERIMENTO.md` | opzioni, dichiarazioni, tecniche e regole della cassetta, verifiche |
| Spiegazione | `docs/PERCHE.md` | perché lo split nel tempo, perché niente SMOTE, cosa vuol dire "non conclusivo", leakage |
| Glossario | in fondo a `PERCHE.md` | ogni parola tecnica in una riga |

Il README resta corto e porta al tutorial.

## 6. Fasi

Ogni fase finisce con `make check`, i benchmark con Gemma della fase (e Nemotron sui dati pubblici dove serve), un
tag locale e l'unione in main. Una sessione ≈ mezza giornata di lavoro.

| Fase | Contenuto | Criterio di fine | Benchmark | Stima |
|---|---|---|---|---|
| **P.0** · Misura di partenza | La prova d'uso di `PROVA_DUSO.md` sullo strumento di oggi, con 2 persone (1 tipo Giulia, 1 tipo Marco); tempo al primo risultato, blocchi, punteggio SUS | esiti scritti; numeri di partenza | nessuno | 1 sessione + le persone |
| **P.1** · Cassetta, parte 1 | `toolbox.py`; sbilanciamento, CV ripetuta, valori lontanissimi, gradient boosting tra i candidati (la ricerca degli iperparametri, misurata, non entra); frasi nel report | ogni tecnica scatta solo quando deve; nessuna verifica tolta; benchmark nuovi con difetti piantati (sbilanciamento 1%, outlier, dati piccoli) | tutti i bench di AF.4 + i nuovi | 3 sessioni |
| **P.2** · Cassetta, parte 2 | categorie con molti valori, date, calibrazione, errori per segmento | come P.1 | come P.1 | 2-3 sessioni |
| **P.3** · Esplorazione | `explore.py` come funzione pura di tabella e `spec.yaml`, grafici, frasi del Reporter, impronta della dichiarazione | grafici giusti su 5 dataset; ogni numero nel testo è nel file; rigenerata in meno di 5 secondi su 200.000 righe; un cambio di `spec.yaml` rende "da rifare" ciò che viene dopo | bench-real, bench-public, bench-large | 2 sessioni |
| **P.4** · Risultato | frase di lavoro, quanto fidarsi, cosa fare dopo, scheda del modello | su IEEE, credit-g, wine, diabetes la frase è vera (ricalcolata a mano) | bench-general, IEEE | 1-2 sessioni |
| **P.5** · Interfaccia | i 5 passi nella pagina, con l'unione di più tabelle dentro il passo 1 e le risposte del passo 2 scritte in `spec.yaml`; due livelli, testi rivisti; app nel terminale ridotta | criteri della sezione 7 sulla prova d'uso; nessuna dichiarazione che esista solo nell'interfaccia (test) | prova d'uso, IEEE con le risposte date dalla pagina | 4-5 sessioni |
| **P.6** · Documentazione | tutorial con schermate, guide, riferimento, spiegazione, glossario | una persona nuova segue il tutorial senza aiuto | prova d'uso | 2 sessioni |
| **P.7** · Prova finale | prova d'uso con 3 persone nuove (2 Giulia, 1 Marco) + regressione completa con Gemma e Nemotron (dati pubblici) | sezione 7 | tutti | 1-2 sessioni |
| P.8 (dopo, se piace) | domande libere sui risultati (A.5), meglio con un modello remoto sui dati pubblici | | | 2 sessioni |

Totale: circa 17-20 sessioni. P.1-P.4 non toccano l'interfaccia e si possono fare mentre si cercano le persone per
P.0.

## 7. Criteri di accettazione del prodotto

1. **Giulia** arriva al primo risultato in meno di 10 minuti dal file, senza aiuto e senza scrivere YAML.
2. **Giulia** sa ridire con parole sue cosa ha trovato il modello e quanto fidarsi (domanda finale della prova).
3. **Marco** trova e cambia una scelta della cassetta e ottiene gli script, in meno di 3 minuti.
4. Punteggio SUS medio ≥ 70 (oggi: da misurare in P.0).
5. Ogni tecnica della cassetta ha un benchmark che mostra quando aiuta o protegge; nessun benchmark di AF.4 peggiora.
6. Le verifiche bloccanti di oggi restano tutte; zero fallimenti dell'harness nella regressione finale.
7. Con dati privati non parte nessuna chiamata remota (verificato da test, come oggi).

## 8. Sicurezza, ottimizzazioni, semplicità

- **Sicurezza:** le tecniche nuove girano negli stessi script in sandbox; i grafici sono SVG scritti dal codice
  (nessun HTML dagli agenti); la regola locale/remoto non cambia.
- **Ottimizzazioni:** la ricerca degli iperparametri ha un tetto di tempo e combinazioni fisse; la si misura (oggi
  il Modeler impiega ~2-4 minuti su IEEE; obiettivo: non più del doppio).
- **Semplicità:** una regola = una funzione con un test; niente tecnica senza benchmark; un'interfaccia principale.

## 9. Rischi

| Rischio | Cosa si fa |
|---|---|
| La cassetta diventa un groviglio di regole | ogni regola ha una frase nel report e un test; se una regola non cambia mai l'esito di nessun benchmark, si toglie |
| Tempi di run raddoppiati | tetto di tempo per la ricerca; scelta "veloce / accurata" nel livello esperto |
| Gemma non regge le spiegazioni più lunghe | spiegazioni a schema compilate dal codice, Gemma solo per raccordarle; il remoto dove i dati lo permettono |
| Due persone, due bisogni | due livelli nella stessa schermata; la prova d'uso le include entrambe |
| Riscrivere l'interfaccia costa e non piace | P.0 prima, bozza approvata (la rappresentazione allegata), P.5 per ultima |

## 10. Esiti

### P.1, cassetta degli attrezzi (fatta il 2026-11-25, tag `p.1`)

Regressione completa con Gemma locale, 2 ripetizioni a temperatura 0, nessun fallimento:

| Benchmark | Esito | Nota |
|---|---|---|
| bench-toolbox (nuovo) | 6/6 approvati, la regola giusta scatta e la frase è nel report | valori corrotti 0,793 (riferimento 0,791), frodi rare 0,777 (0,772), credit-g pulito 0,790 (0,794), nessun falso allarme sui valori lontani |
| bench (M2.2), bench-pipeline (M4) | tutti i criteri | |
| bench-general (M7) | diabetes r2 0,478, wine F1 1,0 | come prima |
| bench-real, relational, pii, hidden | tutti OK, rifiuti compresi | |
| bench-public | Adult 0,931 (prima 0,921), Bank 0,948 (0,945), Bank dichiarato 0,578 (0,584) | il gradient boosting vince su Adult; tempo per run da 135 a 100 s |
| bench-large | 150k 0,873, 1M 0,873, 500 colonne 0,859 | tempo +5-19% (500 colonne da 290 a 308 s) |
| IEEE, ordine del file | approvato al primo tentativo, 0,899 [0,884-0,914], come KDD-54 | probabilità naturali (2,7% di frodi); quantili per il lineare su D12, D6, dist1, D7, C2 |

Da ricordare:
- Su IEEE la regola dei valori lontani scatta su colonne con code vere (D12 al 19,5% oltre 10 IQR): innocua, vince
  il gradient boosting e l'AUC non cambia, ma la frase "valori lontanissimi" lì descrive una distribuzione, non
  errori. Da rivedere in P.4 con la scheda del modello, se chi legge si confonde.
- I tempi della CV ripetuta su credit-g (700 righe) restano sotto i 90 s per run.
