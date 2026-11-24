# Prova d'uso con persone nuove

Una sola prova per tre criteri ancora aperti, che chiedono tutti la stessa cosa: una persona che non conosce lo
strumento arriva da sola al risultato.

| Criterio | Dove è scritto | Cosa deve riuscire |
|---|---|---|
| Criterio 14 di R5 (KDD-39) | [PIANO_R5.md](PIANO_R5.md), sezione 6 | installare, fare un run su un suo CSV, leggere il report, con la sola documentazione |
| U.3 (KDD-31) | [PIANO_UNIONE.md](PIANO_UNIONE.md), sezione 3 | dai due CSV di clienti e ordini arrivare al report, senza aiuto |
| O.4, criterio 8 | [PIANO_UFFICIO.md](PIANO_UFFICIO.md), sezione 6 | guardando l'ufficio, dire quale fase, quale agente e cosa sta facendo |

Scritto il 2026-11-25, prima di fare la prova. La persona la trova chi gestisce il progetto; questo documento
dice come condurla e cosa annotare.

## 1. Chi

- **Una persona per prova**, che non ha mai visto lo strumento né questa conversazione. Va bene chi sa cos'è un
  CSV e ha usato un terminale almeno una volta (per esempio un compagno di corso); non serve che sappia
  programmare o cos'è un modello di machine learning.
- **Almeno due persone in tutto**: si corregge dopo la prima e si rifà con la seconda (così dice U.3).
- **Un suo CSV**, se ce l'ha. Se contiene dati personali, la prova si fa solo con il modello locale. Se non ne
  ha, si usa `wine.csv` (sezione 3) e il criterio 14 resta con una riserva scritta.

## 2. Prima della prova (chi conduce, 15 minuti)

1. Un Mac con almeno 24 GB di RAM, Unsloth Studio installato e Gemma scaricata. L'installazione del modello non
   fa parte della prova: è lunga e non dipende dallo strumento.
2. Unsloth Studio **chiuso**: aprirlo e caricare il modello fa parte della prova (il README lo spiega).
3. Il repository **non clonato**: lo clona la persona. Se non è pubblico, una cartella zip su una chiavetta.
4. Una cartella `prova/` sul Desktop con solo `clienti.csv` e `ordini.csv`, copiati da
   `benchmarks/data/relational/relational_synth_src/` (dopo `make bench-relational` o
   `uv run python -m benchmarks.make_relational`). **Non** copiare `unione.yaml`: è la risposta.
5. Un foglio per gli appunti (sezione 5) e un orologio.

## 3. I compiti

Dati alla persona su un foglio, uno per volta, con queste parole e nient'altro.

> **Compito 1.** Sul Desktop c'è l'indirizzo di un programma che fa analisi di dati. Installalo seguendo le sue
> istruzioni e controlla che sia pronto.

> **Compito 2.** Usalo su un tuo file CSV per prevedere qualcosa che ti interessa. [Se non ha un file: "Usalo
> sul file wine.csv per prevedere la varietà del vino"; il README dice come crearlo.] Mentre lavora, guarda
> anche l'ufficio. Alla fine dimmi: il risultato è buono? Ti fideresti?

> **Compito 3.** Nella cartella `prova` ci sono i clienti di un negozio e i loro ordini. Vogliamo sapere quali
> clienti abbandoneranno (colonna `abbandona`). Usa il programma per rispondere.

Durante il compito 2 o il 3, mentre gira l'analisi, chi conduce chiede una volta sola: **"Guardando l'ufficio,
cosa sta succedendo adesso?"** Si annota la risposta e cosa mostrava davvero la scena in quel momento.

## 4. Regole per chi conduce

- **Non aiutare.** Se la persona chiede, si risponde: "Fai come faresti da solo". Se è bloccata da più di 5
  minuti sullo stesso punto, si annota il blocco, si dà l'aiuto minimo e si va avanti. Quel compito non è
  riuscito.
- **Pensare ad alta voce.** All'inizio si chiede alla persona di dire cosa sta cercando e cosa si aspetta. Le
  esitazioni contano quanto gli errori.
- **Non spiegare dopo ogni passo.** Le domande si fanno alla fine (sezione 6).
- **Niente dati della persona negli appunti:** solo nomi di colonne se servono, mai valori.

## 5. Cosa annotare

Una riga per ogni momento in cui la persona esita, sbaglia o chiede.

| Ora | Compito | Dove (file, schermata, comando) | Cosa è successo | Quanto è durato | Aiutata? |
|---|---|---|---|---|---|
| | | | | | |

E per ogni compito:

| Compito | Riuscito senza aiuto? | Tempo | Note |
|---|---|---|---|
| 1 · installare e `make doctor` | | | |
| 2 · run su un CSV e lettura del risultato | | | |
| 3 · unione di clienti e ordini, run, report | | | |
| Ufficio: fase, agente e azione giusti? | | | |

## 6. Domande finali (5 minuti)

1. Cosa ti ha detto il risultato, con parole tue?
2. Il programma ti ha chiesto quali colonne si conoscono solo dopo l'esito: cosa hai risposto, e perché?
3. C'è stato un momento in cui non sapevi cosa fare?
4. Cosa toglieresti, cosa aggiungeresti?

## 7. Quando un criterio è superato

- **Criterio 14:** compiti 1 e 2 riusciti senza aiuto, e alla domanda 1 la persona dice correttamente l'esito e
  se la soglia è raggiunta.
- **U.3:** compito 3 riuscito senza aiuto, con una tabella di una riga per cliente (non per ordine).
- **O.4:** fase e agente giusti; l'azione giusta o vicina (per esempio "sta scrivendo uno script" quando lo
  script gira).

Se un criterio non passa: si correggono i punti annotati, si fa girare il benchmark della parte toccata
(`bench-relational` per l'unione) e si rifà la prova con una persona nuova. Gli esiti vanno nella sezione
"Esiti" qui sotto e nei piani dei tre criteri.

## 8. Esiti

Da compilare dopo ogni prova.
