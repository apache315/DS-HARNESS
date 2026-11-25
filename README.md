# kdd-agents

Dai un file CSV e una domanda, per esempio "prevedi chi non ripagherà il prestito". Quattro agenti basati su
un modello linguistico preparano i dati, addestrano e confrontano modelli e scrivono un report. Ogni numero
viene da codice eseguito, non dal modello; il codice scritto dagli agenti gira in una sandbox; il tuo file
non viene mai modificato. Con un modello locale tutto resta sul tuo computer.

Alla fine di un'analisi (di solito 2-4 minuti) l'app mostra il risultato, e il report completo è a un tasto:

```
✓ Approvato · 3:12 · 45.908 token
Prevedere se un richiedente sarà un cattivo pagatore
ROC-AUC sul test   0,790  [0,738 – 0,842]
baseline         0,500 · soglia 0.75: non conclusivo, l'intervallo la contiene
modello          random_forest
```

## Che problemi risolve

| Problema | Esempio | Metrica |
|---|---|---|
| Due classi | "Il cliente abbandona? (colonna churn = yes)" | ROC-AUC |
| Più classi | "Quale varietà di vino? (colonna cultivar)" | F1 macro |
| Un numero | "Quanto costerà la casa? (colonna price)" | R² |

Serve una tabella: una riga per ciò che vuoi prevedere, una colonna per variabile, compresa quella da
prevedere. Non fa clustering, serie temporali, testo o immagini. Se i dati sono in più file (clienti e
ordini) il programma ti aiuta a unirli: vedi la [guida](docs/GUIDA.md#più-tabelle-per-esempio-clienti-e-ordini).

## Cosa serve

- **Un Mac**: la sandbox usa `sandbox-exec`, che c'è solo su macOS.
- **[uv](https://docs.astral.sh/uv/)**: `brew install uv` (installa da sé Python 3.12).
- **Un modello.** Il progetto è provato con [Unsloth Studio](https://unsloth.ai) e
  `unsloth/gemma-4-26B-A4B-it-qat-GGUF`, contesto 8192 token, circa 24 GB di RAM. Vanno bene anche Ollama,
  LM Studio, llama.cpp o vLLM sul computer, oppure un servizio in cloud (Anthropic, OpenAI, Google e altri)
  solo per dati pubblici: vedi [Usare un altro modello](docs/GUIDA.md#usare-un-altro-server-o-modello).

## Installazione

```bash
git clone <indirizzo del repository> kdd-agents
cd kdd-agents
uv sync
```

Apri il server del modello (con Unsloth Studio: apri l'app, carica Gemma con contesto 8192 e attiva l'API sulla
porta 8888), poi controlla che sia tutto pronto:

```bash
make doctor
```

Devono risultare tutti `[ok]`. Se una riga è `[KO]`, subito sotto c'è scritto come risolvere.

## La prima analisi

```bash
uv run python cli.py
```

Si apre l'app nel terminale, con una riga sullo stato del modello e un menu da usare con le frecce e Invio.
Scegli **Nuova analisi** e rispondi alle domande, una per volta (Esc torna indietro):

1. quale file;
2. cosa vuoi prevedere: accanto a ogni colonna un riassunto dei suoi valori;
3. con due classi, quale caso vuoi trovare (per esempio `bad`);
4. quali colonne si conoscono solo **dopo** l'esito: l'app mostra le più legate a ciò che vuoi prevedere, e
   quelle che segni non arrivano al modello;
5. il risultato minimo, se ne hai uno (per esempio 0.75);
6. con due classi, come scegliere a chi dare l'allarme (massimo F1 o costi);
7. dichiarazioni facoltative: tempo, gruppi, colonne da escludere.

Poi rileggi l'obiettivo, che puoi modificare, e scegli **Avvia l'analisi**. Mentre lavora l'app mostra chi sta
facendo cosa; alla fine la scheda del risultato e un menu per aprire il report. Puoi chiudere l'app con
`ctrl-d`: l'analisi continua e la ritrovi in **Analisi passate**.

Per provare senza dati tuoi:

```bash
uv run python -m benchmarks.make_general      # scrive benchmarks/data/general/{diabetes,wine}.csv
```

e in Nuova analisi scegli `wine.csv`, colonna `cultivar`.

Lo stesso dalla riga di comando, senza domande:

```bash
uv run python cli.py run --data percorso/del/tuo.csv \
  --goal "Prevedi se il cliente abbandona (colonna churn = yes). Soglia 0.75."
```

Chi preferisce il browser fa doppio clic su `Avvia kdd-agents.command` nella cartella del progetto. Tutte le
strade portano allo stesso run: vedi la [guida](docs/GUIDA.md).

## Leggere il risultato

| Esito | Cosa vuol dire |
|---|---|
| **approvato** | il modello supera la baseline e tutte le verifiche automatiche |
| **non convergente** | dopo i tentativi di correzione non c'è un modello utile: spesso i dati non contengono segnale. È un risultato, non un errore |
| **dati non accettati** | il file ha un'ambiguità che il programma non vuole indovinare (una codifica, un separatore dei decimali): ti dice cosa dichiarare |
| **interrotto** | un agente non è riuscito a finire; si riprende con `uv run python cli.py resume --run runs/<id>` |

- **Il numero** viene con un intervallo (IC95%): se contiene la soglia, il risultato non è conclusivo.
- **La baseline** è chi non guarda i dati (la classe più frequente, la media): un modello che non la supera non
  serve.
- **Il report** (`runs/<id>/artifacts/report.html`) dice cosa è stato fatto ai dati e perché, quali colonne sono
  state tolte, le verifiche e i limiti. Le avvertenze sono domande per te: per esempio "queste colonne reggono da
  sole il risultato: erano note prima dell'esito?".
- **Tutto il lavoro** è in `runs/<id>/`: gli script eseguiti, i dati preparati, le metriche, il registro di ogni
  passo. Puoi rieseguire gli script per verificare i numeri.

## Da sapere prima di fidarsi

- **Le verifiche sono automatiche e sempre attive:** train e test senza righe in comune, colonne che contengono
  quasi la risposta (leakage), baseline, modello scelto senza guardare il test, numeri del report uguali a quelli
  calcolati.
- **Il leakage lo riconosci tu.** Il codice trova le colonne sospettamente forti, ma non sa se erano note al
  momento della decisione: per questo te lo chiede.
- **"Approvato" non vuol dire "adatto al tuo scopo"**: vuol dire corretto nei modi che il codice sa controllare.
- **Dati personali** (codice fiscale, IBAN, email, telefono, nomi…) sono tolti prima che li veda qualunque modello;
  con un modello in cloud l'app ti mostra cosa resta e chiede conferma prima di inviare.
- **Con poche righe** l'intervallo è largo: leggilo sempre.

Il resto (le dichiarazioni con `--spec`, più tabelle, dati personali, altri modelli, sicurezza, limiti) è nella
[guida](docs/GUIDA.md).

## Per chi sviluppa

```bash
make check            # ruff e test, nessuna chiamata al modello
make bench-pipeline   # pipeline su dati con difetti piantati (Gemma, ~11 min)
make bench-general    # diabetes e wine contro riferimenti fatti a mano (~6 min)
make bench-real       # CSV sporchi e ambigui: gestiti, oppure rifiutati e poi dichiarati (~35 min)
make bench-public     # Adult e Bank Marketing di UCI dal file originale (~12 min)
make bench-relational # clienti e ordini uniti con join, e la stessa tabella unita a mano (~7 min)
make bench-pii        # dati personali finti, mascherati e mai nei file del run
make bench-hidden     # leakage nascosto: una coppia di colonne, una colonna aggiornata dopo l'esito (~5 min)
make bench-toolbox    # scelte di metodo: valori lontanissimi, frodi rare, il controllo pulito (~5 min)
make bench-large      # 150.000 righe, 1 milione (campione), 500 e 2.001 colonne (~15 min)
```

Piano e architettura: [docs/PLAN.md](docs/PLAN.md). Decisioni con motivazioni: [docs/decisions.md](docs/decisions.md).
Storia fino a R3: [docs/REPORT.md](docs/REPORT.md). Convenzioni: [CLAUDE.md](CLAUDE.md).
