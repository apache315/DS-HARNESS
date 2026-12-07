# DS-HARNESS

**Un harness di agenti per la data science su dati tabellari: gli LLM lavorano, il codice deterministico verifica.**

*[Read in English](README.md)*

Dai un file CSV e una domanda, per esempio "prevedi chi non ripagherà il prestito". Gli agenti, basati su un
modello linguistico, preparano i dati, addestrano e confrontano modelli e scrivono un report. Ogni numero
viene da codice eseguito, non dal modello; il codice scritto dagli agenti gira in una sandbox; il tuo file
non viene mai modificato. Con un modello locale tutto resta sul tuo computer.

L'interfaccia e i report sono in italiano; la documentazione di dettaglio è in inglese:
[guida](docs/GUIDE.md), [architettura](docs/ARCHITECTURE.md), [risultati](docs/RESULTS.md),
[decisioni](docs/decisions.md).

![La vista "ufficio" della pagina locale su un run concluso su credit-g: gli agenti alle scrivanie, le fasi con i tempi e l'esito](docs/img/office.png)

## Che problemi risolve

| Problema | Esempio | Metrica |
|---|---|---|
| Due classi | "Il cliente abbandona? (colonna churn = yes)" | ROC-AUC |
| Più classi | "Quale varietà di vino? (colonna cultivar)" | F1 macro |
| Un numero | "Quanto costerà la casa? (colonna price)" | R² |

Serve una tabella con una riga per ciò che vuoi prevedere. Non fa clustering, serie temporali, testo o
immagini. Più file (clienti e ordini) si uniscono prima con `cli.py join`.

## Cosa serve

- **Un Mac**: la sandbox usa `sandbox-exec`, che c'è solo su macOS.
- **[uv](https://docs.astral.sh/uv/)**: `brew install uv` (installa da sé Python 3.12).
- **Un modello.** Provato con [Unsloth Studio](https://unsloth.ai) e `unsloth/gemma-4-26B-A4B-it-qat-GGUF`,
  contesto 8192 token, circa 24 GB di RAM. Vanno bene anche Ollama, LM Studio, llama.cpp o vLLM, oppure un
  servizio in cloud, solo per dati pubblici.

## La prima analisi

```bash
git clone <indirizzo del repository> DS-HARNESS
cd DS-HARNESS
uv sync
make doctor          # devono risultare tutti [ok]; sotto un [KO] c'è scritto come risolvere
uv run python cli.py # l'app nel terminale: scegli Nuova analisi
```

L'app fa una domanda per volta: il file, la colonna da prevedere, il caso da trovare, le colonne che si
conoscono solo dopo l'esito, il risultato minimo. Alla fine mostra la scheda del risultato e apre il report.
Chi preferisce il browser fa doppio clic su `Avvia DS-HARNESS.command`.

Lo stesso dalla riga di comando:

```bash
uv run python cli.py run --data percorso/del/tuo.csv \
  --goal "Prevedi se il cliente abbandona (colonna churn = yes). Soglia 0.75."
```

## Leggere il risultato

| Esito | Cosa vuol dire |
|---|---|
| **approvato** | il modello supera la baseline e tutte le verifiche automatiche |
| **non convergente** | non c'è un modello utile: spesso i dati non contengono segnale. È un risultato, non un errore |
| **dati non accettati** | il file ha un'ambiguità che il programma non vuole indovinare: ti dice cosa dichiarare |
| **interrotto** | un agente non è riuscito a finire: `uv run python cli.py resume --run runs/<id>` |

Il numero viene con un intervallo (IC95%): se contiene la soglia, il risultato non è conclusivo. Tutto il
lavoro è in `runs/<id>/`: gli script eseguiti, i dati preparati, le metriche, il report e il registro di ogni
passo.

**"Approvato" non vuol dire "adatto al tuo scopo"**: vuol dire corretto nei modi che il codice sa
controllare. Il leakage lo riconosci tu: il codice trova le colonne sospettamente forti, ma non sa se erano
note al momento della decisione, e per questo te lo chiede.

## Come è stato costruito

DS-HARNESS è stato costruito tra il 12 novembre e il 7 dicembre 2026 (229 commit) da Dylan Toscano insieme a
Claude Code. La direzione, i vincoli e le decisioni sono dell'autore, e sono tutti scritti: ogni scelta è in
[`docs/decisions.md`](docs/decisions.md) con il motivo e l'alternativa scartata (comprese le funzioni costruite
e poi tolte), tutto è misurato, fallimenti inclusi, e le regole date all'assistente sono in
[CLAUDE.md](CLAUDE.md). I commenti come `KDD-20` rimandano a un workspace Linear privato.

## Licenza

[MIT](LICENSE).
