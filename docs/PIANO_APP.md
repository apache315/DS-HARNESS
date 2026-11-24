# Piano · L'app nel terminale (CLI a schermo intero)

Scritto il 2026-11-24, approvato lo stesso giorno. Progetto Linear "CLI dal vivo" (P-KDD-3). Prende il posto
dell'avvio guidato di C.3 e della vista Rich di C.2, che si sono rivelati poco chiari alla prima prova.

## 1. Perché

Il 2026-11-24 l'utente ha provato l'avvio guidato (`cli.py run` senza argomenti):

- le domande non dicevano cosa aspettavano: un `>` muto, e un Invio a vuoto lo ripresentava senza
  spiegare niente;
- il server del modello era spento, e lo si è scoperto solo dopo aver risposto a tutto.

Giudizio dell'utente: "fatto malino, non è come la CLI di Claude o Ollama". L'obiettivo è quella
qualità: chiaro a colpo d'occhio, guidato, senza dover sapere cosa scrivere.

Dopo una simulazione cliccabile (2026-11-24), l'utente ha scelto:
- un'app a schermo intero come Claude Code (strada B), non una procedura con menu nel terminale
  normale (A);
- **prima i soli comandi**, le domande libere al modello in una fase successiva.

## 2. Obiettivi, non obiettivi, cose da evitare

**Obiettivi**
- `uv run python cli.py`, senza argomenti, apre l'app. Si fa tutto da lì:
  - controllare il modello;
  - scegliere file e obiettivo con le frecce;
  - seguire il run;
  - vedere risultato, file e report;
  - aprire l'ufficio nel browser;
  - rivedere i run passati.
- Il modello si controlla **prima** di qualunque domanda.
- Ogni schermata dice cosa aspetta e quali tasti usare; nessun prompt muto.
- La stessa app segue i run lanciati da riga di comando (`cli.py run … ` in un terminale) e riapre
  quelli passati (`cli.py watch`).

**Non obiettivi (per ora)**
- Domande libere al modello sui risultati: fase A.5, dopo che l'app è piaciuta.
- Più run insieme nella stessa app.

**Da evitare** (fallimento anche se "funziona")
- Rompere benchmark, script e pipe: con `--no-live` o senza terminale tutto resta come oggi.
- Un'app che blocca o rallenta il run: il run resta un processo a sé.
- Mostrare dati grezzi: di tabelle e CSV solo nomi, dimensioni e conteggi.
- Due viste nel terminale da mantenere: l'app sostituisce la vista Rich, non le si affianca.

## 3. Vincoli

- **Dipendenza:** Textual (Textualize, gli stessi autori di Rich), scaricata solo con il sì
  dell'utente. Versione fissata in `uv.lock`; l'elenco esatto dei pacchetti in più si vede al
  momento di `uv add` e si scrive negli esiti.
- **Lettura:** solo `RunReader` (`run_state.py`, già testato), `live.file_preview`, `printable`,
  `check_csv`, `DataSpec`, `run_preflight`. Nessuna regola nuova duplicata.
- **Ambiente:** macOS e Linux, come la sandbox.
- **Test:** senza rete né modello, con il pilota di Textual (`App.run_test()`), che preme i tasti e
  legge lo schermo senza terminale.

## 4. Le strade considerate

| | Cosa | Pro | Contro | Esito |
|---|---|---|---|---|
| A. Procedura con menu a frecce (`questionary`) | Domande una dopo l'altra nel terminale normale, poi la vista Rich | Poco codice, una dipendenza piccola | Non è "un'app": niente casella sempre presente, storico, comandi | Non scelta dall'utente |
| **B. App a schermo intero (Textual)** | Una schermata con benvenuto, storico, casella dei comandi, riga di stato | Come Claude Code; una sola interfaccia per avvio, run e run passati; test con il pilota | Più pacchetti e circa il triplo del codice di A | **Scelta dall'utente** |
| C. Menu scritti a mano (termios) | Come A senza dipendenze | Nessun pacchetto | Fragile, molto codice da mantenere | Scartata |

## 5. Come è fatta

### La schermata

```
╭─ ✻ kdd-agents ─────────────────────────────────────────────╮
│ Gemma locale · Unsloth Studio · ✓ pronto · contesto 8192    │   benvenuto: modello controllato subito
│ /nuova per un'analisi · /runs per quelle passate · /aiuto   │
╰─────────────────────────────────────────────────────────────╯
 ✓ PLAN Planner · 2 step · 8 s                                    storico: scorre, si può risalire
   ⏺ write_file(artifacts/brief.json)  ⎿ ok · 0,1 s
 ▶ PREPARE Data Engineer
   ⏺ sandbox · scripts/prepara.py  ⎿ ok · 1,5 s · 212 MB
 ✻ Data Engineer pensa… (12 s · step 3 di 25 · 16.640 token)      riga viva con lo spinner
╭─────────────────────────────────────────────────────────────╮
│ > /web                                                      │   casella: comandi con completamento
╰─────────────────────────────────────────────────────────────╯
 PREPARE ▶ · run 20261124-1014 · 00:37 · costo n/d · ctrl-c ferma il run    riga di stato
```

- **Benvenuto:**
  - all'apertura gira `run_preflight` in background, con uno spinner;
  - se qualcosa è `[KO]` compare il rimedio e `/nuova` resta bloccato, con il motivo;
  - `/controlla` rifà i controlli.
- **Storico:**
  - un run diventa righe "⏺ azione ⎿ esito", come Claude Code: fasi, tool, script con secondi e
    memoria, verifiche ("PREPARE: verifiche 10 su 10"), rimandi ("rimandato a Data Engineer: …");
  - alla fine un riquadro con esito, modello, metrica con l'intervallo, confronto con baseline e
    soglia, tempo, token, file.
- **Riga viva:** "✻ <agente> pensa… (N s · step k di M · token)", oppure "▶ sandbox ·
  scripts/x.py (N s di max M)".
- **Casella:**
  - scrivendo `/` compare l'elenco dei comandi, che si filtra mentre scrivi; Tab completa i comandi e
    i percorsi; ↑ e ↓ richiamano lo storico dei comandi;
  - con un CSV trascinato dentro parte `/nuova` con quel file.
- **Riga di stato:** fase, run, tempo, costo e il tasto più utile del momento.

### I comandi

| Comando | Cosa fa |
|---|---|
| `/nuova [file]` | La procedura guidata (sotto), poi il run |
| `/runs` | Elenco dei run in `runs/` (data, file, esito, metrica); invio per riaprirne uno |
| `/file` | Elenco dei file del run; invio per l'anteprima (2 KB, delle tabelle solo nome e dimensione) |
| `/report` | Apre `report.html` nel browser |
| `/web` | Apre l'ufficio con gli omini nel browser (server della pagina in un processo a sé, 127.0.0.1 e token) |
| `/stop` | Ferma il run, dopo una conferma |
| `/controlla` | Rifà i controlli del modello e dell'ambiente |
| `/aiuto` | Comandi e tasti |
| `/esci` | Chiude l'app; il run, se c'è, continua (e lo dice) |

**Tasti:**
- `esc` chiude una lista o un riquadro;
- `ctrl-c` chiede se fermare il run (senza run, chiede se uscire);
- `ctrl-d` esce;
- `?` mostra l'aiuto.

### La procedura guidata (`/nuova`)

Ogni passo è una lista da scegliere con le frecce. Si può scrivere per filtrare, e Esc torna al
passo prima.

1. **File:** i CSV trovati in `data/` e nella cartella corrente, con righe e colonne; "altro
   percorso…" apre la casella con il completamento. Il file passa da `check_csv`, e se c'è un
   problema compare il suo messaggio.
2. **Cosa prevedere:** le colonne del file. Per ognuna una riga di riassunto calcolata con DuckDB
   sulla sola colonna: per le categoriche i valori più frequenti con i conteggi, per le numeriche
   minimo e massimo. Mai le righe.
3. **Il caso da trovare:** per due classi si sceglie la positiva; per più classi o numeri il passo
   cambia ("più classi" o "regressione").
4. **Risultato minimo:** la metrica proposta per il tipo di problema (ROC-AUC, F1 macro, RMSE), e un
   numero facoltativo. Invio per nessuno.
5. **Dichiarazioni facoltative:** colonna del tempo, del gruppo, colonne da escludere, scelte dalla
   lista delle colonne. Passano da `DataSpec`.
6. **Riepilogo:** l'obiettivo scritto per intero, come lo leggerà il Planner, si può modificare
   prima di partire. Invio parte, Esc torna indietro.

L'obiettivo si compone dalle scelte con le stesse parole che il Planner già capisce (AF.1): "Prevedi
<colonna> = <caso>. Metrica <metrica>, soglia <numero>." Nessuna regola nuova: è il testo che oggi
si scrive a mano.

### Come gira il run

- **Lancio:** come oggi in `live_command`, `cli.py run … --no-live --run-id <id>` in un processo a sé
  (`start_new_session`, senza shell), con l'uscita in un file temporaneo.
- **Aggiornamento:** l'app legge `RunReader(root).update()` 4 volte al secondo e aggiunge allo
  storico solo gli eventi nuovi.
- **Modello remoto:** la pausa di R4 (`awaiting_confirmation`) apre un riquadro con il mascheramento
  e "Confermi? [s/N]"; con il sì riprende con `resume --confirm-pii`.
- **Uscita:** chiudere l'app non ferma il run; riaprendo l'app, o con `/runs`, lo si ritrova.

### Cosa sostituisce

- `cli.py run …` e `resume` in un terminale aprono l'app che segue quel run; `cli.py watch runs/<id>`
  la apre su quel run. Senza terminale, o con `--no-live`, resta l'uscita di oggi.
- **Va via:** la vista Rich di `harness/live.py` (render, tasti, `follow`). `printable` e
  `file_preview` restano, in un modulo senza grafica.
- **Va via:** l'avvio guidato di C.3 (`harness/guided.py`): lo sostituisce `/nuova`. Restano
  `clean_path` e `columns_line`, se servono.

### Dove sta il codice

- **`harness/app/`:**
  - `app.py`: l'app, i comandi e i tasti;
  - `wizard.py`: la procedura e la composizione dell'obiettivo, logica pura e testabile senza
    schermo;
  - `transcript.py`: da un evento del run alle righe dello storico, logica pura;
  - `app.tcss`: lo stile.
- **`cli.py`:** senza sottocomando apre l'app; `run`, `resume` e `watch` in un terminale la aprono su
  quel run.

## 6. Criteri di accettazione

Scritti prima di misurare.

| # | Criterio | Come si verifica |
|---|---|---|
| 1 | Il modello prima di tutto | Con il server spento il benvenuto mostra `[KO]` e il rimedio, e `/nuova` dice perché non parte; nessuna domanda posta (pilota) |
| 2 | Niente prompt muti | Ogni schermata ha una riga che dice cosa scrivere o quali tasti usare; un Invio a vuoto spiega cosa manca (pilota) |
| 3 | Stesse regole, stessi argomenti | Le scelte della procedura diventano gli stessi argomenti di `cli.py run`; gli errori sono quelli di `check_csv` e `DataSpec` (test) |
| 4 | Obiettivo leggibile dal Planner | Gli obiettivi composti per due classi, più classi e regressione danno al codice di AF.1 la stessa soglia e la stessa metrica del testo scritto a mano (test) |
| 5 | Lo storico dice il vero | Il run registrato dei test, riletto evento per evento: ogni fase, tool, script e verifica compare una volta, nell'ordine (test) |
| 6 | Chiudere non ferma | `/esci`, `ctrl-d` e `ctrl-c` con "no" lasciano il processo del run vivo (test con un processo vero) |
| 7 | Niente dati né codici a schermo | Righe dei dati mai mostrate (solo conteggi della colonna scelta); sequenze di controllo da agenti e file ripulite (test) |
| 8 | Senza terminale non cambia niente | Benchmark, `--no-live` e pipe: stessa uscita di oggi (test) |
| 9 | Leggera | Un giro a vuoto sotto i 10 ms su un log di 20.000 righe; CPU dell'app sotto il 3% durante un run |
| 10 | Si capisce | L'utente la prova su credit-g con Gemma e la giudica alla pari di Claude Code o Ollama; insieme a U.3, una persona nuova la usa senza spiegazioni |

## 7. Limiti dichiarati

- **Script in esecuzione:** la loro uscita si vede alla fine, come oggi (la sandbox scrive su file
  anonimi).
- **Riassunto delle colonne:** è una scansione DuckDB di una colonna. Sopra i 2 GB compare uno spinner
  per qualche secondo.
- **Terminali:** quelli moderni (Terminale di macOS, iTerm, VS Code, il pannello dell'app). Colori e
  bordi si adattano.

## 8. Fasi

| Fase | Cosa | Gemma |
|---|---|---|
| A.1 · 1 sessione | `uv add textual` (con il sì); scheletro dell'app: benvenuto con i controlli, casella con comandi e completamento, riga di stato, `/aiuto`, `/runs` e `/file` su run esistenti; criteri 1-2 | No |
| A.2 · 1 sessione | `/nuova`: procedura, riassunto delle colonne, composizione dell'obiettivo, riepilogo; criteri 3-4 e 7 | No |
| A.3 · 1-2 sessioni | Il run nell'app: lancio, storico, riga viva, `/stop`, conferma del mascheramento, `/web`, `/report`; `run`, `resume` e `watch` aprono l'app; via la vista Rich e `guided.py`; criteri 5-6 e 8-9 | Un run su credit-g (~3 min) |
| A.4 | Prova dell'utente e ritocchi; insieme a U.3, la prova con una persona nuova (criterio 10) | Qualche run |
| A.5 | Domande libere al modello sui risultati: agente di sola lettura sui file del run, risposte con i file citati, tetto di token | Sì |

## 9. Screening (sicurezza, ottimizzazioni, semplicità)

- **Una sola vista nel terminale** (semplicità): l'app sostituisce la vista Rich e l'avvio guidato,
  invece di affiancarli.
- **Logica fuori dallo schermo** (semplicità e test): procedura, obiettivo e storico sono funzioni
  pure in `wizard.py` e `transcript.py`. L'app le mostra soltanto.
- **Il run in un processo a sé, senza shell** (sicurezza dei risultati): come oggi; l'app non può
  bloccarlo né rallentarlo.
- **Conteggi, non righe** (sicurezza): il riassunto delle colonne usa DuckDB su una colonna e mostra
  solo valori frequenti e conteggi; mai righe intere.
- **Testo ripulito** (sicurezza): tutto ciò che viene da agenti, file e nomi di colonna passa da
  `printable` e viene mostrato come testo, senza il markup di Rich (che altrimenti interpreterebbe
  `[`…`]`).
- **Lettura incrementale** (ottimizzazioni): solo le righe nuove del log, con `RunReader`.
- **Controlli all'apertura in background** (ottimizzazioni e chiarezza): l'app si apre subito, e lo
  stato del modello arriva in un secondo.

## 9bis. Aggiunte dopo la prima prova (2026-11-24, richieste dell'utente)

Alla prima apertura l'utente ha trovato il benvenuto confuso: un elenco di righe `[ok] …`. Ha
chiesto il nome in grande, come fa Claude Code, e la scelta del modello. Entrambe entrano in A.1.

- **Benvenuto:**
  - "KDD-AGENTS" a blocchi, disegnato da noi, color ambra, con i cinque omini colorati
    dell'ufficio accanto;
  - una riga sul modello: nome, fornitore, se è sul computer, e "✓ pronto" o "✗ …";
  - i controlli compaiono solo se qualcosa non va, con il rimedio; l'elenco completo resta in
    `/controlla`.
- **`/modello`** (prima tra i non obiettivi, ora dentro):
  1. fornitore dalla lista della pagina locale (`ui.PROVIDERS`), con quello in uso segnato;
  2. per i fornitori remoti la chiave, scritta nella casella in modalità nascosta. Invio tiene quella
     attuale, solo se fornitore e indirizzo non cambiano; la chiave non va mai nello storico;
  3. il modello dall'elenco del server (`GET /models`), o scritto a mano se il server non risponde;
  4. il salvataggio: stesse regole e stesso codice della pagina locale (`ui.settings_from`,
     `ui.write_env` con `.env` in 0600), poi i controlli ripartono.

  Un fornitore remoto è segnalato: i dati escono dal computer, e prima di ogni run c'è la conferma
  del mascheramento (R4).

### Ridisegno della home (2026-11-24, approvato dall'utente su una bozza)

Seconda critica dell'utente: "/nuova per un'analisi" non si capisce, troppi ok, "un po' di design".
La home diventa un menu, come Ollama o la configurazione di Claude Code:

```
 █ ▄▀ █▀▀▄ █▀▀▄     ▄▀▀▄ ▄▀▀▀ …                    █ █ █ █ █   (gli omini)
 analisi di dati tabellari, fatta da agenti e verificata dal codice
 ● Modello  gemma-4-26B… · Unsloth Studio · su questo computer   pronto

   Cosa vuoi fare?
 ❯ Nuova analisi        scegli un file CSV e cosa vuoi prevedere
   Analisi passate      rivedi risultati, file e report
   Modello              cambia modello o fornitore (sul computer o in cloud)
   Aiuto                come funziona, comandi e tasti
 ↑↓ scegli · invio conferma · esc indietro · q esce          scorciatoie: /nuova /runs /modello
```

- **Modello non pronto:** la riga diventa rossa; un riquadro dice cosa non va e cosa fare (il
  rimedio di `FIX`). Il menu diventa Riprova · Scegli un altro modello · Analisi passate · Aiuto.
- **Scelta del modello, model agnostic:** "Su questo computer" (Unsloth Studio, Ollama, LM Studio),
  "In cloud · solo dati pubblici · serve una chiave" (Anthropic, OpenAI, Google, DeepSeek, Qwen,
  Kimi, GLM, NVIDIA), "Altro" (qualsiasi server compatibile OpenAI, di cui si scrive l'indirizzo).
- **Analisi passate:** prima le proprie (id senza prefisso o `ui-`), dalla più recente secondo data e
  ora nel nome; i benchmark dietro "Mostra anche i benchmark". Scelto un run: File del run · Apri il
  report · Torna alla home.
- **Comandi `/`:** restano come scorciatoie. Scrivendo `/` il cursore va nella casella, e Tab completa.
- **Correzioni dalla revisione:**
  - controlli in un thread a sé (uscire non aspetta un controllo lento);
  - un numero per ogni giro di controlli (un risultato vecchio non sovrascrive quello nuovo);
  - Tab non porta più via il cursore.

## 10. Esiti

### A.1 · fatta il 2026-11-24 (tag `a.1`)

Piano di implementazione: `docs/superpowers/plans/2026-11-24-app-a1.md`, eseguito qui task per task.

- **Dipendenza:** Textual 8.2.8. Pacchetti nuovi: solo `mdit-py-plugins` 0.7.0 e `linkify-it-py`
  2.2.0; Rich, markdown-it-py e gli altri c'erano già.
- **`harness/app/commands.py`:** i 9 comandi con il loro aiuto, il completamento e la lettura di una
  riga (comando e argomento), più `HINT`, la frase che dice cosa scrivere.
- **`harness/app/runs.py`:** `list_runs(runs_dir, limit=30)` legge solo i più recenti e solo
  `run.json`, `state.json` e `metrics.json`, mai il log. In `runs/` oggi ci sono 1.063 cartelle.
  Salta `ui`, `join-*` e le cartelle senza `run.json`; un JSON rovinato vale come mancante.
- **`harness/app/app.py`:** l'app `KddApp(runs_dir, checks)`.
  - **Benvenuto:** "✻ kdd-agents" e i controlli di `run_preflight` fatti subito in un thread, con
    `format_checks` (lo stesso testo di `doctor`, rimedi compresi).
  - **Storico:** `RichLog` senza markup; tutto passa da `printable` e va a schermo come `Text`.
  - **Casella:** completamento dei comandi mentre scrivi (`→` accetta).
  - **Riga di stato.**
  - **Comandi:**
    - `/aiuto`, `/controlla`, `/esci`;
    - `/runs` e `/file` con una lista da scegliere con le frecce; invio apre, esc chiude;
    - `/nuova` dice perché non parte se il modello non è pronto;
    - `/report`, `/web` e `/stop` rimandano ad A.3.
  - **Tasti:** ctrl-c due volte entro 2 s esce; ctrl-d esce.
  - Invio a vuoto, testo senza `/` o comando sconosciuto: la frase su cosa scrivere.
- **`cli.py`:** senza sottocomando, in un terminale, apre l'app; senza terminale stampa l'aiuto. I
  controlli stanno in `model_checks(registry)`, condivisa con la pagina locale.
- **Test** (`tests/test_app.py`, 12, con il pilota di Textual dentro `asyncio.run`):
  - criterio 1: server spento → `[KO] server` e "come risolvere" nel benvenuto, `/nuova` dice perché
    non parte;
  - criterio 2: nessun prompt muto;
  - `/aiuto` elenca tutto;
  - `/esci` e ctrl-c;
  - `/runs` → scelta → `/file` → anteprima uguale a `file_preview`; esc chiude la lista senza
    scegliere; `/file` prima di `/runs`;
  - nomi con markup di Rich (`[b]`) e caratteri di controllo restano testo, ripuliti;
  - `cli.py` senza argomenti.
- **Prova in un terminale vero** (scheda del Terminale dell'app): l'app si apre a schermo intero, il
  benvenuto mostra quattro controlli (`[KO] server` con il rimedio, perché Unsloth Studio era spento),
  la casella e la riga di stato.
- **`make check`:** 698 test.

**Ridisegno della home e correzioni della revisione** (stesso giorno, prima del tag):
- **Revisione indipendente** (Opus, su tutto il ramo): "With fixes", con quattro problemi.
  1. *Critico:* `/runs` ordinava per nome, e i 1.059 benchmark con prefisso nascondevano i run
     dell'utente. Ora l'ordine viene da data e ora nel nome, con prima i propri (id senza prefisso o
     `ui-`) e i benchmark dietro "Mostra anche i benchmark".
  2. Uscire aspettava un controllo lento (fino a 300 s per la risposta del modello). Ora i controlli
     girano in un thread daemon, e l'uscita con un controllo di 3 s in corso dura meno di 2 s (test).
  3. Un controllo vecchio sovrascriveva quello nuovo. Ora ogni giro ha un numero (test).
  4. Tab portava via il cursore e l'input si perdeva. Ora Tab completa il comando e lo storico non
     prende il cursore (test).
  - Corretti anche due punti minori: lo stato `awaiting_confirmation` ora è in italiano; un file o
    una cartella spariti lo dicono.
- **Ridisegno chiesto dall'utente:**
  - **Home:** il nome "KDD-AGENTS" a blocchi (`banner.py`, lettere 5×5 nostre) con gli omini, e una
    riga sul modello con nome, fornitore, "in cloud" se serve, e lo stato.
  - **Menu:** Nuova analisi · Analisi passate · Modello · Aiuto. Con il modello non pronto diventa
    Riprova · Scegli un altro modello, sotto un riquadro rosso con cosa non va e il rimedio.
  - **Modello, model agnostic:** i fornitori sul computer, in cloud e qualsiasi server compatibile
    OpenAI.
    - La chiave si scrive nascosta e non entra mai nello storico.
    - L'elenco dei modelli viene dal server (`preflight.list_models`), o il nome si scrive a mano.
    - Il salvataggio usa `ui.settings_from` e `ui.write_env` (`.env` in 0600), poi i controlli
      ripartono.
  - **Analisi passate:** il run, poi File del run (con l'anteprima) · Apri il report · Torna alla
    home; Esc torna indietro.
  - **Casella:** `/` dal menu porta nella casella (senza selezionare il testo, così la barra resta).
- **Test dell'app:** 20, con il pilota di Textual.
  - Coprono la home, il modello non pronto, le scorciatoie, Tab, le analisi passate con i file, i
    nomi con markup e caratteri di controllo, l'uscita veloce e il controllo vecchio.
  - Coprono il modello locale, in cloud (la chiave mai nello storico, `.env` in 0600) e senza elenco
    dei modelli, oltre a `cli.py`.
  - La pulizia dell'ambiente nei test rimette le `KDD_*` com'erano anche dopo un salvataggio
    (all'inizio due test di `test_cli.py` si rompevano per questo).
- **Nel terminale vero:** il nome in grande, gli omini, "● Modello
  unsloth/gemma-4-26B-A4B-it-qat-GGUF · Unsloth Studio, su questo computer   pronto" e il menu.

- **`make check`:** 706 test.

### A.2 · fatta il 2026-11-24 (tag `a.2`)

Piano di implementazione: `docs/superpowers/plans/2026-11-24-app-a2.md`.

- **`harness/app/wizard.py`**, senza schermo:
  - `csv_files`: i CSV di `data/` e della cartella corrente, dal più recente;
  - `summarize_all`: tutte le colonne in una passata. SUMMARIZE dà tipi, minimo e massimo; i valori
    si leggono come testo, così yes/no non diventano vero/falso. Conteggio esatto solo dove la stima
    dice "forse una classe", a blocchi di 200 colonne;
  - `summarize`: una colonna, per i file sopra i 50 MB;
  - `problem_of`: due classi, più classi o regressione;
  - `compose_goal`: le parole che AF.1 già legge;
  - `number_text`: i numeri per intero, mai 1.5e+06;
  - `run_args`: gli argomenti di `cli.py run`, con `--goal=…` e lo YAML temporaneo delle
    dichiarazioni.
- **App:** sei passi da scegliere con le frecce, poi il riepilogo con l'obiettivo modificabile.
  - "Avvia l'analisi" chiude l'app con gli argomenti, e `cli.py` li esegue come un `run` scritto a
    mano; lo YAML va via dopo l'avvio.
  - Esc torna al passo prima tenendo le scelte.
  - "Scrivi l'obiettivo a mano…" è sempre disponibile, e diventa automatico se il file non si legge.
- **Revisione indipendente:** "non pronto", con un problema critico e sette importanti, tutti
  riprodotti e corretti, ognuno con un test che prima falliva.
  - *Critico:* le colonne yes/no diventavano "True"/"False" nell'obiettivo (Bank Marketing, `y`), e
    il run si fermava. Ora: "no 36.548 · yes 4.640" e "Prevedi y = yes".
  - Esc dopo un obiettivo scritto a mano chiudeva l'app.
  - Cambiando colonna restavano la regola di decisione e la soglia di quella di prima.
  - Tornando indietro si perdevano la soglia e l'obiettivo modificato.
  - 2.001 colonne richiedevano circa 16 minuti; ora too_wide 2,1 s, wide_500 2,5 s, large_150k 0,7
    s, bank_marketing 0,3 s. Un risultato vecchio poteva prendersi lo schermo; ora ogni file aperto
    ha un numero.
  - Sopra i 50 MB il riassunto di una colonna girava sul thread dell'app, e un valore strano la
    chiudeva; ora gira in background, e un errore porta all'obiettivo scritto a mano.
  - 1500000 diventava "1.5e+06" e AF.1 perdeva i costi.
  - Nomi e cognomi (colonne personali di R4) mostravano i loro valori; ora solo quanti sono.
- **Prova dell'utente:** "Nuova analisi" fino in fondo su credit-g, regressione su `duration`: R²
  0,547 [0,456-0,620], baseline -0,009, approvato (`runs/20261124-153910-c5a9`). Il risultato si
  presentava con la stampa finale di `cli.py run`, "bruttino": lo risolve A.3.
- **Lasciati per dopo:**
  - scrivere per filtrare le liste;
  - la scelta "regressione" per le colonne numeriche con al massimo 20 valori (intanto c'è
    l'obiettivo scritto a mano);
  - evidenziare la scelta precedente in tutti i passi;
  - "1.000" all'italiana nei costi.
- **`make check`:** 732 test.

### A.3 · fatta il 2026-11-24 (tag `a.3`)

Piano di implementazione: `docs/superpowers/plans/2026-11-24-app-a3.md`.

- **Il run nell'app.** "Avvia l'analisi", `cli.py run` e `cli.py resume` in un terminale lanciano
  `cli.py run … --no-live --run-id <id>` in un processo a sé, e l'app lo segue: legge `RunReader` 4
  volte al secondo e solo le righe nuove.
  - **Storico** (`harness/app/transcript.py`): una riga per fase, tool e script.
  - **Riga viva:** "✻ Data Engineer pensa… 12 s · step 3 di 25 · 16.640 token", oppure lo script in
    sandbox.
  - **Alla fine** la scheda del risultato: esito, domanda, metrica con l'intervallo, baseline e
    soglia, modello, tempi delle fasi. Poi un menu: report · file · ufficio · nuova analisi · home.
  - **Pausa del mascheramento:** si conferma dall'app (`resume --confirm-pii`).
  - **Stop:** `ctrl-c` o `/stop` lo chiedono prima.
  - **Uscita durante un run:** il run continua, e si dice come riaprirlo (`watch`, o "Segui il run"
    in Analisi passate).
  - **Errori iniziali:** se il run si ferma ai controlli, l'app mostra l'uscita del comando.
- **`/web` (O.3):** lancia la pagina locale, ne legge l'indirizzo con il token e apre l'ufficio del
  run nel browser. La pagina si chiude con l'app.
- **Andati via:** `harness/live.py` (vista Rich), `harness/guided.py` (avvio guidato di C.3), con i
  loro test. Il testo per lo schermo è in `harness/text.py`.
- **Revisione indipendente:** un problema critico, cinque importanti e diversi minori, corretti con un
  test ciascuno.
  - *Critico:* la ripresa dopo la conferma rileggeva la pausa vecchia e si fermava, e un secondo
    "Conferma" lanciava due riprese. Ora il log vecchio si legge e si salta prima del lancio; fine e
    pausa contano solo se viste da questa app.
  - `--runs-dir` ignorato, e `--run=…` non riconosciuto: ora la cartella del run viene da argparse.
  - Esc non funzionava sulla scheda di un'analisi passata: il run in corso ha una vista sua.
  - I log temporanei restavano: ora si cancellano alla fine, e si tengono solo per un run lasciato
    in corso (il percorso è stampato).
  - Un secondo run partiva sopra il primo: ora è rifiutato finché il primo gira.
  - *Minori:*
    - "Interrotto" invece di "In corso" sulla scheda di un run fermato;
    - YAML delle dichiarazioni cancellato anche se il run non parte;
    - `/web` che non parte lo dice, e non apre due pagine;
    - la pagina nello stesso gruppo di processi dell'app;
    - `watch` senza terminale stampa la scheda;
    - `run --data x.csv` senza obiettivo apre la procedura su quel file;
    - l'uscita di `cli.py` è di nuovo quella del run;
    - "Segui il run" per un run ancora in corso in Analisi passate.
- **`make check`:** 735 test.

