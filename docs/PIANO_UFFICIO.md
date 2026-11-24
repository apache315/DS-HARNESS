# Piano · L'ufficio (C.4, KDD-37)

Scritto il 2026-11-24, approvato lo stesso giorno. Progetto Linear "CLI dal vivo" (P-KDD-3).

## 1. La decisione dell'utente (2026-11-24)

- **La pagina locale si rifà.** Stile: un ufficio in pixel art, con gli agenti come omini al lavoro.
- **Una o l'altra, non due interfacce allineate.** Dalla CLI si apre la pagina, oppure si resta nel
  terminale. Le due viste leggono lo stesso stato (`run_state.RunReader`), ma ognuna è fatta a modo suo.

## 2. Cosa c'è in giro (ricerca del 2026-11-24)

| Progetto | Cosa fa | Cosa ne prendiamo |
|---|---|---|
| [Pixel Agents](https://github.com/pablodelucca/pixel-agents) (estensione di VS Code) | Ogni sessione di Claude Code è un omino in un ufficio. Legge i file JSONL delle sessioni; stati: scrive, legge, aspetta. Ha un editor dell'ufficio e una CLI che lo serve nel browser | L'idea di fondo: il log diventa una scena |
| [Pixel Office](https://github.com/KalebKE/PixelOffice) | Claude Code in pixel art in tempo reale | Gli stati legati alle azioni vere |
| [Pixtuoid](https://cdn.jsdelivr.net/gh/ivanwng97/pixtuoid@main/README.md) | Lo stesso, nel terminale (Rust) | Niente: la vista nel terminale l'abbiamo già |
| [AgentOffice](https://dev.to/harishkotra/how-i-built-agentoffice-self-growing-ai-teams-in-a-pixel-art-virtual-office-4o0p) | Agenti con Ollama che camminano, parlano, assumono. Phaser.js e Colyseus | Niente: simula invece di mostrare |
| [Riel 2D Office](https://dev.to/junhee916/building-a-2d-office-ai-company-where-ai-works-inside-pixel-offices-the-riel-2d-office-project-dhn) | Canvas 2D, ogni agente ha la sua scrivania | Il principio: **mostrare lo stato vero, non un modello che "fa finta di lavorare"** |

**Cosa non prendiamo:**
- la grafica altrui: le licenze degli sprite sono diverse da quelle del codice, e alcuni pacchetti sono
  a pagamento;
- Phaser e Colyseus: dipendenze pesanti, da CDN o da copiare nel progetto;
- la simulazione: un omino si muove solo se il log dice che il suo agente sta facendo qualcosa.

## 3. Vincoli (gli stessi della CLI dal vivo)

- **Sola lettura:** la pagina legge `events.jsonl`, `state.json` e gli artefatti, e non cambia il run.
- **Chiudere la pagina non ferma il run.**
- **Run finiti:** funziona anche su un run finito, per rivederlo.
- **Nessuna dipendenza nuova** e nessuna risorsa esterna: niente CDN e niente font scaricati. La pagina
  funziona senza rete.

## 4. Le scelte

### Come si disegna

| | Sicurezza | Ottimizzazioni | Semplicità | Esito |
|---|---|---|---|---|
| **A. Canvas 2D, sprite disegnati nel codice** (piccole matrici di pixel in JS) | Niente file esterni; JS scritto da noi | Un canvas di 320×180 ingrandito a pixel nitidi; animazione ferma quando la scheda è nascosta | Un file JS di qualche centinaio di righe, nessun framework | **Scelta** |
| B. Phaser.js | Una libreria da circa 1 MB da copiare nel progetto o da CDN | Più del necessario | Un motore di gioco da imparare | Scartata |
| C. Sprite sheet PNG di pacchetti esistenti | Licenze da controllare, file da scaricare | Uguale ad A | Più bello subito, ma non è nostro | Scartata |
| D. Solo CSS ed emoji | Nessun rischio | Leggero | Le emoji cambiano da un sistema all'altro, e non è "figo" | Scartata |

### Cosa fa ogni omino: `harness/office.py`

`scene(state: RunState) -> dict` traduce lo stato del run in quello che si vede: dove sta ogni omino,
cosa fa, cosa dice il fumetto. È Python, quindi si testa su un run registrato come la CLI. Il JS si
limita ad animare.

| Nel log | Nell'ufficio |
|---|---|
| Fase non ancora iniziata | L'agente è alla macchinetta del caffè |
| `stage_start` | L'agente va alla sua scrivania; la lavagna segna la fase |
| Chiamata al modello in corso ("il modello pensa") | Seduto alla scrivania, fumetto "…" con i secondi |
| `query_duckdb`, `read_file`, `list_files` | Legge dei fogli; il fumetto dice il tool e l'inizio della query o del percorso |
| `write_file` | Porta un foglio allo schedario; il file nuovo compare nello schedario |
| `script_start` | Va alla stanza a vetri della sandbox; sul monitor: secondi e tempo massimo |
| `script_run` | Spia verde se è andato bene, rossa se no; l'agente torna alla scrivania |
| Verifiche della fase (`state.json`) | Il responsabile (l'orchestratore, alla sua scrivania) timbra ✓ o ✗, con "N su M" |
| Rimandato indietro (iterazione) | Il responsabile riporta il foglio all'agente della fase indietro |
| Fine: approvato | Tutti si alzano e festeggiano; la lavagna mostra la metrica con l'intervallo |
| Fine: fermato o non convergente | Luce rossa o gialla sulla lavagna, con il motivo |
| Evaluator spento | Scrivania vuota con il cartello "spento" |

Un omino non è mai "occupato per finta": lavora solo se il suo agente è la fase in corso.

### La pagina

- **In alto:** il nome del file, tempo, token e costo.
- **Al centro:** l'ufficio (il canvas).
- **Sotto:** un pannello di testo.
  - Clic su un omino: i suoi ultimi tool, con l'esito e i secondi.
  - Clic sullo schedario: i file, con l'anteprima. Stesse regole della CLI: al massimo 2 KB e, delle
    tabelle di dati, solo nome e dimensione.
  - Il pulsante del report, quando c'è.
- **Aggiornamento:** una richiesta al secondo a `GET /run/<id>/scene.json`. Il server tiene un
  `RunReader` per run e legge solo le righe nuove. Quando la scheda è nascosta la pagina non chiede né
  anima niente.
- **Cosa resta della pagina di oggi:** l'avvio (CSV, obiettivo, dichiarazioni), la pagina del modello e
  l'unione restano, con lo stile nuovo (la "reception" dell'ufficio). Cambia la pagina di avanzamento,
  che diventa l'ufficio.

### Una o l'altra: dalla CLI

- **`w` nella vista dal vivo:** apre l'ufficio di quel run nel browser e chiude la vista nel terminale.
  Il run continua.
- **`cli.py run --web`, `resume --web` e `watch --web`:** partono direttamente nell'ufficio.
- **Avvio guidato:** l'ultima domanda è "Dove lo segui? Invio per il terminale, `w` per il browser".
- **Il server dell'ufficio:** è lo stesso server della pagina di oggi (127.0.0.1, token nell'indirizzo).
  Resta aperto nel terminale finché non premi Ctrl-C: si chiude la pagina, il run continua.

## 5. La schermata (bozza)

```
┌ kdd-agents · credit_g.csv ────────────────────────────── 01:04 · 42.864 token · 0,00 $ ┐
│  ┌──────── LAVAGNA ────────┐        ┌─ sandbox (vetri) ─┐     ┌─ schedario ─┐         │
│  │ ✓PLAN ✓PREPARE ▶MODEL   │        │  [monitor] 3/62 s │     │ ▤ brief      │         │
│  │  ·REPORT                │        │    🙂 Modeler     │     │ ▤ quality    │         │
│  └─────────────────────────┘        └───────────────────┘     │ ▤ clean      │         │
│                                                               └──────────────┘         │
│  [scrivania]   [scrivania]   [scrivania]   [scrivania]      [responsabile]             │
│   🙂 Planner    🙂 Data Eng.   (vuota)      (spento)           🙂 timbro ✓ 10/10        │
│   ☕ in pausa    ☕ in pausa                 Evaluator                                   │
│                                                    ☕ macchinetta: Reporter            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Modeler · step 2 di 20 · ▶ scripts/modello.py in esecuzione da 3 s (max 62 s)          │
│ ✓ write_file scripts/modello.py 0,1 s   ✓ query_duckdb SELECT … 0,1 s       [report]   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Nella pagina vera gli omini sono in pixel art (testa, corpo, colori diversi per agente), con piccole
animazioni: le mani che battono sulla tastiera, la camminata tra scrivania, sandbox e schedario, il
vapore del caffè.

## 6. Criteri di accettazione

Scritti prima di misurare.

| # | Criterio | Come si verifica |
|---|---|---|
| 1 | Fedele al log | Su un run registrato, rilette evento per evento: per ogni evento la scena dice la cosa giusta (agente, posto, fumetto); nessun omino lavora fuori dalla sua fase (test di `scene`) |
| 2 | Nessuna risorsa esterna | HTML e JS senza indirizzi `http(s)://`; intestazione `Content-Security-Policy: default-src 'self'` (test) |
| 3 | Testo sicuro | Il testo che viene da agenti e dati entra nella pagina solo come testo (`textContent`, mai `innerHTML`), senza caratteri di controllo (test con nomi di file e argomenti maligni) |
| 4 | Sola lettura, anteprime con un tetto | Hash dei file del run uguali prima e dopo; anteprime da `live.file_preview` (test) |
| 5 | Leggera | Una richiesta al secondo, solo righe nuove lette; nessuna animazione a scheda nascosta; CPU della scheda misurata sotto il 5% |
| 6 | Chiudere non ferma | Chiusa la pagina e fermato il server, il processo del run continua (test) |
| 7 | Una o l'altra | `w`, `--web` e la domanda dell'avvio guidato aprono l'ufficio; senza, resta la CLI (test) |
| 8 | Si capisce | Prova con una persona nuova (insieme a U.3): dall'ufficio dice quale fase, quale agente, cosa sta facendo |

## 7. Limiti dichiarati

- **Grafica:** pixel art disegnata nel codice. Ha carattere ma non è da studio grafico, e si può
  migliorare dopo senza toccare `scene`.
- **Cosa si vede:** quello che registra il log, come nella CLI. L'uscita degli script si vede solo alla
  fine, e il ragionamento del modello non si vede.
- **Browser:** solo browser recenti (canvas e `fetch`).

## 8. Fasi

| Fase | Cosa | Gemma |
|---|---|---|
| O.1 · 1 sessione | `office.scene`, `scene.json` nel server; test dei criteri 1-4 | No |
| O.2 · 1-2 sessioni | Ufficio, omini e animazioni nel canvas; pannelli; reception con lo stile nuovo. Prove con un run registrato riscritto evento per evento, per vedere le animazioni senza Gemma | No |
| O.3 · 1 sessione | `w`, `--web`, avvio guidato; via la vecchia pagina di avanzamento; criteri 5-7 | Un run su credit-g (~3 min) |
| O.4 | Prova d'uso con una persona nuova, insieme a U.3 (criterio 8) | Un run |

## 9. Screening (sicurezza, ottimizzazioni, semplicità)

- **Il nostro disegno, non asset altrui** (sicurezza e semplicità): nessun file da scaricare né licenze
  da seguire. Gli sprite sono dati nel codice, rivisti come il resto.
- **La scena in Python, il JS solo anima** (semplicità e sicurezza): la parte che decide cosa mostrare
  si testa con i run registrati, e il JS non interpreta mai il log.
- **Nessuna risorsa esterna e CSP stretta** (sicurezza): la pagina non può caricare niente da fuori,
  anche se un nome di colonna contenesse HTML.
- **Lo stesso `RunReader` della CLI** (ottimizzazioni e semplicità): una sola lettura incrementale, già
  testata (C.1); niente da tenere allineato tra due viste.
- **Il run in un processo a sé** (sicurezza dei risultati): come per la CLI, la pagina non può rallentare
  né fermare il run.
- **Una vista o l'altra** (semplicità): niente funzioni da duplicare. Ognuna mostra le stesse cose a modo
  suo, e le regole stanno in `run_state` e `office`.

## 10. Esiti

### O.1 · fatta il 2026-11-24 (tag `o.1`)

- **`harness/office.py`:** `scene(state, now) -> dict`, in JSON per la pagina.
  - **Omini:** per ognuno posto (`coffee`, `desk`, `sandbox`, `off`), azione (`idle`, `think`, `script`,
    `done`, `failed`, `cheer`, `wait`), fumetto, step e tetto. Lavora (`think` o `script`) solo
    l'agente della fase in corso.
  - **Il resto della scena:**
    - lavagna: fasi con i secondi, risultato, dove si è fermato;
    - sandbox: script, secondi, tempo massimo, spia;
    - responsabile: timbro, "N su M", fase verificata, rimando a un agente quando la fase è al secondo
      tentativo;
    - schedario: i file;
    - ultimo tool, con il numero d'ordine dell'evento, perché la pagina lo animi una volta sola;
    - tempo, token, costo, esito, report.
  - Il testo da agenti e dati passa da `printable` ed è tagliato a 80 caratteri.
- **`run_state.ToolView.seq`:** il numero d'ordine dell'evento del tool.
- **Server della pagina:**
  - `GET /run/<id>/scene.json`: la scena. Un `RunReader` per run, che legge solo le righe nuove.
  - `GET /run/<id>/file.json?path=…`: l'anteprima di `live.file_preview`, solo per i nomi elencati da
    `artifacts/` e `scripts/`. Qualunque altro percorso dà 404 (`../`, codificato, assoluto,
    `input/`, `state.json`).
  - Stesse difese delle altre pagine: token, `Host`, CSP, `nosniff`, `no-store`.
- **Criterio 1:** il run registrato dei test, riletto evento per evento.
  - A ogni `stage_start` l'agente va alla scrivania e pensa, e la lavagna cambia fase.
  - A `script_start` va nella sandbox, con la spia accesa.
  - A `script_run` la spia diventa verde o rossa, e l'agente torna alla scrivania.
  - L'ultimo tool è sempre dell'agente in corso.
  - Chi non è di turno sta al caffè, e mai più di un omino lavora (test).
- **Criterio 3, lato server:** nessun carattere di controllo nella scena (test). La parte nel browser
  (`textContent`) è di O.2.
- **Criterio 4:** hash dei file del run uguali prima e dopo le richieste; anteprime uguali a quelle
  della CLI (test).
- **Criterio 2** (nessuna risorsa esterna, CSP con lo script della pagina): in O.2, quando c'è la
  pagina.
- **Sul run vero di credit-g** (`20261124-101451-5cbc`): quattro omini festeggiano, l'Evaluator è
  spento, il responsabile timbra "5 su 5" di REPORT, lo schedario ha 12 file.
- **`make check`:** 682 test.

### O.2 · fatta il 2026-11-24 (tag `o.2`)

- **`harness/static/office.js`:** circa 500 righe di JS, senza librerie.
  - **Canvas:** 320×180 pixel logici disegnati a 3× e ingranditi a pixel nitidi. Lavagna, sandbox a
    vetri con monitor e spia, schedario, macchinetta del caffè con il vapore, cinque scrivanie con il
    nome e la scrivania del responsabile.
  - **Omini:** disegnati nel codice, un colore per agente.
    - Camminano tra caffè, scrivania, sandbox e schedario.
    - Alla scrivania battono sulla tastiera. Con `write_file` portano un foglio allo schedario; con
      `read_file`, `query_duckdb` e `list_files` leggono dei fogli.
    - Hanno il fumetto della scena ("… 5 s", "scripts/profilo.py 0/62 s").
    - Mostrano ✓ quando hanno finito e ! quando si sono fermati. A run approvato festeggiano, con i
      coriandoli.
  - **Responsabile:** a ogni fase verificata timbra, con il fumetto "PREPARE 10 su 10", e dice a chi
    rimanda il lavoro.
  - **Sotto il canvas:**
    - tempo, token e costo;
    - una riga di stato letta dagli screen reader (`aria-live`);
    - il pulsante del report, quando c'è;
    - il pannello: clic su un omino per i suoi ultimi tool, clic sullo schedario per i file;
      l'anteprima viene da `file.json`.
  - **Consumi:** una richiesta al secondo, e nessuna quando la scheda è nascosta o il run è finito.
    Con "riduci movimento" del sistema gli omini si spostano senza camminare e non ci sono coriandoli.
  - **Testo del run:** solo `textContent` o `fillText`. Nessun `innerHTML`, `eval` né `localStorage`.
- **Pagina `GET /run/<id>/office`:**
  - CSP propria: `script-src 'self'`, `connect-src 'self'`, il resto come le altre pagine;
  - un solo script, `/office.js`, che vuole anch'esso il token;
  - la pagina di avanzamento ha il collegamento "Guarda l'ufficio" (il passaggio completo è O.3).
- **Reception:** palette calda come il pavimento dell'ufficio e i cinque omini in pixel art accanto al
  nome, in SVG dentro la pagina. Funziona anche al buio.
- **Criterio 2:** CSP, un solo script dal server, nessun indirizzo esterno nella pagina né nello script
  (test).
- **Criterio 3, nel browser:** niente `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write` né
  `eval` (test); sintassi controllata con `node --check` quando c'è node.
- **Prova nel browser** (pannello del browser dell'app):
  - il run vero di credit-g riprodotto evento per evento, con gli orari di adesso, da uno script nella
    cartella temporanea della sessione;
  - visti, nell'ordine: tutti al caffè all'avvio; il Planner alla scrivania; il Data Engineer che porta
    un foglio allo schedario, va nella sandbox per `profilo.py` (monitor "0/62s", spia accesa, poi
    verde) e torna; il timbro "PREPARE 10 su 10"; le fasi che avanzano sulla lavagna; alla fine
    "random_forest · roc_auc 0,790", i coriandoli, il pulsante del report;
  - schedario cliccato: 12 file, anteprima di `brief.json`;
  - nessun errore nella console, nemmeno violazioni della CSP.
- **Corretto durante la prova:**
  - il pulsante del report si vedeva anche senza report (`hidden` battuto dallo stile `.btn`);
  - gli omini seduti stavano dietro il monitor: ora il monitor è di lato e la scrivania copre le gambe;
  - il cartello "spento" copriva il monitor.
- **Script brevi:** `profilo.py` dura 1,7 s e l'omino arriva alla sandbox quando ha già finito. Va bene
  così: la spia verde lo dice, e gli script lunghi si vedono interi.
