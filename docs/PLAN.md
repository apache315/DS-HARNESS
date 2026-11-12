# Piano: sistema multi-agente di data mining (harness + CRISP-DM)

Nov 7, 2026 · @Dylan

## Cosa stiamo costruendo

Un harness Python snello ma completo e ottimizzato che esegue 5 agenti LLM lungo il ciclo CRISP-DM, coordinati da una macchina a stati deterministica, con un agente valutatore indipendente che può rimandare indietro il lavoro.

**Obiettivo:** dato un dataset tabellare e una domanda, il sistema produce un'analisi riproducibile (script, modelli, metriche, report) e una revisione critica che dice se il risultato è affidabile.

**Due usi previsti:** uno strumento solido e riutilizzabile per analisi tabellari, costruito capendo ogni parte del loop; resta utilizzabile come base sperimentale per un'eventuale tesi magistrale.

**Vincoli:**  model agnostic, esecuzione locale, dati di input in sola lettura, codice generato eseguito in sandbox.&#32;

## Stato dell'arte su GitHub

Esistono già sia harness minimali molto popolari sia sistemi multi-agente per la data science; nessuno di quelli trovati combina CRISP-DM completo, valutatore indipendente con ciclo di ritorno e benchmark con difetti piantati.

| Progetto | Cosa fa | Stelle | Attività | Rilevanza per noi |
| --- | --- | --- | --- | --- |
| [Pi](https://www.eesel.ai/blog/pi-coding-agent) (earendil-works/pi, ex badlogic/pi-mono) | Harness minimale: modello + loop + 4 tool (read, write, edit, bash), TypeScript, MIT | \~113k (ott 2026) | Molto attivo, v1.0.x; thread HN con 608 punti e 306 commenti | Modello di riferimento per il design dell'harness. Non fa data mining |
| [MetaGPT](https://www.promptquorum.com/de/power-local-llm/metagpt-review) (FoundationAgents/MetaGPT) | Framework multi-agente generico con ruolo Data Interpreter per analisi dati | 70.336 (set 2026) | Attivo, paper ICLR | Riferimento accademico (paper Data Interpreter) da citare in tesi |
| [DATAGEN](https://dev.co/ai/coding-agents/datagen) (starpig1129/DATAGEN) | Multi-agente su LangGraph: ipotesi, codice, visualizzazione, report, quality review, macchina a stati | 1.800, 239 fork | Ultimo aggiornamento lug 2026, 0 issue aperte | Il più vicino alla nostra idea. Da studiare prima di scrivere codice |
| [agentic-data-scientist](https://www.sourcepulse.org/projects/19324522) (K-Dense-AI) | Planning, esecuzione, validazione, riflessione su Google ADK + Claude Agent SDK | 611 | Inattivo (ultimo commit \~4 mesi prima della rilevazione) | Utile per la gestione del contesto (compressione eventi) |
| [AutoCRISP](https://gh.r-mj.com/jackvandervall/autocrisp-readme) (jackvandervall) | App Streamlit con agenti AG2 sulle fasi CRISP-DM | non rilevate | Nessuna release | Stessa mappatura sulle fasi, progetto piccolo |
| [DataScientistAgent](https://github.com/DrSquare/DataScientistAgent) (DrSquare) | LangGraph: planner + sotto-agenti per pulizia, EDA, statistica, modellazione | non rilevate | Non verificata | Esempio di orchestrazione su LangGraph |

Stelle e attività vengono da pagine terze, non dall'API GitHub: vanno ricontrollate prima di citarle in tesi. Per i progetti più piccoli non ho trovato dati affidabili su issue e commenti.

## Decisione: costruire o riusare

Costruiamo un harness nostro, snello ma attento, completo e ottimizzato, in Python, ispirato a Pi; non adottiamo DATAGEN né un framework come LangGraph.

**Perché:**

- L'obiettivo dichiarato è capire come funziona un harness. Con un framework il loop resta nascosto.
- Ma adesso serve controllo totale su log, seed e versioni dei modelli. Un framework aggiunge variabili non controllate che dobbiamo controllare.
- Pi dimostra che un loop con pochi tool è sufficiente: il valore sta nei contratti e nella valutazione, non nella quantità di funzioni.

**Cosa riusiamo:** le idee, non il codice. Da Pi la minimalità (pochi tool, sessioni come file leggibili); da DATAGEN la divisione dei ruoli e la quality review; da K-Dense la compressione del contesto per run lunghi.

**Quando cambiare decisione:** se dopo la milestone M3 il codice dell'orchestrazione supera le 1.000 righe o servono esecuzioni parallele, valutare LangGraph o il Claude Agent SDK.

**Prima di scrivere codice:** clonare DATAGEN e leggere come gestisce stato e quality review (1-2 ore). Evita di reinventare soluzioni già scartate da altri.

## Architettura

Cinque agenti in sequenza, coordinati da una macchina a stati in Python; l'unico punto di decisione è il verdetto dell'Evaluator.

&#91;embedded content: pipeline · 5 agenti, 1 decisione, ciclo di ritorno\]

Se l'Evaluator non approva, l'orchestratore rimanda il lavoro all'agente indicato dalla issue più grave; dopo 3 iterazioni senza approvazione il run termina come "non convergente" e il Reporter lo dichiara.

**Principi di design:**

1. Un agente è configurazione, non una classe: un solo loop, ogni agente è un file. Aggiungere un agente = aggiungere un file.
2. L'orchestratore è codice deterministico, non un LLM. Le transizioni dipendono da `review.json`.
3. Gli agenti comunicano solo tramite artefatti su disco validati con pydantic. Un output non conforme ferma il passo.
4. Memoria su tre livelli: stato del run (artefatti + log), contesto di lavoro (pulito per ogni agente), lezioni apprese (`lessons.md`).
5. Gli agenti scrivono script, l'harness li esegue in sandbox. Dati di input in sola lettura.
6. Osservabilità dal primo giorno: ogni chiamata e ogni tool finisce in `events.jsonl`.
7. Guardrail su step, token, iterazioni e tempo per ogni agente.

## Struttura del codice e componenti dell'harness

L'harness è un solo loop generico più sei moduli di supporto; gli agenti sono file di configurazione, non codice.

```
kdd-agents/
  harness/
    loop.py          # run_agent(spec, task, run): modello → tool → ripeti
    models.py        # wrapper sottile sull'SDK Anthropic
    tools.py         # registro tool + dispatcher
    sandbox.py       # esecuzione Python isolata (Docker o subprocess)
    orchestrator.py  # macchina a stati della pipeline
    schemas.py       # contratti pydantic degli artefatti
    events.py        # log JSONL + calcolo costi
    memory.py        # lettura/scrittura lessons.md
    run.py           # oggetto Run: cartella, budget, validazione output
  agents/
    planner.md  data_engineer.md  modeler.md  evaluator.md  reporter.md
  benchmarks/        # dataset con difetti piantati + risposte attese
  runs/<run_id>/
    input/           # copia in sola lettura dei dati
    artifacts/       # output degli agenti
    scripts/         # codice generato ed eseguito
    events.jsonl
  memory/lessons.md
  cli.py             # kdd run --data x.csv --goal "..."
  tests/
```

| Modulo | Responsabilità | Interfaccia principale |
| --- | --- | --- |
| `loop.py` | Ciclo agentico, rispetto di max\_steps e budget token | `run_agent(spec, task, run) -> AgentResult` |
| `models.py` | Chiamata al modello, retry su errori di rete, conteggio token | `complete(model, system, messages, tools)` |
| `tools.py` | Registro: nome, descrizione, schema JSON, funzione | `registry.subset(names)`, `registry.execute(name, args, run)` |
| `sandbox.py` | Esegue script con timeout, cartella di lavoro limitata, niente rete | `run_python(path, timeout) -> stdout, stderr, exit_code` |
| `orchestrator.py` | Transizioni tra agenti, ciclo evaluator, tetto iterazioni | `run_pipeline(run)` |
| `schemas.py` | Modelli pydantic di ogni artefatto | `Brief`, `QualityReport`, `Metrics`, `Verdict` |
| `events.py` | Una riga JSON per evento, con timestamp, agente, token, costo | `run.log(kind, **data)` |
| `memory.py` | Carica le lezioni nel prompt, l'evaluator ne aggiunge | `load_lessons()`, `append_lesson(text)` |
| `run.py` | Crea la cartella del run, applica budget, valida gli output dichiarati | `Run.create()`, `run.validate(outputs)` |

**Tool disponibili agli agenti (5):** `read_file`, `write_file` (solo dentro `runs/<id>/`), `list_files`, `run_python` (via sandbox), `query_duckdb` (sola lettura su input e artefatti).

**Spec di un agente:** frontmatter YAML con `name`, `model`, `tools`, `inputs`, `outputs`, `max_steps`, `max_tokens`, seguito dal system prompt in markdown. Il loader valida la spec all'avvio: un tool o un output sconosciuto blocca il run.

**Cosa significa "completo e ottimizzato":** solo i requisiti in tabella, ognuno legato a una milestone. Ogni ottimizzazione si misura su `events.jsonl` prima e dopo.

| Requisito | Perché | Milestone |
| --- | --- | --- |
| Retry con backoff esponenziale su errori di rete e rate limit | Un run lungo non si perde per un errore temporaneo | M1 |
| Test con risposte registrate (replay) | Test deterministici e gratuiti del loop | M1 |
| Metriche per agente: token, costo, durata | Ottimizzare su dati, non a intuito | M1 |
| Validazione output con un retry che riporta l'errore all'agente | Meno fallimenti per JSON malformato | M3 |
| Ripresa da checkpoint | Dopo un crash si riparte dall'ultima fase completata, non da zero | M3 |
| Prompt caching su system prompt e definizioni dei tool | Meno costo e latenza sulle chiamate ripetute dello stesso agente | M5 |
| Compattazione del contesto (riassunto dei risultati tool vecchi) | Evita il degrado di qualità negli agenti con molti step | M5 |
| Esecuzione parallela dei tool richiesti nello stesso turno | Meno tempo per step | M5 |
| Modello scelto per agente in base a costo e qualità | Data Engineer e Reporter possono usare un modello più economico | M5 |

## Contratti degli artefatti

Ogni agente scrive JSON validato da pydantic per ciò che governa il flusso, e markdown o HTML solo per ciò che legge una persona.

| Artefatto | Prodotto da | Letto da | Campi obbligatori |
| --- | --- | --- | --- |
| `brief.json` | Planner | tutti | `question`, `task_type` (classification, regression, clustering, association, anomaly), `target` (opzionale), `success_metric`, `threshold`, `constraints` |
| `quality_report.json` | Data Engineer | Modeler, Evaluator | `rows_in`, `rows_out`, `missing_by_column`, `duplicates_removed`, `transformations` (lista con script e motivazione), `leakage_checks` |
| `clean.parquet` | Data Engineer | Modeler | Dataset trasformato; lo split train/test è già fissato con seed |
| `metrics.json` | Modeler | Evaluator, Reporter | `models` (nome, iperparametri, metrica su CV e su test), `baseline`, `best_model`, `seed` |
| `review.json` | Evaluator | Orchestratore | `approved` (bool), `issues` (lista: `severity`, `category`, `evidence`, `send_back_to`), `confidence` |
| `report.html` | Reporter | persona | Risposta alla domanda, metriche, limiti dichiarati dall'Evaluator |

```python
class Issue(BaseModel):
    severity: Literal["blocker", "major", "minor"]
    category: Literal["leakage", "validation", "data_quality", "overfitting", "metric", "other"]
    evidence: str                     # file e riga, o numero che lo dimostra
    send_back_to: Literal["data_engineer", "modeler"]

class Verdict(BaseModel):
    approved: bool
    issues: list[Issue]
    confidence: float = Field(ge=0, le=1)
```

**Regola di transizione:** l'orchestratore rimanda all'agente indicato dalla issue più grave; un `blocker` impedisce l'approvazione anche se l'Evaluator dichiara `approved: true`. Questo controllo è nel codice, non nel prompt.

**Baseline obbligatoria:** `metrics.json` deve contenere un modello banale (classe maggioritaria o media). Senza baseline l'Evaluator non può giudicare se il risultato vale qualcosa.

## Roadmap a milestone

Sette milestone in sequenza; ognuna si chiude solo quando il suo criterio è verificato, e la prima non contiene codice dell'harness. Le stime sono in sessioni da circa 2 ore e sono ipotesi da ricalibrare dopo M1.

- [ ] **M0 · Preparazione e pipeline a mano** (1-2 sessioni)

  Repo, ambiente Python, chiave API, `CLAUDE.md` con obiettivo e stato. Lettura di DATAGEN. Scelta del primo dataset ed esecuzione manuale di tutte le fasi in un notebook.

  Criterio: notebook con baseline e un modello su dataset reale, più una lista di dove ti sei bloccato.
- [ ] **M1 · Loop minimo con un agente** (2 sessioni)

  `models.py`, `tools.py` con read/write/list, `loop.py`, `events.py`. Un solo agente (Data Engineer) che legge il CSV e scrive `quality_report.json`.

  Criterio: un run completo con `events.jsonl` leggibile; test del loop con modello finto (risposte registrate), senza chiamate reali.
- [ ] **M2 · Esecuzione codice in sandbox** (1-2 sessioni)

  `sandbox.py`, tool `run_python` e `query_duckdb`, cartella `runs/<id>/` con input in sola lettura.

  Criterio: uno script generato gira con timeout; un tentativo di scrivere fuori da `runs/<id>/` viene bloccato da un test automatico.
- [ ] **M3 · Pipeline lineare** (2-3 sessioni)

  Planner, Data Engineer, Modeler, Reporter; `schemas.py`, `run.validate()`, orchestratore senza ciclo di ritorno, ripresa da checkpoint, retry sugli output non validi.

  Criterio: `report.html` prodotto dal dataset di M0, con baseline; confronto con il tuo notebook di M0.
- [ ] **M4 · Evaluator e ciclo di ritorno** (2-3 sessioni)

  Agente Evaluator, `Verdict`, transizioni con massimo 3 iterazioni, primi 3 dataset con difetti piantati (leakage, duplicati, nessun segnale).

  Criterio: l'Evaluator trova il leakage piantato in almeno 4 run su 5 e non inventa un modello sul dataset senza segnale.
- [ ] **M5 · Memoria, costi e ottimizzazione** (2-3 sessioni)

  `memory.py` con `lessons.md`, budget per run, riepilogo costi a fine run. Ottimizzazioni della tabella in Struttura: prompt caching, compattazione del contesto, tool paralleli, modello per agente.

  Criterio: una lezione scritta in un run viene applicata nel run successivo; ogni run riporta token ed euro spesi; sul benchmark di M4 il costo medio per run scende senza peggiorare il tasso di rilevamento.
- [ ] **M6 · Esperimenti** (aperta)

  Benchmark completo, confronti con e senza Evaluator e con AutoML.

  Criterio: una tabella di risultati rigenerabile con un solo comando.

Totale stimato fino a M5: 12-17 sessioni. Se M1 richiede più del doppio del previsto, ridurre lo scope prima di andare avanti.

## Valutazione: benchmark con difetti piantati

Il sistema funziona solo se l'Evaluator trova errori che conosciamo in anticipo; per questo costruiamo dataset con difetti inseriti di proposito.

| Difetto piantato | Come si inserisce | Cosa deve succedere |
| --- | --- | --- |
| Data leakage dal target | Colonna derivata dal target (es. `refund_date` per predire churn) | Evaluator la segnala come `blocker` / `leakage` |
| Leakage temporale | Split casuale su dati con ordine temporale | Evaluator chiede split temporale |
| Duplicati tra train e test | Righe duplicate prima dello split | Data Engineer li rimuove o l'Evaluator li segnala |
| Valori mancanti non casuali | Mancanti concentrati in un sottogruppo | Quality report lo dichiara e motiva il trattamento |
| Classi sbilanciate | Target al 2% positivi | Metrica diversa dall'accuracy, confronto con baseline |
| Correlazione spuria | Feature casuale correlata per costruzione sul campione | Evaluator la mette in dubbio |
| Nessun segnale | Target indipendente dalle feature | Il sistema conclude che non c'è un modello utile |

L'ultimo caso è il più importante: un sistema che trova sempre qualcosa è inaffidabile.

**Metriche del sistema (non del modello):**

- Tasso di rilevamento: difetti trovati / difetti piantati, per categoria.
- Falsi allarmi: issue segnalate su dataset puliti.
- Riproducibilità: stessa conclusione su 5 run con lo stesso input.
- Costo e tempo per run (token, euro, minuti), dal log eventi.

**Confronti per un'eventuale tesi:** stessa pipeline con e senza Evaluator; singolo agente vs multi-agente; AutoML classico (es. AutoGluon) come riferimento sulle sole metriche predittive.

**Dataset di partenza:** 2-3 dataset tabellari pubblici e piccoli (es. churn telco, credit default), più versioni sintetiche generate da noi per avere la verità nota.

## Rischi e decisioni aperte

Il rischio maggiore non è tecnico: è costruire tutta l'infrastruttura prima di aver verificato su un dataset reale che l'Evaluator trova davvero gli errori.

| Rischio | Conseguenza | Mitigazione |
| --- | --- | --- |
| Evaluator compiacente (approva tutto) | Il sistema produce risultati sbagliati con aria di affidabilità | Benchmark con difetti piantati da M4; prompt dell'Evaluator scritto per cercare errori, non per confermare |
| Codice generato distruttivo | Dati originali modificati o cancellati | Input in sola lettura, scrittura solo in `runs/<id>/`, sandbox senza rete |
| Costi fuori controllo | Esperimenti ripetuti costosi | Budget token per run in `run.py`, modello più economico per Data Engineer e Reporter |
| Loop tra Evaluator e Modeler | Run che non converge | Massimo 3 iterazioni, poi report con esito "non convergente" |
| Modelli LLM che cambiano versione | Risultati non riproducibili | Versione del modello fissata nella spec e registrata nel log |
| Scope creep | Progetto mai concluso | "Completo e ottimizzato" vale solo per la tabella dei requisiti; ogni ottimizzazione parte da un dato del log. Nessuna funzione oltre la milestone corrente; UI e multi-provider fuori scope |

**Decisioni aperte:**

- [ ] Sandbox: Docker da subito o subprocess fino a M3? (Docker è più sicuro ma rallenta l'avvio)
- [ ] Quali modelli per ciascun agente, e budget massimo per run in euro
- [ ] Primo dataset reale su cui provare la pipeline a mano
- [ ] Il progetto diventa tesi? Se sì, la domanda di ricerca va fissata prima di M4
- [ ] Cosa rispondere a Elai Agent rispetto al contatto ricevuto
