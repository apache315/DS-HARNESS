# kdd-agents: report di avanzamento e direzione

Aggiornato il 2026-11-12. Fonte di verità del progetto: [PLAN.md](PLAN.md) (unico piano; l'originale è nella storia git: `git show m8:docs/PLAN_v1.md`). Dettagli operativi: [CLAUDE.md](../CLAUDE.md).

## In una riga

Un harness Python che fa eseguire a 5 agenti LLM il ciclo CRISP-DM con un orchestratore deterministico e un
Evaluator indipendente. Oggi funziona il loop con **un** agente (Data Engineer) che scrive ed esegue codice in
sandbox, con un modello locale. Mancano pipeline completa, Evaluator e benchmark.

## Cosa è cambiato rispetto al piano originale

Il piano attuale è [PLAN.md](PLAN.md); l'originale è nella storia git (`git show m8:docs/PLAN_v1.md`).

| Tema | Piano originale | Piano attuale | Evidenza che lo motiva |
| --- | --- | --- | --- |
| Ordine del lavoro | Evaluator e benchmark in M4 | Valutazione prima della pipeline: benchmark affidabile subito | È il rischio principale dichiarato dal piano originale stesso |
| Controlli | Regole nei prompt, un controllo nel codice (`blocker`) | Verifiche deterministiche nel codice prima del giudizio LLM | Gemma ha ignorato due volte un divieto esplicito (`except: pass`) |
| Sicurezza | "Sandbox senza rete", un test sulla scrittura | Modello di minaccia, 8 controlli, suite di attacchi come test di regressione | 10 prove di attacco riuscite su 17, riconducibili a 8 problemi distinti |
| Modello | SDK Anthropic, prompt caching, costi in euro | Server locale compatibile OpenAI, contesto 8192, budget in token e tempo | Vincolo dell'utente; 32k di contesto non entrano in 24 GB di RAM |
| Contesto | Compattazione in M5 come ottimizzazione | Budget di contesto per agente da M3, come requisito | Un run è fallito per 5021 token di ragionamento in 8192 di contesto |
| Contratti | Campi di testo libero | Campi strutturati, `schema_version`, provenienza dei numeri | Il punteggio del benchmark oggi è per corrispondenza di stringhe |
| Affidabilità | Non trattata | Errori di infrastruttura distinti da errori dell'agente, controlli preliminari | 22 run su 25 del benchmark falliti perché il server ha scaricato il modello |
| Lezioni apprese (M5) | Le scrive l'Evaluator in `lessons.md` | Le scrive il codice, solo da problemi trovati dai controlli e risolti in un run approvato, con testo fisso per categoria | Gemma come Evaluator non ha sollevato issue proprie nel benchmark di M4; un file che entra nei prompt successivi non deve portare testo libero di un modello |
| Processo | Milestone con un criterio | Definition of Done, branch per milestone, registro delle decisioni, manifest del run | Decisioni oggi sparse tra CLAUDE.md e chat; git introdotto solo dopo M2 |

Restano invariati: i cinque agenti, l'orchestratore deterministico, la comunicazione tramite artefatti su
disco, il loop unico con agenti come file, i cinque tool, il tetto di 3 iterazioni, la baseline obbligatoria.

### Rimosso rispetto al piano originale

- La tabella "Stato dell'arte" con stelle e attività non verificate: resta in `PLAN.md` come storia.
- Il client Anthropic, il prompt caching e i costi in euro.
- La decisione aperta "sandbox: Docker o subprocess", sostituita dalla sezione 5 del piano.
- La decisione aperta sul contatto con Elai Agent, che non riguarda il progetto.

## Stato per milestone

| Milestone | Stato | Evidenza |
| --- | --- | --- |
| M0 · pipeline manuale | Fatta | Notebook su `credit-g` che gira da zero; baseline AUC 0.50, logistica 0.81 su test (IC95% 0.75-0.86) |
| M1 · loop con un agente | Fatta | `models`, `schemas`, `events`, `run`, `tools`, `loop`; run reale con Gemma locale su 30 righe: completato, 4 step, 42 s |
| M2 · sandbox | Fatta (rinforzata in M2.1, 2026-11-12: attacchi trovati dalla revisione corretti e coperti da test) | `sandbox.py`, `run_python`, `query_duckdb`; 176 test; run reale con Gemma su 1000 righe: completato, 10 step, 46 s, report corretto |
| M2.2 · benchmark affidabile | Fatta, con una riserva | Benchmark Gemma, 25 run in 30 min: `leak_numeric` 5/5, `duplicates` 5/5, `leak_categorical` 5/5, falsi allarmi su `clean` 0/5, 0 errori di infrastruttura. Riserva: manca il secondo modello; le ripetizioni non sono indipendenti |
| M3 · pipeline lineare | Fatta | Run reale con Gemma su credit-g: 4 fasi in ~2,5 min, AUC test 0.790 (M0: 0.809, intervallo 0.753-0.862), 18 verifiche superate; ripresa verificata con `kill -9` |
| M4 · verifica ed Evaluator | Fatta, con riserve | Benchmark della pipeline con Gemma, 20 run in 64 min: leakage trovato `leak_numeric` 4/5 e `leak_categorical` 5/5, `no_signal` mai approvato (5/5 `not_converged`), falsi allarmi su `clean` 0/5, 0 errori di infrastruttura. Riserve: tutti i blocker vengono dai controlli deterministici, nessuno dall'Evaluator; 1 run su 5 su `clean` fallito per `max_steps` dell'Evaluator |
| M5 · memoria ed efficienza | Fatta, con una riserva | Lezioni apprese: token per run -11% (152,7k -> 135,8k), iterazioni 0,7 -> 0,2, leakage sempre tolto, nessuna colonna tolta a torto; +6% di token su `clean`. Riserva: un fallimento dell'Evaluator su `clean` (`max_steps`, già visto in M4). Cache dei prefissi già attiva sul server |
| M6 · affidabilità | Fatta | Rapporto di qualità da script, verifiche su colonne, soglie e scelta del modello nel codice, arresto anticipato, limite di tempo per agente. Pipeline 20/20 validi, ~110 s per run. Esperimento: l'Evaluator coglie 1 difetto su 2 in modo affidabile, le verifiche nel codice coprono gli stessi casi: Evaluator spento di default, attivabile |
| M7 · generalità | Fatta | Regressione e classificazione a più classi; leakage con regola relativa; script del Modeler per tipo. diabetes (R² 0.478) e wine (F1 1.000) approvati e dentro l'intervallo dei riferimenti a mano; credit-g senza regressioni |
| M8 · usabilità | Fatta, con una riserva | README da utente, riassunto finale leggibile, controllo del CSV prima di partire, suggerimenti "come risolvere" nei controlli preliminari, `.env` letto davvero. Prova da utente nuovo da un clone pulito su un CSV mai visto (tumori al seno): approvato, AUC 0.999, ~2 min, dopo aver corretto la regola del leakage (al massimo due colonne). Regressioni con Gemma: Data Engineer 25/25, pipeline 20/20 (leakage tolto 10/10, `no_signal` mai approvato), diabetes e wine 4/4. Riserve: la prova da utente nuovo l'ho fatta io, non una persona esterna; il secondo modello è rinviato |

## Cosa è stato costruito

- **Loop generico** (`loop.py`): modello, tool, ripeti, con limiti su step e token. Ogni chiamata e ogni tool
  finiscono in `events.jsonl` (token, costo, durata). Output validati con pydantic.
- **Interfaccia neutra al modello** (`models.py`): un client per server locali compatibili OpenAI (Unsloth Studio con
  Gemma 4 26B-A4B; vale anche per llama.cpp, Ollama, LM Studio, vLLM). Il loop non conosce il provider.
- **Sandbox** (`sandbox.py`): subprocess sotto `sandbox-exec`. Scrittura solo in `artifacts/`, `scripts/` e `tmp/` del run,
  rete bloccata anche su loopback, letture nella home vietate salvo run e installazione di Python, segnali verso altri
  processi vietati, niente `fork` né programmi diversi dall'interprete, niente symlink né FIFO, ambiente ripulito, timeout,
  output con testa e coda reali. `input/` è in sola lettura. Ogni punto ha un test automatico.
- **Cinque tool**: `read_file`, `write_file`, `list_files`, `run_python`, `query_duckdb` (una sola SELECT, accesso
  ai file limitato a `input/` e `artifacts/`).
- **Data Engineer** (`agents/data_engineer.md`): calcola i numeri con script e li riporta in `quality_report.json`;
  ogni trasformazione indica lo script che la giustifica.
- **Benchmark con difetti piantati** (`benchmarks/`): 5 dataset da credit-g (controllo pulito, leakage numerico e
  categorico, duplicati, nessun segnale) con verità attesa e punteggio automatico di rilevamenti e falsi allarmi.
- **Pipeline completa** (`orchestrator.py`, `checks.py`, `report.py`): PLAN, PREPARE, MODEL, EVALUATE, REPORT con cinque
  agenti (Planner, Data Engineer, Modeler, Evaluator, Reporter). `state.json` dopo ogni fase, verifiche deterministiche
  dopo ognuna, ripresa dall'ultima fase valida, budget di contesto. I numeri di `metrics.json` e il dataset pulito si
  scrivono solo da script; il report HTML lo rende il codice e il Reporter scrive solo la narrativa.
- **Valutazione e ciclo di ritorno** (M4): lo screening di leakage gira nel codice (AUC a feature singola, Cramér's V,
  solo sul train); un blocker o un verdetto non approvato rimandano il lavoro all'agente indicato dall'issue più grave;
  dopo 3 rimandi l'esito è `not_converged` e il Reporter lo dichiara. Un modello il cui intervallo non supera la
  baseline è un blocker. Il Reporter può essere rimandato 2 volte se scrive numeri che non vengono dai risultati.
- **Qualità**: 238 test senza rete, di cui 21 di sicurezza (modello finto con risposte registrate), ruff pulito.

## Decisioni prese e perché

- **Interfaccia neutra al modello**: il vincolo "model agnostic" del piano contraddiceva un wrapper solo Anthropic.
  Il client Anthropic previsto dal piano è stato rimosso (non usato, mai verificato).
- **Gemma locale**: richiesta dell'utente; costo zero, nessun dato fuori dal Mac.
- **Subprocess invece di Docker**: con 24 GB e un modello da 13 GB, Docker Desktop toglierebbe memoria al modello.
- **Budget `max_tokens` cumulativo** per agente, controllato prima di ogni chiamata.
- **Nessun prezzo inventato**: `prices.toml` va compilato dall'utente, senza prezzo il costo è `n/d`.
- **"searchweb" non aggiunto**: contraddice esecuzione locale e riproducibilità.

## Limiti noti e rischi

- **La sandbox non è un container.** Le letture fuori dal run sono permesse salvo una lista nera, la memoria e i
  processi figli non hanno limiti, `sandbox-exec` è deprecato e solo macOS. Da rivalutare in M3.
- **Contesto locale di 8192 token** (non si riesce ad alzarlo: 32k non entra nella RAM). Con il ragionamento di
  Gemma attivo un run è fallito per saturazione del contesto; con ragionamento spento funziona. M5 (compattazione
  del contesto) diventa necessaria per i modelli locali, non solo ottimizzante.
- **Le regole nel prompt non bastano con un modello piccolo.** Gemma ha scritto un controllo di leakage che segnalava solo
  AUC > 0.9 e inghiottiva errori con `except: pass`, che il prompt vietava. Il prompt più preciso ha corretto l'AUC ma non
  il `pass`. Risolto nel codice: `run_python` rifiuta gli script con `except` che nascondono l'errore; Gemma li ha riscritti
  e il run è completato. Altri controlli simili (es. leakage dichiarato senza numeri) restano da fare nell'Evaluator.
- **Le 5 ripetizioni del benchmark non sono indipendenti.** Con temperatura 0 e seed fisso Gemma segue quasi sempre
  la stessa traiettoria (stessi step e token di input; su `clean` 2 varianti distinte su 5). "5/5" è quindi una prova più
  debole di quanto sembri e gli intervalli di Wilson sovrastimano l'informazione. Servono varianti dei dataset con seed
  diversi o temperatura > 0, e almeno 20 ripetizioni per affermazioni da tesi.
- **`no_signal` fallisce nel 40% dei run** (2 su 5): dopo tre script falliti il contesto da 8192 token si satura e il
  modello si ferma per `max_tokens`. È il caso per cui è stato scritto il budget di contesto di M3.
- **Non verificato**: qualità di Gemma come Evaluator.
- **Non fatto dal piano**: lettura di DATAGEN; il progetto non è un repository git.
- **Rischio principale del piano**: costruire tutta l'infrastruttura prima di sapere se l'Evaluator trova davvero gli errori.

## Direzione

Il progetto è uno strumento, non una tesi (2026-11-13). Roadmap rivista e approvata lo stesso giorno (sezione 8 del
piano):

1. **M5 · Memoria ed efficienza**: fatta il 2026-11-13, con una riserva sull'Evaluator.
2. **M6 · Affidabilità**: fatta il 2026-11-15; Evaluator spento di default, attivabile con `--with-evaluator`.
3. **M7 · Generalità**: fatta il 2026-11-15 (diabetes e wine, regressione e tre classi).
4. **M8 · Usabilità**: fatta il 2026-11-16 (README, output leggibile, controllo del CSV); secondo modello rinviato.

Roadmap completa. Prossimi passi proposti: revisione del codice su sicurezza, ottimizzazioni e semplicità con un
modello più forte; benchmark di regressione dopo le correzioni; secondo modello ed Evaluator con un modello NVIDIA
(solo dati pubblici); mascheramento dei dati personali prima di usare dati reali.

## Idee per dopo (non ancora approvate)

- **Giro di riferimento con un modello cloud (annotato il 2026-11-13).** Finita la costruzione con Gemma, che resta il
  modello di lavoro (gratis, locale), si rifanno i benchmark dove serve con un modello via API compatibile OpenAI, ad
  esempio Gemini, con la chiave messa dall'utente in `.env`. Serve a verificare davvero che l'harness sia model
  agnostic e a capire se un difetto dipende dal ruolo o dal modello (in particolare per l'Evaluator).
  - Consumo misurato: un run della pipeline ~132k token in ingresso e ~5k in uscita; un run del solo Data Engineer
    ~22k e ~1k. Benchmark della pipeline (20 run) + esperimento sull'Evaluator (25) + benchmark del Data Engineer (25)
    = ~6,5M token in ingresso e ~0,26M in uscita.
  - Costo stimato con i listini di novembre 2026 (da riverificare: cambiano spesso): Gemini 3.8 Flash ~6 $ (~12 $ dal
    2027), Gemini 3.1 Pro ~16 $, Gemini 4 Argon ~15-30 $; con un margine ×2-3 per ripetizioni, sotto 50-60 $.
  - Tempo stimato: mezza giornata di adattamento (controlli di `make doctor` specifici di Unsloth Studio, parametri
    extra della richiesta) e ~2 ore di esecuzione (1-2 min a run contro 3-4 con Gemma: stima, non misurata).
  - Condizione di sicurezza: con un'API i dati escono dal Mac. Solo dataset pubblici (credit-g e benchmark), mai CSV
    privati senza una decisione esplicita.
- **Mascheramento dei dati sensibili (annotato il 2026-11-13).** Prima di analizzare dati reali, e soprattutto prima di
  mandarli a un modello cloud, mascherare le informazioni personali con uno strumento dedicato: l'utente ha indicato
  Rizzo PII o strumenti simili (da valutare quando servirà: non ancora provato). Il punto naturale è un passo prima
  della copia in `input/`, così nessun agente vede i dati in chiaro.

## Decisioni ancora aperte

- Modelli per agente e budget massimo per run in euro.
- ~~Se il progetto diventa tesi~~: deciso il 2026-11-13, resta uno strumento. La roadmap dopo M5 va rivista di conseguenza.
- Se l'Evaluator può essere un modello locale piccolo o richiede un modello più forte: in M4 non si è potuto dire, perché
  nel benchmark i difetti li hanno trovati i controlli nel codice e l'Evaluator non ha sollevato issue proprie; lo
  stabilisce l'esperimento con e senza Evaluator di M6.

## Appendice: storia per milestone

Testo che stava nella sezione Stato di CLAUDE.md fino a M8, spostato qui il 2026-11-16.

Fatto prima di M2.1 (155 test, nessuna chiamata di rete, ruff pulito): M0 (notebook su `credit-g`; riferimento per M3,
SEED=42: baseline ROC-AUC 0.50, logistica test 0.809, IC95% 0.753-0.862), M1 (loop, tool, client locale), M2 (sandbox,
`run_python`, `query_duckdb`, Data Engineer che calcola i numeri con script), benchmark con difetti piantati in
`benchmarks/`. Run reali con Gemma locale (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, contesto 8192, ragionamento spento):
su `credit_g.csv` 8-12 step, 66-84 s, report corretto.

M2.1 (176 test, ruff pulito): i problemi trovati dalla revisione con attacchi eseguiti sono corretti e ognuno ha un test
in `tests/test_security.py`, che contro il codice di prima falliva in 15 casi su 21. Sandbox: segnali verso altri
processi vietati, letture nella home vietate salvo run e installazione di Python (lista bianca), `fork` ed `exec` di
altri programmi vietati (niente figli, quindi niente discendenti che sopravvivano al timeout), symlink e FIFO non
creabili, output con testa e coda reali. Tool: solo file regolari (FIFO e device rifiutati), `read_file` rifiuta file
sopra 50 MB, `write_file` sopra 1 M caratteri, `query_duckdb` interrotta dopo 20 s, tetto di 1 GiB per run controllato
prima e dopo ogni script. Run reale con Gemma completato con la sandbox nuova (10 step, 46 s, report corretto).

M2.2 (196 test): contratto strutturato (`leakage_checks` tipizzati con AUC e Cramér's V, `duplicates_found`), controlli
preliminari (`make doctor`), esiti `valid`/`agent_failure`/`infra_error` con arresto su errore di infrastruttura, intervalli
di Wilson, verifica automatica del criterio, `run.json` (codice, input, spec, server, seed), un retry sull'output non
valido, `make check` e `make bench`. Benchmark con Gemma, 25 run, 30 minuti: `leak_numeric` 5/5, `duplicates` 5/5,
`leak_categorical` 5/5, falsi allarmi su `clean` 0/5, nessun errore di infrastruttura; `no_signal` 3 validi e 2 fallimenti
dell'agente (satura il contesto dopo tre script falliti: motivo del budget di contesto di M3). Criterio soddisfatto
sulle soglie. Limite del metodo: con temperatura 0 e seed fisso le 5 ripetizioni NON sono indipendenti (stessa
traiettoria in 1-4 varianti su 5), quindi gli intervalli sovrastimano l'informazione. Residuo: secondo modello.

M3 (238 test): orchestratore con `state.json` (nella radice del run, non scrivibile dagli agenti) e ripresa; Planner,
Data Engineer (anche `clean.parquet` e split), Modeler, Reporter, ciascuno con uno script di riferimento nel prompt che un
test esegue a catena nella sandbox; verifiche deterministiche in `checks.py` (schema, split, righe in comune tra train e
test, baseline, seed, test usato una volta, script citati davvero eseguiti, numeri del report coerenti con `metrics.json`);
`metrics.json` e `clean.parquet` scrivibili solo da script; budget di contesto (oltre il 60% della finestra i risultati
vecchi si abbreviano). Run reale con Gemma su `credit-g`: 4 fasi in ~2,5 min, AUC test 0.790 dentro l'intervallo di M0
[0.753, 0.862], CV 0.782 ± 0.032 (M0: 0.773 ± 0.029), baseline 0.50, 18 verifiche superate, report onesto sull'incertezza.
Ripresa verificata con `kill -9` a metà della fase MODEL: `resume` ha saltato PLAN e PREPARE e ha completato.
Limiti: un solo run riuscito (Gemma è quasi deterministico a temperatura 0, quindi ripeterlo dice poco: servono dataset
diversi); `quality_report.json` è ancora scritto dal modello con `write_file` (da portare a script dopo aver rimisurato il
benchmark); il benchmark di M2.2 non è stato rieseguito con il nuovo prompt del Data Engineer.

Limiti permanenti: contesto massimo 8192 token (con 32768 il modello non entra in RAM). Sandbox: non è un container,
memoria non limitata, `sandbox-exec` deprecato e solo macOS, letture fuori dalla home permesse, metadati dei file
visibili ovunque, niente multiprocessing (`n_jobs > 1` con processi fallisce; i thread funzionano), il tetto di spazio
è verificato dopo lo script e non durante.

M4 (286 test): Evaluator con contesto pulito (rifà un modello di riferimento e confronta il test dichiarato), `Verdict`,
ciclo di ritorno (max 3 iterazioni, esiti `approved`/`not_converged`/`failed`), screening di leakage e controllo di utilità nel
codice, report HTML reso dal codice con il Reporter che scrive solo la narrativa. Benchmark della pipeline con Gemma (20 run,
64 min): leakage trovato 4/5 (`leak_numeric`) e 5/5 (`leak_categorical`), `no_signal` mai approvato (5/5 `not_converged`),
falsi allarmi su `clean` 0/5, 0 errori di infrastruttura: criterio soddisfatto. Riserve: (1) ogni blocker del benchmark viene dai
controlli deterministici, nessuno dall'Evaluator, quindi il suo contributo non è misurato (lo misura M6 con e senza Evaluator);
(2) `clean` 1 run su 5 fallito perché l'Evaluator ha esaurito `max_steps`; (3) su `no_signal` il ciclo ripete 3 volte lo stesso
blocker, che il Modeler non può correggere: iterazioni sprecate, non errore; (4) temperatura 0 e seed fisso, ripetizioni non
indipendenti; un solo modello.

M5 (330 test): lezioni apprese (`harness/memory.py`, scritte dal codice solo da run approvati dopo un rimando, mai
all'Evaluator), `--no-lessons` e `--lessons`, `benchmarks/compare_batches.py`; durata, step e token di una fase sono ora totali
su tutti i tentativi (prima i rimandi non venivano contati); il benchmark conta le colonne tolte a torto. Misure con Gemma
(6 run per batch, `leak_categorical`, `leak_numeric`, `clean`): token medi per run 152,7k -> 135,8k (-11%), iterazioni
0,7 -> 0,2, tempo 243 -> 203 s (indicativo); leakage tolto 2/2 ovunque, nessuna colonna tolta a torto; su `clean` la lezione
costa +6% di token. Riserva: su `clean` un run su 2 fallito per `max_steps` dell'Evaluator (lo stesso difetto di M4, che
non riceve lezioni). Cache dei prefissi già usata dal server; tool in parallelo e modello per agente senza guadagno oggi.
Errore trovato dal benchmark: un paragrafo aggiunto al prompt del Data Engineer faceva fallire `leak_numeric` 2 su 2;
ritirato. Ogni modifica a un prompt va seguita da un benchmark.

M6 (369 test): `quality_report.json` scritto solo da script (`profilo.py` lo crea, `prepara.py` lo completa, colonne da
togliere nella lista `drop`); `check_report_columns` (colonne citate esistenti, colonne tolte dichiarate); soglie del
leakage nel contratto (`SUSPECT_AT`); arresto anticipato quando la stessa verifica fallisce di nuovo dopo un rimando
(`stop_reason`); `max_seconds` per agente; `write_file` segnala un contenuto identico (freno ai cicli); due verifiche in
`check_metrics` (modello scelto in CV, test coerente con la CV). Benchmark con Gemma: pipeline 20/20 validi, leakage tolto
10/10, ~110 s per run (M5: 165-245), `no_signal` 2 iterazioni; Data Engineer 25/25, 0 falsi allarmi. Esperimento
sull'Evaluator (25 run, Modeler a script fisso con difetti): coglie `train_on_test` 4/5 e `select_on_test` 1/5, 0 falsi
allarmi; le due verifiche nel codice coprono gli stessi casi. Decisione (utente, 2026-11-15): **Evaluator spento di
default**, attivabile con `--with-evaluator`; la ripresa usa le fasi scelte alla partenza (`stage_names` in `state.json`).
Limite: un addestramento sul test che gonfia poco (+0.04) non lo vede né il codice né l'Evaluator. Errori trovati e
corretti strada facendo: soglia 0.6 usata da Gemma anche per l'AUC; `bool()` tolto dallo script di profilo; link
simbolico `data` rotto in git (dati ripristinati).

M7 (391 test): tre tipi di problema dal brief (`problem_kind`): binario (`roc_auc`), più classi (`f1_macro`), regressione
(`r2`), metrica sempre "più alto è meglio" (`METRIC_FOR`) e verificata in `check_brief`. Leakage per tipo (AUC uno contro
gli altri, Cramér's V, |Spearman|, rapporto di correlazione) con una regola relativa nel contratto (`expected_suspects`):
oltre la soglia del metodo e fuori scala sulle altre colonne (+0.25 sulla mediana della forza), o quasi deterministica;
motivo: su wine 6 colonne legittime superavano 0.9. Split stratificato solo per la classificazione. Script del Modeler in
`agents/reference/modello_{binary,multiclass,regression}.py`, messo nel task dall'orchestratore; Evaluator saltato fuori
dal binario. Dataset reali `diabetes` e `wine` (inclusi in scikit-learn) con riferimenti a mano in
`benchmarks/expected_general/`. Misure con Gemma: diabetes R² 0.478 e wine F1 1.000, 4/4 approvati e dentro l'intervallo
del riferimento; credit-g senza regressioni (pulito 5/5, leakage 10/10, `no_signal` 5/5 non convergente dopo la correzione
della regola del Modeler, 66-93 s per run). Limiti: un leakage debole su un problema facile non si distingue dalle colonne
vere; una colonna legittima che da sola spiega quasi tutto il target viene segnalata; su wine l'IC bootstrap di un test
perfetto si riduce a [1, 1]. Incidente: `data/credit_g.csv` di nuovo perso (il vecchio link `data` ricreato da un checkout
di `main`), ripristinato: non può ripetersi.

M8 (400 test): README da utente, riassunto finale della CLI (esito, metrica con IC, baseline, soglia, modello, percorsi),
controllo del CSV prima di partire (`check_csv`: estensione, separatore, almeno 2 colonne e 30 righe), suggerimenti "come
risolvere" in `make doctor`, `.env` letto da `cli.py` senza sovrascrivere l'ambiente. Prova da utente nuovo da un clone pulito
su un CSV mai visto (tumori al seno): la regola relativa segnalava 5 misure legittime a cascata; ora il leakage segnalato è al
massimo di due colonne (`MAX_LEAKED_COLUMNS`), le quasi deterministiche restano sempre sospette; poi approvato, AUC 0.999.
Regressioni con Gemma: Data Engineer 25/25 (0 falsi allarmi), pipeline 20/20 (leakage tolto 10/10, `no_signal` mai approvato,
70-105 s per run), diabetes e wine 4/4. Riserve: prova da utente nuovo simulata; secondo modello rinviato.

Prossimi passi (proposti, da approvare): revisione su sicurezza, ottimizzazioni e semplicità con un modello più forte, poi
benchmark di regressione; secondo modello ed Evaluator con un modello NVIDIA (chiave in `.env` come `NVIDIA_API_KEY`, solo dati
pubblici); mascheramento dei dati personali (es. Rizzo PII) prima di dati reali. Il progetto è uno strumento, non una tesi.
