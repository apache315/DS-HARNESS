# Registro delle decisioni

Una voce per decisione: data, cosa, perché, alternative scartate. Le voci non si riscrivono: se una decisione
cambia, se ne aggiunge una nuova che la sostituisce.

| Data | Decisione | Perché | Scartato |
| --- | --- | --- | --- |
| 2026-11-07 | Interfaccia neutra `ModelClient.complete()` con tipi propri per messaggi, tool call e usage | Il vincolo "model agnostic" contraddiceva un wrapper solo sull'SDK Anthropic | Wrapper diretto sull'SDK |
| 2026-11-12 | Un solo client, compatibile OpenAI (`/v1/chat/completions`); client Anthropic rimosso | L'utente lavora con modelli locali (Gemma via Unsloth Studio); il client Anthropic non era mai stato verificato | Tenere due client |
| 2026-11-12 | Sandbox: subprocess con `sandbox-exec`, non Docker | 24 GB di RAM con un modello da 13 GB: la macchina virtuale di Docker toglierebbe memoria al modello | Docker (da rivalutare se un controllo non fosse realizzabile) |
| 2026-11-12 | `max_tokens` della spec = budget cumulativo input+output per `run_agent` | Il piano non precisava se fosse per chiamata o totale | Limite per chiamata |
| 2026-11-12 | `Transformation.script` obbligatorio | Ogni trasformazione deve poter essere ricondotta a uno script eseguito | Campo opzionale |
| 2026-11-12 | `run_python` rifiuta script con `except` che nascondono l'errore | Gemma ha ignorato due volte il divieto scritto nel prompt | Solo regola nel prompt |
| 2026-11-12 | Repository git inizializzato dopo M2 | Cancellazioni irreversibili già avvenute senza storia | - |
| 2026-11-12 | Piano rivisto approvato come fonte di verità; originale conservato in `docs/PLAN_v1.md` | Il piano rivisto nasce dai dati di M0-M2 | - |
| 2026-11-12 | Approvate come proposte le decisioni 1-4 della sezione 10 del piano (all'epoca numerata 11) (artefatti numerici scritti da script, secondo modello locale, `send_back_to` con `planner`, budget in token e secondi) | L'utente ha approvato il piano nel suo insieme | - |
| 2026-11-12 | Ancora aperte: DATAGEN (leggerlo o toglierlo dal piano) e domanda di ricerca della tesi | Non ancora decise | - |
| 2026-11-12 | Sandbox: letture in lista bianca (run e installazione di Python), `fork` ed `exec` di altri programmi vietati, `(deny signal)` con eccezione per sé | Il prototipo ha mostrato che `(deny signal (target others))` non basta: l'eccezione `(target self)` sì. Vietando il fork non esistono discendenti da tracciare | Tracciare e uccidere l'albero dei processi; lista nera di cartelle |
| 2026-11-12 | Il tetto di spazio per run (1 GiB) si controlla prima e dopo ogni script, non durante | Un controllo continuo richiederebbe un processo di sorveglianza; il limite per file (200 MB) e il timeout contengono il danno | Quota a livello di filesystem |
| 2026-11-12 | M2.1 chiusa: 176 test, 15 test di sicurezza falliscono sul codice precedente | Dimostra che i test rilevano le falle e non sono tautologici | - |
| 2026-11-12 | M2.2 chiusa con una riserva: il benchmark è stato eseguito solo con Gemma | Il criterio del piano chiede due modelli; il secondo va caricato in Studio dall'utente e non entra in memoria insieme al primo | Non chiudere M2.2 |
| 2026-11-12 | Le 5 ripetizioni del benchmark sono dichiarate non indipendenti | Con temperatura 0 e seed fisso le traiettorie coincidono in gran parte (stessi step e token di input): `clean` ha 2 esecuzioni distinte su 5 | Presentare 5/5 come prova statistica |
| 2026-11-12 | Il retry sull'output non valido (un solo ritorno con l'errore di schema) passa da M3 a M2.2 | Influisce direttamente sul tasso di rilevamento del benchmark: un JSON malformato contava come difetto non trovato | Aspettare M3 |
| 2026-11-12 | `state.json` sta nella radice del run e `artifacts/checks.json` ne è solo una copia derivata, riscritta per intero | Gli script possono scrivere in `artifacts/`: se `checks.json` fosse l'originale, uno script potrebbe cancellare una verifica non superata | `checks.json` come unica fonte |
| 2026-11-12 | Ripresa: si rifà tutto dalla prima fase non valida in poi | Le uscite a valle dipendono da quelle a monte; saltarle darebbe artefatti incoerenti | Rifare solo la fase mancante |
| 2026-11-12 | `metrics.json` e `clean.parquet` si scrivono solo da script (`write_file` li rifiuta); `quality_report.json` per ora no | Principio 9 del piano. Per `quality_report.json` serve prima rimisurare il benchmark: l'agente oggi compone il JSON dall'output dello script | Applicarlo a tutti subito |
| 2026-11-12 | Budget di contesto: oltre il 60% della finestra i risultati dei tool vecchi (e gli argomenti lunghi dei vecchi `write_file`) si abbreviano; lo spazio per l'output è ciò che resta | Con 8192 token il contesto si satura in pochi step; l'abbreviazione è deterministica e l'agente può rileggere i file | Riassunto fatto da un modello (costoso, non verificabile) |
| 2026-11-12 | Ogni agente nuovo riceve uno script di riferimento nel prompt, e un test li esegue a catena nella sandbox | Un modello piccolo li copia quasi alla lettera: uno snippet sbagliato farebbe fallire l'agente senza colpa sua | Solo istruzioni in prosa |
| 2026-11-12 | In M3 tutti gli agenti usano lo stesso modello locale | La scelta del modello per agente è un'ottimizzazione di M5 e va misurata | Modelli diversi per agente subito |
| 2026-11-12 | M3 chiusa: AUC test 0.790 dentro l'intervallo di M0 e ripresa dopo `kill -9` verificata con il modello vero | Sono i due criteri del piano | - |
| 2026-11-12 | Il benchmark di M2.2 va rieseguito con il Data Engineer esteso di M3 | Il prompt è cambiato dopo la misura: serve escludere una regressione | Assumere che non cambi nulla |
| 2026-11-12 | Lo screening di leakage (AUC a feature singola ≥ 0.9, Cramér's V ≥ 0.6, sul solo train) gira nel codice (`checks.py`), non nell'Evaluator | Il rilevamento non deve dipendere da un modello piccolo che potrebbe non guardare, né da ciò che il Data Engineer dichiara; l'Evaluator LLM resta un controllo complementare | Affidarlo all'Evaluator |
| 2026-11-12 | Ciclo di ritorno: un blocker correggibile o un verdetto non approvato rimandano all'agente dell'issue più grave, con le segnalazioni nel task; max 3 rimandi, poi `not_converged` e il Reporter lo dichiara | Come da piano; il rimedio del leakage è togliere la colonna, e il prompt del Data Engineer lo prevede | Fermare subito la pipeline al primo blocker |
| 2026-11-12 | Un modello il cui IC al 95% non supera la baseline di almeno 0.02 è un blocker (`check_usefulness`) | È il modo con cui un dataset senza segnale non produce un "modello utile"; assume una metrica più alta = meglio (solo classificazione, per ora) | Lasciarlo giudicare all'Evaluator |
| 2026-11-12 | Gli esiti della pipeline passano da `completed` a `approved`, `not_converged`, `failed`; un run concluso non si rilancia | `completed` non distingue un risultato approvato da uno bocciato | Mantenere `completed` |
| 2026-11-12 | Gli `inputs` del Reporter si riducono a `brief.json` | Deve poter girare anche in un run non convergente, dove `metrics.json` può mancare | Uno script diverso per il caso non convergente |
| 2026-11-12 | L'Evaluator rifà un modello di riferimento (regressione logistica) sul solo train e confronta il test dichiarato | È un controllo di plausibilità indipendente dal Modeler, economico e generico | Rieseguire lo script del Modeler (non indipendente) |

