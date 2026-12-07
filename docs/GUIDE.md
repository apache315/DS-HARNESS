# Guide

The [README](../README.en.md) is enough for a first analysis. This guide covers the rest: what happens to your
file, how to declare what the program cannot guess, several tables, personal data, other models, security
and limits. The interface and the reports are in Italian; menu items are quoted as they appear.

- [The terminal app](#the-terminal-app)
- [From the command line](#from-the-command-line)
- [The web page](#the-web-page)
- [What happens to your file](#what-happens-to-your-file)
- [Declarations (`--spec`)](#declarations---spec)
- [Several tables](#several-tables)
- [Reading the result](#reading-the-result)
- [Personal data](#personal-data)
- [Using another server or model](#using-another-server-or-model)
- [Security and privacy](#security-and-privacy)
- [Limits](#limits)

## The terminal app

`uv run python cli.py` opens a full-screen app. Use the arrows and Enter, or type commands (`/` moves to
the input box, Tab completes, `/aiuto` lists them).

**Nuova analisi** (new analysis) asks one question at a time; Esc goes back and keeps your answers.

1. **The file**: CSVs from known folders, or a path.
2. **The column to predict**, with a summary of each column's values. For columns with personal data or
   many distinct values the app shows only how many values there are, never which.
3. **The case to find** (two classes only), for example `bad` in a `good`/`bad` column.
4. **Columns known only after the outcome.** The app shows the eight columns most related to the target,
   each with its strength, and asks which ones are known only *after* the outcome. For example, in a loan
   archive "days of repayment delay" is known only once the loan has gone bad. Marked columns never reach
   the model; the others are confirmed as known before. The report lists both.
5. **The minimum result**, optional: for example 0.75 ROC-AUC. Without it the model is judged against the
   baseline.
6. **How to choose whom to alert** (two classes only): maximum F1, or the cost of a false alarm and of a
   missed case.
7. **Optional declarations**: a time column (time-based split), a group column (the same customer never in
   both train and test), columns to exclude.

Then you review the full goal, which you can edit, and start the analysis. While it runs, the app writes a
line for each stage, tool and script, and shows who is working ("Data Engineer pensa… 12 s · step 3 di
25"). At the end a result card shows the metric with its interval, baseline, threshold, model and times,
with a menu to open the report or the run's files.

| Key or command | Effect |
|---|---|
| `ctrl-c` or `/stop` | asks whether to stop the run |
| `ctrl-d` or `/esci` | closes the app; the run continues, and you find it in "Analisi passate" or with `cli.py watch runs/<id>` |
| `/report` | opens the report in the browser |
| `/file` | the run's files, with a preview (tables show only name and size) |
| `/web` | the animated office view in the browser |
| `/modello` | changes model or provider |
| `/controlla` | reruns the `make doctor` checks |

## From the command line

The same run, without questions:

```bash
uv run python cli.py run --data path/to/your.csv \
  --goal "Prevedi se il cliente abbandona (colonna churn = yes). Soglia 0.75."
```

In a terminal this opens the app on that run; with `--no-live`, or in a pipe, only the final summary is
printed. `cli.py run` with no arguments opens the app on "Nuova analisi".

How to write the goal (`--goal`):

- **name the column to predict** exactly as in the CSV;
- with two classes, **say which case you care about** (`churn = yes`, `class = bad`);
- if you have a **minimum result**, write it ("soglia 0.75"). Code keeps in the brief only the numbers you
  wrote; without a threshold the model is judged against the baseline;
- to **choose whom to alert**: "scegli la soglia che massimizza F1", or the costs ("un falso allarme costa
  5, un caso mancato 50");
- the metric need not be given: the problem type fixes it (ROC-AUC, macro F1, R²).

| Option | Effect |
|---|---|
| `--spec FILE.yaml` | declarations about the data (next sections) |
| `--confirm-pii` | with a remote model, confirms the masking upfront (for scripts) |
| `--with-evaluator` | adds a fifth agent that reviews the work (two classes only; slower, and it added nothing measurable: see [RESULTS.md](RESULTS.md#the-evaluator-experiment)) |
| `--runs-dir DIR` | where runs are saved (default `runs/`) |
| `--open` | opens the report in the browser at the end |
| `--no-live` | no app, only the final summary |

```bash
uv run python cli.py resume --run runs/<id>   # restarts from the last valid stage
uv run python cli.py watch runs/<id>          # the app on a running or finished run
uv run python cli.py doctor                   # same as make doctor
```

Examples with public data shipped with scikit-learn:

```bash
uv run python -m benchmarks.make_general      # writes benchmarks/data/general/{diabetes,wine}.csv
uv run python cli.py run --data benchmarks/data/general/wine.csv \
  --goal "Prevedi la varietà del vino (colonna cultivar, tre classi)."
uv run python cli.py run --data benchmarks/data/general/diabetes.csv \
  --goal "Prevedi la progressione della malattia a un anno (colonna progression)."
```

## The web page

For those who prefer not to use the terminal: double-click **`Avvia DS-HARNESS.command`** in the project
folder, or run `make ui`. The browser opens a page served only to this computer, alive as long as the
Terminal window stays open.

Upload the CSV (up to 200 MB) or give its path, write what you want to predict and any declarations. The
page follows the analysis stage by stage: the data profile as soon as it is ready, the cause if ingest
stops (with a form to rerun with the missing declaration), and at the end the result and the report. Next
to the model name, **Cambia** chooses server, model and key and checks them before starting. The run is the
same as `cli.py run`. The page does not ask about columns known after the outcome: declare them with
`after_outcome` in a `--spec` file.

## What happens to your file

Before any agent starts, code reads the file and makes it uniform, without guessing:

- it **handles** known, unambiguous cases: `;` or tab separators, BOM, numbers like `1.234,5` or `12 €`,
  missing values written `?`, `n.d.`, `-` in a numeric column;
- it **drops and declares** columns that cannot help: constant, empty, dates, text with almost all values
  distinct (codes, notes), personal data, columns you marked as known after the outcome, row counters
  (integers that grow by 1 each row: they only tell the position in the file);
- it **flags without touching** what only you can judge: values like `-999`, all-distinct integers (maybe
  an identifier), duplicate rows, a file already sorted by a numeric column (if it is time, declare it as
  `time_column`: with a random split the result can be optimistic);
- it **stops** with the cause and the remedy when an ambiguity would change the results: a non-UTF-8
  encoding, `1.169` that could mean 1.169 or 1169, a mostly numeric column with a few odd values, rows
  with a different number of columns. No agent starts.

Only this canonical table enters the run; your original stays where it is, and the run records its name and
sha256. What was done is in `ingest.json` and in the report.

Limits: files up to 2 GB and 2,000 columns, at least 30 rows, one file (join several files first, see
[Several tables](#several-tables)). Up to 200,000 rows are all used; beyond that, the analysis runs on a
random sample of 200,000 rows, always the same for the same file, declared in the report. An agent script
that exceeds 4 GB of memory is stopped.

## Declarations (`--spec`)

What code cannot know, you declare in a YAML file and rerun with `--spec`. Every line is optional:

```yaml
encoding: cp1252          # file encoding (Excel on Windows)
delimiter: ";"            # separator, if ambiguous
decimal: ","              # decimal separator, if ambiguous
na_values: ["unknown", "-999"]   # other ways the file writes a missing value
date_format: "%d/%m/%Y"   # date format, if ambiguous
exclude: [customer_id]    # columns not to use
time_column: ref_date     # time-based split: the test set is the most recent period
group_column: customer_id # rows of the same group go all to train or all to test
after_outcome: [days_late]       # known only after the outcome: never given to the model
known_before: [age, amount]      # known before the outcome: confirmed and listed in the report
pii_mask: [doctor]        # more personal data to remove
pii_keep: [product_code]  # not personal data (local model only)
```

Inconsistent declarations are refused: two splits at once (`time_column` and `group_column`), a column
both in `after_outcome` and in `known_before`, the time column also excluded. A name that does not exist
in the file stops ingest.

## Several tables

The analysis needs **one row per thing to predict**: to predict customer churn, one row per customer. If
the data is split across files, for example `customers.csv` (one row per customer, with the target) and
`orders.csv` (many rows per customer), join them first. The program proposes how they connect, with the
reason for each choice; you check and confirm.

**From the page:** "Hai più tabelle?" → "Unisci più tabelle". Upload the tables or give their paths. The
next step has keys and dates already filled in, each with its reason, and a preview: excluded rows, new
columns, the first 5 rows. No file is written until you confirm.

**From the terminal:**

```bash
uv run python cli.py join folder/customers.csv folder/orders.csv
```

writes `folder/unione.yaml` with the proposed keys and dates and their reasons, and shows the preview;
where the program is not sure it writes `DA SCEGLIERE` (to choose). `--spec unione.yaml --preview` redoes
the preview after an edit. Or write it yourself:

```yaml
entities: customers.csv   # the table with one row per entity and the target
key: customer_id          # its key
time: ref_date            # optional: the moment of the prediction
children:
  - file: orders.csv
    key: customer_id      # the column of orders.csv that points to customers.customer_id
    time: order_date      # optional: only orders before ref_date count
```

```bash
uv run python cli.py join --spec folder/unione.yaml --out folder/table.csv
```

The program checks that `customer_id` is unique in `customers.csv`, that keys have the same type, that
nearly all orders find their customer, and that one row per customer remains; if not, it stops and says
why. Then it summarises each customer's orders: count, and sum, mean, minimum and maximum of each numeric
column, distinct values of each text column. A table with at most one row per customer (a profile) arrives
as it is, with `<file>_n` = 0 or 1. It writes `table.csv`, on which you run the usual analysis, and
`table.join.json`, the record the report cites.

**Why time matters.** An order placed *after* the moment of the prediction (a cancellation, say) already
contains the answer: with `time` on both tables it is left out; without, the report warns that the result
may be optimistic. Several levels (payments → orders → customers) take two passes.

**If you already joined by hand** (one row per order with the customer's target), the same customer ends up
in both train and test and the result is optimistic. The report flags it ("righe ripetute per la stessa
entità"): declare `group_column: customer_id`, or redo the join with `join`.

## Reading the result

- **The result card** in the app (or the summary with `--no-live`): outcome, test metric with its
  confidence interval, baseline, threshold, chosen model.
- **The report** `runs/<id>/artifacts/report.html`: answer, results, how the work was done (method
  choices and why: models compared, class imbalance, repeated validation with little data, extreme
  values), data, columns removed and why, checks performed, limits; with two classes also the decision
  threshold.
- **All the work** in `runs/<id>/`: the scripts that ran (`scripts/`), the prepared data with the `split`
  column (`artifacts/clean.parquet`), the metrics (`artifacts/metrics.json`), the log of every step
  (`events.jsonl`). You can rerun the scripts to check the numbers.

| Outcome | Meaning |
|---|---|
| approved | the model beats the baseline and passes every automatic check |
| not converged | after the correction attempts there is no useful model; often the data has no signal. It is a result, not an error |
| rejected | the file has an ambiguity the program will not guess (an encoding, a decimal separator): it says what to declare |
| failed | an agent could not finish; resume with `cli.py resume --run runs/<id>` |

- **The interval** (95% CI) says how uncertain the test result is. If it contains the threshold, the outcome
  is "not conclusive".
- **The baseline** is the result of ignoring the data (the most frequent class, the mean). A model that does
  not beat it is useless.
- **Warnings** in the report are questions for you, not errors: for example "these columns carry most of
  the result on their own: were they known before the outcome?".

## Personal data

At ingest, code looks for columns with personal data and removes them before any agent or model, local or
remote, sees them:

- **from the values alone**: Italian tax code, VAT number, IBAN, card number (check digit verified), email;
- **from the column name and the values**: phone, first and last name, address, licence plate (a `telefono`
  column with phone numbers is removed; the same numbers in `misura` stay);
- **people's names in columns with any name**, if first and last name are among the most common;
- **identifying combinations**: if postcode and age or sex together isolate fewer than 5 rows, age and
  postcode are generalised and, if that is not enough, removed in those rows (k-anonymity, k = 5).

If the personal column is the group column, each value becomes a pseudonym (`p_` and 16 characters, an
HMAC with a key created for that run and never saved): the group split still works, the real value is gone.
The report's personal data section lists which columns, how they were recognised and what was done, never
the values.

With a cloud model, after ingest the run stops and shows what was removed, generalised and what remains,
before sending anything. Confirm in the app, on the page, or with
`cli.py resume --run runs/<id> --confirm-pii`. With a cloud model `pii_keep` stops the run.

Limits: rare names, or names without a surname, are not recognised (use `pii_mask`); without a postcode, age
and sex stay and the report lists them; a pseudonym is pseudonymisation, not anonymisation, so under the
GDPR the data is still personal. Files uploaded from the page stay in `runs/ui/` on your computer.

## Using another server or model

From the app ("Modello" in the menu) or the page ("Cambia" next to the model name): choose the provider
(Unsloth Studio, Ollama or LM Studio on your computer; Anthropic, OpenAI, Google Gemini, DeepSeek, Qwen,
Kimi, GLM or NVIDIA with a key; or another OpenAI-compatible server), the model and the key. The program
writes the `KDD_*` lines of `.env` and runs the same checks as `make doctor`. A provider's key is dropped
when you switch to another, so it never reaches a different service. Claude uses Anthropic's native API,
the others the OpenAI-compatible format.

Or by hand: `cp .env.example .env` and uncomment what you need.

- `KDD_BASE_URL`: server address, e.g. `http://127.0.0.1:11434/v1` for Ollama;
- `KDD_MODEL`: exact model name as the server exposes it;
- `KDD_API_KEY`: only if the server asks for a key;
- `KDD_PROVIDER=anthropic`: Claude through Anthropic's API (no address needed);
- `KDD_MAX_TOKENS_FIELD=max_completion_tokens` and `KDD_TEMPERATURE=none`: for recent OpenAI models;
- `KDD_EXTRA_BODY`: extra request options in JSON (the default turns off Gemma's reasoning, which would
  otherwise fill the context); with a server that does not accept it, use `{}`.

The program reads only the `KDD_*` lines of `.env`, and git ignores the file. **Keys go only in `.env`,
never in `.env.example`**, which is versioned.

Measured models are Gemma locally and Nemotron via the NVIDIA API: same outcomes on the benchmarks. With
another provider the connection is verified, the agents' behaviour is not: `make bench-pipeline` measures it
on data with known defects. With a remote service your data leaves the computer: use it only with public or
anonymised data. Free tiers have rate limits: if the service stops answering, the run stops and `resume`
continues it.

## Security and privacy

- **Local**: with a local server the data never leaves the computer; with a remote server `make doctor`, the
  app and every run say so before starting.
- **Read-only data**: your CSV is never modified; the run receives the canonical table, without the personal
  data that was recognised.
- **Generated code in a sandbox**: agent scripts have no network, read and write only inside the run, do not
  see your environment variables or `.env`, cannot start other programs or use system services (clipboard,
  opening URLs and apps).
- **Local page**: listens only on 127.0.0.1 on a random port, answers only with the token in the address
  printed at startup and only if the browser calls it with that address; one run at a time; serves only
  files under `runs/`; no external resources.
- **Sandbox limits**: it is not a container; file names and sizes remain visible. Do not use it on data or
  machines where that is not acceptable.

## Limits

- **Leakage is checked with statistics, and statistics are not enough.** A column that alone nearly contains
  the answer stops the stage; one or two columns that carry most of the result (even only together, like a
  ratio) give a warning. Code cannot tell leakage from a strong real signal: only someone who knows the data
  can. That is why the app asks which columns are known only after the outcome, and why the question always
  stands: would each column be known at decision time?
- **Rows of the same entity** without a declared group column can end up in both train and test: the CV then
  rewards models that memorise entities. Declare `group_column`.
- **The combined check uses a sample.** Leakage that emerges only with all rows can escape.
- **The decision threshold** exists only for two classes. With a time split, a threshold chosen on the past
  is worth less on the future if prevalence changes: the report says so when it changes by more than 20%.
- **A small local model can make mistakes or stop.** That is why numbers come from code and checks are
  deterministic. "Approved" says the work is correct in the ways code can check, not that the model fits
  your purpose.
- **With few rows the test interval is wide**: always read it.
- **macOS only**, because of the sandbox.
