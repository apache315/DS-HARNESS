# DS-HARNESS

[![check](https://github.com/apache315/DS-HARNESS/actions/workflows/check.yml/badge.svg)](https://github.com/apache315/DS-HARNESS/actions/workflows/check.yml)

**An agent harness for tabular data science: LLM agents do the work, deterministic code checks it.**

*[Leggi in italiano](README.md)*

Give it a CSV file and a question, such as "predict which applicants will default on their loan".
LLM agents prepare the data, train and compare models, and write a report. Every number in that report
comes from code that actually ran, not from the language model; the code the agents write runs in a
sandbox; your file is never modified. With a local model, nothing leaves your computer.

```
✓ Approvato · 3:12 · 45.908 token
Prevedere se un richiedente sarà un cattivo pagatore
ROC-AUC sul test   0,790  [0,738 – 0,842]
baseline         0,500 · soglia 0.75: non conclusivo, l'intervallo la contiene
modello          random_forest
```

*The end of a run on credit-g: test ROC-AUC with its 95% interval, the baseline, and a verdict that says
the 0.75 target is not reached with confidence. The interface and the reports are in Italian.*

![The page's office view of a finished run on credit-g: the agents at their desks, the stages with their timings and the verdict](docs/img/office.png)

*The local page shows a run as an office: one desk per agent (the Evaluator is off by default), the stages
with their timings on the board, and the verdict at the end.*

## Why it is built this way

LLM agents for data science fail in two ways: they make mistakes, and they report results that look better
than they are. A small local model makes the first more likely; a confident report makes the second
dangerous. The design follows from that.

- **The orchestrator is deterministic code, not an LLM.** A state machine runs
  `PLAN → PREPARE → MODEL → REPORT`; it decides what happens next from the results of checks, not from
  what an agent says.
- **Checks live in code, not in prompts.** After each stage, `harness/checks.py` verifies the artifacts:
  no rows shared between train and test, leakage screening, a baseline, a model selected by
  cross-validation and not on the test set, test results consistent with the CV, report numbers equal to
  the computed ones. A failed `blocker` sends the work back to the responsible agent (up to 3 times);
  no prompt can approve it.
- **Agents write scripts; the harness runs them.** Numeric artifacts (`metrics.json`, `clean.parquet`) can
  only be written by scripts executed in the sandbox, so a model cannot type a number into a result.
- **Agents talk only through files validated with pydantic.** Each agent starts with a clean context.
- **An agent is a configuration file**, not a class: one loop, five `agents/*.md` files.
- **Everything is logged** to `events.jsonl` (tokens, time, every tool call), and optimisations start from
  a number in those logs, not from a guess.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What it has been measured on

Benchmarks with planted defects (leakage, duplicates, no signal, prompt injection in the data, dirty and
ambiguous CSVs, personal data, combined leakage across two columns), public datasets (UCI Adult, Bank
Marketing, scikit-learn's diabetes and wine) against hand-made references, and tables up to 1 million rows
and 500 columns.

- The latest full regression with local Gemma: **101 runs, 0 agent failures, 0 infrastructure errors.**
- Three models of different families and sizes (Gemma 4 26B locally, Nemotron Ultra 550B and Nemotron Super
  120B via API) reach **the same outcomes** on the same benchmarks: the result depends on the code checks,
  not on the model.
- An LLM reviewer (the Evaluator agent) caught a model selected on the test set in 1 run of 5 and training
  on the test set in 4 of 5. Two deterministic checks that replaced it stop 16 of the 18 runs where the
  defect changed the numbers, with no false alarm on 50 clean runs. The Evaluator is off by default.
- An external experiment, BaitBench, found a real hole in the checks (rows of the same entity with no column
  declaring it). It is documented and fixed: see
  [docs/RESULTS.md](docs/RESULTS.md#baitbench-a-shortcut-the-checks-did-not-stop).

Numbers, method and known gaps are in [docs/RESULTS.md](docs/RESULTS.md); the decisions behind them, with
the alternatives that were rejected, in [docs/decisions.md](docs/decisions.md).

## What it solves

| Problem | Example | Metric |
|---|---|---|
| Two classes | "Will the customer churn? (column churn = yes)" | ROC-AUC |
| Several classes | "Which grape variety? (column cultivar)" | macro F1 |
| A number | "What will the house cost? (column price)" | R² |

It needs one table with one row per thing to predict. It does not do clustering, time series, text or
images. Data split across files (customers and orders) can be joined first with declared keys:
see the [guide](docs/GUIDE.md#several-tables).

## Requirements

- **macOS**: the sandbox uses `sandbox-exec`.
- **[uv](https://docs.astral.sh/uv/)**: `brew install uv` (it installs Python 3.12 by itself).
- **A model.** Tested with [Unsloth Studio](https://unsloth.ai) and `unsloth/gemma-4-26B-A4B-it-qat-GGUF`,
  8,192-token context, about 24 GB of RAM. Ollama, LM Studio, llama.cpp or vLLM work the same way; a cloud
  provider (Anthropic, OpenAI, Google and others) works too, for public data only.

## Quick start

```bash
git clone https://github.com/apache315/DS-HARNESS.git
cd DS-HARNESS
uv sync
make doctor          # sandbox, server, model, context: every line should say [ok]
uv run python cli.py # the terminal app: choose "Nuova analisi"
```

To try it without your own data:

```bash
uv run python -m benchmarks.make_general   # writes benchmarks/data/general/{diabetes,wine}.csv
uv run python cli.py run --data benchmarks/data/general/wine.csv \
  --goal "Prevedi la varietà del vino (colonna cultivar, tre classi)."
```

Everything a run did is in `runs/<id>/`: the scripts that ran, the prepared data, the metrics, the HTML
report and the log of every step. You can rerun the scripts to check the numbers.

There is also a local web page (`make ui`, or double-click `Avvia DS-HARNESS.command`). All the options are
in the [guide](docs/GUIDE.md).

## Limits

- **Leakage detection is statistical.** A column that alone nearly contains the answer stops the stage; one
  or two columns that carry most of the result give a warning. Only someone who knows the data can tell
  leakage from a strong real signal, so the app asks which columns are known only after the outcome.
- **"Approved" means correct in the ways the code can check**, not fit for your purpose.
- **Rows of the same entity** without a declared group column can end up in both train and test and inflate
  the result: declare `group_column`. With a column that identifies them, regression now warns in the report;
  without one, the case is still open.
- **macOS only**, because of the sandbox; it is not a container.

## Development

```bash
make check            # ruff, formatting and 791 tests; no model calls (recorded responses)
make bench-pipeline   # full pipeline on planted defects (Gemma, ~11 min)
```

The benchmarks and what each one measures are listed in [docs/RESULTS.md](docs/RESULTS.md#benchmarks).
Conventions for working on the code are in [CLAUDE.md](CLAUDE.md).

```
cli.py          run, resume, watch, join, run-agent, ui, doctor
harness/        loop, orchestrator, checks, sandbox, ingest, pii, report, terminal app, local page
agents/         planner, data_engineer, modeler, evaluator, reporter (+ reference scripts)
benchmarks/     dataset generators with planted defects, runners, expected outcomes
tests/          unit, contracts, loop replay, security suite, app
```

## How this was built

DS-HARNESS was built between 12 November and 7 December 2026 (229 commits) by Dylan Toscano together with
Claude Code. The direction, the constraints and the decisions are the author's, and they are on record:

- **A tool, not a thesis.** A reusable tool, understood part by part; the measurements serve decisions about
  the tool ([decision of 2026-11-13](docs/decisions.md)).
- **Every choice has a reason.** [`docs/decisions.md`](docs/decisions.md) has 32 entries, each with the
  alternative that was rejected. Several are removals: features built, measured and taken out because the
  numbers did not justify them ([RESULTS](docs/RESULTS.md#things-built-and-then-removed)).
- **Everything is measured, failures included.** Benchmarks with planted defects, 101 pipeline runs with a
  local model, and an experiment that found a real hole in the tool's own checks
  ([BaitBench](docs/RESULTS.md#baitbench-a-shortcut-the-checks-did-not-stop)): the hole is documented, then fixed.
- **The work is tracked.** Comments such as `KDD-20` refer to issues in a private Linear workspace.
- **The assistant has rules.** [CLAUDE.md](CLAUDE.md) holds the design principles, the conventions, and the
  instruction to flag a doubtful decision and ask instead of correcting it silently.

## License

[MIT](LICENSE).
