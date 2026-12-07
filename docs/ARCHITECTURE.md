# Architecture

How DS-HARNESS works and why it is built this way. For using it, see the [guide](GUIDE.md); for what has
been measured, [RESULTS.md](RESULTS.md); for individual decisions, [decisions.md](decisions.md).

## Goal and constraints

Given a tabular dataset and a question, produce a reproducible analysis (scripts, models, metrics, report)
and checks that say whether the result can be trusted.

- **Model agnostic.** The loop depends only on a `ModelClient` protocol with neutral types. No cloud
  provider is required.
- **Local.** Model, data and code can all stay on one Mac.
- **Input data is read-only**; generated code runs only in a sandbox.
- **It must work with a small model and an 8,192-token context.** A more capable model is a change of URL
  and name, not of code.

Every choice is weighed against three values, in this order: security, efficiency, simplicity.

## Why a custom harness

In November 2026 there were minimal harnesses (Pi: a model, a loop and four tools) and multi-agent systems
for data science (MetaGPT Data Interpreter, DATAGEN on LangGraph, AutoCRISP). None combined a full
CRISP-DM cycle, independent verification with a feedback loop, and benchmarks with planted defects.

The harness is plain Python without an agent framework: to understand the loop instead of hiding it, to keep
full control over logs, seeds and versions, and because the value lies in the contracts and in the
evaluation, not in the number of features. Ideas are reused, code is not.

## Principles

1. **An agent is configuration, not a class.** One loop; each agent is a Markdown file with a YAML header
   (`agents/*.md`: model, tools, inputs, outputs, budgets) and a system prompt.
2. **The orchestrator is deterministic code**, not an LLM.
3. **Agents communicate only through artifacts on disk**, validated with pydantic. Non-conforming output
   stops the step.
4. **Two levels of memory**: the state of the run (artifacts and log) and a clean working context for each
   agent. Lessons carried between runs were built, measured, and removed because they brought no gain.
5. **Agents write scripts; the harness runs them** in a sandbox.
6. **Observability from day one**: every model call and every tool call goes to `events.jsonl`.
7. **Guardrails** on steps, tokens, iterations and time for every agent.
8. **Checks in code before checks in prompts.** What can be checked mechanically, the harness checks.
   The prompt explains; the code enforces. A `blocker` prevents approval in code.
9. **Numbers come from executed code.** `quality_report.json`, `clean.parquet` and `metrics.json` are
   written only by scripts in the sandbox; `checks.json` only by the harness.
10. **Context is a budgeted resource.** Past 75% of the window, old tool results are shortened.
11. **An infrastructure error is not an agent error.** A missing server or an unloaded model stops the
    work and stays out of every statistic.
12. **Every run is reproducible from a manifest** (`run.json`): model, context, seed, commit, hashes of the
    agent specs and of the data.

## Components

```
cli.py                    run, resume, watch, join, run-agent, ui, doctor
harness/
  loop.py                 the single agent loop; budgets for steps, tokens, context, time
  models.py               ModelClient protocol + OpenAI-compatible client (anthropic_client.py: Claude)
  tools.py                five tools: list_files, read_file, write_file, run_python, query_duckdb
  sandbox.py              isolated execution with sandbox-exec
  ingest.py               the CSV made canonical without guessing; user declarations (DataSpec)
  pii.py                  personal data removed or pseudonymised before any agent sees it
  profile.py, join.py     data profile; several tables joined on declared keys
  checks.py               deterministic checks on scripts and artifacts
  importance.py           combined leakage: permutation importance after PREPARE
  toolbox.py              method choices made by code (class imbalance, repeated CV, outliers)
  decision.py             decision threshold for two classes (max F1 or costs)
  orchestrator.py         state machine, state.json, resume, early stop
  schemas.py              pydantic contracts, leakage rules, metric per problem type
  run.py, events.py       run folder, manifest, safe paths; JSONL log
  report.py               HTML report rendered by code
  preflight.py            preliminary checks with "how to fix" hints
  app/                    terminal app (Textual)
  ui.py, office.py        local web page (127.0.0.1, token) and its animated office scene
agents/*.md               planner, data_engineer, modeler, evaluator, reporter
agents/reference/         reference scripts compiled into the agents' tasks
benchmarks/               generators with planted defects, real and public datasets, runners
tests/                    unit, contracts, loop with recorded responses, security suite, app
```

## The state machine

```
ingest -> PLAN -> PREPARE -> MODEL -> [EVALUATE] -> REPORT
                     ^          |          |
                     +----------+----------+   back to the responsible agent, at most 3 times
```

- **Ingest is all code.** The CSV is made canonical or rejected with its cause, personal data is removed,
  columns declared as known only after the outcome are dropped. With a remote model the run stops here
  until the user confirms what will be sent.
- **PLAN.** The Planner writes `brief.json`: target, problem type, positive class, metric. A threshold or
  costs stay in the brief only if they appear in the user's goal; otherwise code removes them.
- **PREPARE.** The Data Engineer runs a profile script and a preparation script, both compiled by the
  orchestrator for the declared split. Afterwards the harness runs a fixed script that measures permutation
  importance: one or two columns that carry the result alone give a warning.
- **MODEL.** The Modeler runs the reference script for the problem type, with the method choices made by
  `toolbox.py`. The harness computes the decision threshold from out-of-fold predictions.
- **EVALUATE** is optional (`--with-evaluator`): an agent with a clean context that sees artifacts,
  scripts and `checks.json`, not the other agents' reasoning. It is off by default because the code checks
  cover what it caught (see [RESULTS.md](RESULTS.md#the-evaluator-experiment)).
- **REPORT.** The Reporter writes a short narrative; the report itself, with every number, is rendered by
  code, and a check verifies that the narrative's numbers equal the computed ones.

After each stage `checks.py` writes `checks.json`. A `blocker` sends the work back to the responsible agent
with the findings in its task. Outcomes: `approved`, `not_converged` (3 iterations, or the same check fails
again after a send-back), `rejected` (the data cannot be analysed without a declaration), `failed`.
`state.json`, which agents cannot write, records the stages and the sha256 of their outputs: an artifact
rewritten by a later stage fails the run, and `resume` restarts from the last valid stage.

## Guardrails per agent

| Guardrail | Rule |
|---|---|
| Steps | `max_steps` in the spec (10-25) |
| Tokens | `max_tokens`: cumulative input plus output, checked before every call |
| Context | the next request is estimated; past 75% of the window old results are shortened |
| Time | `max_seconds` per agent, scaled on the data size, plus a timeout per script |
| Invalid output | one retry that reports the schema error |
| Loops | `write_file` with identical content answers "no change"; an agent stops as soon as all its outputs are rewritten and valid |

## Supported problems

| Type | Metric | Leakage measured with | Split |
|---|---|---|---|
| Binary | ROC-AUC | single-feature AUC, Cramér's V (bias-corrected) | stratified |
| Multiclass | macro F1 | one-vs-rest AUC, Cramér's V | stratified |
| Regression | R² | \|Spearman\|, correlation ratio | random |

All metrics are higher-is-better, so baseline, usefulness and test-vs-CV checks share one rule. A time
column or a group column declared by the user replaces the random split, and code verifies it.

A column is suspect if it exceeds the threshold of its method **and** stands out from the others (at least
0.25 above the median, at most two columns), or if it is nearly deterministic (strength ≥ 0.98). A fixed
threshold cannot separate leakage from strong legitimate columns: on wine, six legitimate columns exceed
0.9 AUC, while the column planted in credit-g has 0.96.

## Artifact contracts

Common rules: `schema_version`; extra fields forbidden; fields that drive the flow or the scoring are
structured, not free text.

| Artifact | Written by | Key content |
|---|---|---|
| `brief.json` | Planner | question, type, target, `positive_class`, metric, threshold |
| `quality_report.json` | Data Engineer's script | leakage checks `{column, method, value, suspect}`, duplicates, transformations with their script, split |
| `clean.parquet` | Data Engineer's script | the data with a `split` column (`train`, `test`) |
| `metrics.json` | Modeler's script | baseline, CV with standard deviation, test with confidence interval, procedure, seed |
| `checks.json` | harness | outcome of every check, with the files involved |
| `report.html` | code, with the Reporter's narrative | numbers from `metrics.json`, checks, warnings, limits |

**Checks in `checks.py`:** schema and brief; cited scripts executed with exit code 0; cited columns exist
and dropped columns are declared; no rows shared between train and test; stratification by count; leakage
screening; baseline and usefulness (the 95% interval must clear the baseline); seed; test used once; model
selected in CV, not on the test; test consistent with CV; the validation procedure is the one code chose;
no weights or resampling that distort probabilities; report and narrative numbers equal to the computed
ones.

## Security

**Threat.** Generated code that is wrong or hijacked, including by text in the dataset that the model reads
as instructions. **Assets.** Input data, the user's files outside the run, the Mac's processes, the
availability of the harness.

| Control | How |
|---|---|
| Writes | only in the run's `artifacts/`, `scripts/` and `tmp/` |
| Network | blocked, loopback included |
| Reads | allow-list: the run, the Python installation, system libraries; everything else denied, `.env` included |
| System services (`mach-lookup`) | denied: no opening URLs or apps, no clipboard |
| Environment | rebuilt from scratch: scripts do not see the harness's variables or keys |
| Other programs, `fork`, `exec` | denied: no children that survive a timeout |
| Special files (FIFO, symlink, device) | refused by the tools, cannot be created by scripts |
| DuckDB queries | interrupted after 20 s |
| Memory | script stopped above 4 GB, read by the harness every 0.25 s |
| Size | 50 MB per read, 1 M characters per write, 1 GiB per run checked before and after each script |
| Keys | only in `.env` (ignored by git); the CLI loads only `KDD_*` lines |

Every successful attack becomes a permanent test in `tests/test_security.py` (67 tests). Residual risks:
`sandbox-exec` is deprecated and macOS-only; it is not a container; the memory cap is a brake, not a hard
limit; file names and sizes remain visible; the disk cap is checked after the script, not during.

## Testing and process

- **Tests never call a model.** The loop is tested with a fake model that replays recorded responses
  (`tests/replay.py`, `tests/fixtures/`). The reference scripts are run as a chain in the real sandbox.
- **Acceptance uses the real model**: the benchmarks, launched by hand. Every change to a prompt is followed
  by a benchmark, because recorded responses cannot see how the model reacts.
- **Honest numbers**: runs are classified as valid, agent failure or infrastructure error, and only the
  first two enter the rates. At temperature 0 repetitions are not independent, so independence comes from
  data variants with different seeds.
- **Decisions** go in [decisions.md](decisions.md) with the reason and the rejected alternatives.

## Risks

| Risk | Mitigation |
|---|---|
| A small model makes mistakes or stops | numbers from code, deterministic checks, resume |
| 8,192-token context | context budget; data never goes through the context; reference scripts in the task |
| Imperfect statistical leakage detection | relative rule, combined leakage as a warning, the user declares columns known after the outcome |
| The sandbox is not a container | the controls above and the attack suite |
| Personal data sent to a remote model | masking at ingest and confirmation before sending |
| Malicious instructions in the data | sandbox, limited tools, benchmark cases with injected instructions |
