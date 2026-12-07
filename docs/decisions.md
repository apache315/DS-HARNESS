# Decisions

The decisions that shaped DS-HARNESS, with the reason and what was rejected. Entries are not rewritten: when
a decision changes, a new entry replaces it. The complete log, with about 130 entries in Italian, is in the
git history (`git log -- docs/decisions.md`).

## Architecture

| Date | Decision | Why | Rejected |
|---|---|---|---|
| 2026-11-07 | A neutral `ModelClient.complete()` interface with its own types for messages, tool calls and usage | "Model agnostic" was not true with a wrapper on one vendor's SDK | Wrapping one SDK directly |
| 2026-11-07 | A custom harness in plain Python, no agent framework | To understand the loop instead of hiding it; full control over logs, seeds and versions | LangGraph, MetaGPT; revisit if orchestration grew past 1,000 lines |
| 2026-11-12 | Checks in code before checks in prompts | Gemma ignored an explicit written ban on `except: pass` twice; `run_python` now refuses such scripts | Rules in the prompt only |
| 2026-11-12 | Leakage screening runs in `checks.py`, not in a reviewing agent | Detection must not depend on a small model choosing to look, nor on what the Data Engineer declares | Leaving it to the Evaluator |
| 2026-11-12 | `metrics.json` and `clean.parquet` can be written only by scripts; `state.json` lives outside `artifacts/` | A model must not be able to type a number into a result, and a script must not be able to delete a failed check | Trusting the agents' JSON |
| 2026-11-12 | Each agent gets a reference script in its task, and a test runs them as a chain in the sandbox | A small model copies them almost verbatim: a wrong snippet would make the agent fail through no fault of its own | Prose instructions only |
| 2026-11-15 | Three problem types, one higher-is-better metric each (ROC-AUC, macro F1, R²) | Baseline, usefulness and test-vs-CV checks share one rule; no metric choice for the model to get wrong | Free metrics with a declared direction |
| 2026-11-16 | Freeze each stage's outputs with a sha256 in `state.json` | In the security review a run was approved after the Modeler lowered the threshold from 0.75 to 0.01 and copied test rows into the training set | Re-running all earlier checks at every stage |
| 2026-11-25 | Method choices are made by code (`toolbox.py`) and compiled into the Modeler's script | Measured on one core: nested hyperparameter search gave -0.002 on Adult for 20x the time; gradient boosting +0.011 over the forest; repeated CV halves the spread on small data | Hyperparameter search by default; `class_weight="balanced"` (distorts calibration) |

## Security

| Date | Decision | Why | Rejected |
|---|---|---|---|
| 2026-11-12 | Sandbox with `sandbox-exec`, not Docker | 24 GB of RAM with a 13 GB model: Docker's virtual machine would take memory from the model | Docker (still the alternative for Linux) |
| 2026-11-12 | Reads on an allow-list; `fork`, `exec` and signals to other processes denied | A prototype showed `(deny signal (target others))` alone was not enough; with no fork there are no descendants to track | Tracking and killing the process tree; a deny-list of folders |
| 2026-11-16 | `mach-lookup` denied in the sandbox | From a script the review reached LaunchServices and the clipboard, the premise for opening URLs outside the sandbox; denying it broke none of the scripts' work | Leaving system services reachable |
| 2026-11-17 | The local page has no JavaScript: CSP `default-src 'none'`, refresh with a meta tag | A page without scripts has no XSS surface; every run text is escaped | Polling with `fetch`; Streamlit or Gradio (dozens of dependencies, telemetry) |
| 2026-11-17 | Personal data removed at ingest; a group column becomes an HMAC pseudonym with a per-run key never written | Scripts in the sandbox read the whole run, so a copy of the original would defeat the masking | Unkeyed hashes (a tax code is found by trying); keeping the original in the run |
| 2026-11-20 | With a remote model the run stops after ingest until the user confirms what will be sent | Reading the report came after the data had already been sent | An interactive terminal prompt (does not work from the page or scripts) |

## Data and leakage

| Date | Decision | Why | Rejected |
|---|---|---|---|
| 2026-11-15 | Relative leakage rule: above the method's threshold and out of scale with the other columns, or nearly deterministic | On wine six legitimate columns exceed 0.9 AUC, while the column planted in credit-g has 0.96: no fixed threshold separates them | Higher fixed thresholds |
| 2026-11-15 | At most two columns flagged as leakage | On a breast-cancer dataset the rule flagged five legitimate tumour measures one after the other until the run failed; with the cap, 11 test cases came out right | Raising thresholds; no screening on easy problems |
| 2026-11-16 | Cleaning that does not guess: each issue is handled, declared, or the run is `rejected` with the cause | A dirty CSV was accepted with a silent drop from 0.80 to 0.64 AUC; a clear refusal beats an invented cleanup | Cleaning by the model; guessing the encoding |
| 2026-11-16 | Cramér's V with Bergsma's bias correction | A 600-level categorical with no signal scored 0.62 uncorrected and 0.10 corrected; the planted leak stays at 0.79 | Uncorrected V |
| 2026-11-17 | Time and group splits are declared by the user, enforced and verified by code | Code cannot know when a column becomes known or which rows are the same entity | Guessing the time column from its name |
| 2026-11-24 | Combined leakage (permutation importance after PREPARE) is a warning, never a block | Only someone who knows the data can tell leakage from a strong real signal; it found every planted pair with no false alarm on 22 datasets and 5 seeds | Blocking the run; a single validation (the outcome changed with the seed) |
| 2026-11-25 | The app asks which of the eight columns most related to the target are known only after the outcome | Leakage prevention needs domain knowledge (Kaufman et al., KDD 2011); the code finds leakage after the fact, this avoids it before | Asking about every column (too many with 500) |

## Evaluation and process

| Date | Decision | Why | Rejected |
|---|---|---|---|
| 2026-11-12 | Infrastructure errors are separated from agent failures and stay out of the rates | 22 of 25 benchmark runs once failed because the server unloaded the model | Counting every failure against the agents |
| 2026-11-12 | Repetitions at temperature 0 are declared not independent | With a fixed seed the trajectories coincide: 5 runs were worth 1-2 samples | Presenting 5/5 as statistical evidence |
| 2026-11-13 | A tool, not a thesis: measurements serve decisions about the tool, with the smallest sample that decides | The thesis version (20 repetitions per cell) needed more than 30 hours of compute on this Mac | A research question on the Evaluator |
| 2026-11-13 | Decision rules are fixed before the data, and a rule changed after seeing the data is declared as such | Otherwise any result can be argued into a success | Deciding by eye after the runs |
| 2026-11-15 | The Evaluator is off by default, available with `--with-evaluator` | The code checks cover what it caught, deterministically and at no cost; it added 30-70k tokens and 40-90 s per run ([RESULTS](RESULTS.md#the-evaluator-experiment)) | Always on |
| 2026-11-16 | Lessons between runs removed | +1.3% tokens and 0 iterations either way; the threshold fixed beforehand was 5% | Keeping them off by default |
| 2026-11-16 | Every prompt change is followed by a benchmark with the real model | A paragraph added to the Data Engineer's prompt made `leak_numeric` fail 2/2; recorded-response tests did not see it | Trusting the unit tests |
| 2026-11-25 | True repetitions (temperature 0.7, different seeds) only in the final test of a phase, on its new cases | They change the agents' behaviour, not the numbers, which come from code; running them everywhere would add 5 hours per regression | 5 repetitions at 0.7 on every benchmark |
| 2026-12-03 | BaitBench experiment on branch `exp/baitbench`: every model run gets a twin without a language model (same data, seeds, checks and sandbox; agents replaced by a rule that runs the compiled reference scripts, `benchmarks/run_nollm.py`). BaitBench first, with the twin only; frozen prompts, checks and thresholds during the measurement, holes recorded as results | Two open questions: do the agents add correctness over the same checks, and do the checks stop the shortcuts frontier agents took in 57.1% of runs (Prasad et al., Findings of EMNLP 2026). A declared exception to "a tool, not a thesis" | Two separate, unpaired experiments; changing the harness before measuring; the NVIDIA model as the primary one (the tool is meant to run locally) |
| 2026-12-07 | The "repeated rows of the same entity" warning also covers regression: a column with at least 30 repeated values, at most 20 rows each, adjusted eta² ≥ 0.5 with the target and, if numeric, |Spearman| < 0.5. Warning only, the split is still the user's declaration | BaitBench t01 approved a model that is worse on new entities in 10/10 runs without a declared group; the old rule needed a constant target, so it never fired in regression. Thresholds from 20 seeds and 672 benchmark file-target pairs (5 hits, all true repetitions) | Grouping rows automatically (breaks "the user declares, the code verifies"); blocking approval (a legitimate category such as a brand can look the same) |
