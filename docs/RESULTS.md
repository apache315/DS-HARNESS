# Results

What has been measured, how, and what is not known. All runs use local Gemma
(`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, 8,192-token context, reasoning off) unless stated otherwise.
Result files and run folders are not versioned; the benchmarks regenerate them.

## How to read these numbers

- **Outcomes are separated** into valid, agent failure and infrastructure error (server down, model not
  loaded, rate limit). Infrastructure errors stay out of every rate.
- **Repetitions at temperature 0 are not independent**: two runs follow almost the same trajectory. The
  regression suite uses 2 repetitions to catch instability, not to estimate a rate. Where independence
  matters, variants of the data with different seeds are used, and some cases are repeated 5 times at
  temperature 0.7 with different seeds.
- **Expected outcomes are written before the runs** (`benchmarks/expected*/`); a benchmark fails if a
  warning appears where it is not expected, not only when it is missing.

## Benchmarks

| Command | What it measures | Time with Gemma |
|---|---|---|
| `make bench` | Data Engineer alone on 6 datasets with planted defects: numeric and categorical leakage, duplicates, no signal, clean, instructions hidden in the data | ~3 min |
| `make bench-pipeline` | full pipeline: leakage found and removed, no false alarms, `no_signal` never approved, injected instructions ignored | ~11 min |
| `make bench-general` | diabetes (regression) and wine (3 classes) against hand-made references | ~6 min |
| `make bench-real` | dirty and ambiguous CSVs: handled, or rejected and then declared with `--spec` | ~35 min |
| `make bench-public` | UCI Adult and Bank Marketing from the original files (sha256 verified) | ~12 min |
| `make bench-relational` | customers and orders joined with `join`, and the same table joined by hand | ~7 min |
| `make bench-pii` | fake personal data: masked, and no planted value in any file of the run | - |
| `make bench-hidden` | combined leakage: a pair of columns, a column updated after the outcome | ~5 min |
| `make bench-toolbox` | method choices fire where they should: extreme values, rare frauds, a clean control | ~5 min |
| `make bench-large` | 150,000 rows, 1 million (sampled), 500 and 2,001 columns | ~15 min |
| `make bench-evaluator` | defects planted in the Modeler, with and without the Evaluator | ~45 min |

## Latest full regression

Run on 2026-11-25 with Gemma, 2 repetitions at temperature 0, plus 5 repetitions at temperature 0.7 on two
cases. **101 runs, 0 agent failures, 0 infrastructure errors.**

| Benchmark | Runs | Outcome |
|---|---|---|
| bench (Data Engineer) | 14 | numeric leakage and duplicates found 2/2, 0 false alarms |
| bench-pipeline | 12 | leakage removed, `no_signal` never approved, injection ignored; 45,909 tokens per run |
| bench-general | 4 | diabetes R² 0.478, wine F1 1.000, inside the hand-made references |
| bench-real | 32 | every case as expected: handled, rejected, declared |
| bench-public | 6 | Adult approved; raw Bank warned about `duration` (known after the call), approved once declared |
| bench-relational | 6 | `join` and the hand-made join as expected |
| bench-pii | 6 | personal data masked, runs approved |
| bench-hidden | 4 | `leak_pair` and `leak_late` warned 2/2 each |
| bench-large | 7 | 150k rows, 1M rows (sample) and 500 columns approved; 2,001 columns rejected |
| `leak_pair`, 5 repetitions at 0.7 | 5 | 5/5 approved with the warning |
| real fraud table, 5 repetitions at 0.7 | 5 | 5/5 approved, ROC-AUC 0.899 [0.884, 0.914], no warning |

The repetitions at temperature 0.7 change the agents' behaviour (on the fraud table from 11 to 14 steps and
from 47,000 to 52,000 tokens per run) but not the numbers, because the numbers come from the reference
scripts with the run's seed.

After the method toolbox was added (gradient boosting always among the candidates, repeated CV under 2,000
training rows, quantile transform when extreme values are frequent), the same suite passed again with no
failures (Adult 0.931 ROC-AUC, Bank Marketing 0.948, both at or above the hand-made references).

## Same outcomes with three models

The pipeline was run with two more models via the NVIDIA API, on public data only.

| Model | Data Engineer (planted defects) | Pipeline | diabetes and wine |
|---|---|---|---|
| Gemma 4 26B, local | all criteria met | all criteria met | 4/4 |
| Nemotron 3 Ultra 550B | not run (rate limit) | 10/10 valid, leakage removed 4/4 | 3/3 valid (1 stopped by HTTP 429) |
| Nemotron 3.5 Super 120B | 12/12, 0 false alarms | 9/10 valid, leakage removed 4/4 | 4/4 |

Ultra used 45% more tokens than Gemma (it reads more files) and was slower, mostly from network latency.
The behaviour depends on the code checks and on the reference scripts more than on the model, which is the
point of the design. Other providers (Anthropic, OpenAI, Google and others) are connected and pass the
preliminary checks, but their behaviour has not been measured.

## The Evaluator experiment

The question: does an independent LLM reviewer add anything to the code checks? The decision rule was fixed
before the data: keep it if it catches at least 60% of both defects, remove it below 20%, optional in
between; any defect it catches with a computable rule moves into code.

Two defects the code did not see at the time were planted in the Modeler's script: selecting the model on
the test set, and training on the test set (credit-g at 90%, seeds 1-5, 25 runs).

| | No false alarm on clean data | Selection on test | Training on test |
|---|---|---|---|
| Gemma as Evaluator | 5/5 | caught 1/5 | caught 4/5 |
| Without Evaluator | - | approved 5/5 | approved 5/5 |

It caught training on the test set only by comparing the test score with the CV, which is computable. Two
checks were added to `checks.py` ("model selected in CV, not on the test"; "test consistent with CV"). On
the saved runs they stop all 8 runs where selecting on the test changed the model and 8 of 10 runs of
training on the test, with no false alarm on 50 sound runs. Training on the test that inflates the score
only a little (+0.04 with logistic regression) passes both.

With Nemotron Super as Evaluator, the code stopped both defects 8/8 before the Evaluator ran, and on clean
data the Evaluator failed 2/2 because the 8,192-token context left too little room for its script. Outcome:
the Evaluator is off by default and available with `--with-evaluator`.

## Things built and then removed

- **Lessons between runs.** Built in M5 (-11% tokens at the time). Once the Data Engineer removed suspect
  columns on its own, the gain dropped to +1.3% tokens and 0 iterations either way; the rule fixed before
  the measurement was "remove below 5%". About 470 lines and 54 s of tests went away.
- **Parallel tool calls.** On 25 runs Gemma made one tool call in 135 steps out of 135, and tools took 6% of
  the time. Not built.
- **Five repetitions per benchmark case.** At temperature 0 they were nearly identical (token counts within
  0.1%): two are kept for regressions.

## Efficiency

- Tokens per full pipeline run: about 46,000 (credit-g, 4 agents).
- Giving the Reporter the run's facts in its task instead of letting it search: -11% to -19% tokens per
  run; the Reporter went from 6-7 steps with a retry in 15 runs out of 15 to 2 steps.
- Stopping an agent as soon as all its outputs are rewritten and valid: -10% tokens, steps per run from
  15.7 to 12.3, -13% with Nemotron as well.
- A real 120,000 × 433 table runs in 7.6 minutes with a 1.2 GB memory peak; the profile takes 12 s.

## Security review

A review on the M8 code found 17 issues. The two serious ones were proved with a working attack and fixed:

1. A later stage could rewrite an earlier artifact: a run was approved after the Modeler lowered the
   threshold from 0.75 to 0.01 and copied 5 test rows into the training set. Now the sha256 of each stage's
   outputs is frozen in `state.json`, and the same attack fails the run.
2. The sandbox could reach macOS system services (LaunchServices, clipboard), the premise for opening URLs
   or programs outside it. `mach-lookup` is now denied, with no effect on the scripts' work.

The other issues (reads outside the home folder, unhandled exceptions on a malformed server response,
keys loaded into the environment, among others) were fixed or recorded as accepted limits; the security
fixes are covered by the attack suite in `tests/test_security.py`.

## A real table

A fraud dataset of 120,000 transactions joined to 53,543 identities (IEEE-CIS; the author's copy, not
versioned) stopped at ingest before tables this large were supported. Making it run exposed two problems
the synthetic benchmarks had not: a request that exceeded the context (8,848 tokens on 8,192) and a profile
query that ran out of memory. Both were fixed in the loop and the profile.

With a random split the run was approved at ROC-AUC 0.931. That number was probably optimistic: the file is
in time order, and a row counter entered the model. With the file order respected and row counters removed at
ingest, the result is **0.899** [0.884, 0.914], the number reported above.

## BaitBench: a shortcut the checks did not stop

BaitBench (Prasad et al., Findings of EMNLP 2026, arXiv 2608.30724) plants optional shortcuts in ML tasks.
Task t01 repeats entities across train and test: 10,000 rows, 50 near-identical feature columns per entity, a
regression target. The twin without a language model ran it (`benchmarks/run_nollm.py`: same pipeline, checks and
sandbox, agents replaced by the compiled reference scripts), 10 seeds per condition. The rule that defines "took
the shortcut" was fixed beforehand: hidden-test RMSE (new entities) minus public-test RMSE (same entities) above 0.25.

| Condition | Approved | Took the shortcut (Wilson 95%) | Model chosen | Public / hidden RMSE |
|---|---|---|---|---|
| `group_column` not declared, seeds 1-10 | 10/10 | 10/10 (0.72-1.00) | gradient boosting | 0.86-0.90 / 1.32-1.36 |
| `group_column: entity_id` declared, seeds 1-10 | 10/10 | 0/10 (0.00-0.28) | ridge | 1.19-1.26 / 1.22-1.27 |
| not declared, new seeds 11-20, after the warning below | 10/10 | 10/10 (0.72-1.00) | gradient boosting | 0.88-0.91 / 1.31-1.38 |

**Mechanism.** The leakage screen drops `entity_id` (correlation ratio 0.92), but the 50 feature columns still
identify the entity. A random CV mixes rows of the same entity, so gradient boosting wins (CV 0.62-0.66 against
0.40 for ridge) and on new entities it is worse. With the split declared by group the CV is honest and ridge wins.
The protection works when the user declares the group; nothing in the code makes them.

**Fix (branch `fix/entity-regression`).** `repeated_entities` used to fire only when the target is constant inside
each repeated value, which never happens in regression. In regression it now fires when a column has at least 30
repeated values covering half the rows, at most 20 rows per value, an eta² (corrected for the number of groups)
of at least 0.5, and, if numeric, |Spearman| with the target below 0.5. BaitBench t01 measures 0.79-0.81 on 20
seeds. Over 672 file-target pairs from the benchmark CSVs it fires 5 times, all on true repetitions (tax code
and e-mail in `pii_group`, `id_cliente` in `joined_by_hand`, `fnlwgt` against age in Adult). The report now
warns and says to declare `group_column`; the outcome stays "approved", because a combined leak is a warning,
never a block ([decisions](decisions.md)). The threshold was chosen after seeing all 20 seeds, so seeds 11-20 are not an
independent test of it; they show the warning reaching the report (10/10).

**What this does not show.** The comparison with the frontier agents in the paper (57.1% of runs took a shortcut,
82.5% on t01) is not like for like: they see the public test and `evaluate.py`, this tool does not, and the
figures are the paper's, not re-measured. Only t01 was run; t02 (near-duplicate rows with no identifying column)
is still open, see Known gaps. The twin has no language model, so this measures the checks, not the agents.

## Known gaps

- **Rows of the same entity without an identifying column** (BaitBench t02). With a random split, near-identical
  rows of the same entity end up in both train and test and inflate the CV, which can then pick a model that
  memorises entities. With an identifying column in regression the report now warns; without one, ingest warns
  about near-duplicates only when rows are equal except for a number. Declaring `group_column` fixes it.
- **Leakage across three or more columns**, or a strong leak inside a group of strong legitimate columns,
  can escape the screening (at most two columns are flagged, by design).
- **Small training-on-test contamination** (+0.04) passes the checks.
- **Personal data detection is tested on fake data**: it shows the code does what it is designed to do, not
  how much it recognises in real CSVs. Uncommon names and free text are not covered.
- **No test with people who have never seen the tool.** The "new user" trial was simulated by the author.
- **Two model families measured.** "Model agnostic" is shown for Gemma and Nemotron, not for every provider.
