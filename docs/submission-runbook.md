# Submission runbook

Measured, not estimated. Every command below was run end to end against a synthetic 400-row
benchmark shaped like the organizers' file.

## The one number that decides everything

**ViennaRNA folding is the only slow step, and the benchmark can never be cached.**
`load_structure_features` is keyed by `guid`; benchmark guids are new by construction, so every
structure model folds the whole benchmark live, every run.

Measured at **0.75 s/sequence on 2 cores**. It parallelises, so divide by your core count.

| benchmark size | 2 cores | 8 cores |
|---:|---:|---:|
| 200 | 2.5 min | 0.6 min |
| 400 | 5.0 min | 1.3 min |
| 800 | 10.0 min | 2.5 min |
| 1500 | 18.8 min | 4.7 min |
| 3000 | 37.5 min | 9.4 min |

A **cold training cache adds ~21 min on 2 cores** on top of that. The cache is ~1 MB in
git-ignored `work/`, so **it does not travel with a clone** — it must be warmed on the machine
that will run the submission.

## Tonight, not tomorrow

```bash
conda env create -f environment.yml && conda activate ires-hack   # or pip install the pins
python -m pytest tests/ -q                                        # expect 53 passed
python scripts/warm_structure_cache.py                            # ~21 min on 2 cores, once
python scripts/predict.py --model two_stage \
    --input work/fake_benchmark.csv --output /tmp/rehearsal.csv   # proves the path end to end
```

Verify the pins actually took — `lightgbm 4.7`, `xgboost 3.4`, `viennarna 2.8`. A missing booster
does not degrade quietly: `predict.py` **refuses to write** rather than substituting
HistGradientBoosting (the EXP-007 lesson). That is correct, and it means a missing dependency is a
hard stop at 11:00, not a slightly worse score.

## At 11:00

```bash
python scripts/predict.py --model <chosen> \
    --input <organizers' benchmark.csv> --output Submission/submission_<team>.csv
```

Watch for two notes on stderr, both benign and both informative:

- `note: mapped U->T in N RNA-alphabet sequence(s)` — the benchmark came in RNA alphabet. Handled
  at the door; without that fix the ranking would have correlated ~0.74 with the right answer and
  nothing would have raised.
- `note: ignored N blank row(s)` — trailing blank lines in their CSV.

## Measured runtimes, 400 rows, 2 cores, warm cache

| model | wall | needs |
|---|---:|---|
| `two_stage` | **18 s** | sklearn only |
| `two_stage_struct_xgb` | 22 s | lightgbm, xgboost, ViennaRNA |
| `specialist_hepa` (bonus) | 19 s | lightgbm |
| `two_stage_struct` cold cache | ~26 min | as above, plus the fold |

## Decision rule

Fall back to **`two_stage`** — 18 s, sklearn only, no fold — if any of these is true at 11:00:

1. The structure cache is cold and the benchmark is large (cold cache + fold > ~30 min).
2. `predict.py` refuses on a missing booster and the environment cannot be fixed in minutes.
3. Anything at all is unclear with 15 minutes left.

It scores worse on CV. It cannot fail. A banked `two_stage` submission beats a `two_stage_struct`
that did not finish.

## The bonus needs no artefact at all — do not run `specialist_hepa`

Corrected on merge, because the original note here would have caused a scramble on the day.
`BonusTaskDescription.md` says that if no specialised model beats the general one, the hepatocyte
column of the **main submission** is scored for the bonus instead. [EXP-006](experiments/EXP-006-bonus-specialists.md)
measured exactly that on identical folds: the general model wins (3.605 against 3.538 for the
restricted specialist), so we deliberately ship **no** separate bonus file.

So the bonus is not a dependency risk and has no separate path to fail. Submitting the main file
claims it. The one thing that would lose those points is submitting a *worse* hepatocyte column,
which is an argument for the better model rather than against it.

## What has been verified

Deterministic across runs (byte-identical output). Survives, end to end, with valid output:
single-row benchmarks, extra and reordered columns, duplicate sequences under different guids,
20 % `N` bases, sequences at 120 nt and at 2× the training maximum, lowercase, and RNA alphabet.
Trailing whitespace fails loudly, which is the right behaviour. Suite: 53 passed.
