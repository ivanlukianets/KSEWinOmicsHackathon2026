# EXP-020 — A dedicated detector in stage 1: +0.48, and it holds across seeds

- **Date:** 2026-12-19
- **Author:** Stiven
- **Commit:** 86dab09 (+ `stiven/metric-fit`)
- **Under decision:** ADR-0013 (proposed), ADR-0003
- **Command:** `python scripts/exp_metric_fit.py detector`

## Hypothesis

Block 1 is AUPRC — it pays only for ranking actives above inactives. Stage 1 answers it with a
regressor on log2 over every row, and 88 % of myotube rows are inactive, so the squared loss is
set by sequences block 1 barely cares about. A classifier fitted on the binary label with
balanced class weights optimises the ordering block 1 is actually scored on.

## Setup

`DetectorCell` (`src/ires/models/detect_classifier.py`) is `TwoStageCell` with a
`HistGradientBoostingClassifier` (balanced class weights, same depth and regularisation as stage
1) blended into stage 1 in z-space at weight `gamma`, then rescaled to stage 1's own mean and
spread so the gate quantiles in `blend` keep their meaning. Each cell type uses only its own
labels. Baseline is `two_stage_cw`; Andris's file is not edited.

## Result

### Sweep, official seed 20260101

| `gamma` | Block 1 | Block 2 | Block 4 | Total | vs baseline |
|---|---|---|---|---|---|
| baseline | 12.327 | 6.398 | 15.442 | 34.167 | — |
| **0.25** | **12.800** | 6.426 | 15.406 | **34.632** | **+0.465** |
| 0.50 | 12.990 | 6.276 | 14.859 | 34.126 | −0.042 |
| 0.75 | 13.013 | 6.046 | 13.591 | 32.650 | −1.517 |
| 1.00 | 12.947 | 5.758 | 11.678 | 30.383 | −3.784 |

Block 1 keeps improving past `gamma = 0.25` and block 4 falls faster, so the optimum is early.
Pushed to `gamma = 1` — the detector alone — the model gives up 3.8 points: detection and
cell-type discrimination are not the same ordering, and block 4 is worth as much as block 1.

### Where the gain comes from — not where it was expected

| AUPRC | mtubes | tcell | hepa |
|---|---|---|---|
| baseline | 0.4859 | 0.7430 | 0.8503 |
| `gamma = 0.25` | 0.4879 | **0.7574** | **0.8713** |

**Myotubes do not move.** The cell type the idea was aimed at gains 0.002; hepatocytes and T
cells gain 0.021 and 0.014. Whatever limits myotube detection, it is not the loss function.

### Paired seed check

A single 5-fold run cannot resolve half a point against a fold spread of 1.1, so the comparison
was repeated on three further seeds. Folds are identical within each row, so this is paired:

| seed | baseline | detector | delta | Δ block 1 | Δ block 4 |
|---|---|---|---|---|---|
| 20260101 | 34.167 | 34.632 | **+0.465** | +0.473 | −0.036 |
| 1 | 34.468 | 34.880 | **+0.413** | +0.392 | −0.011 |
| 7 | 34.984 | 35.502 | **+0.518** | +0.505 | −0.023 |
| 42 | 34.876 | 35.388 | **+0.512** | +0.499 | −0.033 |

**Paired mean +0.477, sd 0.049, four of four positive.** `gamma = 0.25` was chosen on the
official seed, so that row carries selection bias; the three seeds it was *not* chosen on average
**+0.481**, which is the number to quote.

## Verdict

**Confirmed.** The first change in EXP-017 to EXP-020 that survives a robustness check. The
effect is small but it is consistent: every seed, almost entirely in block 1, costing a stable
0.01–0.04 on block 4.

It also reframes the myotube problem. ADR-0007 and the README both treat myotube detection as a
modelling gap to be closed with a better feature or a better loss. This is the second measurement
pointing elsewhere: the rank objective did not help it (EXP-018), the classifier does not help
it, and [EXP-019](EXP-019-family-confound.md) shows within-family lift there is 0.287 against
0.421 overall. The ceiling in myotubes looks like a property of the labels, not of the loss.

## What to try next

1. **Re-run on `two_stage_struct`**, which is the submission candidate and already has stronger
   stage-1 features. The gain here is on `two_stage_cw`; whether it stacks on the structure model
   is unmeasured, and that is Marko's call and his ViennaRNA cache. If it stacks, the headline
   moves from 35.77 to roughly 36.2.
2. Do not tune `gamma` further on one seed. If it is tuned at all, tune it paired across seeds —
   the curve between 0.1 and 0.4 is flat enough that the risk of fitting noise is larger than the
   prize.
3. Myotube detection should not get another loss-function attempt. The next honest option there
   is a real homology search (ADR-0007), aimed at the family axis EXP-019 measured.
