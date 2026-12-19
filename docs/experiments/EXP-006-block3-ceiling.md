# EXP-006 — Block 3 cannot be bought with calibration: the ceiling is 0.00 / 15

- **Date:** 2026-12-19
- **Author:** Stiven
- **Commit:** 86dab09 (+ `stiven/metric-fit`)
- **Under decision:** ADR-0008 (proposed), ADR-0004, ADR-0006
- **Command:** `python scripts/exp_metric_fit.py shrink`

## Hypothesis

`two_stage` scores RMSE 0.99 / 1.07 / 0.40 among true actives while the constant `kappa` predictor
scores 0.66 / 0.77 / 0.43. Our magnitude head is **71 % and 61 % worse than predicting one number**
in myotubes and T cells, which looks like a scale error rather than a modelling failure. Shrinking
log2 predictions toward `kappa_c` with one shared factor should therefore recover block 3 points
for free, since blocks 1, 2 and 4 are invariant to that map.

## Setup

One 5-fold grouped CV run of `two_stage` (seed 20260101), out-of-fold predictions cached to
`work/oof_two_stage.csv`, then `s` swept **post hoc** over the stored predictions — shrinkage is a
pure post-processing step, so nothing is refitted per `s`. Scored with `ires.scoring.score`.

## Result

### The invariance holds exactly

Across `s` from 0.05 to 2.0, the largest drift in blocks 1, 2 and 4 was **0.00e+00**. The claim in
CLAUDE.md extends to the per-cell centre, as ADR-0008 argues.

### Block 3 stays at zero everywhere

| `s` | total | blk 1 | blk 2 | blk 3 | blk 4 | RMSE mtubes | RMSE tcell | RMSE hepa |
|---|---|---|---|---|---|---|---|---|
| 2.00 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | 1.6562 | 1.8035 | 0.4280 |
| 1.20 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | 1.1135 | 1.2032 | 0.3993 |
| 1.10 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | 1.0518 | 1.1364 | **0.3987** |
| 1.00 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | 0.9925 | 1.0727 | 0.3987 |
| 0.60 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | 0.7879 | 0.8610 | 0.4054 |
| 0.20 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | 0.6709 | 0.7605 | 0.4225 |
| 0.05 | 34.110 | 12.352 | 6.391 | **0.000** | 15.366 | **0.6603** | **0.7591** | 0.4313 |

Shrinkage does what it was supposed to in myotubes and T cells — RMSE falls to the constant's
level, 0.66 and 0.76 — and it is **not enough**: `R_hi` is 0.4911 and 0.6976. In hepatocytes,
the only cell type whose RMSE is near its `R_hi`, shrinking makes things **worse**: its optimum
sits at `s ≈ 1.0–1.1` and bottoms out at 0.3987, above `R_hi = 0.3858`.

### The ceiling, computed rather than swept

For any affine rescaling of a predictor, the best achievable RMSE is `sd · sqrt(1 - r²)` with `r`
the Pearson correlation among true actives. That is an upper bound on what *any* calibration can
do — including the per-cell affine form ADR-0004 forbids:

| cell | n active | sd | Pearson `r` | best RMSE under any affine map | `R_hi` | `r` needed | points |
|---|---|---|---|---|---|---|---|
| mtubes | 207 | 0.6614 | 0.1792 | 0.6507 | 0.4911 | 0.6698 | 0.000 |
| tcell | 300 | 0.7677 | 0.4174 | 0.6976 | 0.6976 | 0.4175 | 0.000 |
| hepa | 895 | 0.4345 | 0.4683 | 0.3839 | 0.3858 | 0.4601 | 0.036 |

**Block 3's ceiling is 0.036 of 15 points, and that is with a calibration the rules do not allow.**
With the legal shared-`s` form it is 0.000. T cells land on the threshold to four decimals, which
is a coincidence worth not over-reading.

## Verdict

**Refuted, and more usefully than expected.** The mis-centring is real and the fix is free, but it
buys nothing. The important result is the ceiling: block 3 is not "a mirage worth ~2" (ADR-0006)
nor "~1.7 on the benchmark" (README known-limitations) — it is **worth 0.00**, and no sweep of any
scale parameter can change that. The global-scale sweep assigned to Marko cannot pay and should
not be run.

Buying block 3 requires Pearson `r` among hepatocyte actives to rise from 0.468 to about 0.55 for
one point. Blocks 1 and 2 hold 19 unearned points between them at far better rates.

## What to try next

1. Update the README known-limitations line from "projected ~1.7" to the measured 0.00 — an
   examiner can check this one.
2. Marko moves to block 1 (myotubes, 3.02 / 7) rather than the scale sweep.
3. The real block 3 lever, if anyone ever wants it, is hepatocyte magnitude accuracy, and the
   threshold to beat is `r > 0.4601`. Everything else about block 3 is settled.
