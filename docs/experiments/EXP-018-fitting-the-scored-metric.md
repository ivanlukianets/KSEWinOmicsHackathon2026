# EXP-018 — Three ways to fit the metric instead of the label, all refuted

- **Date:** 2026-12-19
- **Author:** Stiven
- **Commit:** 86dab09 (+ `stiven/metric-fit`)
- **Under decision:** ADR-0012 (proposed)
- **Command:** `python scripts/exp_metric_fit.py rank | transfer | delta`

## Hypothesis

`two_stage` is trained on squared error over log2 values, but no block is scored on squared error
over log2 values. Three mismatches, each with an obvious fix:

1. **Block 2** scores Spearman among actives; stage 2 minimises squared error on 207–300 rows,
   where the tail sets the fit. → fit stage 2 on rank-normal targets.
2. **Myotubes** have 207 actives and agree with T cells at Spearman +0.744. → pool the two cell
   types' actives in stage 2, down-weighting the borrowed rows.
3. **Block 4** ranks `log2_a - log2_b`, which `two_stage` never models — it subtracts two
   independent heads, so the scored quantity carries both heads' noise. → fit the difference
   directly and reconcile the three predictions against it.

## Setup

Baseline is `two_stage_cw` (ADR-0005's cluster-wise kNN variant), 5-fold grouped CV, seed
20260101, scored by `ires.scoring`. Per-fold spread on this baseline is **sd ≈ 1.1–1.4 points**,
which is the bar any claimed gain has to clear. Andris's `src/ires/models/two_stage.py` is not
edited; the variants live in `src/ires/models/rank_two_stage.py` and `delta_heads.py` and import
from it.

## Result

| Variant | Block 1 | Block 2 | Block 4 | Total | vs baseline |
|---|---|---|---|---|---|
| `two_stage_cw` (baseline) | 12.327 | 6.398 | 15.442 | **34.167** | — |
| Rank-normal stage 2 | 12.347 | 6.236 | 15.473 | 34.057 | −0.111 |
| Transfer, both ways, w = 0.25 | 12.311 | 6.175 | 15.548 | 34.034 | −0.134 |
| Transfer, both ways, w = 0.5 | 12.270 | 6.049 | 15.586 | 33.905 | −0.262 |
| Transfer, into myotubes only, w = 0.25 | 12.376 | 6.419 | 15.492 | 34.287 | +0.120 |
| Delta heads, λ = 0.25 | 12.200 | 4.206 | **15.939** | 32.345 | −1.822 |
| Delta heads + monotone, λ = 1.0 | 12.407 | 6.134 | 15.529 | 34.069 | −0.098 |

Within-active Spearman, which block 2 is paid on:

| cell | baseline | rank target | transfer w = 0.5 |
|---|---|---|---|
| mtubes | 0.0923 | 0.0943 | 0.0893 |
| tcell | 0.4581 | 0.4358 | 0.4030 |
| hepa | 0.5159 | 0.5094 | 0.5159 |

### 1. Rank targets: no

The rank transform costs 0.16 on block 2 rather than gaining. A squared-error GBM already
estimates a conditional mean whose *ordering* is close to the rank ordering, and flattening the
target to rank-normal scores throws away magnitude information the trees were using to split.

### 2. Transfer: no

Pooling hurts the cell type that lends. T cells have 300 actives and lose 0.055 Spearman when
diluted with 207 myotube rows; myotubes gain 0.004, which is noise. Keeping T cells untouched and
letting only myotubes borrow gives **+0.12 total** — a tenth of the fold spread. The +0.744
correlation between the two cell types is real but it is a correlation over *all* sequences,
driven by which sequences are active at all; within the actives, where block 2 is scored, the two
orderings are not interchangeable.

### 3. Delta heads: the signal is real, the price is higher

Fitting the difference directly **does** improve block 4: +0.497 at λ = 0.25. Reconciling the
three predictions against those differences then costs 2.19 points on block 2, because moving a
prediction to satisfy a difference reorders it within its own cell type.

Blocks 1 and 2 only care about the *order* within a cell type, never the spacing — and spacing is
exactly what block 4 ranks. So the reconciliation was redone as an **isotonic projection** back
onto the base model's ordering, with a 1e-9 slope added to break the ties isotonic regression
creates. Per fold, that is exactly as advertised:

| fold | block 1 base / delta | block 2 base / delta | block 4 base / delta |
|---|---|---|---|
| 1 | 13.385 / 13.385 | 5.952 / 5.952 | 15.458 / 15.247 |
| 2 | 12.466 / 12.466 | 6.624 / 6.624 | 15.881 / 16.015 |
| 3 | 12.158 / 12.158 | 7.447 / 7.447 | 15.594 / 15.977 |
| 4 | 13.410 / 13.410 | 8.414 / 8.414 | 15.036 / 14.959 |
| 5 | 12.043 / 12.043 | 5.079 / 5.079 | 15.354 / 15.392 |

**Blocks 1 and 2 are identical in every fold.** Block 4 moves by ±0.2 and averages **+0.053** —
and the per-fold total still falls by 0.134, because the rescaling gives up the small block 3
credit the base model earns in some folds. The mechanism works; the signal it carries is too
small to pay for itself.

Note the pooled out-of-fold number understates all of this: the isotonic map is fitted per fold,
so pooling five differently-rescaled folds breaks the very ordering the projection preserves.
**Batch-dependent post-processing has to be read per fold, not pooled** — the same hazard EXP-005
addressed by freezing the struct model's gate statistics.

## Verdict

**All three refuted.** The largest effect in the table, +0.12, is a tenth of the fold spread.
Nothing here should be merged into the submission path.

Two by-products are worth keeping:

- **The monotone-projection trick is sound and reusable.** Any future post-processing that wants
  to move block 3 or block 4 can be projected onto the base ordering and leave blocks 1 and 2
  bit-identical. Pinned in `tests/test_calibration.py`.
- **Block 4 responds to direct difference modelling** (+0.50 before reconciliation costs). A model
  that predicts differences *natively*, rather than one that patches three independent heads
  afterwards, is the version of this idea that was not tested here.

## What to try next

1. Nothing further on rank targets or cross-cell pooling — both lines are exhausted.
2. If anyone picks up block 4 again, build the difference into the architecture (a shared trunk
   with three heads and a loss term on `delta`), rather than reconciling afterwards. Expect the
   ceiling to be around half a point, so do it only after block 1.
3. Block 1 on myotubes (3.02 of 7) remains the largest untouched upside, and
   [EXP-019](EXP-019-family-confound.md) says what is actually driving it.
