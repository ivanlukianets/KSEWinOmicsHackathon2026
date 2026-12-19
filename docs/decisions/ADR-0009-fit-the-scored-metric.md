# ADR-0009 — Fit the scored metric, not the label

- **Status:** proposed — **the evidence says reject; a reviewer should flip this to `rejected`**
- **Date:** 2026-12-19
- **Owner:** Stiven (proposing); stage 2 is Andris's, block 4 touches everyone
- **Affects:** `src/ires/models/rank_two_stage.py`, `src/ires/models/delta_heads.py` (both new),
  ADR-0003

## Context

ADR-0003 settled the two-stage shape: detect on all rows, fit magnitude on actives, gate between
them. Both stages minimise squared error on log2 values. No block is scored on squared error on
log2 values:

- block 2 is Spearman among actives — ordering, not values;
- block 4 is Spearman of `log2_a - log2_b` — a quantity the model never fits, only subtracts.

Three changes follow from that mismatch, and [EXP-007](../experiments/EXP-007-fitting-the-scored-metric.md)
measured all three against `two_stage_cw` (34.167), where the per-fold spread is **sd ≈ 1.1–1.4**.

## Options

| Option | For | Against |
|---|---|---|
| A. Rank-normal targets in stage 2 | fits the statistic block 2 pays for | **−0.11 measured**; discards magnitude the trees split on |
| B. Pool myotube and T-cell actives | myotubes have 207 actives; the pair agrees at +0.744 | **−0.13 measured**; the lender loses more than the borrower gains (T-cell ρ 0.458 → 0.403). Asymmetric: **+0.12**, a tenth of the spread |
| C. Direct delta heads + reconciliation | block 4 improves **+0.50** | reconciliation reorders within cells and costs 2.19 on block 2; net **−1.82** |
| D. C, projected back onto the base ordering | blocks 1 and 2 **bit-identical per fold**; mechanism verified | block 4 gain shrinks to **+0.05**; net −0.13 |
| E. Change nothing | nothing is spent on effects smaller than the noise | three plausible ideas stay untested — which is why they were tested |

## Decision

**E.** None of A–D goes into the submission path. Every measured effect is inside the fold spread,
and the largest is a tenth of it.

Two artefacts are kept anyway, because they are correct and cheap to reuse:

1. `delta_heads._isotonic` — the monotone projection that lets any post-processing move block 3 or
   block 4 while leaving blocks 1 and 2 **exactly** unchanged. Verified per fold in EXP-007 and
   pinned in `tests/test_calibration.py`. This generalises the rank-invariance argument from the
   affine case (ADR-0004, ADR-0008) to any rescaling.
2. The negative results themselves. They are written up rather than reverted silently, so nobody
   spends an afternoon rediscovering them, and so the presentation can show that the architecture
   was questioned with measurements rather than defended with reasons.

## Consequences

- ADR-0003 stands unchanged. Stage 2 keeps its squared-error target.
- We accept block 4 at ~15.4 of 21 and stop patching it after the fact. If it is reopened, the
  difference belongs **inside** the architecture — a shared trunk with a loss term on `delta` —
  not in a reconciliation step bolted on afterwards. Expect under half a point either way.
- `rank_two_stage.py` and `delta_heads.py` stay in the tree as the record of what was tried. They
  are not registered in `scripts/predict.py:MODELS` and cannot reach a submission by accident.
- Risk accepted: all four measurements are single 5-fold runs on one seed. An effect of ±0.15 is
  not resolvable that way. The conclusion "none of these is worth more than the noise" is safe;
  the conclusion "each is exactly this many points" is not, and is not claimed.

## How we will know if this was wrong

If a later model lifts myotube within-active ρ well above 0.10, the cross-cell transfer in option
B becomes worth re-testing — the reason it fails now may be that there is no ordering signal in
myotubes to transfer *into*. Likewise, if block 1 improves substantially, the delta heads inherit
cleaner inputs and option D's +0.05 could grow. Both are cheap to re-run:
`python scripts/exp_metric_fit.py transfer | delta`.
