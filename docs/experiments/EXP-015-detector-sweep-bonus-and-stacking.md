# EXP-015 — The detector stacks with cross-cell, γ is safe at 0.15–0.25, and the bonus gain is marginal

- **Date:** 2026-12-19
- **Author:** Andris
- **Commit:** on `claude/test-detector-on-struct`
- **Under decision:** Stiven's detector-head ADR; extends **EXP-014**
- **Command:** paired `cross_validate` / `grouped_folds` + `ires.scoring.bonus_score`; no metric computed here

Three questions left open by EXP-014 and Stiven's EXP-009, run as one series.

## A — Does the detector pay more on the bonus, where there is no block 4?

Hypothesis: the detector's only measured cost was block 4, and the bonus task has no block 4, so
the gain should be larger there. **Wrong.**

Bonus task, hepatocytes, out of 9, mean of 3 seeds:

| γ | total | accuracy | rank | magnitude | vs γ=0 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 3.578 | 2.079 | 1.498 | 0.00 | — |
| **0.25** | **3.650** | 2.203 | 1.448 | 0.00 | **+0.072** |
| 0.50 | 3.616 | 2.248 | 1.368 | 0.00 | +0.038 |
| 0.75 | 3.533 | 2.257 | 1.276 | 0.00 | −0.045 |
| 1.00 | 3.423 | 2.239 | 1.183 | 0.00 | −0.155 |

**The cost does not vanish — it relocates to block 2.** Accuracy rises monotonically with γ
(2.079 → 2.257) while rank falls monotonically (1.498 → 1.183). A classifier fitted on the binary
label sharpens active-against-inactive separation and flattens the ordering *among* actives, which
is exactly what block 2 pays for. Removing block 4 does not remove the trade; it moves it.

γ = 0.25 is the optimum here too, for a different reason than on the main task. The gain is
**+0.072 of 9** — real (3/3 seeds) but marginal, and far smaller than the +0.26 on the main task.

## B — Does the detector stack with cross-cell stacking (`two_stage_struct_cc`, the leaderboard top)?

**Yes, and it is additive.** `cross_cell_w = 0.25`, with and without `detector_gamma = 0.25`:

| seed | cc only | cc + detector | delta |
|---|---:|---:|---:|
| 20260101 | 35.980 | **36.171** | +0.190 |
| 1 | 36.342 | **36.719** | +0.378 |
| 7 | 36.401 | **36.522** | +0.120 |
| 42 | 35.463 | **35.743** | +0.280 |
| 2024 | 36.081 | **36.404** | +0.323 |

**Paired mean +0.258, sd 0.103, five of five positive.** Best single run **36.719**.

The two changes touch the same stage-1/stage-2 ordering, so they could easily have overlapped. They
do not: the detector's gain on top of cross-cell (+0.258) is within noise of its gain without it
(+0.297, EXP-014). **The best measured configuration is now `use_xgb` + `cross_cell_w=0.25` +
`detector_gamma=0.25`.**

## C — Is γ = 0.25 a cliff edge?

No. Paired gain over γ = 0 on the structure model, 3 seeds:

| γ | mean gain | sd | positive |
|---:|---:|---:|---|
| 0.15 | **+0.300** | 0.055 | 3/3 |
| 0.25 | +0.284 | 0.099 | 3/3 |
| 0.35 | +0.098 | 0.155 | 2/3 |

0.15 and 0.25 are indistinguishable — 0.016 apart against sds of 0.055 and 0.099. The curve does
fall off by 0.35. Stiven's "flat between 0.1 and 0.4" is right at the low end and slightly
optimistic at the high end; the usable plateau is about **0.15–0.25**.

**Do not re-tune γ.** 0.15 edges 0.25 by less than a fifth of its own standard deviation, and
switching on that basis is fitting noise. Keep 0.25, which was chosen on a different model and
therefore carries no selection bias here.

## Verdict

Confirmed on all three. The submission candidate should be `use_xgb=True, cross_cell_w=0.25,
detector_gamma=0.25`, measured at **36.17 on the official seed** against 35.98 for the current top.

## What to try next

1. **Marko:** the integration. `detector_gamma` as a parameter on `structure_specialists.predict_fn`,
   the spike deleted, then a leaderboard row via `run_cv.py` so this becomes official rather than
   a branch measurement.
2. **The bonus gain is probably not worth the dependency surface** — +0.072 of 9, against a bonus
   path that already has no sklearn-only fallback (see the submission runbook). Ship the bonus
   without the detector unless Ivan wants the 0.07.
3. Nothing further on γ.
