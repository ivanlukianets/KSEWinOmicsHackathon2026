# EXP-018 — A Tobit likelihood buys +0.14, and it buys it in block 4, not where it was aimed

- **Date:** 2026-12-19
- **Author:** Andris (idea and implementation), run by Andrii on local hardware
- **Under decision:** none yet — a proposal
- **Command:** `python scripts/exp_censored_likelihood.py` (3 configs + base, 4 seeds, paired)

## Hypothesis

Myotube activity is left-censored: 15 % of values sit within 0.3 log2 of the floor (−7.33), 4 % for
T cells, 0 % for hepatocytes. Squared error treats those as exact measurements and spends capacity
on distinctions that do not exist, which should cost blocks 2 and 3 — the measurable range.

**That hypothesis was wrong**, and the experiment is more interesting for it.

## Setup

Tobit (left-censored) negative log-likelihood as a custom LightGBM objective at **stage 1 only** —
stage 2 is fitted on actives, nowhere near the floor. Hepatocytes have no censored rows, so the
objective reduces to squared error there with no special-casing. Ships with a gradient self-test on
synthetic censored data.

`floor_pad` sets which rows count as below detection. `sigma` is held fixed because it is
effectively not a tunable: Newton boosting sets a leaf to −Σg/Σh and the uncensored part carries
1/σ² in both, so it cancels exactly — verified directly, scaling gradient and hessian 9× gives
bit-identical models.

## Result

Paired over four seeds, against `use_xgb=True, cross_cell_w=0.25, detector_gamma=0.25`:

| config | censored rows (mtubes) | Δ total | Δ blocks 1+2+3 | Δ block 4 | positive |
|---|---:|---:|---:|---:|---|
| `tobit_p0.1` | 5.3 % | **+0.143** (sd 0.097) | +0.010 | **+0.133** | **4/4** |
| `tobit_p0.3` | 14.8 % | −0.116 (sd 0.063) | −0.036 | −0.080 | 0/4 |
| `tobit_p0.5` | 17.4 % | −0.423 (sd 0.159) | −0.094 | −0.329 | 0/4 |

**Monotone in `floor_pad` across all three levels, in both block groups.** A single config winning
on four seeds could be selection; a clean dose–response across three levels is much harder to get
by chance, and it is the main reason to believe this.

## Verdict

**Confirmed, small, and for a different reason than proposed.**

93 % of the gain is block 4, which is where the idea was *not* aimed. The likely mechanism:
**the two assays bottom out at different levels** — myotubes at −7.33, T cells at −8.49. Squared
error fits those floors as if they were measurements, so for every floored sequence the predicted
myotube-minus-T-cell difference is partly set by where each assay happened to stop rather than by
biology. Block 4 is scored over all 1,686 sequences and 15 % of myotube rows are floored, so that
artefact goes straight into the delta ranking. Declining to fit the floor removes it.

The dose–response fits that story exactly: at 0.1 you catch the pile-up and drop the artefact; at
0.3 and 0.5 you start declaring real measurements unmeasurable and throw away signal with it.

This is the first thing all weekend to move block 4, and it does so by removing an assay artefact
rather than by modelling anything new.

## Recommendation: record it, do not ship it tonight

+0.143 at mean/sd = 1.5, against the detector's +0.26 at 3.5. Taking it means a custom LightGBM
objective inside `structure_specialists`, at 22:00, with a 45-minute submission window in the
morning. That is a poor risk for a tenth of a point. **Marko's call**, but the honest comparison is
that the detector earned its integration and this does not.

`tobit_p0.1` was also the best of three configs on the same folds, so some of +0.143 is selection.
The monotone trend argues it is not all of it.

## What to try next

If anyone does pursue it, the cheap falsification is `floor_pad=0.05`: it should land *between*
base and 0.1, since as the pad shrinks fewer rows are censored and the objective tends to squared
error. If it does not, the mechanism above is wrong.

A better use of the finding may be diagnostic rather than modelling: if cell-type-specific assay
floors are contaminating block 4, that is worth a sentence in the presentation regardless of
whether the Tobit objective ships.
