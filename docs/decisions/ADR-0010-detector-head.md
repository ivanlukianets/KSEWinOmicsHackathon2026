# ADR-0010 — Blend a dedicated detector into stage 1 at gamma = 0.25

- **Status:** proposed
- **Date:** 2026-12-19
- **Owner:** Stiven (proposing); stage 1 is Andris's, the submission model is Marko's and Ivan's
- **Affects:** `src/ires/models/detect_classifier.py` (new), ADR-0003, the submission model

## Context

ADR-0003 fits stage 1 as a regressor on log2 over all rows. Block 1 scores AUPRC, which depends
only on the ordering of actives against inactives, and 88 % of myotube rows are inactive — so the
loss that trains stage 1 is dominated by sequences block 1 barely weighs.

[EXP-009](../experiments/EXP-009-detector-head.md) blends a balanced-class-weight classifier into
stage 1 in z-space, rescaled back to stage 1's mean and spread so the gate keeps its meaning.
Unlike the three changes ADR-0009 rejected, this one survives a paired seed check:
**+0.477 mean, sd 0.049, four of four seeds positive**, and **+0.481** on the three seeds that
`gamma` was not chosen on.

## Options

| Option | For | Against |
|---|---|---|
| A. `gamma = 0.25` | +0.48 paired, almost all in block 1; costs 0.01–0.04 on block 4 | one more moving part in the submission path |
| B. Larger `gamma` | block 1 keeps rising to 13.01 at `gamma = 0.75` | block 4 falls faster: −1.5 at 0.75, −3.8 at 1.0 |
| C. Replace stage 1 with the classifier | simplest story | −3.8; the detector's ordering is not the ordering block 4 needs |
| D. Nothing | zero risk | leaves half a point on a 75-point board where nothing else has moved |

## Decision

**A.** Blend the detector at `gamma = 0.25`.

The value is **not** tuned further. The curve between 0.1 and 0.4 is flat, the seed-to-seed
spread of the gain is 0.049, and tuning one more parameter on out-of-fold predictions is how
EXP-002 ended up 0.4 points optimistic. If anyone does tune it, tune it paired across seeds and
say so.

## Consequences

- Stage 1 gains a second model per cell type. Fit cost rises by roughly a third; still well under
  a minute per fold, so nothing about the submission-day runbook changes.
- **This has only been measured on `two_stage_cw`.** The submission candidate is
  `two_stage_struct`, which already has stronger stage-1 features, and the gain may not stack.
  Marko holds the ViennaRNA cache; this is his re-run to make, and the decision should not be
  accepted for the submission path until he has made it.
- Not registered in `scripts/predict.py:MODELS`. It cannot reach a submission until Ivan puts it
  there deliberately.
- Risk accepted: block 4 loses a consistent 0.01–0.04. That is real and it is one tenth of the
  block-1 gain, but it is the same trade that kills every larger `gamma`, so it should be watched
  rather than ignored.

## How we will know if this was wrong

If the re-run on `two_stage_struct` shows the gain is not additive — struct's stage 1 already
reaching the same ordering — then this buys nothing on the model we actually ship, and it should
be dropped rather than carried for the sake of a number measured on a weaker baseline. One run
answers it.
