# EXP-014 — Stiven's detector head stacks on the structure model, at about 60 % of its size

- **Date:** 2026-12-19
- **Author:** Andris
- **Commit:** on `claude/test-detector-on-struct`
- **Under decision:** Stiven's detector-head ADR (on `stiven/metric-fit`, needs renumbering); amends **ADR-0010**
- **Command:** paired `cross_validate` over four seeds, `two_stage_struct_xgb` with and without the detector at `gamma = 0.25`

## Hypothesis

Stiven measured `+0.477` paired over four seeds for a balanced binary detector blended into stage 1
at `gamma = 0.25`, on `two_stage_cw`. His own "what to try next" asks whether it stacks on
`two_stage_struct`, which already has stronger stage-1 features and is the submission candidate.
If the detector is supplying something the structure features do not, it should stack.

## Setup

`gamma = 0.25` carried over **untuned** — it was selected on `two_stage_cw`'s official seed, so
transferring it without re-tuning is the cleaner test. Detector blended into stage 1 in z-space
exactly as `detect_classifier.DetectorCell.predict` does, then rescaled to stage 1's own mean and
spread so the gate quantiles keep their meaning.

Marko owns `structure_specialists.py`, so it was **not edited**: the measurement runs against a
generated copy with one hook added (a generated copy with one hook; the integration is a separate PR). If this is
adopted, the right end state is a `detector_gamma` parameter on Marko's function and the spike
deleted.

## Result

| seed | baseline | detector | delta | Δ block 1 | Δ block 4 |
|---|---:|---:|---:|---:|---:|
| 20260101 | 35.789 | **36.048** | +0.259 | +0.459 | −0.200 |
| 1 | 36.207 | **36.600** | +0.393 | +0.571 | −0.178 |
| 7 | 36.204 | **36.403** | +0.199 | +0.289 | −0.090 |
| 42 | 35.214 | **35.550** | +0.336 | +0.507 | −0.171 |

**Paired mean +0.297, sd 0.085, four of four positive.** Block 1 gains +0.457 on average, block 4
pays −0.160.

## Verdict

**Confirmed, and it stacks — at about 60 % of its size on the simpler model.**

The block-1 gain transfers almost exactly: `+0.457` here against Stiven's `+0.47`. What differs is
the cost. On `two_stage_cw` block 4 paid `0.01–0.04`; on the structure model it pays `0.09–0.20`.
Net `+0.30` rather than `+0.48`. The structure features already supply part of what the detector
was adding to the gate ordering, so the same block-1 lift now disturbs a better-calibrated set of
cell-type differences.

Small, but it is paired, it is consistent, and `gamma` was not tuned here — mean over sd is 3.5.

## This amends ADR-0010, which was too strong

ADR-0010 lists "a separate classifier for block 1 reconciled into the submitted number" as closed,
citing Marko's `cb_clf_hs` (+0.18 on block 1, −4.4 on block 4). Its stated reopening condition was
*"show a measurement where block 4 does not pay for the gain."*

Strictly, block 4 **does** still pay here — −0.160. But the record's conclusion was that the trade
is always unfavourable, and that is wrong. The error was treating the detector as binary when it is
a continuum: Marko measured the `gamma = 1` end, where this experiment also loses heavily (Stiven's
sweep: −3.78). The optimum is near `gamma = 0.25`, and nobody had looked there.

The mechanism in ADR-0010 survives and is confirmed by the sweep. Its conclusion does not. A
soft blend at low weight buys more block 1 than it costs block 4.

## What to try next

1. **Marko's call**: take the hook as a `detector_gamma` parameter on `structure_specialists.predict_fn`
   and delete the spike. It is a six-line change to his file.
2. **Do not re-tune `gamma` on the structure model.** The gain is 0.3 against a fold spread of
   about 1.0; a sweep would fit noise faster than it would find a better value. If it is tuned at
   all, tune paired across seeds, as Stiven did.
3. Combining with `cross_cell_w = 0.25` (`two_stage_struct_cc`, the current leaderboard top) is
   unmeasured. Both touch stage 1/2 ordering, so they may not be additive.
