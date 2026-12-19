# EXP-019 — Tobit and seed averaging are redundant; shipping both anyway, for a reason CV cannot see

- **Date:** 2026-12-19
- **Author:** Andris
- **Under decision:** none yet — proposes the submission configuration
- **Command:** `python scripts/verify_shipping.py`

## Question

EXP-018 measured a Tobit stage-1 objective at +0.143 and EXP-016 measured 3-seed averaging at
+0.097, each against the same base. **Neither was measured against the other.** They could be
additive, redundant, or interfering, and nothing should ship until that is known.

## Result — four arms, paired on identical folds, four seeds

| arm | mean | sd | mean/sd | positive | CV wall |
|---|---:|---:|---:|---|---:|
| `tobit` | +0.143 | 0.097 | 1.47 | 4/4 | 35 s |
| `avg` | +0.124 | 0.086 | 1.44 | 4/4 | 107 s |
| `shipping` (both) | **+0.155** | 0.128 | 1.21 | 4/4 | 103 s |

Additive would predict **+0.268**; measured **+0.155**, an interaction of **−0.112**. They are
substantially redundant — both stabilise stage 1, so they correct much the same noise.

And the margin of the combination over Tobit alone is not a measurement:

| seed | tobit | shipping | diff |
|---|---:|---:|---:|
| 20260101 | 36.319 | 36.290 | −0.029 |
| 1 | 36.713 | 36.698 | −0.015 |
| 7 | 36.602 | 36.651 | +0.049 |
| 42 | 35.929 | 35.972 | +0.043 |

**+0.012, sd 0.038, 2/4 positive.** Choosing the combination because it scored higher would be
selecting on noise, which this repository has already measured at −0.19.

## Decision: ship both, for a reason the table cannot show

Cross-validation measures a **mean over folds**. The submission is a **single draw**. With one
model seed the submitted file is whatever `random_state = 20260101` happens to give on that
particular benchmark; averaging three narrows the spread of that one realisation by roughly 1/√3.
No CV mean can see this, which is why the comparison above is the wrong instrument for the choice.

It is also consistent with how this team already decides: ADR-0006 banked dependency-free
`two_stage` over a better-scoring model specifically to protect the one shot that counts.

The +0.012 is noise and is **not** the reason. Variance of the realised score is.

## Safety, since this mutates a module global

`shipping.predict_fn` swaps `structure_specialists.SEED` and the stage-1 factories inside context
managers. Verified:

- two consecutive runs agree to **2.2e-16** — summation order in the average, not non-determinism;
  every other model is bit-identical;
- `SEED` and the stage-1 factories are restored after a normal run **and after a forced failure**;
- both are now regression-tested in `tests/test_submission.py`;
- `floor_pad=0, n_seeds=1` reproduces **`structure_specialists.predict_fn(use_xgb=True,
  cross_cell_w=0.25, detector_gamma=0.25)`** bit-for-bit — verified, max diff 0.00e+00. That is
  the `base` arm, so it runs through the same code path as the shipping arm.
  It is **not** `two_stage_struct_cc`, which is a different model (`use_xgb=False`,
  `detector_gamma=0`); those differ by 0.308 on a 50-row sample, as they should.

Dry run, 400 rows, warm structure cache, 2 cores: **104 s**, output finite and strictly positive,
schema matching the template. The ViennaRNA fold is unchanged and still dominates on a real
benchmark — see the submission runbook for that timing.

## Caveat for the presentation

Four arms were compared on the same folds here, on top of a pool that grew all weekend. The
headline should be a **nested** estimate, not 36.3.
