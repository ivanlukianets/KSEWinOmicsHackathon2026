# EXP-016 — Seed averaging: small, consistent, and the only "ensemble" left that is not selection

- **Date:** 2026-12-19
- **Author:** Andris
- **Commit:** on `claude/test-detector-on-struct`
- **Under decision:** none — no strategy change; extends EXP-015
- **Command:** paired `cross_validate` over four CV seeds, best config with and without model-seed averaging

## Why this and not more model families

Two ensembling ideas were already closed by measurement, and this records why so nobody reopens them:

- **More estimators on the same features.** EXP-007's XGBoost stage 2 returned `+0.10` (p = 0.54);
  cross-cell `+0.02`. The stage-2 pool is ~15 candidates compared on the same out-of-fold
  predictions, against a measured selection bias of `−0.19` at eight and growing with each
  addition. Adding candidates now costs more in bias than it returns.
- **Averaging the existing pool.** Already measured: the zero-selection all-8 average scores
  `35.25` against `35.77` for the selected best. The members are too correlated to gain from it.

Seed averaging is neither. It introduces **no new candidate and makes no selection**, so it cannot
add bias. And there is real variance to recover: every model in `structure_specialists` is
stochastic — `subsample=0.8`, `colsample_bytree=0.7–0.8`, `max_features="sqrt"` — with
`random_state` pinned to a single value. Fixing one seed throws that variance away rather than
averaging over it.

## Setup

Best configuration from EXP-015: `use_xgb=True, cross_cell_w=0.25, detector_gamma=0.25`.
Three model seeds (`SEED`, `SEED+1009`, `SEED+2018`), predictions averaged **in log2 space** before
the ratio is formed. Paired across four CV seeds; folds identical within each row.

## Result

| CV seed | single seed | average of 3 | delta |
|---|---:|---:|---:|
| 20260101 | 36.171 | **36.233** | +0.062 |
| 1 | 36.719 | **36.797** | +0.078 |
| 7 | 36.522 | **36.590** | +0.068 |
| 42 | 35.743 | **35.923** | +0.180 |

**Paired mean +0.097, sd 0.056, four of four positive.** Discrimination moves with it
(+0.024 to +0.061), so unlike every reparameterisation in EXP-012 nothing is being traded away —
this is variance reduction, not a transfer between blocks.

## Verdict

**Confirmed, and worth taking, with the size stated honestly.** Mean over sd is 1.7, weaker
evidence than the detector's 3.5. But variance reduction is theoretically non-negative, so a
consistent small positive is the expected shape of result rather than a surprise, which is a
reason to trust it more than an equal-sized empirical gain from a new candidate.

Cost: three model fits instead of one. In CV that tripled wall time (170 s → 500 s). **At
submission time it is much cheaper than it looks** — the ViennaRNA fold dominates and is cached per
guid, so averaging adds only model-fitting time, roughly 40 s on top of the fold.

Running total for the configuration, against `two_stage_struct_cc` at 35.98 on the official seed:
detector `+0.26` (EXP-015), seed averaging `+0.10`, giving **36.23**.

## A caution that matters more than the gain

Every number above comes from a pool that has grown all day, and this branch added configurations
to it. EXP-002 found the headline 34.8 was really 34.4 under nested selection. **The figure that
goes in the presentation should be a nested estimate of the final chosen configuration, not 36.23.**
Quoting the out-of-fold number as if it were unbiased repeats the mistake the team has already
measured once.

## What to try next

Nothing further on ensembling. The remaining work is integration — `detector_gamma` as a parameter
on Marko's `structure_specialists.predict_fn`, the spike deleted, a `run_cv.py` row — and a nested
audit of whatever configuration is finally chosen.
