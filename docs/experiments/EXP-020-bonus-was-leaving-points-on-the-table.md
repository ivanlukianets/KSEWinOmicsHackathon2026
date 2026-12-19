# EXP-020 — The bonus specialist was running with the detector and XGBoost stage 2 switched off

- **Date:** 2026-12-19
- **Author:** Andris
- **Under decision:** none — a settings fix, plus a strengthened compliance test
- **Command:** per-cell `grouped_folds` + `ires.scoring.bonus_score`, 3 seeds, paired

## What was wrong

`specialist()` called `_structure_predict(permitted, test)` with no keyword arguments, so the bonus
ran with `use_xgb=False` and `detector_gamma=0.0` — the structure model's defaults, not the
settings the main task ships. Both measure positive on hepatocytes, the cell type the organizers
named for the bonus.

## Result — hepatocytes, paired over three seeds

| change | gain (of 9) | sd | mean/sd | positive |
|---|---:|---:|---:|---|
| `+ detector_gamma=0.25` | **+0.072** | 0.013 | 5.5 | 3/3 |
| `+ use_xgb=True` | +0.008 | 0.006 | 1.3 | 3/3 |
| **both** | **+0.080** | 0.007 | **11.4** | 3/3 |

The detector is essentially the whole effect; XGBoost stage 2 is noise-sized but free and positive
on every seed. mean/sd of 11.4 is the tightest measurement in the repository — single-cell bonus
scoring carries far less fold noise than the 75-point composite, because there is no block 4 and
no cross-cell term.

Consistent with EXP-015: the detector helps the bonus too, and 0.25 is still the optimum there.
Its cost does not vanish without block 4 — it moves to block 2 — but the trade stays favourable.

## A scale idea that did not work, recorded so nobody repeats it

Blocks 1 and 2 of the bonus are rank statistics, so they are invariant to any positive rescaling —
**verified**: scales of 0.10, 0.25, 0.50 and 1.00 give byte-identical accuracy and rank. Only
magnitude moves, and magnitude is clipped at zero. So re-tuning the output scale for the bonus has
a downside of exactly nothing, which made it look like free points.

It is not. The default `GLOBAL_SCALE = 0.25` is already near-optimal across every plausible
benchmark dispersion:

| benchmark active sd | magnitude at 0.25 | at optimal | gain |
|---:|---:|---:|---:|
| 0.26 | 1.855 | 1.859 | +0.003 |
| 0.30 | 1.461 | 1.463 | +0.002 |
| 0.3858 (`R_hi` bound) | 0.567 | 0.613 | +0.047 |

The quadratic penalty for a 17 % scale error is too small to matter. **Do not spend time here.**

## Worth knowing for expectations

That table also says the bonus magnitude block, which reads **0.000 on cross-validation**, projects
to **0.57–1.86 of 3** on the benchmark — because benchmark actives are tighter than training ones
(`R_hi` 0.3858 against a training spread of 0.4345). So the bonus should land nearer **4.2–5.5 of
9** than the 3.6 that CV reports. Block 3 is not dead for the bonus; it is invisible to CV.

## The compliance test is now stronger

`test_a_specialist_never_sees_another_cell_types_labels` broke on this change — its stub did not
accept keyword arguments. The compliance property was never at risk, but fixing the stub exposed a
real gap: **`cross_cell_w` blends another cell type's stage-2 predictions in, which would use that
cell type's labels — exactly what the bonus rule bars.** The main task may use it; a specialist may
not, and it is one keyword away from being switched on.

The test now asserts `cross_cell_w` is falsy, and the guard was verified by switching it on and
confirming the test fails.

## What to try next

Nothing on the bonus scale. The remaining levers are the same as the main task's — within-active ρ
on hepatocytes, currently ~0.51 — and nothing this weekend has moved it.
