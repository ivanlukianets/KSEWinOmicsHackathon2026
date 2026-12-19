# ADR-0008 — Shrink log2 predictions toward kappa, and stop spending time on block 3

- **Status:** proposed
- **Date:** 2026-12-19
- **Owner:** Stiven (proposing); block 3 belongs to Marko under ADR-0006
- **Affects:** `src/ires/calibration.py` (new), `configs/blend_config.json`, ADR-0004, ADR-0006

## Context

ADR-0004 fixed one **global multiplicative** scale on log2 predictions, shrinking toward
`log2 = 0`. Block 3 pays on RMSE among true actives against `R_hi`, and the constant it is
calibrated against is `kappa_c`, the mean activity of the training actives — not zero. Shrinking
toward the wrong centre leaves RMSE higher than it needs to be.
на
A shared-`s` shrinkage toward the per-cell `kappa_c`

    pred'_c = kappa_c + s * (pred_c - kappa_c)

is invariant on blocks 1, 2 and 4, by the same argument CLAUDE.md gives for the global scale:
blocks 1 and 2 are rank statistics inside one cell type and the map is strictly increasing; block 4
ranks `delta = y_a - y_b`, which the map sends to `s * delta + (kappa_a - kappa_b)(1 - s)`, an
increasing affine function of `delta`. The per-cell **centre** is allowed; the per-cell **scale**
ADR-0004 forbids is still forbidden, and for exactly the reason ADR-0004 gives.

So the lever is free, and the question is only whether it pays. README assigns Marko a
global-scale sweep to "settle block 3", and the known-limitations list projects "~1.7 of 15 on the
benchmark". [EXP-006](../experiments/EXP-006-block3-ceiling.md) measured it.

## Options

| Option | For | Against |
|---|---|---|
| A. Ship the kappa shrinkage and sweep `s` | free on blocks 1, 2, 4; corrects a real mis-centring | measured gain is 0.000 points |
| B. Leave ADR-0004's scale alone and declare block 3 closed at zero | stops spending hours on a block that cannot pay; frees Marko for block 1 | we bank 0 of 15 and must say so out loud |
| C. Chase block 3 with better magnitude modelling | the only route that can actually pay | needs Pearson `r` on hepatocyte actives to rise from 0.468 to ~0.55 for ~1 point; blocks 1 and 2 hold 19 points between them at far better rates |

## Decision

**B, with A kept as a no-cost correction.**

1. `src/ires/calibration.py` lands as the documented, invariance-checked way to rescale log2
   predictions. It is correct and it is free, so there is no reason to carry the wrong centre.
2. Block 3 is **closed at 0.00 / 15.** Nobody sweeps a scale for it again. The ceiling is
   measured, not guessed: with a *perfect per-cell affine* calibration — more than the rules
   allow — the three cell types yield 0.000, 0.000 and 0.036 points. With the shared-`s` form that
   is actually legal, exactly 0.000.
3. The presentation states this as a measured limitation with the number behind it, rather than
   as a projection.

## Consequences

- Marko's "settle block 3" task is finished by this record, at zero. His time moves to block 1,
  where myotubes score 3.02 of 7.
- We accept banking 0 of 15 points. The risk is that the organizers' benchmark actives behave
  differently from ours and block 3 would have paid there — but `R_hi` is *their* constant and is
  **tighter** than ours in all three cell types, so their block 3 is harder, not easier. The error
  is in the safe direction.
- ADR-0004 is not superseded: its finding (one global scale, never per-cell) stands. This record
  corrects the centre it shrinks toward and settles what the lever is worth.

## How we will know if this was wrong

If a future model lifts Pearson `r` among hepatocyte actives above ~0.55, block 3 starts paying
and the sweep becomes worth re-running. `EXP-006` records the exact threshold per cell type, so
the test is one number, not an opinion.
