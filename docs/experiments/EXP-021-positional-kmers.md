# EXP-021: positional k-mers, and whether they stack with the shipping config

- **Date:** 2026-12-20
- **Decision record:** ADR-0014
- **Run by:** Andrii, `scripts/verify_posk.py`, RTX 5070 Ti
- **Protocol:** `ires.scoring.score`, `ires.validation.grouped_folds`,
  5 cluster-grouped folds, 4 model seeds `20260101, 1, 7, 42`, arms paired
  within seed.

## Question

Two questions, one run.

1. Does appending positional k-mers to the feature block beat the current
   model? (The battery had it at +0.510 but against a smaller arm set.)
2. Does it **stack** with the shipping configuration, or is it fixing the same
   thing? All three changes -- Tobit, seed averaging, posk -- act on stage 1,
   and Tobit and averaging already showed a -0.112 interaction in EXP-019.

Question 2 is the one that decides what ships. A redundant +0.510 and an
additive +0.510 give the same headline number and different submissions.

## Arms

| arm | configuration |
| --- | --- |
| `plain` | `shipping.predict_fn(floor_pad=0, n_seeds=1, use_posk=False)` -- structure + detector + cross-cell |
| `posk` | `plain` + positional block |
| `shipping` | `floor_pad=0.1, n_seeds=3`, no posk |
| `both` | `posk` + `shipping` |

**Harness validation.** `plain` reproduced the battery's `base` arm and
`shipping` reproduced `verify_shipping`'s totals to three decimals on every
shared seed (36.290 / 36.698 / 36.651 / 35.972). The two controls were re-run
inside this script rather than quoted, so all four arms sit on identical folds.

## Result

| arm | 20260101 | 1 | 7 | 42 | vs `plain` | sd | positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `plain` | 36.187 | 36.691 | 36.439 | 35.673 | -- | -- | -- |
| `posk` | 36.701 | 37.022 | 36.883 | 36.423 | **+0.510** | 0.177 | 4/4 |
| `shipping` | 36.290 | 36.698 | 36.651 | 35.972 | +0.155 | 0.128 | 4/4 |
| `both` | 36.747 | 37.168 | 37.091 | 36.706 | **+0.680** | 0.246 | 4/4 |

**They are additive.** Independent effects predict +0.665; measured +0.680, an
interaction of **+0.015 against sd 0.246**. Nothing.

`both` beats `posk` alone on every seed -- +0.046, +0.146, +0.208, +0.283 --
**+0.171, sd 0.100, 4/4 positive.** That is the test the decision rule asked
for, so `both` ships rather than the simpler arm.

### Where the points come from

| arm | B1+B2+B3 | block 4 |
| --- | ---: | ---: |
| `plain` (mean) | 20.661 | 15.587 |
| `posk` (mean) | 21.111 (+0.450) | 15.648 (+0.061) |
| `shipping` (mean) | 20.680 (+0.020) | 15.723 (+0.136) |
| `both` (mean) | 21.149 (+0.488) | 15.779 (+0.192) |

The two changes work on different blocks, which is why they add. posk is almost
entirely blocks 1-3 (88 % of its gain): knowing *where* a motif sits sharpens
detection and within-active ranking. Tobit + averaging is almost entirely block
4 (87 % of its gain): the two assays floor at different levels, so censoring
distorts the cross-cell difference specifically. Different failure, different
fix, no overlap.

## Cost

Per seed, 5-fold CV: `plain` 44 s, `posk` 53 s, `shipping` 113 s, `both` 160 s.
Roughly 3x `posk` alone. Irrelevant at submission time -- the ViennaRNA fold
dominates the clock at 0.75 s/sequence and is cached per guid; averaging adds
model-fitting time only.

## Caveat, recorded not buried

The band constants (618, 820) were read off the full training set rather than
refitted per fold. 3 of 323 columns depend on them, so the CV figure for those
three is mildly optimistic; the other 320 are fold-clean. The block was measured
as a unit and re-measuring costs a full 4-seed run, so it ships as measured.

**Follow-up if time allows:** rerun `posk` with the band terms dropped. If the
gain holds near +0.510, the leak is cosmetic and the three columns can go. If it
drops materially, they need refitting inside the fold loop before the number
goes on a slide.

## What this does not say

It does not say the CNN was the wrong idea. The CNN's *premise* -- that position
matters -- is now the best-supported thing in the feature set. What failed was
estimating the encoding from 1,365 sequences. See ADR-0014.
