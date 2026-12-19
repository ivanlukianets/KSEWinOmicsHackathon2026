# EXP-017 — Learning-to-rank objectives lose, and the reason is a metric mismatch

- **Date:** 2026-12-19
- **Author:** Andris (idea), run by Andrii on local hardware
- **Under decision:** none — a proposal that did not survive
- **Command:** `python scripts/exp_rank_objective.py` (4 configs + base, 4 seeds, paired)

## Hypothesis

54 of the 75 points are rank statistics, yet every learner is fitted with pointwise squared error,
which estimates a conditional mean and yields an ordering only as a by-product. LightGBM
`lambdarank` and XGBoost `rank:pairwise` optimise ordering directly, so swapping the objective
should raise blocks 1 and 2 without touching block 4's value scale.

Distinct from EXP-007, which transformed the *target* and kept the squared loss. This changed the
loss and left the target alone. Query groups were matched to the scored populations: one query over
all measured rows for stage 1 (block 1's AUPRC population), one over the actives for stage 2
(block 2's Spearman population).

## Result

Base `use_xgb=True, cross_cell_w=0.25, detector_gamma=0.25`. Paired over four seeds:

| config | mean | sd | positive |
|---|---:|---:|---|
| `s2_lgb` — lambdarank at stage 2 | **−0.415** | 0.155 | 0/4 |
| `s2_xgb` — rank:pairwise at stage 2 | **−1.933** | 0.115 | 0/4 |
| `s1_lgb` — lambdarank at stage 1 | **−0.791** | 0.312 | 0/4 |
| `s1s2_lgb` — both | **−1.241** | 0.376 | 0/4 |

Sixteen of sixteen runs below base. The sds are small, so this is not fold noise.

Where each one loses is the informative part:

| config | Δ blocks 1+2+3 | Δ block 4 |
|---|---:|---:|
| `s2_lgb` | −0.53 | **−0.00** |
| `s1_lgb` | −0.18 | **−0.73** |

Stage-2 ranking leaves block 4 untouched and loses everything on the blocks it was aimed at.
Stage-1 ranking does the opposite: it barely moves blocks 1–3 and damages block 4.

## Verdict

**Refuted.** Two mechanisms, both of which should have been predicted:

1. **The objective optimises the wrong rank metric.** LambdaRank optimises NDCG, which is
   *top-weighted* — it cares far more about the head of the list than the tail. Block 2 is
   Spearman, which weights every rank equally. Optimising a top-heavy surrogate when scored on a
   uniform one is a mismatch, and it is the most likely reason stage-2 ranking loses on exactly
   the block it targeted. This is a flaw in the idea, not in the implementation.
2. **Ranking objectives need ordinal grades, and binning destroys ordering.** The target was
   quantile-binned into 32 grades. With 207 myotube actives that is about six per bin, all tied —
   the fine-grained ordering Spearman rewards is thrown away before the model ever sees it.
   Squared error uses the exact value and keeps it.

Stage 1's block-4 damage is the ADR-0010 mechanism again: a ranking objective reorders stage 1
without regard to cell-type differences, and block 4 pays.

Together with EXP-007 this closes rank-flavoured objectives from two directions — transform the
target, or change the loss. Neither helps. **The plain squared-error conditional mean is a better
ranker here than an objective built to rank**, because the available ranking objectives optimise a
different ordering metric than the one being scored.

## What to try next

Nothing further on ranking objectives. A uniformly-weighted pairwise loss would match Spearman
better in principle, but neither library offers one off the shelf, and the binning problem remains.

## Side finding: the pipeline is not bit-reproducible across machines

Base scores, same seeds, same code:

| seed | this container (2 cores) | Andrii's machine |
|---|---:|---:|
| 20260101 | 36.171 | 36.187 |
| 1 | 36.719 | 36.691 |
| 7 | 36.522 | 36.439 |
| 42 | 35.743 | 35.673 |

Up to **0.083** apart. Small, but `scripts/predict.py` states "the same input gives the same output
on any machine", and that is not quite true — LightGBM and XGBoost histogram construction depends
on thread count. Not a risk to the submission, which is produced once on one machine, but the
reproducibility claim in the README should say *same machine and thread count* rather than
*any machine*.
