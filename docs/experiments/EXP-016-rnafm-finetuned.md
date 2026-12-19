# EXP-016 — Fine-tuned RNA-FM: the third convergent negative on learned sequence representations

- **Date:** 2026-12-19
- **Author:** Ivan (run by Ivan on Colab, A100)
- **Under decision:** ADR-0010 (which named RNA-LM representations as a lead; EXP-013 closed the
  frozen half, this closes the fine-tuned half)
- **Notebook:** [`notebooks/colab_rnafm_finetune.ipynb`](../../notebooks/colab_rnafm_finetune.ipynb)
- **Commands:** notebook, then
  `python scripts/analyze_blend.py --base two_stage_struct_xgb --other rnafm_finetune`

## Hypothesis

[EXP-013](EXP-013-rna-lm-embeddings.md) froze RNA-FM and pooled it, which asks whether a *generic*
RNA representation happens to contain IRES activity. It does not — frozen embeddings landed on
their own shape-matched noise control.

Fine-tuning asks a different question: whether the encoder can be **moved** to this task. Millions
of sequences of pretraining as a starting point, 1,365 labelled sequences per fold to specialise
it. That is the standard answer to "the representation is wrong", and it was the last untested
form of the idea.

## Setup

`multimolecule/rnafm` (100M, hidden 640), three regression heads on a mean-pooled encoder,
masked MSE so the 88 rows without a hepatocyte reading still train the other two heads. Encoder LR
`1e-5`, head LR `1e-3`, AdamW, 8 epochs max, early stopping with patience 2 on a 15 % **cluster-
grouped** split inside each training fold. Targets standardised with training-fold statistics only.
Repository folds, built by calling `ires.validation.grouped_folds` in the notebook, so the split is
identical by construction.

## Result — refuted

| | total | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|---:|
| `two_stage_struct_cc` (best) | **35.80** | 12.98 | 7.01 | 0.00 | 15.81 |
| `two_stage_struct_xgb` | 35.72 | 12.92 | 7.08 | 0.00 | 15.72 |
| **`rnafm_finetune`, standalone** | **29.28** | 11.90 | 3.62 | 0.00 | 13.76 |

Blended into the tuned pipeline, sweeping the weight: best **+0.03** at `w = 0.20`, and that weight
was chosen on the same out-of-fold predictions the score is read from. The target pair moved
`0.5144 → 0.5153`. Nothing.

## The shape of the failure is the interesting part

It did **not** fail to train. Every check says the run is sound: all five folds present, no NaN,
full prediction spread (sd 2.60 / 2.76 / 0.76), consistent per-fold spread, and it beats a constant
predictor in all three cell types (RMSE 1.46 / 1.41 / 0.93 against 2.71 / 2.81 / 1.10).

What it learned is **detection, not ranking**:

| | AUPRC (fine-tuned) | AUPRC (baseline) | within-active ρ (fine-tuned) | ρ (baseline) |
|---|---:|---:|---:|---:|
| mtubes | 0.4985 | 0.5093 | **0.0926** | 0.1842 |
| tcell | 0.7479 | 0.7678 | **0.1472** | 0.4790 |
| hepa | 0.8147 | 0.8664 | **0.3638** | 0.5048 |

Detection lands within 0.01–0.05 of a pipeline built over months of feature work. Within-active ρ
is **a third of it** on T cells. The model finds which sequences are active and cannot order the
ones that are — exactly the split [EXP-011](EXP-011-cnn-sequence-view.md) found in the CNN.

**Was it stopped too early?** The natural suspicion, and the evidence is against it. Undertraining
depresses detection and ranking together, and collapses predictions toward the fold mean. Here
detection is at baseline and the spread is full. A model three times short on ρ while matching
AUPRC is not a model that needed more epochs; it is a model that has learned what it can see.

## Verdict

**Refuted.** Three independent attempts now agree:

| record | approach | result |
|---|---|---|
| EXP-011 | 1D CNN, representation learned from scratch | 20.29 / 75 |
| EXP-013 | RNA-FM frozen, pooled into stage 2 | 34.12 against a 33.90 noise control |
| **EXP-016** | **RNA-FM fine-tuned end to end** | **29.28 standalone, +0.03 blended** |

From scratch, frozen, and fine-tuned — the three ways to use a learned sequence representation —
and all three land at or below counting k-mers. Combined with
[EXP-012](EXP-012-reparameterisation-is-closed.md)'s finding that `len()` alone supplies 0.167 of
the 0.185 myotube ρ, the reading is that **whole-sequence representations are not where the
remaining signal is**, and that this is a property of the assay and the sample size rather than of
any one model class.

## For the presentation

This is a limitations slide that strengthens the work rather than apologising for it. We did not
skip deep learning; we tried it three ways, pre-registered a bar in one of them, ran a noise
control in another, and reported all three nulls with the numbers. The positive claim that
survives is narrow and defensible: **at n = 1,686 with 207–895 actives per cell type, a tuned
feature pipeline beats every learned representation we could build or borrow.**

## What not to do next

Do not try a fourth model. RiNALMo (650M) is the obvious candidate and
[EXP-013](EXP-013-rna-lm-embeddings.md) already judged it not worth more than ten minutes; after
this result it is not worth that. Each further variant also adds selection bias to a pool already
carrying −0.19. The remaining named information source is ITAF expression interactions
([ADR-0008](../decisions/ADR-0008-itaf-expression-features.md)), which is a different kind of
input, not another way to read the same sequence.
