# Presentation brief — 5 minutes, 15 points

**For Stiven.** Everything here is measured and traceable to a record in `docs/experiments/`. Every
number is the repository's verified figure, not a teammate's local run — if you quote a number that
is not in this file, check it against `docs/results/leaderboard.csv` first.

The brief asks for four things: **architecture, validation, limitations, failure modes.** Limitations
and failure modes are half the ask and the half most teams skip. We have unusually strong material
there, so lean into it rather than apologising.

---

## The one-sentence version

> We predict IRES activity in three cell types from sequence alone, scoring 35.8 of 75 on grouped
> cross-validation; we know exactly which part of the remaining gap is reachable and which is not,
> because we measured both.

---

## Slide 1 — The problem, and the one thing that shapes everything

270 circRNA sequences, three cell types, one number each. The scoring function couples four blocks
through a **single submitted value per sequence and cell type**:

| block | points | what it reads |
|---|---:|---|
| 1 accuracy | 21 | AUPRC — can we tell active from inactive |
| 2 rank | 18 | Spearman **among true actives only** |
| 3 magnitude | 15 | RMSE **among true actives only** |
| 4 discrimination | 21 | Spearman of the **difference between cell types** |

Say this early, because every later finding follows from it: **blocks 1 and 2 read the ordering
within a cell type; block 4 reads the difference between them. One number has to serve both.**

## Slide 2 — Architecture

Two stages per cell type, joined by a logistic gate:

- **Stage 1** — all sequences, "is this active at all" → block 1
- **Stage 2** — true actives only, "how active" → blocks 2 and 3
- **Three separate per-cell heads**, because the cell types disagree: hepatocytes anti-correlate
  with the other two (−0.36, −0.38) while myotubes and T cells correlate at +0.744
- **Features:** k-mers (1–4), 61 ViennaRNA structure features, 5-mer kNN homology transfer,
  cross-cell transfer from T cells into myotubes

Worth one line: **gate parameters, z-score statistics and calibration constants are all frozen from
the training fold.** Before that fix, a prediction depended on which other sequences happened to be
in the same batch. That is the kind of bug that never shows up in a score.

## Slide 3 — Validation, and why the split is the whole story

**1,686 sequences fall into 1,522 identity clusters.** A random split puts near-duplicates on both
sides and inflates everything. We group on cluster, 5 folds, fixed seed, one scoring implementation
that nothing else is allowed to duplicate.

Then the part most teams will not have:

- **Selection bias measured, not assumed.** Picking the best of 8 stage-2 candidates on the same
  out-of-fold predictions you then report is worth **−0.19** — we nested it and know the size.
- A pre-registered acceptance bar, fixed before the run, on one experiment (EXP-011).
- A **shape-matched noise control** on another (EXP-013).

## Slide 4 — Score, honestly

| | points |
|---|---:|
| Block 1 accuracy | 12.98 / 21 |
| Block 2 rank | 7.01 / 18 |
| Block 3 magnitude | **0.00 / 15** |
| Block 4 discrimination | 15.81 / 21 |
| **Total** | **35.80 / 75** |

**Do not hide block 3.** Say it plainly and explain it, because the explanation is a result:
block 3 pays only when RMSE among actives beats a published threshold, and **its ceiling is 0.00,
measured across the whole range of calibration rather than projected** — the myotube optimum
bottoms out at RMSE 0.66 against a 0.49 threshold, hepatocytes get *worse* as you shrink, and even
a per-cell affine calibration yields 0.036 points. Buying block 3 would need Pearson *r* among
hepatocyte actives to rise from 0.468 to about 0.55. We proved the block is closed instead of
assuming it, and stopped spending effort there. *(EXP-017)*

## Slide 5 — The science: structure matters in two cell types and not the third

The strongest finding we have. Two independent measurements agree:

| | activity lost when shuffled | folding z-score (actives) |
|---|---:|---:|
| myotubes | **0.87 log2** | −3.46 |
| T cells | **1.01 log2** | −3.99 |
| hepatocytes | **0.01 log2** | −3.10 vs −3.13 inactive |

Shuffles **preserve dinucleotide composition**, so GC content and k-mer composition cannot explain
it — say that, it closes the obvious objection before it is asked.

**Myotube and T-cell IRES activity depends on evolved secondary structure. Hepatocyte activity does
not.** It is consistent with hepatocytes being the cell type we predict best (ρ 0.506) while
sequence length carries nothing there (−0.04). *(EXP-015, EXP-012)*

## Slide 6 — Limitations and failure modes

Five, each with a number.

**1. One number cannot serve block 1 and block 4 at once.** Demonstrated three separate ways: a
dedicated classifier gained 0.18 on accuracy and lost **4.4** on discrimination; floor-clipping
raised myotube AUPRC 0.507 → 0.529 and collapsed discrimination 15.91 → **13.03** (p = 0.000);
rank-space blending gained 0.33 and paid 1.28. This is a property of the scoring function, not of
our model. *(ADR-0010)*

**2. Deep learning does not help here, and we tried all three ways.**

| approach | result |
|---|---|
| CNN learned from scratch | 20.29 / 75 |
| RNA-FM frozen | 34.12 vs a **33.90 noise control** |
| RNA-FM fine-tuned | 29.28 standalone, **+0.03** blended |

The fine-tuned model is the interesting one: it reached **baseline detection** (AUPRC 0.50 / 0.75 /
0.81) and a **third of baseline ranking** (ρ 0.09 / 0.15 / 0.36). It can find the active sequences
and cannot order them. At n = 1,686 the binding constraint is the data, not the model class.
*(EXP-011, EXP-013, EXP-016)*

**3. Myotube ranking is almost entirely sequence length.** ρ = 0.185, and `len()` alone gives
**0.167**. We are barely beating one number. *(EXP-012)*

**4. Detection in two cell types leans on one virus family.** ~204 of the 207 myotube actives are
Picornaviridae, and every other family is **0.0 %** active there; hepatocytes are the opposite, with
every family 41–86 % active. So block 1 in myotubes and T cells is substantially the question *"is
this a picornaviral IRES?"*. It is not the whole signal — holding family constant, myotube lift is
0.287 against 0.421 overall, so about a third of it is the family axis and the rest is real
within-family discrimination. **A benchmark with a different family mix would move block 1**, and
the honest bound is ~0.9 of the 7 points for that cell type, not a collapse. *(EXP-019)*

> Caveat to state if asked: `family` is inferred rather than sourced. Length and GC separability
> do not depend on that labelling and point the same way.

**5. The largest remaining gap needs information we do not have.** Block 4's shortfall is one pair
— myotubes vs T cells, ρ(Δ) 0.514 against 0.845 and 0.886 for the hepatocyte pairs, worth **+2.89**.
Cause: every feature we have is a function of the sequence alone, so the same sequence hands all
three heads an identical vector; the only thing separating the myotube head from the T-cell head is
labels correlated at +0.744. We built an architecture to exploit that and **lost 2.6 points**. The
fix is cell-type-specific *inputs* — ITAF motif × expression — not a better model. *(EXP-008,
EXP-010, ADR-0008)*

## Slide 7 — Close

> Everything above is reproducible from one command. 16 experiments, 10 decision records, 41 tests,
> every negative result still in the repository with its numbers.

If you have 20 seconds left, the line worth saying: **we can tell you what we cannot predict, and
why, with a number attached to each.** That is the difference between a model and an understanding
of a model.

---

## Q&A preparation

**"Why is block 3 zero?"** Because the threshold is below the achievable RMSE for two of three cell
types. Measured, not assumed — a κ-predictor's RMSE equals the standard deviation of the actives,
and for myotubes the best shrinkage we found bottoms out at 0.66 against a 0.49 threshold.

**"Did you try transformers / foundation models?"** Three ways. Slide 6, item 2.

**"Isn't 35.8 out of 75 low?"** The maximum is not 75. Block 3 contributes ~0 for anyone with this
assay's noise floor, and block 4 is capped by how much two correlated cell types can be told apart.
Our realistic ceiling is ~40–41 and we are at 35.8.

**"How do you know you are not overfitting the validation?"** We measured the selection bias at
−0.19 by nesting the model choice, and one experiment used a bar fixed before the run.

**"What would you do with another week?"** ITAF expression interactions — the one input that
differs per cell type for the same sequence — and external IRES positives. Not another model.

## Numbers that must not be misquoted

| claim | correct figure |
|---|---|
| best out-of-fold | **35.80 / 75** (`two_stage_struct_cc`) |
| previous bests | 35.72 `two_stage_struct_xgb`, 35.66 `two_stage_struct` |
| none of those gaps is significant | cross-cell p = 0.163, XGBoost p = 0.54 |
| bonus | ~3.6 / 9, from the main submission's `rel_hepa` |
| sequences / clusters | 1,686 / 1,522 |
| actives per cell | 207 mtubes, 300 tcell, 895 hepa |

`docs/results/marko_achievements.md` quotes 35.89 / 35.87 / 35.77 — those are one machine's numbers
and read about 0.1 high. **Use the table above.**
