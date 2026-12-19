# EXP-019 — Myotube and T-cell detection is almost entirely one virus family

- **Date:** 2026-12-19
- **Author:** Stiven
- **Commit:** 86dab09 (+ `stiven/metric-fit`)
- **Under decision:** ADR-0005, ADR-0007 (homology), ADR-0006 (what to work on)
- **Command:** `python scripts/eda_report.py` — writes `work/eda/*.png` and `work/eda/summary.md`

## Hypothesis

Not a model run. Block 1 scores 12.93 of 21 and myotubes contribute 3.02 of 7, and nothing in the
record says *what* the detector is keying on in the two hard cell types. This asks that question
of the data before anyone builds another feature for it.

## Setup

Aggregates only, never rows (CLAUDE.md). Figures and a numeric summary are written to
`work/eda/` — nine PNGs plus `summary.md`. Separability of a single raw column is reported as a
**descriptive rank AUC** (Mann-Whitney U over n₁n₂); it is not a score and must never be reported
as one.

## Result

### Actives outside Picornaviridae are essentially zero in two cell types

| family | n | active % mtubes | active % tcell | active % hepa |
|---|---|---|---|---|
| Picornaviridae | 706 | **28.9** | **42.1** | 41.0 |
| unknown | 594 | 0.5 | 0.5 | 67.4 |
| Flaviviridae | 104 | 0.0 | 0.0 | 49.0 |
| Paramyxoviridae | 24 | 0.0 | 0.0 | 58.3 |
| Hypoviridae | 20 | 0.0 | 0.0 | 70.0 |
| Iflaviridae | 17 | 0.0 | 0.0 | 82.4 |
| Polycipiviridae | 14 | 0.0 | 0.0 | 71.4 |
| Picobirnaviridae | 14 | 0.0 | 0.0 | 85.7 |

About 204 of the 207 myotube actives sit in one family. **Block 1 in myotubes and T cells is
largely the question "is this a picornaviral IRES?"**, not a question about IRES biology in
general. Hepatocytes are the opposite: every family is 41–86 % active, and family tells you little.

### A single raw column already carries most of it

Descriptive rank AUC, 0.5 = nothing:

| column | mtubes | tcell | hepa |
|---|---|---|---|
| length | 0.745 | 0.740 | 0.502 |
| GC fraction | 0.688 | 0.688 | 0.414 |

Myotube and T-cell actives occupy a narrow length band (5–95 % spans 618–820 nt and 617–801 nt
against 327–949 nt for the full set) — the typical length of a picornaviral IRES. In hepatocytes
length is worthless and GC runs *backwards*.

### Supporting structure

- Cross-cell Spearman: mtubes↔tcell **+0.744**, mtubes↔hepa **−0.357**, tcell↔hepa **−0.378**.
- 240 of 1,686 sequences share an identity cluster with at least one other, which is what a random
  split would leak; 1,446 are singletons, largest cluster 17.
- The 88 rows with no hepatocyte measurement are 86 Picornaviridae, mean 767 nt against 597, and
  61.4 % active in myotubes against 9.6 % — the strongest myotube training material we hold.

### How much of block 1 is the family axis?

Scored with `ires.scoring` on subsets of the same out-of-fold predictions. "Lift" is block 1's own
normalisation, `(AUPRC − π) / (1 − π)` — what the 7 points per cell type are paid on:

| subset | cell | n | π | AUPRC | lift |
|---|---|---|---|---|---|
| all | mtubes | 1686 | 0.123 | 0.4922 | **0.421** |
| Picornaviridae only | mtubes | 706 | 0.289 | 0.4931 | **0.287** |
| all | tcell | 1686 | 0.178 | 0.7399 | 0.684 |
| Picornaviridae only | tcell | 706 | 0.421 | 0.7427 | 0.556 |
| all | hepa | 1598 | 0.560 | 0.8504 | 0.660 |
| Picornaviridae only | hepa | 620 | 0.410 | 0.7451 | 0.568 |

Outside Picornaviridae there are **3** myotube actives and 3 T-cell actives in 980 sequences, so
nothing can be measured there — which is itself the finding.

**So the detector is not merely a family detector.** Within the family, where the family label
carries no information at all, myotube lift is 0.287 against 0.421 overall. Roughly a third of
the measured block-1 signal in myotubes is the family axis; the rest is real within-family
discrimination. The same pattern holds in T cells (0.556 within, 0.684 overall).

### The homology buckets are the family split, so one of our talking points is unsafe

README's limitations and Stiven's brief both lead on "performance holds on low-homology
sequences — the real screening regime". Scoring the same out-of-fold predictions by maximum
5-mer cosine similarity to the row's own training fold:

| bucket | n | % Picornaviridae | mtubes lift | tcell lift | hepa lift |
|---|---|---|---|---|---|
| < 0.80 | 1376 | **30.2 %** | 0.428 | 0.635 | 0.651 |
| 0.80–0.90 | 303 | **93.4 %** | 0.181 | 0.414 | 0.628 |
| 0.90–0.95 | 7 | 100 % | — (1 active) | — (1 active) | — (4 actives) |

Performance on low-homology sequences does not merely hold, it is **higher** — which sounds like
a strong generalisation result and is not one. The high-homology bucket is 93 % Picornaviridae
and the low-homology bucket 30 %, so the two buckets are the family split under another name.
Low homology looks easy because it is mostly the across-family question; high homology looks hard
because it is the within-family question measured above.

Nobody should claim low-homology robustness from this table. The defensible version is the
within-family lift of 0.287: it holds the family constant, which is what "generalises beyond the
training set" has to mean here.

## Verdict

**Confirmed with an important qualification.** The confound is real and large, but it is not the
whole signal. Two consequences:

1. **A benchmark with a different family mix would move block 1**, in either direction. Our 12.93
   of 21 is conditional on the organizers' test set resembling ours in composition, which we
   cannot check. The within-family lift above bounds the damage: if their benchmark were entirely
   Picornaviridae, myotube lift would fall from 0.421 to about 0.287, costing roughly 0.9 of the
   7 points for that cell type. That is the honest number to quote, not "block 1 collapses".
2. **It is evidence for reopening homology.** ADR-0007 deferred MMseqs2/BLAST because a learned
   feature beat the kNN trigger on myotubes. This says the signal that matters in myotubes is
   family membership, which an alignment search addresses directly and a 5-mer cosine only
   approximates.

**Caveat, and it is a real one:** `family` is **inferred, not sourced** (CLAUDE.md). The length
and GC separability above do not depend on that labelling and point the same way, but the family
table itself inherits whatever error the inference carries. Before this goes on a slide as a
number, it is worth confirming on one taxonomy-independent proxy.

## What to try next

1. Confirm the confound without the inferred labels — cluster the 5-mer profiles and check that
   myotube actives concentrate in one or two clusters.
2. If confirmed, reopen ADR-0007 for a real homology search aimed at block 1 in myotubes.
3. Carry limitation 1 into the presentation. Measured limitations are what block 5 pays for, and
   this one is measured.
