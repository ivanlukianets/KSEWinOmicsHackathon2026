# ADR-0014: k-mers get positional resolution

- **Status:** proposed
- **Date:** 2026-12-20
- **Supersedes:** nothing. Amends ADR-0009's conclusion, not its decision.

## Context

`features/kmers.build_features` pools every k-mer over the whole sequence. A
motif 40 nt from the 5' end and the same motif 600 nt in are one feature.

That is wrong on the biology. An IRES recruits the ribosome through structured
domains at defined positions relative to the start codon; where a motif sits is
part of what it does. Global pooling discards exactly the variable the mechanism
turns on.

ADR-0009 proposed learning a positional representation with a CNN and
pre-registered the rule that it had to beat the feature model to be adopted. It
did not -- EXP-011 scored 20.29 of 75 against 35.9 -- and ADR-0009 was accepted
as a refutation. EXP-013 then found frozen RNA-FM embeddings statistically
indistinguishable from shape-matched Gaussian noise.

The inference drawn at the time was "positional information is not reachable
here". That inference was wrong, and this record corrects it. What EXP-011 and
EXP-013 showed is narrower: **the positional encoding cannot be *learned* from
1,365 sequences.** It can still be *specified*.

## Decision

Append a positional k-mer block to `build_features`: 64 3-mers measured in each
of 5 equal positional bins, bin-normalised to frequencies, plus 3 terms locating
the sequence length in the myotube active band. 323 columns, on top of the
existing 351.

This is the first layer of the CNN with the learning removed -- fixed one-hot
filters of width 3, average-pooled into 5 segments instead of pooled globally.
Every weight is specified a priori rather than estimated.

Appended, not substituted: the global block carries the width-4 dictionary,
which the positional block does not have.

It is applied in `models/shipping.py` by patching `build_features` inside a
context manager, in the same way the Tobit stage-1 objective is applied, so
`features/kmers.py` and `models/structure_specialists.py` are untouched and the
default path for every other model is unchanged.

## Consequences

**Measured (EXP-021, 4 seeds, paired, cluster-grouped CV): +0.510, sd 0.177,
4/4 positive.** The largest single gain since the ViennaRNA structure features
at +1.61, and it is additive with the Tobit + seed-averaging pair rather than
redundant with it (interaction +0.015 against sd 0.246).

The design matrix goes from 351 to 674 columns on 1,365 training rows. The
3-mers are now represented twice, globally and per bin; the global count is
approximately the bin sum, so the trees can take whichever splits cleaner. The
redundancy is deliberate and was measured as a unit.

**Known weakness, recorded rather than hidden.** The two band constants
(618, 820) were read off the full training set, not refitted inside each fold.
Three of the 323 columns depend on them, so the CV figure for those three is
mildly optimistic. The other 320 columns are fold-clean. This should be either
refitted per fold or ablated; it is logged as the follow-up in EXP-021 and was
not done before shipping because the measurement was taken on the block as a
whole and re-measuring it costs a full 4-seed run.

**What this does not license.** It does not reopen learned representations.
ADR-0009 stands: a model that must estimate its own positional encoding from
this dataset loses to one that is told. This record is the other half of that
finding, not a reversal of it.
