"""Positional k-mer counts: the same k-mer dictionary at bin resolution.

`kmers.build_features` pools every k-mer over the whole sequence, so a motif at
the 5' end and the same motif at the 3' end are one feature. An IRES is not
position-agnostic -- the structured domains that recruit the ribosome sit at
defined places relative to the start codon -- so pooling over the whole molecule
throws away the one thing the biology says matters.

This is a convolution layer with the learning removed: fixed one-hot filters of
width `k`, average-pooled into `n_bins` positional segments instead of pooled
globally. EXP-011 tried to learn the filters and the pooling from 1,365
sequences and scored 20.29 of 75; fixing both a priori is worth +0.510
(EXP-021). The width-4 dictionary stays global, so this block is appended to
`build_features` rather than replacing it.

The three trailing columns are length-band terms, and they carry a caveat --
see `BANDS`.
"""

from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np

N_BINS = 5
K = 3

BANDS = (618.0, 820.0)
"""Myotube active-length band, read off the full training set rather than
refitted per fold. Three of this block's 323 columns depend on it, so the CV
estimate for those three is mildly optimistic. Kept because the block was
measured as a unit; EXP-021 records the ablation."""


def positional_kmers(
    seqs: Sequence[str], n_bins: int = N_BINS, k: int = K
) -> np.ndarray:
    """`n_bins * 4**k` bin-normalised k-mer frequencies, plus 3 length-band terms.

    Frequencies rather than counts, so a short bin and a long bin are
    comparable; k-mers containing anything outside ACGT are dropped, matching
    `kmers.build_features`.
    """
    idx = {"".join(p): i for i, p in enumerate(product("ACGT", repeat=k))}
    out = np.zeros((len(seqs), n_bins * len(idx) + 3), np.float32)
    lo, hi = BANDS
    for r, s in enumerate(seqs):
        n = len(s)
        for b in range(n_bins):
            seg = s[n * b // n_bins : n * (b + 1) // n_bins]
            base = b * len(idx)
            for i in range(len(seg) - k + 1):
                j = idx.get(seg[i : i + k])
                if j is not None:
                    out[r, base + j] += 1.0
            out[r, base : base + len(idx)] /= max(len(seg) - k + 1, 1)
        out[r, -3] = 1.0 if lo <= n <= hi else 0.0
        out[r, -2] = (n - (lo + hi) / 2) / ((hi - lo) / 2)
        out[r, -1] = abs(out[r, -2])
    return out
