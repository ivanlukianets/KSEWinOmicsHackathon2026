"""Guards on the resumable structure cache.

The library folds a whole batch and writes once at the end, so an interrupt
costs the lot. `warm_structure_cache` chunks the work and writes atomically
after each chunk. Submission day is the one day nobody can afford to refold
from zero, so the properties that make resuming safe are tested rather than
assumed.

Synthetic sequences throughout: these test the cache mechanics, not the model,
and keeping the fixtures short keeps the suite fast.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ires.features.structure import STRUCTURE_COLUMNS, load_structure_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import warm_structure_cache as W  # noqa: E402


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = random.Random(7)
    return pd.DataFrame(
        {
            "guid": [f"syn{i:03d}" for i in range(12)],
            "sequence": [
                "".join(rng.choice("ACGT") for _ in range(120)) for _ in range(12)
            ],
        }
    )


def test_chunked_matches_the_one_shot_library_path(frame, tmp_path):
    """The whole point: chunking changes when the file is written, nothing else."""
    reference = load_structure_features(frame, cache_path=tmp_path / "one.csv")
    W.warm(frame, tmp_path / "chunked.csv", chunk=5, label="t")
    chunked = load_structure_features(
        frame, cache_path=tmp_path / "chunked.csv", compute_missing=False
    )
    assert np.array_equal(reference, chunked)


def test_an_interrupt_leaves_whole_chunks_and_no_temp_file(frame, tmp_path):
    cache = tmp_path / "crash.csv"
    real = W.compute_structure_features
    calls = {"n": 0}

    def flaky(guids, seqs):
        calls["n"] += 1
        if calls["n"] > 1:
            raise KeyboardInterrupt("simulated Ctrl-C")
        return real(guids, seqs)

    W.compute_structure_features = flaky
    try:
        with pytest.raises(KeyboardInterrupt):
            W.warm(frame, cache, chunk=5, label="t")
    finally:
        W.compute_structure_features = real

    assert len(pd.read_csv(cache)) == 5, "a partial chunk must never be written"
    assert not cache.with_name(cache.name + ".tmp").exists()


def test_resuming_after_an_interrupt_reaches_the_same_answer(frame, tmp_path):
    cache = tmp_path / "resume.csv"
    reference = load_structure_features(frame, cache_path=tmp_path / "one.csv")

    W.warm(frame.head(5), cache, chunk=5, label="t")
    assert len(pd.read_csv(cache)) == 5
    W.warm(frame, cache, chunk=5, label="t")

    resumed = load_structure_features(frame, cache_path=cache, compute_missing=False)
    assert np.array_equal(reference, resumed)


def test_rerunning_a_complete_cache_folds_nothing_and_rewrites_nothing(
    frame, tmp_path
):
    """Idempotence matters because the runbook says to run this before predict."""
    cache = tmp_path / "idem.csv"
    W.warm(frame, cache, chunk=5, label="t")
    before = cache.read_bytes()
    assert W.warm(frame, cache, chunk=5, label="t") == 0
    assert cache.read_bytes() == before


def test_the_cache_schema_is_what_the_library_reads(frame, tmp_path):
    cache = tmp_path / "schema.csv"
    W.warm(frame, cache, chunk=5, label="t")
    assert list(pd.read_csv(cache).columns) == ["guid", *STRUCTURE_COLUMNS]


def test_duplicate_guids_are_folded_once(frame, tmp_path):
    cache = tmp_path / "dup.csv"
    doubled = pd.concat([frame.head(4), frame.head(4)], ignore_index=True)
    assert W.warm(doubled, cache, chunk=5, label="t") == 4
    assert len(pd.read_csv(cache)) == 4
