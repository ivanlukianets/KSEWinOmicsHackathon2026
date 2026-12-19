#!/usr/bin/env python3
"""Experiments for ADR-0008 / ADR-0009: fit what the blocks actually score.

    python scripts/exp_metric_fit.py shrink        # ADR-0008, block 3
    python scripts/exp_metric_fit.py rank          # ADR-0009, block 2
    python scripts/exp_metric_fit.py transfer      # ADR-0009, blocks 1-2
    python scripts/exp_metric_fit.py delta         # ADR-0009, block 4

Splits come from `ires.validation.grouped_folds` and every number from
`ires.scoring` -- this script computes no metric of its own. It writes nothing
to the leaderboard; a result that survives gets logged by `run_cv.py` once the
decision record it belongs to is accepted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.calibration import shrink_to_kappa  # noqa: E402
from ires.data import load_train  # noqa: E402
from ires.scoring import CELL_TYPES, Score, score  # noqa: E402
from ires.validation import PredictFn, cross_validate  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work"


def out_of_fold(data: pd.DataFrame, predict_fn: PredictFn,
                cache: str | None = None) -> pd.DataFrame:
    """Pooled out-of-fold predictions, via the one sanctioned CV protocol.

    `cross_validate` returns scores, not predictions, so the fold predictions
    are captured on the way past rather than by reimplementing the loop.
    """
    if cache is not None:
        path = WORK / f"oof_{cache}.csv"
        if path.exists():
            print(f"reusing {path}")
            return pd.read_csv(path)

    captured: list[pd.DataFrame] = []

    def capture(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        predictions = predict_fn(train, test)
        captured.append(predictions)
        return predictions

    cross_validate(data, capture, verbose=True)
    pooled = pd.concat(captured, ignore_index=True)

    if cache is not None:
        WORK.mkdir(parents=True, exist_ok=True)
        pooled.to_csv(WORK / f"oof_{cache}.csv", index=False)
    return pooled


def blocks(result: Score) -> tuple[float, float, float, float, float]:
    return result.total, result.s1, result.s2, result.s3, result.s4


def cmd_shrink(args: argparse.Namespace) -> int:
    """ADR-0008: sweep one shared shrinkage factor, check the invariance."""
    from ires.models import two_stage

    data = load_train()
    oof = out_of_fold(data, two_stage, cache="two_stage")

    print(f"\n{'s':>6} {'total':>7} {'blk1':>7} {'blk2':>7} {'blk3':>7} {'blk4':>7}"
          f"  {'rmse_mt':>8} {'rmse_tc':>8} {'rmse_hp':>8}")
    rows = []
    for s in [2.0, 1.6, 1.4, 1.2, 1.1, 1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05]:
        result = score(data, shrink_to_kappa(oof, s))
        rmse = [result.per_celltype.loc[c, "rmse"] for c in CELL_TYPES]
        total, b1, b2, b3, b4 = blocks(result)
        print(f"{s:6.2f} {total:7.3f} {b1:7.3f} {b2:7.3f} {b3:7.3f} {b4:7.3f}"
              f"  {rmse[0]:8.4f} {rmse[1]:8.4f} {rmse[2]:8.4f}")
        rows.append({"s": s, "total": total, "block1": b1, "block2": b2,
                     "block3": b3, "block4": b4,
                     **{f"rmse_{c}": v for c, v in zip(CELL_TYPES, rmse)}})

    frame = pd.DataFrame(rows)
    base = frame.iloc[0]
    drift = frame[["block1", "block2", "block4"]].sub(
        base[["block1", "block2", "block4"]]).abs().to_numpy().max()
    print(f"\nlargest drift in blocks 1, 2 and 4 across the sweep: {drift:.2e}")
    print("invariance holds" if drift < 1e-9 else "INVARIANCE BROKEN -- stop")

    WORK.mkdir(parents=True, exist_ok=True)
    frame.to_csv(WORK / "exp_shrink.csv", index=False)
    print(f"wrote {WORK / 'exp_shrink.csv'}")
    return 0


def cmd_rank(args: argparse.Namespace) -> int:
    """ADR-0009: stage 2 on rank-normal targets, against the same baseline."""
    from ires.models.rank_two_stage import predict_fn as rank_fn
    from ires.models.two_stage import predict_fn_clustered as baseline_fn

    data = load_train()
    print("=== baseline: two_stage_cw ===")
    base = cross_validate(data, baseline_fn)[0]
    print("\n=== rank-normal stage 2 ===")
    rank = cross_validate(data, rank_fn)[0]

    print(f"\n{'':14}{'block1':>9}{'block2':>9}{'block3':>9}{'block4':>9}{'total':>9}")
    for name, result in (("two_stage_cw", base), ("rank_stage2", rank)):
        total, b1, b2, b3, b4 = blocks(result)
        print(f"{name:14}{b1:9.3f}{b2:9.3f}{b3:9.3f}{b4:9.3f}{total:9.3f}")
    print(f"{'delta':14}{rank.s1 - base.s1:+9.3f}{rank.s2 - base.s2:+9.3f}"
          f"{rank.s3 - base.s3:+9.3f}{rank.s4 - base.s4:+9.3f}"
          f"{rank.total - base.total:+9.3f}")

    print(f"\nwithin-active Spearman (block 2 is paid on this)")
    print(f"{'cell':8}{'baseline':>10}{'rank':>10}{'delta':>9}")
    for cell in CELL_TYPES:
        a = base.per_celltype.loc[cell, "rho"]
        b = rank.per_celltype.loc[cell, "rho"]
        print(f"{cell:8}{a:10.4f}{b:10.4f}{b - a:+9.4f}")
    return 0


def cmd_transfer(args: argparse.Namespace) -> int:
    """ADR-0009: pool myotube and T-cell actives into each other's stage 2."""
    from functools import partial

    from ires.models.rank_two_stage import predict_fn, transfer_factory
    from ires.models.two_stage import predict_fn_clustered as baseline_fn

    data = load_train()
    print("=== baseline: two_stage_cw ===")
    results = {"two_stage_cw": cross_validate(data, baseline_fn)[0]}

    for weight in [0.25, 0.5, 1.0]:
        print(f"\n=== transfer, aux_weight={weight} ===")
        fn = partial(predict_fn, make_cell=transfer_factory(weight))
        results[f"transfer_w{weight}"] = cross_validate(data, fn)[0]

    base = results["two_stage_cw"]
    print(f"\n{'':18}{'block1':>9}{'block2':>9}{'block4':>9}{'total':>9}{'d_total':>9}")
    for name, result in results.items():
        total, b1, b2, _, b4 = blocks(result)
        print(f"{name:18}{b1:9.3f}{b2:9.3f}{b4:9.3f}{total:9.3f}"
              f"{total - base.total:+9.3f}")

    print(f"\nwithin-active Spearman")
    print(f"{'cell':8}" + "".join(f"{n:>18}" for n in results))
    for cell in CELL_TYPES:
        row = "".join(f"{r.per_celltype.loc[cell, 'rho']:18.4f}" for r in results.values())
        print(f"{cell:8}{row}")
    return 0


def cmd_delta(args: argparse.Namespace) -> int:
    """ADR-0009: fit the cell-type difference directly and reconcile to it."""
    from functools import partial

    from ires.models.delta_heads import predict_fn as delta_fn
    from ires.models.two_stage import predict_fn_clustered as baseline_fn

    data = load_train()
    print("=== baseline: two_stage_cw ===")
    results = {"two_stage_cw": cross_validate(data, baseline_fn, verbose=False)[0]}
    print(f"total {results['two_stage_cw'].total:.3f}")

    for lam in [0.25, 0.5, 1.0]:
        print(f"\n=== delta heads, lam={lam} ===")
        result = cross_validate(data, partial(delta_fn, lam=lam), verbose=False)[0]
        results[f"delta_lam{lam}"] = result
        print(f"total {result.total:.3f}")

    base = results["two_stage_cw"]
    print(f"\n{'':18}{'block1':>9}{'block2':>9}{'block4':>9}{'total':>9}{'d_total':>9}")
    for name, result in results.items():
        total, b1, b2, _, b4 = blocks(result)
        print(f"{name:18}{b1:9.3f}{b2:9.3f}{b4:9.3f}{total:9.3f}"
              f"{total - base.total:+9.3f}")
    return 0


def cmd_detector(args: argparse.Namespace) -> int:
    """ADR-0010: a balanced classifier blended into stage 1, checked on four seeds."""
    from functools import partial

    from ires.models.detect_classifier import predict_fn as detector_fn
    from ires.models.two_stage import predict_fn_clustered as baseline_fn
    from ires.validation import SEED

    data = load_train()
    print(f"{'gamma':>7}{'block1':>9}{'block2':>9}{'block4':>9}{'total':>9}{'delta':>9}")
    base = cross_validate(data, baseline_fn, verbose=False)[0]
    print(f"{'base':>7}{base.s1:9.3f}{base.s2:9.3f}{base.s4:9.3f}{base.total:9.3f}"
          f"{0.0:+9.3f}")
    for gamma in [0.25, 0.5, 0.75, 1.0]:
        result = cross_validate(data, partial(detector_fn, gamma=gamma), verbose=False)[0]
        print(f"{gamma:7.2f}{result.s1:9.3f}{result.s2:9.3f}{result.s4:9.3f}"
              f"{result.total:9.3f}{result.total - base.total:+9.3f}")

    print("\npaired across seeds at gamma = 0.25 "
          "(the fold spread is ~1.1, so a single run cannot settle half a point)")
    print(f"{'seed':>10}{'base':>9}{'detector':>10}{'delta':>9}")
    deltas = []
    for seed in (SEED, 1, 7, 42):
        b = cross_validate(data, baseline_fn, seed=seed, verbose=False)[0]
        d = cross_validate(data, partial(detector_fn, gamma=0.25), seed=seed,
                           verbose=False)[0]
        deltas.append(d.total - b.total)
        print(f"{seed:>10}{b.total:9.3f}{d.total:10.3f}{deltas[-1]:+9.3f}")
    print(f"\npaired mean {np.mean(deltas):+.3f}  sd {np.std(deltas, ddof=1):.3f}  "
          f"all positive: {all(d > 0 for d in deltas)}")
    return 0


COMMANDS = {"shrink": cmd_shrink, "rank": cmd_rank, "transfer": cmd_transfer,
            "delta": cmd_delta, "detector": cmd_detector}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    args = parser.parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
