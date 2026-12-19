# EXP-014 — Cross-cell `tcell → mtubes` transfer, plus Stage 1 floor-clipping & Stage 2 rank-target negative results

- **Date:** 2026-12-19
- **Author:** Marko
- **Under decision:** ADR-0001, ADR-0003, ADR-0004, ADR-0005, ADR-0006, ADR-0007
- **Command:** `python scripts/run_cv.py --model two_stage_struct_cc --note "EXP-014: cross-cell tcell->mtubes Stage 2 blend (w=0.25, main task only)"`

## Hypothesis

Three fast zero-folding experiments targeting our weakest cell type (`mtubes`, `AUPRC 0.50`, `ρ = 0.19`):

1. **Cross-cell stacking (`tcell → mtubes` Stage 2, main 75-pt task only):** `mtubes` and `tcell` correlate at **`+0.744`**, while `mtubes` only has 207 actives (~165 per training fold). Blending `tcell`'s stronger Stage 2 prediction into `mtubes` should transfer signal. *(Never used in the single-cell bonus `specialist_mtubes`.)*
2. **`mtubes` Stage 1 floor clipping (`-3.5 / -2.5 / -1.5`):** 15% of `mtubes` rows sit near the `-7.33` assay floor; clipping the floor may focus splits around `y = 0`.
3. **Stage 2 rank-transformed target (`rank(y_act) / n`):** optimizes Spearman ordering directly without outlier pull.

## Official Result (`two_stage_struct_cc`, 5-fold GroupKFold, `SEED = 20260101`)

| Model | Total (/75) | Acc (/21) | Rank (/18) | Mag (/15) | Disc (/21) | Fold Mean ± SD |
|---|---:|---:|---:|---:|---:|---|
| `constant` (floor) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — |
| `length_gc` (EXP-001) | 33.24 | 12.99 | 5.14 | 0.00 | 15.12 | — |
| `two_stage_cw` (EXP-003) | 34.16 | — | — | 0.00 | 15.44 | — |
| `two_stage_struct` (EXP-005) | 35.77 | 12.93 | 7.08 | 0.00 | 15.76 | 36.34 ± 1.25 |
| `two_stage_struct_xgb` (EXP-007) | 35.87 | 13.03 | **7.12** | 0.00 | 15.72 | 36.37 ± 1.07 |
| **`two_stage_struct_cc` (EXP-014)** | **35.89** | **13.04** | 7.03 | 0.00 | **15.82** | **36.52 ± 1.34** |

Per-fold totals vs `two_stage_struct`:
- Fold 1: `36.91 → 36.92` (`+0.01`)
- Fold 2: `37.32 → 37.39` (`+0.07`)
- Fold 3: `36.64 → 37.19` (`+0.55`)
- Fold 4: `36.94 → 37.26` (`+0.32`)
- Fold 5: `33.87 → 33.85` (`−0.02`)

Per-cell breakdown:

| Cell | `n` | `n_active` | `AUPRC` | `acc_pts` | `rho` (actives) | `rank_pts` | `rmse` | `R_hi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mtubes` | 1686 | 207 | **0.5164** | **3.14** | 0.1865 | 1.12 | 1.1391 | 0.4911 |
| `tcell` | 1686 | 300 | 0.7672 | 5.02 | 0.4784 | 2.87 | 1.2332 | 0.6976 |
| `hepa` | 1598 | 895 | 0.8671 | 4.89 | 0.5068 | 3.04 | 0.4007 | 0.3858 |

**`mtubes` AUPRC jumped `+0.0148` (`0.5016 → 0.5164`)**, and both **Accuracy (`13.04`)** and **Discrimination (`15.82`)** set new official records. Zero-shot, `P2_tcell` alone scores **`+0.2294`** within-active `ρ` on `mtubes` actives (smooth blend curve: `w=0.00: 0.3161`, `0.15: 0.3279`, `0.25: 0.3340`, `0.35: 0.3330`, `0.50: 0.3319`).

## Negative results (paired 5-fold CV vs `two_stage_struct` baseline)

| Experiment | Total (/75) | Acc (/21) | Rank (/18) | Disc (/21) | Paired `Δ` (`p`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `mtubes` Stage 1 floor clip `-2.5` | `33.16` | `12.73` | `7.53` | **`12.90`** | **`−2.70` (`p=0.000`)** | Retire |
| Stage 2 rank-transformed target | `35.67` | `12.78` | `7.28` | `15.61` | `−0.22` (`p=0.283`) | Retire |

- **Floor clipping (`-3.5 / -2.5 / -1.5`)** reproduces the exact S1↔S4 coupling law found with the binary classifier in EXP-007: `mtubes` Stage 1 AUPRC rises (`0.5067 → 0.5292`) and `active_rho` rises (`0.075 → 0.142`), **but `S4` discrimination collapses (`15.91 → 13.03`, `p = 0.000`)**.
- **Rank-transformed target** hurt `mtubes` Stage 2 (`0.3161 → 0.2734`, `−0.0426`) and was flat on `tcell` (`+0.0004`) and `hepa` (`+0.0035`).

## Bonus-rule guardrail
Cross-cell transfer is gated strictly behind `cross_cell_w > 0.0 and "mtubes" in cells and "tcell" in cells`. The single-cell bonus model `specialist_mtubes` calls `two_stage_struct` with `cross_cell_w=0.0` and never sees `tcell` labels.

## Review (Ivan, 2026-12-19)

**Merged, renumbered from EXP-009 — third collision; please check `docs/experiments/` before
numbering.** EXP-009 and EXP-010 were both taken, the latter by my decomposed-architecture record
from this morning.

**Reproduced on this machine: 35.80**, against your 35.89 — the same ~0.1 gap the README already
documents between our environments, so nothing new. Against the figures this repository trusts:

| model | verified here | `mtubes` AUPRC | discrimination |
|---|---:|---:|---:|
| `two_stage_struct` | 35.66 | 0.5016 | 15.76 |
| `two_stage_struct_xgb` | 35.72 | 0.4953 | 15.72 |
| **`two_stage_struct_cc`** | **35.80** | **0.5093** | **15.81** |

The mtubes AUPRC gain reproduces almost exactly (+0.014 here against your +0.0148), and
discrimination is a genuine best. The design is clean: the blend happens in z-space before
calibration, `tcell` is fitted first, and the bonus guardrail is real — `specialist_mtubes` passes
`cells=("mtubes",)`, so `use_cc` is False and no T-cell label can reach it.

**But the headline gain is not significant, and you tested both negatives without testing this.**
Paired over your own folds against `two_stage_struct`:

    delta +0.01 +0.07 +0.55 +0.32 -0.02
    mean +0.186, t = 1.708, p = 0.163, 95% CI [-0.12, +0.49], 4/5 folds improved

You reported p for the floor clip (−2.70, p = 0.000) and the rank target (−0.22, p = 0.283) and
retired both, correctly. Apply the same test to a result you like. Asymmetric rigour — testing
what you hope is wrong and not what you hope is right — is the one habit that will cost us
credibility in the presentation, and it is easy to fix.

What I would actually claim: the *total* is indistinguishable from `two_stage_struct_xgb`, and the
honest positive finding is the **per-cell** one — cross-cell transfer raises myotube AUPRC by a
reproducible +0.014 and discrimination to a best-so-far 15.81. That is a narrower claim and it
survives scrutiny.

**The floor-clipping negative is more valuable than it looks.** It reproduces the S1/S4 coupling
law from EXP-007 by a completely different mechanism: myotube stage-1 AUPRC up (0.5067 → 0.5292),
active ρ up (0.075 → 0.142), and discrimination collapsing 15.91 → 13.03 at p = 0.000. That is now
the third independent demonstration that one submitted number cannot serve block 1 and block 4 at
once, which is exactly what [ADR-0010](../decisions/ADR-0010-block4-pins-the-value-scale.md)
closed as a family. Cite it there.

`DEFAULT_MODEL` stays `two_stage` per ADR-0006: the banked path keeps no ViennaRNA and nothing
that can fail on the morning.
