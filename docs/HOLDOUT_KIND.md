# A4 — Is F38's behaviour drop an extrapolation effect?

**Status: FROZEN preregistration, 2026-12-19, on the owner's go ("draft and
freeze").** It was drafted and frozen in one sitting: draft 1 is the parent
commit, and nothing in §3–§6 changed at the freeze. The session is
Mac-only, so the freeze is timestamped by this commit alone. The owner
added no odds.

**§6 is hashed.** Its SHA-256 covers the bytes from the `## 6.` heading line
up to the `## 7.` heading:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/HOLDOUT_KIND.md | shasum -a 256
      793f44226b9c9d4b6664c7b54b335783721fd04ffe37f0d9dacf4292a059897a

The runs use the trainer, `crossview_measure` and `a4_verdicts` at this
freeze commit.

## 1. Why this, why now

F38 (A3) trained P0 on Cycles pixels instead of MuJoCo's:
- friction in z went from 0.421 to 0.864, and log density from 0.020 to
  0.822;
- held-out behaviour gain *fell*, from 1.043 to 1.001;
- the no-material ctrl worlds scored 1.037.

That gain was measured on one split: 20 test scenes in the extrapolation
corner (density 0.55–1.01, restitution 0.6–0.9). F38 named two untested
mechanisms.

| mechanism | idea | predicts on an interior holdout |
|---|---|---|
| **M1, extrapolation** | A density-blind z (MuJoCo) maps heavy test objects into familiar territory, where the head returns a shape-based answer worth about 1.04. A density-encoding z (Cycles) puts them where the head has no training data. | The A3 gap closes: Cycles' gain ≥ MuJoCo's |
| **M2, capacity competition** | The joint loss spends z on appearance at the behaviour head's expense, wherever the test objects lie. | The gap persists: Cycles' gain < MuJoCo's |

**The question.** On an interior holdout, does the Cycles-trained
encoder's held-out behaviour gain still fall below the MuJoCo-trained
one's?

## 2. What was measured before this draft (disclosed)

- **F38's numbers above.** Gain sd per arm: T-mj 0.004, T-cy 0.019,
  ctrl 0.001 (20, 20 and 5 seeds).
- **The interior worlds were built and checked; nothing was trained on
  them.**
  - Each has 471 train and 41 test scenes.
  - The relabel code reproduces the stored extrapolation labels on 512 of
    512 scenes.
  - The dataset loader reads 471 train and 41 test through the symlinks.

## 3. Arms and apparatus

**Worlds.** `data/pm_f31fix_{loud,ctrl}_cam{,_cyR1}_int`, built by
`scripts/a4_relabel_world.py --holdout interpolation` from the four A3
worlds.
- The holdout is the project's standing interior box,
  `splits.DEFAULT_REGION_HOLDOUT`: normalized friction 0.55–0.80 and
  restitution 0.55–0.80, any density.
- Every image and every physics value is the A3 world's own, symlinked
  or copied byte for byte. Only `split` changes.
- Scene ids keep their old `train_`/`test_` prefixes, which are cosmetic:
  nothing reads the split from the id.

**The training set changes with the split.** The 20 extrapolation-corner
scenes now train, and the 41 interior scenes now test. So A4 is compared
within itself, not paired with A3.

| arm | world | seeds |
|---|---|---|
| T-mj | `loud_cam_int` | 0–19 |
| T-cy | `loud_cam_cyR1_int` | 0–19 |
| C-mj | `ctrl_cam_int` | 0–4 |
| C-cy | `ctrl_cam_cyR1_int` | 0–4 |

Everything else is A3's §3 unchanged: P0 (view mean), MLX, lr 2e-4,
batch 16, 50 epochs, joint loss, and `crossview_measure` CPU-encoded. The
budget is 50 runs, about 3.5 h on AC.

## 4. Readouts

From `crossview_measure`:
- **`heldout_gain`** (primary): MSE of predicting the train mean ÷ MSE of
  the model, on the 41 interior test scenes;
- `friction_nested` and `log_density_nested` (gates G2 and G3);
- final latent PR (G1).

## 5. Gates, hypothesis and rules

**Gates.** G1 and G2 failures withhold H1.
- **G1 health:** every run's PR ≥ 8 and finite.
- **G2:** every ctrl run reads friction and log density nested < 0.10.
- **G3 apparatus (reported only):** T-cy exceeds T-mj by ≥ 0.10 on both
  friction and log density nested. This replicates A3's direction on the
  new training set.

**H1.** Δ = mean gain(T-cy) − mean gain(T-mj), with Welch t over 20 + 20
seeds.

| verdict | condition |
|---|---|
| **CY_HIGHER** | Δ ≥ +0.02 and t ≥ 2.5 |
| **MJ_HIGHER** | Δ ≤ −0.02 and t ≤ −2.5 |
| **NULL** | \|Δ\| < 0.01 |
| **INCONCLUSIVE** | otherwise |

**The A3 gap "closes" unless H1 is MJ_HIGHER.**
- That outcome counts against M2 at this size and is consistent with M1.
- MJ_HIGHER is consistent with M2 and counts against M1 as the whole
  story.

**Why 0.02.** It is half of A3's observed |Δ| (0.042), so an A3-sized gap
clears it easily. At A3's sds, n = 20 gives an SE of about 0.0044, so
t = 2.5 binds near 0.011 and the bar, not t, decides.

**H2 (descriptive).** Each loud arm's gain minus its same-renderer ctrl
arm's: the material benefit beyond shape.

**No re-runs to change a verdict.** No seeds are added after the run.

## 6. Predictions (Mac session, 2026-12-19, before any training on these worlds)

- **P1. G1 passes in all four arms: 90 %.** P0 passed in all 50 A3 runs
  (lowest final PR 28.8).
- **P2. H1 is not MJ_HIGHER (the A3 gap closes): 60 %.**
  - CY_HIGHER 35 %, NULL 15 %, INCONCLUSIVE 10 %, MJ_HIGHER 40 %.
  - M1 is the more specific story: the drop appeared exactly where
    density, newly encoded, is extreme.
  - M2 keeps 40 %. Restitution's small drop in F38 (0.982 → 0.962) and
    F18's "the head ignores essence" both leave room for a general cost.
- **P3. T-cy's gain exceeds C-cy's by more than 0.02 (H2): 35 %.** F18–F21:
  the behaviour head has rarely turned essence into held-out gain.
- **P4. G3 passes: 90 %.** F38's separation was complete. Moving 61 scenes
  between train and test should not undo it.

## 7. What each outcome means

- **CY_HIGHER.** On interior objects, a z that encodes material predicts
  behaviour better. F38's drop was an extrapolation artefact (M1), and
  the head *can* use essence when test objects lie inside the training
  support. This would be the first held-out behaviour benefit from
  essence in z on these worlds.
- **NULL or INCONCLUSIVE.** The A3 drop does not reappear, but no benefit
  shows. M1 removes the drop, and the head still ignores essence
  (F18–F21).
- **MJ_HIGHER.** Encoding more material costs behaviour prediction even
  for interior objects (M2). This is a capacity or loss-competition
  finding about the joint objective.
- **WITHHELD.** Numbers are reported descriptively.

## 8. What this does not test

It does not test coherence or unity (F26–F29), other architectures,
other budgets, R2, real objects, or why the head ignores essence. The
41-scene test set is still small, and the scenes are shared across
seeds.

## 9. Reproduce

```bash
for W in loud_cam loud_cam_cyR1 ctrl_cam ctrl_cam_cyR1; do
  python scripts/a4_relabel_world.py --source data/pm_f31fix_$W \
    --dest data/pm_f31fix_${W}_int --holdout interpolation
done
# train: as A3 section 10, on the *_int worlds, outputs in runs/a4/
for W in loud_cam_int loud_cam_cyR1_int ctrl_cam_int ctrl_cam_cyR1_int; do
  python scripts/crossview_measure.py --data data/pm_f31fix_$W \
    --runs runs/a4/${W}_s*(/) --out runs/a4/$W.json
done
python scripts/a4_verdicts.py --root runs/a4 --out runs/a4/verdicts.json
```
