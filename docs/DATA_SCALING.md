# A5 — Does more labelled data cure the material penalty on behaviour?

**Status: FROZEN preregistration, 2026-12-19, on the owner's go ("both
renderers, draft and freeze").** Draft 1 is the parent commit; nothing in
§3–§6 changed at the freeze. The session is Mac-only, and the owner added
no odds.

**§6 is hashed.** Its SHA-256 covers the bytes from the `## 6.` heading line
up to the `## 7.` heading:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/DATA_SCALING.md | shasum -a 256
      76293eb1fed5658ee71fdcc207f3edfdef0073c255bb382d86d3701c37790425

The autopilot runs from a worktree pinned at this freeze commit.

**Deviation 1 (2026-12-19, during the run; does not touch §3–§6 or any
outcome).** The frozen autopilot compared G-render images by file bytes,
and that check failed 0 of 16. Every difference was in PNG `tEXt` metadata:
Blender stamps the render date and timings. The decoded pixels and the
IDAT image bytes were identical in 16 of 16, which is A2's G-repro method
(`a2_sweep.py gate-check`). `runs/a5/render_check.json` was re-scored
that way, and the byte-level first pass is kept inside it. The autopilot's
check is fixed for reruns (this commit). The running autopilot, pinned at
the freeze, reads the re-scored file.

## 1. Why this, why now

F39 (A4) found that on the interior holdout, models whose z carries
material predict held-out behaviour *worse than the training mean*:

| arm | held-out gain |
|---|---|
| MuJoCo-trained | 0.634 |
| Cycles-trained | 0.497 |
| no-material ctrl | 0.98 |

The post-hoc candidate is **M3**: from 471 labelled scenes, the behaviour
head learns a material → behaviour map that does not generalise. M3
predicts that the penalty shrinks as labelled scenes grow.

**This is labelled-scene scaling, not F30.** F30 as registered
(`docs/DIRECTIONAL_COHERENCE.md`) adds *unlabelled* render-only data.

**The question.** With 2× and 4× the labelled training scenes, and the
same 41 interior test scenes, does held-out behaviour gain rise?

## 2. What was measured before this draft (disclosed)

- **F39's numbers** (seeds 0–19). Gain sd per arm: T-mj 0.020, T-cy 0.036.
- **New worlds, generated and checked; nothing trained or rendered in
  Cycles yet.**
  - `data/pm_a5_{loud,ctrl}_2048` come from the original generator
    command with `--num-scenes 2048` (seed 1234), at main 697348d.
  - Scenes 0–511 are byte-identical to `pm_f31fix_{loud,ctrl}_cam`: 512 of
    512 `sample.json` files and 8,192 of 8,192 images in each world.
  - Generation took 32 s.
- **The levels are built** (`scripts/a5_subset_world.py`). The MuJoCo L1
  equals A4's `loud_cam_int` (same scene list, splits and `sample.json`
  bytes). The trainer and `crossview_measure` are unchanged since A4's
  freeze (c5d7960).

## 3. Arms and apparatus

**Levels.** Scenes with index below K, holding out the interior box
(`splits.DEFAULT_REGION_HOLDOUT`). Test is **only** the 41 interior scenes
among indices < 512, which is A4's test set. Interior scenes with index ≥
512 are dropped, so every level has the same test set and the same hole.

| level | K | train | test | dropped interior |
|---|---|---|---|---|
| L1 | 512 | 471 | 41 | 0 |
| L2 | 1024 | 935 | 41 | 48 |
| L3 | 2048 | 1876 | 41 | 131 |

**Cells** (P0, MLX, lr 2e-4, batch 16, 50 epochs, joint loss;
CPU-encoded `crossview_measure`):

| cell | world | seeds |
|---|---|---|
| mj_L1, cy_L1 | A4's runs, seeds 0–9 (reused, see the reuse check) | 0–9 |
| mj_L2, mj_L3 | `pm_a5_loud_L2`, `_L3` | 0–9 |
| cy_L2, cy_L3 | `pm_a5_loud_cyR1_L2`, `_L3` | 0–9 |
| ctrl_L3 | `pm_a5_ctrl_L3` (MuJoCo, no material) | 0–4 |

- **Cycles renders.** These are A2's rig unchanged: `a2_blender_render.py`
  sha `18132cd2…`, headless, R1, 256 samples, seed 0.
  - Scenes 0–511 reuse A2's renders by symlink; those scenes are
    byte-identical.
  - The 24,576 new images are rendered fresh, then assembled with
    `a2_assemble_world.py`, which refuses missing or mis-sized renders and
    verifies that every non-image file matches.
- **Epochs are fixed at 50**, so larger levels take more gradient steps
  (about 2× and 4×). This standard data-scaling choice is disclosed, not
  separated out.
- **Ctrl uses MuJoCo only.** A4's two ctrl arms gave the same gain (0.981
  vs 0.982), so a MuJoCo ctrl serves as the shape-only reference at L3.
- **Everything runs unattended** via `scripts/a5_autopilot.sh`
  (restartable; training waits for AC). It writes `runs/a5/verdicts.txt`.
- **Budget:** about 70 min rendering, then 45 trainings of about 8 or 16
  min each. About 10 h in all.

## 4. Readouts

- **`heldout_gain`** on the 41 interior test scenes (primary);
- latent PR (G1);
- ctrl `friction_nested` and `log_density_nested` (G2);
- loud medians of the same (G3).

## 5. Gates, hypotheses and rules

**Gates.**
- **G1:** every graded run's PR ≥ 8 and finite.
- **G2:** every ctrl_L3 run reads < 0.10 on both nested readouts.
- **G-render (Cycles hypotheses only).** 16 reused A2 images (every 512th
  job of scenes 0–511) are re-rendered by the frozen rig and must be
  bit-identical.
- A G1, G2 or G-render failure withholds the hypotheses it touches.
- **G3 (reported only):** at every level, the Cycles median exceeds the
  MuJoCo median by ≥ 0.10 on friction and log density nested. Medians are
  used because of A4's s14 outlier.
- **Reuse check (apparatus, not a gate).** The autopilot retrains mj L1
  seed 0 from `pm_a5_loud_L1`. If it is bit-identical to A4's T-mj s0, L1
  reuses A4's seeds 0–9. If not, L1 is retrained fresh in both arms
  before grading.

**Hypotheses.** Δ = mean gain(L3) − mean gain(L1), with Welch t over 10 +
10 seeds.

| verdict | condition |
|---|---|
| **RISES** | Δ ≥ +0.05 and t ≥ 2.5 |
| **FALLS** | Δ ≤ −0.05 and t ≤ −2.5 |
| **NULL** | \|Δ\| < 0.02 |
| **INCONCLUSIVE** | otherwise |

- **H1:** the Cycles arm.
- **H2:** the MuJoCo arm.
- **H3 (descriptive):** the Cycles − MuJoCo gap at each level.
- **H4 (descriptive):** ctrl_L3's gain against A4's ctrl (0.981).

**Why 0.05.** At A4's sds, 10 + 10 seeds give an SE of about 0.013, so
t = 2.5 binds near 0.03 and the bar decides. 0.05 is about a third of the
Cycles arm's distance to the ctrl level (0.48). **No re-runs and no added
seeds.**

## 6. Predictions (Mac session, 2026-12-19, before any training on these worlds)

- **P1. G1 passes in every cell: 90 %.**
- **P2. H1, Cycles RISES: 50 %.** NULL 20 %, INCONCLUSIVE 25 %, FALLS
  5 %. M3 is the leading candidate, but a 4× increase may be too small
  to move a head that F18–F21 found ignores held-out structure.
- **P3. H2, MuJoCo RISES: 40 %.** It has less material to overfit, so
  less room to recover.
- **P4. At L3, the Cycles arm's gain exceeds ctrl_L3's: 15 %.** That would
  mean material in z finally *helps* held-out behaviour.
- **P5. The H3 gap narrows from L1 to L3 (Cycles − MuJoCo is less negative
  at L3): 60 %.**

## 7. What each outcome means

- **H1 RISES (and H2).** The penalty is a data-scale effect: M3 gains
  support. If P4 also comes true, the essence → behaviour route opens
  with data. That is the project's first positive on behaviour from
  material.
- **NULL or INCONCLUSIVE.** Four times the labelled data does not move the
  penalty. M3 at this scale fails, and the head's misuse of material is
  not cured by data alone. The next lever is the head or objective (a
  regularised or essence-blind head).
- **FALLS.** More data makes the penalty worse: the head commits harder
  to a wrong map. That would be a surprise needing its own follow-up.
- **WITHHELD.** Numbers are reported descriptively.

## 8. What this does not test

It does not test F30 (unlabelled scaling), coherence or unity, other
architectures, fixed-step budgets, or real objects. The test set is still
41 scenes shared across seeds.

## 9. Reproduce

```bash
for spec in "loud 1 8" "ctrl 0 1"; do set -- ${=spec}
  python -m pseudomarble.data.generate_mujoco --output data/pm_a5_$1_2048 \
    --num-scenes 2048 --views 16 --resolution 128 --seed 1234 --shapes box \
    --coupling-alpha $2 --coupling-gain $3 --camera-layout above
done
nohup caffeinate -is scripts/a5_autopilot.sh > runs/a5/autopilot.out 2>&1 &   # everything else
cat runs/a5/verdicts.txt
```
