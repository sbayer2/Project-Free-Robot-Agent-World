# A3 — Does a trained encoder keep what Cycles shows?

**Status: FROZEN preregistration, 2026-12-18, on the owner's go ("freeze
A3 and start the run").** Draft 1 was merged in #65, and O1 and O2 were
closed in #66. Nothing in §3–§6 changed at the freeze. The session is
Mac-only: the cloud session was retired on 2026-12-18, so the freeze is
timestamped by this commit alone.

**§6 is hashed.** Its SHA-256 covers the bytes from the `## 6.` heading line
up to the `## 7.` heading:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/CYCLES_TRAINED.md | shasum -a 256
      aa41e2335e9abba0ca8127879504d9949e87d43419cb479decbb5068e8a25e42

The runs use the trainer and `scripts/crossview_measure.py` at this freeze
commit. Before any loud-world training on a Cycles world, the only
training was the ctrl-world stability check (§3).

## 1. Why this, why now

F37 (A2) found pixel legibility renderer-DEPENDENT ↑. Re-rendered in Blender
Cycles, the same 512 materials read friction at 0.97 and log density at
0.98–0.99 with a linear pixel readout. Under MuJoCo they read 0.62 and
0.51–0.53. Its frozen §7 names the next question: *a trained-model arm on
Cycles worlds, under its own prereg.* This is that preregistration.

F37's post-hoc view-average table sharpens the question:
- Under MuJoCo, friction at 8×8 is visible only across views (view average
  0.005, concatenation 0.630).
- Under Cycles, the view average keeps it (0.922).

F36 asked whether a learned cross-view mixer recovers friction that today's
mean-pool encoder (P0) loses. All its verdicts were WITHHELD. If the
Cycles cue survives averaging, P0 itself may keep it, with no mixer. That
would relocate F36's loss from the architecture to the renderer.

**The question.** Train the same encoder, P0 (view mean), on the same
worlds with the same physics, seeds, trainer and budget, and change only
the renderer of the training pixels: MuJoCo vs Cycles R1. Does z hold more
friction, more density, and does behaviour prediction move?

## 2. What was measured before this draft (disclosed)

All of it is pixel-level and from A2/F37. No trained readout on a Cycles
world exists.

| pixel readout, loud world, R² | MuJoCo | Cycles R1 |
|---|---|---|
| friction, concat 16×16 | 0.616 | 0.976 |
| friction, view mean 16×16 | 0.597 | 0.966 |
| friction, view mean 8×8 | 0.005 | 0.922 |
| log density, view mean 16×16 | 0.328 | 0.959 |

The trained MuJoCo reference is F36's P0 on `pm_f31fix_loud_cam`: friction
z R² **0.421 ± 0.048** (nested, CPU-encoded, 20 seeds), with D1's best
per-view construction at 0.641.

## 3. Arms and apparatus

| arm | training world | seeds |
|---|---|---|
| T-mj | `data/pm_f31fix_loud_cam` (MuJoCo) | loud 0–19 |
| T-cy | `data/pm_f31fix_loud_cam_cyR1` (Cycles R1, F37) | loud 0–19 |
| C-mj | `data/pm_f31fix_ctrl_cam` | ctrl 0–4 |
| C-cy | `data/pm_f31fix_ctrl_cam_cyR1` | ctrl 0–4 |

- **Fixed for every arm:** encoder P0 (view mean, the default
  `--view-pool`), MLX, lr 2e-4, batch 16, 50 epochs, joint loss only.
  These are F36's settings.
- **Both arms are retrained at one frozen commit.** F36's P0 runs are not
  reused, so code drift cannot enter Δ. F36's P0 serves only as the G3
  apparatus anchor.
- **The worlds differ only in `images`.** G-complete in F37 verified that
  every non-image file is byte-identical, so physics, labels and splits are
  the same.
- **Pre-freeze stability check.** This applies F36's lesson that one ctrl
  seed per arm is too weak. P0 trains on `ctrl_cam_cyR1` with seeds
  100–102 (`runs/a3/stability`, local), reporting only final PR and
  finiteness.
  - **Result (2026-12-18, code 472b698):** all three are healthy.
  - Final PR: 35.0, 36.4 and 39.9.
  - The lowest PR at any epoch is 33.9 (floor 8), and no value is
    non-finite.
  - Unlike F36's attention arms, P0 never approached the floor on the
    Cycles ctrl world.

Cost: about 4.2 min per run on the Mac (measured in the stability check),
so 50 runs take about 3.5 h, on AC under caffeinate.

## 4. Readouts

All come from `scripts/crossview_measure.py` (unchanged since F36), with
checkpoints encoded on MLX's CPU stream (frozen, as in F36 §4):
- **friction z R², nested** (primary for H1);
- **log-density z R², nested** (`log_density_nested`; primary for H2);
- final latent PR (G1);
- held-out behaviour gain (H3, descriptive).

## 5. Gates, hypotheses and rules

**Gates (read first; a failure withholds every comparison that includes
the failing arm).**
- **G1 health:** every run's final PR ≥ 8, and no PR is non-finite.
- **G2 memorisation guard:** every ctrl run's friction and density z R²
  is < 0.10 (nested).
- **G3 apparatus (reported; withholds nothing):** T-mj's friction mean is
  within ±0.10 of F36's P0, 0.421.

**Hypotheses.** Δ = mean(T-cy) − mean(T-mj) over 20 seeds, with Welch t,
using F36's rules unchanged:

| verdict | condition |
|---|---|
| RISES | Δ ≥ 0.10 and t ≥ 2.5 |
| FALLS | Δ ≤ −0.10 and t ≤ −2.5 |
| NULL | \|Δ\| < 0.05, reported with its realised upper bound |
| INCONCLUSIVE | otherwise |

- **H1:** friction z R².
- **H2:** log-density z R².
- **H3 (descriptive, no verdict):** held-out behaviour gain. It is listed
  because F21 found render fidelity did not move behaviour. A3 is the
  first test with a renderer that measurably shows more.

**Power.** F36's P0 friction sd was 0.048 nested at n = 20. At sd 0.085
(F36's conservative figure), n = 20 gives a NULL upper bound ≤ 0.095.

**No re-runs to change a verdict.**

## 6. Predictions (Mac session, 2026-12-18, before any loud Cycles training)

- **P1. G1 passes in all four arms: 85 %.** P0 passed G1 in F36. The risk
  is that brighter, higher-contrast Cycles images change early training.
- **P2. H1 friction RISES: 60 %.**
  - The view-mean pixel readout goes from 0.597 to 0.966 at 16×16, so
    the mean pool no longer has to destroy the cue.
  - The 40 % reflects F19/F20: a latent trained on a joint loss has never
    kept all that the pixels carry.
  - NULL 25 %, INCONCLUSIVE 15 %, FALLS < 1 %.
- **P3. H2 log density RISES: 65 %.** It has the larger pixel gap (0.328 →
  0.959 view mean).
- **P4. H3 held-out behaviour gain rises by more than 0.05: 25 %.** F18–F21
  locate the behaviour bottleneck in the model, not the pixels. A3 should
  not be expected to move it, and if it does, that is the discovery.

## 7. What each outcome means

- **H1 or H2 RISES:** the encoder keeps what the renderer shows, and F36's
  pooling loss was largely a MuJoCo artefact. The mixer question (F36
  option c) loses its premise for Cycles worlds.
- **NULL with pixels at 0.97:** the bottleneck is the encoder or its loss,
  not the renderer. F19/F20's "latent keeps less than pixels carry"
  generalises across renderers.
- **H3 moves:** this would qualify F21's "render fidelity is not the
  barrier". It is reported descriptively, and a claim needs its own
  preregistration.

## 8. What this does not test

Mixers (F36's P1/P2), other lighting rigs, R2 (transmission), resolution
other than 128 px, real objects, and Atlas.

## 9. Open items before freeze

- **O1 — density nested readout: DONE (2026-12-18).** `crossview_measure`
  now also reports `log_density_nested`: the same frozen grid and
  `nested_grid` rule as friction, on log density. It is an additive key,
  so F36's readouts are unchanged (test:
  `test_measure_log_density_nested_is_additive`). H2 is graded on it.
- **O2 — stability result: DONE** (§3; healthy, PR ≥ 33.9).
- **O3 — owner's odds: none added** (owner, 2026-12-18). The §6 odds are
  the Mac session's alone.

## 10. Reproduce (after the freeze)

```bash
for W in loud_cam loud_cam_cyR1; do for S in $(seq 0 19); do
  python -m pseudomarble.models.train --data data/pm_f31fix_$W \
    --epochs 50 --lr 2e-4 --batch-size 16 --seed $S --out runs/a3/${W}_s$S
done; done
for W in ctrl_cam ctrl_cam_cyR1; do for S in $(seq 0 4); do
  python -m pseudomarble.models.train --data data/pm_f31fix_$W \
    --epochs 50 --lr 2e-4 --batch-size 16 --seed $S --out runs/a3/${W}_s$S
done; done
for W in loud_cam loud_cam_cyR1 ctrl_cam ctrl_cam_cyR1; do
  python scripts/crossview_measure.py --data data/pm_f31fix_$W \
    --runs runs/a3/${W}_s* --out runs/a3/$W.json
done
```
