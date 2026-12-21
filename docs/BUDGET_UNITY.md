# A6 — Budget or data, and is it one essence? (registered replication of F40 + unity re-test)

**Status: FROZEN preregistration, 2026-12-20, on the owner's go ("full plan,
draft and freeze").** Draft 1 is the parent commit; nothing in §3–§6 changed at
the freeze. The owner added no odds. **The run starts only on the owner's
separate "go".**

**§6 is hashed.** Its SHA-256 covers the bytes from the `## 6.` heading line up to
the `## 7.` heading:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/BUDGET_UNITY.md | shasum -a 256
      a461bd9a43d4de91554cd95b4f1e468eb745a3845baaf10577c276fab04915aa   (original freeze; superseded by Amendment 1 below)

The autopilot runs from a worktree pinned at this freeze commit.

**Amendment 1 (2026-12-21, before any A6 training; owner's request: "add the
MuJoCo 1876×200 cell, re-freeze, then go").** One cell is added: M1876e200, MuJoCo
pixels at 1876 scenes × 200 epochs, 10 seeds. It gives MuJoCo both data *and*
budget at once, the strongest test of whether MuJoCo's pictures carry enough of
the essence. Two hypotheses (H6, H7), two predictions (P11, P12) and one §7 reading
are added. Nothing else in §3–§6 changed. No A6 run had started.
- §6 SHA-256 at the original freeze (87a26b1): `a461bd9a43d4de91554cd95b4f1e468eb745a3845baaf10577c276fab04915aa`
- **§6 SHA-256 after Amendment 1 (this re-freeze): `06666fb96837e4d321b0ce8407d4ce2d92cbefec7b81fcd5fb7eb7e54ab1773f`**

**Run note 1 (2026-12-21, apparatus only; §3–§6 untouched).** Owner's request: on
battery, keep working until the charge drops below 25 %, then pause. The autopilot
now starts new work on battery only at ≥ 25 %, and `scripts/power_watchdog.sh`
freezes in-flight work (SIGSTOP) below 25 % unplugged and resumes it (SIGCONT) on
AC. The autopilot was restarted at a training boundary, and no finished run was
redone.

## 1. Why this, why now

F40 (A5) found that with Cycles pixels and enough training, P0's z drives held-out
behaviour (interior holdout):
- gain 6.60 at 1876 scenes × 50 epochs;
- 5.4–6.1 at 471 scenes × 200 epochs (exploratory, seeds 0–2);
- MuJoCo ≤ 0.81 and the shape-only ctrl 1.0.

Two things are unsettled.

1. **Budget vs data.** In A5, more data also meant more steps, and the
   budget result rests on 3 + 3 + 2 post-hoc seeds. A registered 2 × 2 with
   10 seeds per cell separates them.
2. **Unity.** F28 (directional coherence = 0) and F29 (no joint-over-disjoint
   transfer advantage) were measured on MuJoCo worlds where friction barely
   reached the pixels and the model never used material. F40 is the first
   setup where re-running them could come out differently.

The owner fixed the design principles (2026-12-20):
- reuse F28's and F29's frozen rules **verbatim**, including their failure
  gates, because new rules would make "did the answer change?" unanswerable;
- run the unity instruments on **every seed**, with the escaped-only split
  secondary and decided now;
- keep the **interior split primary**, so results compare with F39/F40;
- add the extrapolation corner as a labelled secondary arm.

## 2. What was measured before this draft (disclosed)

- **F40's registered and exploratory numbers** (seeds 0–9 and 0–2). A6 uses
  **fresh seeds 10–19**, because training is deterministic and seeds 0–2 would
  replay outcomes already known.
- **Ladder worlds.** `data/pm_a6u_{base,g2}` were generated with the f31fix
  recipe (seed 1234, 512 scenes, 16 views, 128 px, above-floor cameras) at
  F27's dials: base α 1 gain 1, g2 α 1 gain 2. ctrl and loud are the existing
  `pm_f31fix_{ctrl,loud}_cam` (α 0 gain 1; α 1 gain 8).
  - Training physics are identical across the four, as F29's generator asserts.
  - Coupling r on the train split: ctrl 0.000, base 0.257, g2 0.807, loud 0.992.
    That reproduces F27's ladder (≈ 0 / 0.26 / 0.81 / 0.99).
- **F29 holdouts.** `data/pm_a6u_holdout_{arm}` come from F29's own machinery
  (`pilot_assignments`, α\* = 0.40 from F29 Amendment 1, the product threshold,
  outside the training hull, matched arms) at a fresh seed, **2943**. 2940–2942
  are F29's pilot, main and confirm seeds.
  - Each has 128 scenes, accepted from 1488 draws. Holdout r per arm: −0.001 /
    0.262 / 0.857 / 0.995.
  - Every holdout scene lies outside the training hull (100 % in all four),
    and r matches within F29's Amendment-2 tolerance.
  - No model has been trained or measured on any of these worlds.
- **Smoke test.** `scripts/a6_unity.py` was run end to end on stand-in
  checkpoints. The frozen verdict scripts read its reports.

## 3. Arms and apparatus

Every run is P0 (view mean), MLX, lr 2e-4, batch 16, joint loss unless noted,
with CPU-encoded readouts.

**3.1 Primary: budget × data (Cycles R1, interior split; seeds 10–19).**

| cell | world | train scenes | epochs |
|---|---|---|---|
| P471e50 | `pm_a5_loud_cyR1_L1` | 471 | 50 |
| P471e200 | `pm_a5_loud_cyR1_L1` | 471 | 200 |
| P1876e50 | `pm_a5_loud_cyR1_L3` | 1876 | 50 |
| P1876e200 | `pm_a5_loud_cyR1_L3` | 1876 | 200 |
| M471e200 | `pm_a5_loud_L1` (MuJoCo) | 471 | 200 |
| M1876e200 | `pm_a5_loud_L3` (MuJoCo) | 1876 | 200 (Amendment 1) |
| C471e200 | `pm_f31fix_ctrl_cam_cyR1_int` (no material) | 471 | 200 (seeds 10–14) |

The **equal-steps pair** is P471e200 against P1876e50: both take about
471 × 200 ≈ 1876 × 50 sample-steps.

**3.2 Unity ladder (Cycles R1, default extrapolation split, 200 epochs).**
These worlds use the default split for three reasons:
- F27b and F29 trained on default-split worlds;
- F29's generator reads training physics from `train_*` scene names;
- the interior relabel keeps the old prefixes.

| cell | runs |
|---|---|
| U-{ctrl,base,g2} | joint, seeds 10–12 |
| U-loud | joint, seeds 10–14. This is also the Cycles side of the corner arm (§3.3), and all 5 seeds enter the unity instruments |
| B-{arm}_p{0,1,2} | behaviour-only, `--render-weight 0`, seeds 10/11/12, sharing init with the joint seeds (F29's convention) |
| R-{arm}_p{0,1,2} | render-only, `--behavior-weight 0 --essence-weight 0`, same seeds. F28's disjoint stitched reference uses pair 0, as F28 had one pair per arm |

The ladder base and g2 worlds and the four F29 holdouts are rendered in
Cycles by A2's rig, unchanged (`a2_blender_render.py` sha `18132cd2…`, R1,
256 samples, seed 0), and assembled by `a2_assemble_world.py`.

**3.3 Secondary: the extrapolation corner (F38's split, 200 epochs).**
U-loud is the Cycles side. Mext (`pm_f31fix_loud_cam`, MuJoCo, seeds 10–14)
is the MuJoCo side. It is queued last. If the run stops before it finishes,
its absence is reported and nothing is substituted.

**Budget.** About 108 trainings, about 28–32 h (A5's log puts a 1876-scene run at about 10 min per 50 epochs), plus about 1.5 h of Cycles
rendering (24,576 + 8,192 images), all unattended via
`scripts/a6_autopilot.sh`. The autopilot is restartable and training waits
for AC.

**Disclosed deviations from F27b/F28/F29 apparatus** (the rules are untouched):

| apparatus | originals | A6 |
|---|---|---|
| batch | 32 | 16 (F40's) |
| epochs | 50 | 200 (the manipulated variable) |
| worlds | MuJoCo, before the tilt fix | the fixed tilt ramp, above-floor cameras, Cycles |
| encoding | GPU (before the 29f4c9a fix) | CPU |
| joint seeds per arm | 3 | all seeds of the cell (5 for loud) |
| F29 holdout seed | 2941 | 2943 |
| coupling r | carried from F27's report | recomputed on each A6 world's train split |

## 4. Readouts

- **`crossview_measure`** (unchanged), for every cell: held-out behaviour gain
  on the world's own test split, nested friction and log density in z, and
  latent PR.
- **`scripts/a6_unity.py`.** It imports F28's and F29's measurement functions
  unchanged, and changes only paths, the arm map, CPU encoding and the
  all-seeds lists. It writes:
  - `unity/f28_all.json` and `unity/f29_all.json` in the frozen verdict
    scripts' schemas;
  - `unity/f28_escaped.json` and `unity/f29_escaped.json`, the secondary.

## 5. Gates, hypotheses and rules

**5.1 Budget × data** (`scripts/a6_verdicts.py`, which uses **A5's rule
unchanged**):
- RISES: Δ ≥ +0.05 and t ≥ 2.5;
- FALLS: Δ ≤ −0.05 and t ≤ −2.5;
- NULL: |Δ| < 0.02;
- INCONCLUSIVE otherwise.

Welch t throughout.

| hypothesis | Δ |
|---|---|
| H1 budget at 471 | P471e200 − P471e50 |
| H2 data at 200 epochs | P1876e200 − P471e200 |
| H3 equal steps | P471e200 − P1876e50. FALLS = data beats budget at equal steps; RISES = budget beats data |
| H4 data at 50 epochs | P1876e50 − P471e50. F40's H1, with fresh seeds |
| H5 renderer | P471e200 − M471e200 |
| H6 MuJoCo, data at 200 epochs (Amendment 1) | M1876e200 − M471e200 |
| H7 renderer at 1876 × 200 (Amendment 1) | P1876e200 − M1876e200 |

- **The gain spread is now large.** F40's sds run to 0.35, so NULL (|Δ| < 0.02)
  is practically unreachable, and INCONCLUSIVE is the "no detectable
  difference" outcome. This is accepted, so that the rule stays A5's.
- **G1:** every graded run's PR ≥ 8 and finite. A failure withholds the
  hypotheses touching that cell.
- **G2:** C471e200 and U-ctrl read < 0.10 on friction and log density nested.
  A failure withholds all of 5.1.
- **Secondary:** the extrapolation corner, U-loud − Mext, by the same rule,
  reported descriptively.

**5.2 Unity.** These are graded by the **frozen `scripts/f28_verdicts.py` and
`scripts/f29_verdicts.py`, byte-identical**, on a6_unity's reports. Every
constant, gate and band is theirs, including:
- **F28:** the BIASED gate (learned_D at ctrl ≤ −0.10 → VOID); the PR
  collapse floor of 8; the probe-R² gates; the Jacobian gate; the H2a power
  anchor; H2 CONTENT / NULL (g2 vs ctrl); H3 disjoint bounds; and H4
  Spearman, descriptive.
- **F29:** the H0 kill switch (min gain ≥ 1.5 for **both** students on loud);
  H2 POSITIVE ≥ +0.15 / NEGATIVE ≤ −0.15 with |t| ≥ 2.5, NULL |adv| < 0.05;
  H3 across the ladder; the r-match and 100 %-outside gates; and the
  retraining-sanity gate.
- **F10.** Every directional-coherence value is reported with its seed's
  gain-over-mean (`gain_over_mean_per_seed`), never alone.

**5.3 All seeds primary; escaped-only secondary (decided now).**
- **Primary:** the primary unity verdicts use every seed of every unity cell.
- **Escape:** a run has escaped if its held-out gain on its own world's test
  split is ≥ 1.5 (F29's kill-switch value).
- **Secondary:** the escaped-only reports filter joint seeds and
  behaviour-only pairs by that rule. They are graded by the same frozen
  scripts and labelled **secondary, conditioned on a correlate of the
  outcome**. They never carry a headline verdict.
- **Escape fractions** for every cell, together with per-seed values and
  medians, are reported at equal prominence with every verdict.

**No re-runs and no added seeds.**

## 6. Predictions (Mac session, 2026-12-20, before any A6 training)

- **P1. G1 passes in every primary cell: 85 %.**
- **P2. H1, budget at 471, RISES: 92 %.** The exploratory seeds read 5.4–6.1
  against F40's 0.49.
- **P3. H2, data at 200 epochs, RISES: 45 %.** INCONCLUSIVE 45 %, NULL 5 %,
  FALLS 5 %. The exploratory 5.68 against 6.60 suggests data adds something
  at a fixed budget, but 1876 × 200 may saturate near 7.
- **P4. H3, equal steps.** FALLS (data beats budget at equal steps) 50 %,
  INCONCLUSIVE 35 %, RISES 10 %, NULL 5 %.
- **P5. H4, data at 50 epochs, RISES (F40 replicates on fresh seeds): 85 %.**
  The 15 % allows for F40's bimodal escape. Fresh seeds at 1876 × 50 may not
  all escape.
- **P6. H5, renderer, RISES: 95 %.**
- **P7. Escape at P471e200 is 10 of 10: 70 %.**
- **P8. F28:**
  - H1 at ctrl comes out CLEAN: 60 %.
  - The BIASED gate trips (VOID): 10 %.
  - H2 (g2 vs ctrl) CONTENT: 25 %, NULL 40 %, INCONCLUSIVE 35 %.
- **P9. F29:**
  - The H0 kill switch passes: 55 %. Behaviour-only students must also reach
    1.5 on F29's holdout.
  - Given H0, H2 POSITIVE 35 %, NULL 15 %, INCONCLUSIVE 30 %, NEGATIVE 20 %.
- **P11 (Amendment 1). H6, MuJoCo data at 200 epochs, RISES: 35 %.** INCONCLUSIVE 50 %,
  NULL 10 %, FALLS 5 %. M1876e200 escapes (gain ≥ 1.5) in at least 5 of 10 seeds:
  15 %. Its mean gain stays below 1.0: 60 %.
- **P12 (Amendment 1). H7, renderer at 1876 × 200, RISES: 92 %.**
- **P10. Secondary corner: U-loud − Mext RISES: 70 %.** U-loud's mean gain on
  the corner ≥ 2.0: 50 %. The cubic oracle on the corner reaches 16.6, but
  15-NN only 2.1. Whether P0 extrapolates like the cubic is open.

## 7. What each outcome means

- **H1 RISES and H3 INCONCLUSIVE or RISES.** Budget, not data, opens the
  behaviour route, which confirms F40's exploratory reading.
- **H3 FALLS.** At equal steps, more data helps: data matters beyond steps.
- **H4 does not RISE.** F40's registered H1 fails to replicate on fresh seeds,
  and the correction is issued at F40 with equal prominence.
- **M1876e200 escapes (Amendment 1).** MuJoCo's pictures carry enough of the
  essence once data and budget are both large. F40's "the renderer is necessary"
  is corrected to "MuJoCo needs more of both", with equal prominence at F40.
  If it stays stuck, the renderer gap survives its strongest test at this scale.
- **F28 H2 CONTENT** (with H1 CLEAN, not VOID). F28's "directional coherence
  is zero" was regime-specific, and the walk-back is committed at F28 with
  equal prominence. **NULL** extends F28's zero to the regime where material
  demonstrably drives behaviour.
- **F29 H2 POSITIVE.** Unity has an operational signature once the essence
  reaches the pixels, and F28/F29's standing headline is revised. **NULL or
  NEGATIVE** extends F29 to this regime. **WITHHELD by H0** means F29's
  apparatus threshold was not met, a finding in itself (for example,
  behaviour-only students fail to escape).
- **The escaped-only secondary disagrees with the all-seeds primary.** This
  is reported as an escape-dependence, never as the verdict.

## 8. What this does not test

It does not test F30 (unlabelled scaling), real objects, other architectures,
resolution other than 128 px, or a dynamics head. It also does not test
whether F27's magnitude coherence moves: F27 showed that joint training
manufactures it.

## 9. Reproduce

```bash
# worlds (done before the freeze; see section 2)
for spec in "base 1 1" "g2 1 2"; do set -- ${=spec}
  python -m pseudomarble.data.generate_mujoco --output data/pm_a6u_$1 --num-scenes 512 \
    --views 16 --resolution 128 --seed 1234 --shapes box --coupling-alpha $2 \
    --coupling-gain $3 --camera-layout above
done
ln -s $PWD/data/pm_f31fix_ctrl_cam data/pm_a6u_ctrl; ln -s $PWD/data/pm_f31fix_loud_cam data/pm_a6u_loud
ln -s $PWD/data/pm_f31fix_ctrl_cam_cyR1 data/pm_a6u_ctrl_cyR1
ln -s $PWD/data/pm_f31fix_loud_cam_cyR1 data/pm_a6u_loud_cyR1
python scripts/a6_unity.py generate-holdout
# everything else (renders, 98 trainings, measures, all verdicts)
nohup caffeinate -is scripts/a6_autopilot.sh > runs/a6/autopilot.out 2>&1 &
cat runs/a6/verdicts.txt runs/a6/unity/*.txt
```
