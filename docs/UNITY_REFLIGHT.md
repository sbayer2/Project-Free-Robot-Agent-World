# A7 — Unity re-flight: F28 and F29 with A6's failures fixed in advance (DRAFT, not frozen)

*Status: DRAFT 1, 2026-12-24, Mac session, on the owner's go ("do the whole thing
again now that you know"). Nothing is frozen. The freeze needs the owner's decisions
on §9 and the pre-flight in §8 passing.*

## 1. Why

A6 (F41) answered its primary question, but both unity verdicts were WITHHELD by
gates:
- **F29:** its retraining gate compared against F27b's MuJoCo-era constant.
- **F28:** its fixed-α probe broke on rare latent outliers.

The owner's framing: build it, fly it, see how it fails, fix it, fly again. **A6's
unity models are the development flight. A7 is the confirmation flight** on fresh
seeds, with every fix chosen and frozen before any A7 model exists.

## 2. What is known before A7 (disclosed)

- **A6's exploratory unity reading** (F41), with the corrected benchmark: no joint
  advantage. ctrl −0.01, base +0.01, g2 −0.08, loud −1.63 (t −1.3).
  Behaviour-only z holds the same material as joint z.
- **The development-set diagnosis** (F41 addendum):
  - the F29 constant;
  - F28's latent-outlier fragility and the clip-plus-nested probe, which passes
    38 of 38 development models;
  - F29's NULL band being unreachable at gain scale.
- **Worlds and holdouts** are A6's, already rendered and gate-checked: the
  `pm_a6u_*` ladder and the `pm_a6u_holdout_*_cyR1` holdouts. r reproduces F27's
  ladder, and the holdouts lie 100 % outside the training hull.

## 3. Design (as A6's unity part, fresh seeds)

- **The ladder:** Cycles R1 ctrl / base / g2 / loud, default split, P0, MLX, lr 2e-4,
  batch 16, 200 epochs, CPU-encoded.
- **Per world:** joint seeds, plus behaviour-only (`--render-weight 0`) and
  render-only (`--behavior-weight 0 --essence-weight 0`) pairs. The pairs share
  init with the joint seeds.
- **Seeds start at 20.** A6 used 10–19.
- **Counts** are an open decision (§9).

## 4. Fixes registered in advance

1. **F29 benchmark.** `TRAIN_GAIN_JOINT[arm]` is the mean own-split held-out gain of
   **A7's own** joint seeds for that arm, computed by `crossview_measure` before
   F29 grading. Every other F29 constant and rule is unchanged.
2. **F28 probe.** The trained and untrained probes, and the renderonly reference
   probe, are fit on z clipped at ±5 sd (train-split mean and sd) with nested α
   (frozen grid). Everything else in F28 is unchanged: matched channels, Jacobians,
   learned_D, every gate and every band. This applies to every model alike.
3. **The escaped-only secondary** is restricted to the arms where escape is
   possible (g2, loud). It is reported per arm with F29's per-arm co-report rule,
   and needs no ctrl arm.
4. **The F29 bar** is an open decision (§9).

## 5. Readouts and verdicts

These are A6's (`crossview_measure`, `a6_unity.py`, and F28/F29 verdict logic),
with only §4's changes. Every changed constant is printed in the report beside its
F27b-era value.

## 6. Predictions

These are written at the freeze, after §9 is decided.

## 7. Ways this yields no answer (odds, and compute at risk)

| risk | odds | compute at risk | mitigation |
|---|---|---|---|
| F28 probe gate still fails on a fresh seed | 10 % | all of F28 (about 40 % of the run) | clip + nested passed 38 / 38 on the development set; the pre-flight re-checks it |
| F29 H0 kill switch (a loud seed below 1.5) | 10 % | all of F29 | A6: 8 / 8 loud students ≥ 6.08 on the holdout |
| F29 retraining gate (behaviour-only < 0.85 × A7 joint) | 15 % | the affected arm | A6 g2: min 1.93 vs 0.85 × 2.25 = 1.91, a narrow margin |
| a true zero reads INCONCLUSIVE under the verbatim bar | about 80 % if there is no effect | F29's interpretability | §9 option (b) |
| power-down, restart or battery | low | none (restartable) | autopilot, watchdog at 7 % |

## 8. Pre-flight (before the freeze; no new training)

- Run A7's full corrected grader end to end on A6's unity checkpoints (the
  development set).
- Every gate must pass, and every report must be produced, including the
  escaped-only reports.
- Any warning is resolved or explicitly accepted in this document before the
  freeze.

## 9. Open decisions for the owner

- **(a) The F29 bar.**
  - (i) Verbatim bars only. A no-effect outcome will most likely read INCONCLUSIVE.
  - (ii) Verbatim, plus a **scale-free companion** registered now: relative
    advantage, joint ÷ behaviour-only − 1. POSITIVE ≥ +10 %, NEGATIVE ≤ −10 % (both
    with |t| ≥ 2.5 on log gains), NULL within ±5 %. Both are reported, and the
    verbatim one stays the headline comparison with F29.
  - *Mac recommendation: (ii).*
- **(b) Counts and budget** (about 17 min per 200-epoch run):
  - (i) as A6: joint 3 per arm (5 for loud), and 3 behaviour-only plus 3 render-only
    pairs per arm. 38 runs, about 11 h.
  - (ii) 5 joint and 5 + 5 pairs per arm, for power at loud. 60 runs, about 17 h.
  - *Mac recommendation: (ii) for loud and g2, (i) for ctrl and base. 48 runs,
    about 14 h.*
