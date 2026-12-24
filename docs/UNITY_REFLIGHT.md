# A7 — Unity re-flight: is it one understanding or two skills? (F29's design, fresh rule, fixes frozen in advance)

**Status: FROZEN preregistration, 2026-12-24, on the owner's go ("go with 70 runs,
draft and freeze A7").** Draft 2 is the parent commit, and the pre-flight (§8) passed.
Nothing in §3–§6 changed at the freeze. The owner added no odds. **The run starts on
the owner's separate go.**

**§6 is hashed.** Its SHA-256 covers the bytes from the `## 6.` heading line up to the
`## 7.` heading:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/UNITY_REFLIGHT.md | shasum -a 256
      1d483d74d272106c2ec9d87e0ca5ffd97b2b71b1a0131e30e6d6286fbcf28c9d

The autopilot runs from a worktree pinned at this freeze commit.

## 1. Why

A6 (F41) answered its budget × data question cleanly. Both unity verdicts were
WITHHELD by gates:
- **F29:** its retraining gate compared against a constant from F27b's MuJoCo models.
- **F28:** its fixed-α probe broke on rare latent outliers.

The owner's framing: build it, fly it, see how it fails, fix it, fly again. **A6's unity
models are the development flight. A7 is the confirmation flight**, on fresh seeds,
with every fix chosen before any A7 model exists.

The unity question is the project's thesis: does one shared understanding (the essence)
behind looks and behaviour make a model predict behaviour better than a specialist that
never learns to draw?

## 2. What is known before A7 (disclosed)

- **A6's exploratory unity reading** (F41), with A6's own benchmark. Joint minus
  behaviour-only advantage on F29's out-of-hull holdout:
  - ctrl −0.01, base +0.01, g2 −0.08;
  - loud −1.63 (t −1.3; about −18 % relative, on 5 joint vs 3 behaviour-only seeds).

  Behaviour-only z holds the same material as joint z.
- **The development-set diagnosis** (F41 addendum):
  - the F29 constant;
  - F28's latent-outlier fragility, with the clip-plus-nested probe passing 38 of 38
    development models (min R² 0.44);
  - F29's NULL band being unreachable at the current gain scale.
- **Worlds and holdouts are A6's,** already rendered and gate-checked: the `pm_a6u_*`
  ladder and the `pm_a6u_holdout_*_cyR1` holdouts. r reproduces F27's ladder, and the
  holdouts lie 100 % outside the training hull. No rendering is needed.
- **Noise used for sizing:** A6's loud log-gain sd is about 0.20 (joint and
  behaviour-only). Only this spread is used to size the rule; A6's direction is not.

## 3. How A7 differs from A6's unity part

| | A6's unity part (failed) | A7 |
|---|---|---|
| trainings | 38 | 70 |
| compute | about 11 h (about 30 % of A6's 37 h) | about 21.5 h, all of it on unity |
| loud joint vs specialist seeds | **5 vs 3** | **22 vs 22** |
| smallest loud difference it could detect | about ±50 % or more | about ±20 % |
| g2 / ctrl / base seeds | 3 + 3 each | 5 + 5 / 3 + 3 / 3 + 3 |
| render-only models | 12 (3 per world, only 1 per world used) | 4 (only the one F28 uses) |
| F29 benchmark | an old MuJoCo-era constant (3.625), which caused WITHHELD | A7's own joint models |
| F29 pass/fail rule | summer-era bars, which essentially guaranteed INCONCLUSIVE | a fresh ±20 % two-sided rule; F29's rule kept as a footnote |
| F28 probe | fixed setting, broke on outlier scenes | clipped at ±5 sd + cross-validated (passes 38/38 development models) |
| pre-flight | a one-world smoke test, warnings dismissed | the full grader on all 38 A6 models; every gate must pass before freeze |

## 4. Design

**F29's design is kept unchanged.** Joint vs behaviour-only students, on the same data,
with the same seeds (pairs share init with the joint seeds) and the same out-of-hull
holdout.
- **Common settings:** Cycles R1 ladder worlds on the default split; P0, MLX, lr 2e-4,
  batch 16, 200 epochs, CPU-encoded.
- **Seeds start at 20** (A6 used 10–19).

| world | joint (`U-`) | behaviour-only (`B-`, `--render-weight 0`) | render-only (`R-`, F28's reference) | runs |
|---|---|---|---|---|
| **loud** (primary) | 22 (seeds 20–41) | 22 | 1 | 45 |
| g2 | 5 | 5 | 1 | 11 |
| ctrl | 3 | 3 | 1 | 7 |
| base | 3 | 3 | 1 | 7 |
| total | | | | **70**, about 21.5 h |

## 5. Rules

**Primary (`scripts/a7_verdicts.py`): a fresh rule, two-sided, sized from noise alone.**
- **The statistic:** advantage = mean log gain(joint) − mean log gain(behaviour-only) on
  F29's holdout, with Welch t and the margin δ = log 1.2 (±20 % relative).

| verdict | condition |
|---|---|
| **POSITIVE** (unity edge) | advantage ≥ +δ and t ≥ 2.5 |
| **NEGATIVE** (specialist ahead) | advantage ≤ −δ and t ≤ −2.5 |
| **NULL** (no difference that matters) | the 90 % CI lies inside (−δ, +δ) |
| **INCONCLUSIVE** | otherwise |

- **Primary world:** loud. g2, ctrl and base are co-reported by the same rule.
- **Why ±20 %:** a unity advantage smaller than that would not count for the thesis
  (the owner's decision).
- **Power:** at an sd of about 0.20 with 22 + 22 seeds, a true ±20 % difference reaches
  t ≥ 2.5 about 80 % of the time. A true zero gives a 90 % CI of about ±0.10, inside ±δ.

**Validity gates (a failure withholds that world's verdict).** These are F29's apparatus
gates, with their constants unchanged except for one registered fix:
- r match within F29's Amendment-2 tolerance;
- 100 % of the holdout outside the training hull;
- PR ≥ 8 for every student on the holdout;
- **retraining:** behaviour-only train-world gain ≥ 0.85 × **A7's own** mean joint
  own-split gain for that world (registered fix 1);
- **H0, loud:** every joint and behaviour-only student reaches gain ≥ 1.5 on the
  holdout;
- **G1:** every A7 run's PR ≥ 8 and finite;
- **G2:** the ctrl joint z reads < 0.10 on friction and log density.

**F28 (`scripts/f28_verdicts.py`, unchanged).** It runs on `scripts/a7_unity.py`'s
report.
- **Registered fix 2:** every probe (trained, untrained and the renderonly reference)
  is fit on z clipped at ±5 sd (train-split stats), with α picked by inner 4-fold CV on
  the frozen grid.
- Everything else in F28 is unchanged.
- **F10:** every directional value travels with its seed's gain-over-mean.

**Continuity footnote.** F29's own frozen verdict (`scripts/a7_f29_footnote.py`:
`f29_verdicts.py` unchanged, benchmark set to A7's) is reported as a footnote only.

**Secondary: escaped-only, decided now.**
- Only g2 and loud, the worlds where escape is possible.
- Students with own-split gain ≥ 1.5, under the same primary rule.
- Labelled conditioned on a correlate. It never carries a headline.

**No re-runs and no added seeds.**

## 6. Predictions (Mac session, 2026-12-24, before any A7 training)

A6's loud glimpse was about −18 % on 5 + 3 seeds (t −1.3). Shrunk toward zero, the best
guess for the true value is about −10 %: the specialist slightly ahead, because the joint
model spends capacity redrawing the pictures.

- **P1. Loud primary:**
  - NEGATIVE 30 %;
  - NULL 30 %;
  - INCONCLUSIVE 35 %;
  - POSITIVE 5 %.
- **P2. Every validity gate passes at loud: 85 %.** The development set passed every
  gate with the fixes.
- **P3. F28's probe gate passes in all four worlds: 85 %.**
- **P4. F28's directional H2 (g2 vs ctrl) reads CONTENT: 10 %.**
- **P5. ctrl and base read NULL or INCONCLUSIVE, never POSITIVE or NEGATIVE: 90 %.**
  The instrument must read zero where there is no material.
- **P6. Every loud student escapes (gain ≥ 1.5 on its own split): 85 %.**

## 7. Ways this yields no answer (odds, and compute at risk)

| risk | odds | compute at risk | mitigation |
|---|---|---|---|
| F28's probe gate fails on a fresh seed | 10 % | F28 only (measurement, not training) | 38 / 38 development models pass with the fix |
| H0 kill switch at loud (a student below 1.5 on the holdout) | 10 % | the loud primary | A6: 8 / 8 loud students ≥ 6.08 |
| the retraining gate fails in a world | 15 % (mostly g2) | that world's co-report | A6 g2: min 1.93 vs 0.85 × 2.25 = 1.91, a narrow margin |
| a true effect between 0 and ±20 % reads INCONCLUSIVE | about 35 % (P1) | interpretability, not compute | inherent to a ±20 % margin at 22 + 22 |
| F28's H2 reads "unreadable" (its frozen H2a power anchor UNDERPOWERED) | about 60 % | F28's H2 only | **accepted**: it is F28's own design, and the pre-flight shows it. It means no detectable directional content at loud. |
| power-down, restart or battery | low | none (restartable) | autopilot; the watchdog freezes work at 7 % |

## 8. Pre-flight (before the freeze; no new training)

The full A7 measurement and grading pipeline (`a7_unity.py` → `a7_verdicts.py`,
`f28_verdicts.py`, `a7_f29_footnote.py`) runs on A6's 38 unity checkpoints, the
development set. Every gate must pass, and every report must be produced.

**Result (2026-12-24): PASS.**
- **Every gate passes**, with every report produced (`runs/a7_preflight/`, local):
  - A7's G1, G2, retraining (A7 benchmark), H0, r-match, hull and PR gates;
  - F28's gates, including the probe gate under fix 2;
  - the F29 footnote's gates under fix 1.
- **The escaped-only secondary** is produced for g2 and loud.
- **The development-set readings are not predictions of A7;** they are A6's seeds,
  already known. Under A7's rule:
  - loud INCONCLUSIVE (−18.2 %, 90 % CI −39 % to +10 %, on 5 + 3 seeds);
  - g2, ctrl and base NULL.

  F28 reads H1 CLEAN, H2 "NULL (unreadable, H2a UNDERPOWERED)", H3 PASS.
- **One warning is accepted, not resolved:** F28's H2a UNDERPOWERED (§7).

## 9. Reproduce

```bash
nohup caffeinate -is scripts/a7_autopilot.sh > runs/a7/autopilot.out 2>&1 &
cat runs/a7/verdicts.txt runs/a7/unity/f28.txt runs/a7/unity/f29_footnote.txt
```
