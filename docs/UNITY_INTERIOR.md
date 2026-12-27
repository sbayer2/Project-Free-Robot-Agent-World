# A8 — Unity on familiar-range boxes: joint vs behaviour-only on the interior split

**Status: FROZEN preregistration, 2026-12-27, on the owner's choice of option (c).**
Draft 1 is the parent commit; nothing in §3–§6 changed at the freeze. The owner added
no odds. **The run starts on the owner's go.** The owner may switch to 12 + 12 (about
22 h) by amendment *before* the go.

**Amendment 1 (2026-12-27, before the go; the owner chose "slightly tighter"):** 12 + 12
students (seeds 50–61, about 22 h), up from 10 + 10. This changes only §3's count and §7's
computed odds. §6, and so its hash, is unchanged.

**§6 is hashed.** Its SHA-256 covers the bytes from the `## 6.` heading line up to the
`## 7.` heading:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/UNITY_INTERIOR.md | shasum -a 256
      23be3b5b72c31a6a3740bdae2b5d75af2a20e9b39781e8972db328b7e93c0c8c

## 1. Why

A7 (F42) asked the unity question on F29's holdout, boxes whose friction and
bounciness lie **outside** the training range.
- **g2:** a registered NULL (joint = specialist within ±6 %).
- **loud:** withheld, for two reasons that A8 fixes:
  1. a min-over-students gate tripped on 2 stuck models of 44;
  2. more fundamentally, **outside the training range, models scatter about ±40 %
     from one another.** That is twice the ±20 % that was estimated from A6's 8 loud
     models, so even 22 + 22 could only detect about ±50 %.

**Inside the training range** (the 41 interior test boxes of F40/F41), models agree
closely. A6's 10 joint models at 1876 scenes × 200 epochs scatter by a log sd of
**0.068** (about ±7 %).

**The question (the thesis, familiar-range version).** Does a model that learns to
redraw a box's pictures *and* predict its drop / tilt / push behaviour (joint) predict
the behaviour of **new boxes within the familiar range** better than a model trained
only to predict behaviour (specialist)?

## 2. What is known before A8 (disclosed)

- **F42 (A7):**
  - g2 NULL, ctrl and base NULL;
  - loud specialist ahead by about 12 % out of range (withheld);
  - on their own default-split test, the loud specialists' median gain was 5.01
    against the joint's 4.50 (about +11 % for the specialist).
- **A6:**
  - joint at 1876 × 200 on this split: gains 7.84–10.16, mean 8.64, log sd 0.068;
  - **no behaviour-only model has been trained at this setting,** so the specialist's
    scatter is unknown (§7).
- **Timing:** A6's log shows about 56 min per 1876-scene × 200-epoch run.

## 3. Design

- **World:** `pm_a5_loud_cyR1_L3`, the Cycles R1 loud world (coupling gain 8). It has
  1876 training boxes and the **41 interior test boxes**, the same test set as F39–F41.
- **Training:** P0, MLX, lr 2e-4, batch 16, **200 epochs**, CPU-encoded readouts.
- **Students:**
  - joint (`U_s50`…`U_s61`): the default loss;
  - specialist (`B_p0`…`B_p11`): `--render-weight 0`. Pair k shares init seed 50 + k.
- **Count:** **12 + 12 = 24 trainings, about 22 h** (Amendment 1).
- **Seeds 50–61 are fresh:** A6 used 10–19 and A7 20–41.
- **Not included:** no ctrl, g2 or base arms (A7 registered those), no render-only
  models, and no F28. F28's H2 is unreadable by design at this scale and its probe is
  fragile on worlds without material; its readings across A6/A7 are descriptive and
  near zero.

## 4. Readouts

`crossview_measure` (unchanged) gives, per student: held-out gain on the 41 interior
test boxes (primary), latent PR (G1), and friction / log density in z (descriptive).

## 5. Rules (`scripts/a8_verdicts.py`)

**Primary:** A7's rule, imported unchanged (`a7_verdicts.arm_rule`).
- **The statistic:** advantage = mean log gain(joint) − mean log gain(specialist), with
  Welch t and margin δ = log 1.2.

| verdict | condition |
|---|---|
| **POSITIVE** | advantage ≥ +δ and t ≥ 2.5 |
| **NEGATIVE** | advantage ≤ −δ and t ≤ −2.5 |
| **NULL** | the 90 % CI lies inside (−δ, +δ) |
| **INCONCLUSIVE** | otherwise |

- **Every student enters** (the all-seeds rule).

**Gates (a failure withholds the verdict).**
- **G1:** every run's PR ≥ 8 and finite.
- **STUCK:** at most 2 students per side below gain 1.5. This replaces F29's
  minimum-over-every-student gates (F42's lesson).
- **No retraining gate:** here the specialist's own-split gain *is* the outcome, so
  such a gate would be circular.

**No re-runs and no added seeds.**

## 6. Predictions (Mac session, 2026-12-27, before any A8 training)

- **P1. Primary:**
  - NULL 55 %;
  - INCONCLUSIVE 20 %;
  - NEGATIVE 20 %;
  - POSITIVE 5 %.
- **P2. The specialist's point estimate is ahead (advantage < 0): 70 %.** A6 and A7's
  own-split medians favoured the specialist by about 11–16 %.
- **P3. No student is stuck: 90 %** (0 of 30 so far at 1876 scenes).
- **P4. The specialist's log-gain sd is ≤ 0.15: 70 %.**

## 7. Ways this yields no answer (computed odds, and compute at risk)

| risk | computed odds | at risk | note |
|---|---|---|---|
| STUCK gate (more than 2 stuck in a side of 12) | about 0.2 % per side at the pooled 2.1 % stuck rate (0 / 30 observed at 1876 scenes) | the verdict | binomial, P(X ≥ 3), n = 12, p = 0.021 |
| G1 (a collapsed latent) | about 1 % | the verdict | no G1 failure in the about 320 P0 runs of A3–A7 |
| **the specialist scatters more than the joint** | unknown | precision | detectable at 80 % power with 12 + 12 if the specialist sd is 0.07 / 0.15 / 0.25: ±10 % / ±17 % / ±28 % |
| a true gap of 10–20 % reads INCONCLUSIVE | about 20 % (P1) | interpretability | if the specialist sd is 0.15, NULL needs |true gap| < about 11 % |
| power-down or restart | low | none (restartable) | watchdog at 7 % |

## 8. Pre-flight (before the freeze; mechanics only)

`a8_verdicts.py` was run on A6's reports. *(No behaviour-only model exists at this
setting, so the pre-flight can check the mechanics but not the specialist's scatter.)*
- A6 P1876e200 as both arms: **NULL** (90 % CI −5.1 % to +5.4 %).
- A6 P1876e200 against P1876e50, a real 32 % difference: **POSITIVE** (+32.0 %,
  t 6.69).

The rule neither invents nor misses a real difference. Both gates pass, and the stuck
gate's thresholds are tested (`tests/test_a8.py`).

## 9. Reproduce

```bash
nohup caffeinate -is scripts/a8_autopilot.sh > runs/a8/autopilot.out 2>&1 &
cat runs/a8/verdicts.txt
```
