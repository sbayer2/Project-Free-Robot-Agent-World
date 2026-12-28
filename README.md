# Batting Practice

*(Formerly **pseudo-marble**. The Python package and commands keep the old name, `pseudomarble`.)*

> A small, runnable experiment about giving machines a piece of the **physical
> common sense** humans build over a lifetime: understanding an object well
> enough to predict *what it will do when you act on it* — not just what it looks
> like.

**Personal research.** Not affiliated with World Labs, and not an attempt to copy
their [Marble](https://www.worldlabs.ai/) product. It's a thinking instrument you
can actually run on a MacBook Pro.

---

## The big picture

**Rendering** is going from an *idea* of an object to a *picture* of it. Machines
are very good at this now — type "a ceramic cup" and you get a convincing image.

The hard part is the **inverse**. Go from the description or appearance of an
object to *what it will do when you act on it*: how heavy it is, whether it
slides or grips, how it tips, whether it shatters when dropped, whether it can
hold water. That bundle of "what it will do" is the **essence of the thing** — and
it's *physical*, not linguistic.

Here's the gap. When a machine reads "ceramic cup," it treats those words as text
to continue — the next likely token. When *you* read it, you instantly know it's
hard, brittle, roughly the weight of a small apple, that it'll smash if it hits
tile, that it tips if you push its rim. You don't reason this out; you just know
it. You know because you spent a **childhood physically exploring the world** —
dropping, stacking, spilling, breaking, catching things — as a baby, toddler,
child, teenager, adult. That long, embodied curriculum is the advantage we have
over machines, and it's exactly what these systems are missing.

**Marble and Marble-like systems are early attempts to put that physical
understanding inside a model.** Batting Practice is a tiny version of the same idea,
small enough to run and study on commodity hardware.

## A simple way to picture it

Imagine a machine that, given a soda can, hands you both a **photo** of the can
*and* its **weight**.

- It could be **two separate machines in one box** — a camera and a scale that
  know nothing about each other.
- Or it could be **one machine that genuinely understands "full aluminum can,"**
  and produces both the photo and the weight from that single understanding.

From the outside they look identical. The whole question behind world models —
and behind this project — is whether you can build (and recognize) the *second*
kind: one understanding from which both appearance and behavior come.

## Where this sits in Li's taxonomy

Fei-Fei Li's [*A Functional Taxonomy of World
Models*](https://www.worldlabs.ai/blog/taxonomy-of-world-models) is the clearest
map of this landscape. It sorts these systems by what they output:

- **Renderer** — outputs **pixels** (how it looks).
- **Simulator** — outputs **state** (how it behaves: shape, mass, friction).
- **Planner** — outputs **actions** (what to do). Li calls the planner *"the
  inverse of the renderer"* — which is exactly the inversion described above.

Her bet is that these are three views of one underlying understanding.
**Batting Practice focuses on the renderer↔simulator link**: can a single model
understand a thing well enough to produce both how it looks *and* how it behaves —
and is that genuinely *one* understanding, or two outputs glued together?

## What Batting Practice actually does

1. Takes a simple scene — a **shape** (cube, cylinder, …) made of a **material**.
   Materials aren't a short menu; they're sampled along a continuous range, so a
   model can't win by memorizing a handful of names.
2. **Acts on the object** — drops it, tilts it on a ramp, pushes it — and asks
   the model to predict **what happens**: does it bounce, slide, or topple? That
   "what it does when acted on" *is* the physical essence we care about (not just
   three static numbers). A tall object topples where a squat one slides, so
   **shape and material genuinely interact**.
3. **Measures whether looks and behavior come from one understanding** or are
   just bolted together — by nudging the model's internal state and checking
   whether how it *looks* and how it *behaves* change together (they should, if
   it's truly one thing).

> The full task design — continuous materials, the drop/tilt/push probes, and the
> held-out essence regions — is in [`docs/BEHAVIOR_TASK.md`](docs/BEHAVIOR_TASK.md).

It runs on Apple-silicon (MLX/Metal), with training data anyone can generate
using free tools (MuJoCo, optionally Blender) — no industrial GPU cluster.

## The baseball intuition (how to read the numbers)

This analogy makes the training numbers in
[`docs/FINDINGS.md`](docs/FINDINGS.md) readable without the jargon.

Think of the model as **a batter who can't strike out and never tires**. It
learns to hit by facing a pitching machine.

| In the experiment | In baseball |
|---|---|
| the model | the batter |
| one scene (one training example) | one pitch |
| the training set (471, 935 or 1,876 scenes) | the bucket of pitches in the machine |
| one **epoch** | one practice session: every pitch in the bucket once, in shuffled order |
| 10 **seeds** | 10 cloned batters, each with slightly different starting habits (initial weights) and a different shuffle order |
| the held-out test (e.g. A4/A5's 41 interior scenes) | pitches from the middle of the range that the batter never saw in practice |
| held-out **gain** | how much better than an eyes-closed batter who always swings at the average spot. 1.0 = no better; 6.6 = errors about 1/6.6 as large |
| **escaped** (gain ≥ 1.5) | the batter clearly beats blind guessing |
| Blender Cycles renders | a clear view of the ball's spin |
| MuJoCo renders | the same pitch through a foggy window |
| the no-material **ctrl** world | a pitcher whose grip has nothing to do with the spin |

**What the batters did (F38–F40, 50 sessions unless stated; gain on the
held-out pitches):**

| practice | clear view (Cycles) | foggy window (MuJoCo) | ctrl |
|---|---|---|---|
| 471 pitches | 0.50 | 0.63 | 0.98 |
| 935 pitches | 2.20 (4 of 10 clones escape) | 0.73 | — |
| 1,876 pitches | **6.60** (all 10 escape) | 0.74 | 1.01 |
| 471 pitches, **200 sessions** (exploratory, 3 clones) | 5.4–6.1 | 0.75–0.81 | 1.00 |

- **Halfway through learning looks worse than not trying.** At first, the
  clear-view batter scored *below* blind guessing. Reading the spin wasn't
  hurting him; he hadn't finished learning to use it.
- **Practice length did most of the work.** The small bucket with 200
  sessions came close to the big bucket.
- **The fog is a hard limit.** The foggy-window batter never escaped. He can
  read how bouncy the ball is, but not its grip, and the swing depends on
  both together.

**Practice against bucket size, properly (A6 → F41).** Ten fresh clones per
camp:

| practice (clear view) | gain | escaped |
|---|---|---|
| 471 pitches × 50 sessions | 0.50 | 0 / 10 |
| 471 × 200 | 5.89 | 10 / 10 |
| 1,876 × 50 | 6.57 | 10 / 10 |
| 1,876 × 200 | **8.64** | 10 / 10 |
| foggy window, 1,876 × 200 (his fairest chance) | **0.66** | 0 / 10 |

- **Both levers help:** practice opens the door, and a bigger bucket adds a lot
  on top.
- **The fog never lifts,** even with 4× the pitches and 4× the practice.

**One understanding or two skills?** This is the project's real question. It
compares an **all-rounder** (learns to describe the pitch *and* hit it; joint
training) with a **specialist** (learns only to hit; behaviour-only), now on
batters who can see the spin. A difference only counts if it is at least ±20 %.

| test | pitches | all-rounder vs specialist | verdict |
|---|---|---|---|
| A7 → **F42**, medium-revealing pitcher (g2) | beyond the practice range | −0.2 % (−6 % to +6 %) | **no difference** |
| A7 → **F42**, most revealing pitcher (loud) | beyond the practice range | specialist ~13 % ahead | withheld (2 of 44 clones stuck); a +20 % all-rounder edge is ruled out |
| A8 → **F43**, loud | familiar, inside the range | 8.70 vs 8.76: −1.0 % (−8 % to +7 %) | **no difference** (registered) |

- **The specialist reads the spin just as well** (grippiness 0.96, weight 0.94
  in `z`), though nobody asked him to describe it. Hitting practice alone
  teaches what he needs.
- **Bottom line at this scale:** learning to describe the pitch adds nothing
  to hitting it, familiar or unfamiliar. The summer's "no unity signature"
  (F28/F29) now holds, as a registered result, where the essence reaches the
  pixels and drives behaviour.
- **Open:** a much bigger model, other architectures or training styles, real
  objects.

The same story, written for a class, is in the
[lab notebook](https://claude.ai/artifact/G1eRdPJv4VZaaxavTzX7HJ) (entries
36–41).

### Definitions

- **Scene:** one object (a shape made of a sampled material), photographed
  from 16 cameras and acted on by the probes. One training example.
- **Probes:** drop it, tilt it on a ramp, push it. The behaviour target is 21
  numbers: 3 probes × 7 outcome fields (`probes.py`).
- **Essence:** the hidden material, i.e. density, friction and restitution
  (`materials.py`).
- **Latent (`z`):** the model's compact internal summary of a scene. The
  render head and the behaviour head both read from it.
- **Render head / behaviour head:** the parts that turn `z` into a picture,
  or into predicted behaviour.
- **Epoch:** one full pass through the training set.
- **Seed:** the random starting point (initial weights and data order).
  Every result is reported over several seeds; a single seed is a smoke test.
- **Held-out gain:** MSE of always predicting the training mean ÷ MSE of the
  model, on scenes not trained on (`heldout_gain` in
  `models/train_torch.py`). 1.0 means no better than the mean.
- **Escaped:** held-out gain ≥ 1.5 (F29's kill-switch value, reused in A6).
- **Interior / extrapolation holdout:** the test scenes come from the middle
  of the material range (A4/A5) or its heavy-and-bouncy corner (the default,
  `splits.py`).
- **ctrl world:** appearance is drawn independently of the physics, so
  pictures carry no material. It is the shape-only reference.
- **Cycles / MuJoCo:** the two renderers. MuJoCo is the simulator's simple
  rasteriser; Cycles is Blender's path tracer, run on A2's frozen rig
  (F37).
- **Joint / disjoint (F29):** one model trained on both picture and behaviour,
  against separately trained render-only and behaviour-only models.
- **Directional coherence (F28):** nudge `z` along a material direction and
  check whether the look and the behaviour change together.
- **PR (participation ratio):** how many dimensions of `z` are actually in
  use. A collapsed model has a low PR (F10).
- **Preregistration / freeze:** predictions and pass/fail rules are written
  and fingerprinted (§6 sha256) before any result exists.

## Why it has value

- It's a **runnable, honest, small-scale probe** of the central question behind
  world models: *can a machine hold the physical essence of an object the way a
  person does?*
- It produces a **measurement** for whether a system's looks and physics actually
  share one understanding — something even large systems leave fuzzy.
- It's **reproducible on a laptop**, for everyday coders, not just industry labs.

## Being honest about the limits

- **We can't measure real friction.** We hand the model plausible textbook
  values, so it's learning a simplified world, not the real one. (`materials.py`)
- **A small model might just memorize.** So we test it on shape+material
  combinations it *never saw together* — if it gets those right, it learned the
  rule, not the examples. (`splits.py`)
- **Maybe "glued together" works just as well** as one shared understanding. We
  said up front we'd report that if it happened, and largely it did — see the
  headline below. On the MuJoCo worlds at 50 epochs, the shared latent learns a
  small, real coupling, but what it actually uses is the object's *shape*, not
  its hidden material.
  - **Since F40 (2026-12-20):** with Blender Cycles renders and a large enough
    training budget, the material in `z` *does* drive held-out behaviour (gain
    6.6 against about 1.0 for shape alone). MuJoCo renders never get there.
  - That is a prediction result, not unity. **F42 and F43 (2026-12-26/28)**
    tested unity on the Cycles worlds, where the essence does reach the
    pixels. A behaviour-only specialist learns the same material and predicts
    as well as the joint model (F43: −1.0 %, 90 % CI −8.3 % to +6.9 %, a
    registered NULL). So "glued together" works just as well here too.

The deeper background argument — Li's taxonomy, what Marble is and isn't, and how
this project relates to it — lives in
[`docs/TAXONOMY_NOTES.md`](docs/TAXONOMY_NOTES.md).

## Quick start

```bash
# core logic + tests — no MuJoCo/Blender/MLX needed
python -m pytest                      # or: python tests/test_materials.py

# generate a tiny SYNTHETIC dataset (primary path: MuJoCo, native on Apple silicon)
pip install -e ".[mujoco]"
python -m pseudomarble.data.generate_mujoco \
    --output data/pseudo_marble --num-scenes 16 --views 16 --resolution 256 \
    --render-workers 0 --sim-workers 0   # phase-aware: small GPU render pool, wide CPU sim

# REAL scanned objects (Google Scanned Objects) — measured mass + concave physics
pip install -e ".[gso]" coacd
python -m pseudomarble.data.generate_gso \
    --gso-root /path/to/google_scanned_objects --output data/pm_gso --views 16 --workers 0
# (the mesh physics path is sandbox-verified: python scripts/smoke_gso.py)
```

Full setup (including the optional Blender path and Apple-silicon/MLX) is in
[`docs/HOWTO.md`](docs/HOWTO.md).

## Status

> **Latest (December 2026, F37–F43).**
> - **Path-traced pictures carry the material; MuJoCo's don't.** Blender
>   Cycles renders make friction and density readable at 0.97–0.99 (F37).
> - **With those pictures and enough training, the model's `z` drives
>   held-out behaviour:** gain 8.6 against about 1.0 for shape alone and 0.66
>   for MuJoCo (F40–F41).
> - **No unity advantage.** Joint training does no better than a
>   behaviour-only specialist, on out-of-range boxes (F42, NULL where
>   readable) and on familiar ones (F43, registered NULL).
>
> The older headline below describes the MuJoCo-era results.

> **Headline (the F18→F21 arc is closed).** A shared latent *does* learn a small,
> real coupling between looks and behavior (+0.146, 20 seeds). But the prediction
> gain behind it is **shape-driven, not essence-driven**: a model shown only the
> object's silhouette — no density, friction or restitution — scores 1.33×, and
> the trained model scores 1.41×, against a fair ceiling of 2.31×. It extracts
> roughly **8% of the reachable material signal**. Making the material more
> available (less noise) and more legible (256 px, oblique lighting) moves that
> number by ~0. **Render fidelity is not the barrier** — *for those MuJoCo-side
> levers at 50 epochs; F40 shows a path tracer plus a larger budget is.* The negative is reported
> at equal prominence with the positive — see
> [`docs/FINDINGS.md`](docs/FINDINGS.md) and
> [`artifacts/RETROSPECTIVE.md`](artifacts/RETROSPECTIVE.md).
>
> **Open question (preregistered, not yet run):** that evidence is consistent
> with two readings — the authored coupling was too *faint* to exploit, or the
> architecture cannot route material essence to behavior at *any* strength.
> Nothing so far separates them: the fidelity levers cleaned and lit the signal
> without ever making it stronger. [`docs/ABO_COUPLING.md`](docs/ABO_COUPLING.md)
> (F22) preregisters the experiment that does, with a plain-English explanation
> in its Appendix A.
>
> **Latest (F37, 2026-12-18): the renderer was capping what the photos show.**
> The same 512 materials were re-rendered with a path tracer (Blender Cycles)
> in place of MuJoCo's rasteriser. Nothing else changed: cameras, lighting,
> folds and readout are identical. A linear pixel readout then recovers
> friction at R² 0.97 (MuJoCo 0.62) and log density at 0.98–0.99 (MuJoCo
> 0.51–0.53). All four preregistered gates pass, and the verdict is
> DEPENDENT ↑ on every readout and every seed. Every pixel-legibility number
> above is therefore a MuJoCo-specific *lower bound*. This concerns the
> appearance side only: no model was trained, and the behavior results
> stand. Next is a separately preregistered trained-model arm on the Cycles
> worlds ([FINDINGS F37](docs/FINDINGS.md),
> [`docs/RENDERER_ROBUSTNESS.md`](docs/RENDERER_ROBUSTNESS.md)).
>
> **And the model keeps it (F38, 2026-12-18).** Trained on the Cycles
> pixels, the same encoder holds friction at 0.86 (was 0.42) and density
> at 0.82 (was 0.02). All 20 seeds separate from the MuJoCo-trained arm.
> But held-out behavior prediction *fell* to chance (gain 1.043 → 1.001):
> far more material in the latent did not help predict how objects move.
> The essence reaches the latent and still doesn't reach behavior
> ([FINDINGS F38](docs/FINDINGS.md), [`docs/CYCLES_TRAINED.md`](docs/CYCLES_TRAINED.md)).
>
> **Not an edge effect (F39, 2026-12-19).** Re-tested on objects from the
> *middle* of the training range, the drop got larger. Models whose latent
> carries material predict held-out behavior *worse than a constant guess*
> (MuJoCo-trained 0.63, Cycles-trained 0.50). Models trained on worlds where
> looks carry no physics stay at the guess (0.98). At this data scale, letting
> the behavior head see material hurts generalization
> ([FINDINGS F39](docs/FINDINGS.md), [`docs/HOLDOUT_KIND.md`](docs/HOLDOUT_KIND.md)).
>
> **Then it opened (F40, 2026-12-20).** Train longer and the penalty flips.
> With path-traced (Cycles) pixels, the same model predicts held-out
> behavior **5–7× better than a constant guess** (gain 6.6 with 1,876 scenes,
> 5.4–6.1 with 471 scenes at 4× the training steps). A no-physics control
> stays at 1.0, and MuJoCo-rendered training never gets above 0.81. The
> F38/F39 penalty was under-training. The barrier was the renderer *and*
> the training budget, together. The budget part is exploratory, and a
> registered replication is next ([FINDINGS F40](docs/FINDINGS.md),
> [`docs/DATA_SCALING.md`](docs/DATA_SCALING.md)).
>
> **Registered (F41, 2026-12-24).** With 10 fresh seeds per cell, both training
> budget and data open the behavior route on Cycles pixels: 471 scenes go from
> 0.50 at 50 epochs to 5.89 at 200 epochs, and 1,876 scenes at 200 epochs reach
> 8.64, about 73 % of a perfect-knowledge oracle. MuJoCo pixels never escape,
> even at 4× data × 4× budget (0.66). Unity still shows no signature: models
> trained only on behavior learn the same material and transfer at least as well
> as jointly trained ones. Both frozen unity verdicts were withheld by gates, so
> this is the consistent direction, not a registered null
> ([FINDINGS F41](docs/FINDINGS.md), [`docs/BUDGET_UNITY.md`](docs/BUDGET_UNITY.md)).
>
> **Unity re-test (F42, 2026-12-27).** Is it one understanding or two skills? On
> the mid-coupling world, a model trained to both draw and predict and a model
> trained only to predict perform **identically within ±6 %**, a registered null.
> On the loudest world, the behavior-only specialist is about 12 % ahead, and a
> +20 % unity edge is ruled out by the 90 % interval. That verdict was formally
> withheld because 2 of 44 students never trained up. No measurable benefit from
> one shared essence, at this scale
> ([FINDINGS F42](docs/FINDINGS.md), [`docs/UNITY_REFLIGHT.md`](docs/UNITY_REFLIGHT.md)).
>
> **Settled at this scale (F43, 2026-12-28).** On new boxes within the familiar
> range, a model that learns to both draw the boxes and predict their behavior
> scores **8.70**, and a behavior-only model **8.76**. The difference is −1 % (90 %
> range −8 % to +7 %), a registered null. Both learn the same friction and density
> from the pictures. One shared essence behind looks and behavior gives no measurable
> benefit here ([FINDINGS F43](docs/FINDINGS.md),
> [`docs/UNITY_INTERIOR.md`](docs/UNITY_INTERIOR.md)).

| Part | State |
|---|---|
| Continuous materials (no memorizable 10-item menu) | ✅ done + tested |
| Acting on objects: drop / tilt / push → behavior outcomes | ✅ done + tested |
| Held-out *essence regions* (checks understanding, not memorization) | ✅ done + tested |
| The "do look and behavior move together?" measurement | ✅ done + tested |
| Data generation — MuJoCo (primary), Blender (optional, appearance) | ✅ done; runs on your Mac |
| Dataset loader (images + behavior targets, batched) | ✅ done + tested |
| Encoder + behavior head (MLX trainer; numpy forward stand-in) | ✅ authored + forward-tested; trains on the Mac |
| Training verified in-sandbox (PyTorch CPU stand-in; loss drops) | ✅ done + tested |
| Render head (appearance): conv decoder → mean-view reconstruction | ✅ done + tested (128px/~1M trains) |
| Coherence benchmark harness (shared vs. glued, with controls) | ✅ done + tested |
| Real-render coherence: learned +0.146 behavior / +0.123 essence | ✅ 20 seeds, lr 5e-4 ([FINDINGS F13](docs/FINDINGS.md)) |
| Encoder-collapse mechanism identified and fixed | ✅ F10→F12: collapse is early-LR overshoot; 5e-4 trains 20/20 healthy |
| Oracle ceiling: the gain is shape, not essence | ✅ F18: model 1.41× vs shape-only 1.33×, shape+appearance 2.31× |
| z-appearance probe + appearance auxiliary head | ✅ F19/F20: latent retains color; forcing material channels in does not lift behavior |
| Render-fidelity ladder (noise + oblique 256 px lighting) | ✅ F21: neither lever moves behavior gain off ~1.5; render is not the barrier |
| Real scanned objects (GSO): measured mass + concave mesh physics | ✅ data layer done; **physics path sandbox-verified** ([GSO_EXPERIMENT.md](docs/GSO_EXPERIMENT.md)) |
| Real-product reality test (ABO) | ⚠️ VOID by preregistered gates ([FINDINGS F14/F16](docs/FINDINGS.md)); probe battery mass-blind under assumed contact params |
| Renderer robustness: MuJoCo vs Blender Cycles, same materials | ✅ F37: DEPENDENT ↑ — Cycles pixels carry far more friction/density (0.97–0.99 vs 0.51–0.63); gates pass |
| Trained encoder on Cycles worlds | ✅ F38: material in z RISES (friction 0.42→0.86, density 0.02→0.82); held-out behavior gain falls to chance |
| Interior holdout: is the behavior drop an edge effect? | ✅ F39: no — MJ_HIGHER; material-informed models fall below the train-mean baseline on interior objects |
| Labelled-data scaling + training budget | ✅ F40: Cycles-trained behavior gain 0.49 → 6.60; budget (not data) does most of it; MuJoCo ≤ 0.81, ctrl 1.0 |
| Budget × data + unity re-test (Cycles ladder) | ✅ F41: both levers work (Cycles up to 8.64); MuJoCo never escapes; no unity signature (frozen verdicts withheld by gates) |
| Unity re-flight (joint vs behaviour-only, ±20 % rule) | ✅ F42: g2 NULL (±6 %), ctrl/base NULL; loud withheld (2/44 stuck), specialist ~12 % ahead |
| Unity on familiar-range boxes (joint vs behaviour-only, 12+12) | ✅ F43: registered NULL, −1.0 % (CI −8 % to +7 %); same material learned |
| Coupling-strength ladder: is the limit the world or the architecture? | 📋 preregistered, not run ([ABO_COUPLING.md](docs/ABO_COUPLING.md)); staged — cheap synthetic pilot gates the rest |

## Repository layout

```
src/pseudomarble/
  materials.py            # named materials + continuous MaterialSampler (the essence)
  probes.py               # drop/tilt/push actions + behavior-outcome summaries
  splits.py               # held-out essence regions (tests understanding)
  config.py               # settings, sized for a MacBook Pro
  data/
    samples.py            # the shared data format (sample.json, schema v2)
    dataset.py            # loads a dataset: images + behavior targets, batched
    generate_mujoco.py    # primary: renders + drop/tilt/push behavior (synthetic)
    generate_gso.py       # real scanned objects: measured mass + concave mesh physics
    generate_abo.py       # real products (Amazon Berkeley Objects): listed weights
    generate_blender.py   # optional: photorealistic renders, same format
    mesh_validate.py      # checks a 3D mesh is solid enough to have a real mass
    collision.py          # keeps an object's real shape (e.g. a cup's cavity)
    parallel.py           # unified-memory-aware render/sim phase split
  models/
    mlx_net.py            # the trainable encoder + behavior/essence heads (MLX, on Mac)
    numpy_net.py          # same architecture in numpy: forward-only, runs in any session
    torch_net.py          # same architecture in PyTorch CPU: trainable smoke-test stand-in
    losses.py             # framework-agnostic loss reference (tested anywhere)
    train.py              # training loop (MLX); eval on the held-out essence region
    coherence.py          # the "do look and behavior move together?" measurement
    coherence_bench.py    # the shared-vs-glued comparison harness
docs/
  FINDINGS.md             # THE EMPIRICAL RECORD (F1-F21) — read this first
  TAXONOMY_NOTES.md       # background: Li's taxonomy, what Marble is and isn't
  BEHAVIOR_TASK.md        # the continuous + act-on-it task design (v2)
  ARCHITECTURE.md         # design decisions + honest limitations
  HARDWARE.md             # why unified memory shapes the code
  HOWTO.md                # setup & usage
  GSO_EXPERIMENT.md       # real scanned objects: data layer built + sandbox-verified
  ORACLE_CEILING.md       # F18 prereg: the shape-only oracle that reframed everything
  PROBE_APPEARANCE.md     # F19 prereg: what the latent retains, per channel
  APPEARANCE_AUX.md       # F20 prereg: forcing material channels back into z
  RENDER_FIDELITY.md      # F21 prereg: the fidelity ladder (render is not the barrier)
  ABO_COUPLING.md         # F22 prereg: world or architecture? (open; Appendix A = plain English)
  PREDICTIVE_CODING.md    # the Rao & Ballard framing
artifacts/                # RETROSPECTIVE.{md,html} — the public summary of the arc
tests/                    # runnable anywhere, no special hardware
```

## License

[MIT](LICENSE) © 2026 sbayer2. Independent research; not affiliated with or
endorsed by World Labs.
