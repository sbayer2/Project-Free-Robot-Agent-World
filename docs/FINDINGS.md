# pseudo-marble — model & initial sandbox findings

Status: the apparatus is complete **and the headline experiment has been run on the
Mac.** F1–F7 record the model and what the **in-sandbox** (Linux CPU, no Mac) tests
established; **F8** is the first real-MuJoCo result (probe-label stability); **F9**
is the 5-seed coherence measurement (a weak, seed-unstable positive); **F10** is the
20-seed resolution — the mean gain is significant, the "instability" is two training
basins (escaped vs encoder-collapsed), and raw coherence is inflated by the collapsed
basin. **Quote F10, not F9.** **F11** turns the instrument outward: an external LLM
world model (Qwen-AgentWorld) scored against our MuJoCo ground truth — reasoning
format transfers, contact physics doesn't, topple calibration beats our own model.
**F12** closes F10's mystery: encoder collapse is an early-LR overshoot pathology —
at lr 5e-4 all 20 seeds train healthy (20/20 vs 13/20), so the "two basins" were an
avoidable artifact. **F13** is the payoff: unconditional learned coherence **+0.146
(t≈8.3) / +0.123 (t≈5.5)**, both targets clearing the band with no conditioning —
the project's headline number (quote F13). **F14** took the instrument to reality
(ABO, real products, real listed masses) and returned VOID by its own preregistered
gates: with contact parameters assumed constant, the probe battery is nearly
mass-blind, so prediction fails on held-out categories and coherence is
uninterpretable there — the reality test remains open, honestly. **F15** closes the
soft-topple loose end (cleaner labels help the topple field 3.3→5.5×, not the
coupling). **F16** falsifies the cheap F14 repair (within-category holdout: gain
0.975) — the probes, not the split, are binding. **F17** measures the essence's
size with an FSQ bottleneck: behavior saturates at ONE trit (~1.6 bits) while
render starves at fifty, and a 1-trit code nearly doubles learned coherence with
prediction intact. **F18 corrects F17's closing claim** and is the one to quote
on "what is the essence?": an oracle on the generator's own inputs shows the
trained model's held-out gain is **statistically indistinguishable from a
shape-only oracle** (1.41 vs 1.33, CI [1.01, 1.79]) while shape+appearance
reaches 2.31 — the model extracts **~8% of the essence signal reachable from
pixels**. The 1.6 bits was the *shape bucket*, not the world's richness, and the
**model — not the benchmark — is the binding constraint.** **F19** locates that
constraint with a `z → appearance_params` probe: the visible appearance IS in
the latent (color retention 84–89%) but the behavior head converts none of it to
held-out gain (loss/architecture, cheap to fix), while friction and restitution
were authored nearly out of the pixels entirely (render-bound, expensive) — "the
head is binding for what's visible; the renderer for the contact physics."
**F20** tests and corrects F19: an appearance-reconstruction auxiliary *does*
force the essence-bearing channels (roughness/metallic/transmission) back into
`z`, but behavior gain moves only 1.37 → 1.46 (ceiling 1.57), not toward 2.26 —
the channels sit in `z` too noisily at 128px to use. The 1.33→2.26 gap is
~+0.1 head + ~+0.1 encoder-retention + **~+0.7 render-fidelity-bound**; the
last dominates. F19's "loss/architecture, cheap fix" is retracted.
**F21** then *refutes* F20's own "render-bound" conclusion: Arm 1 made the essence
more available (noise→0 widens the oracle−model gap 0.80→1.01) and Arm 2 made it
more legible (oblique 256px doubles roughness reachability 0.16→0.37), and
**neither moved behavior gain off ~1.5.** Render fidelity is not the barrier —
the essence→behavior coupling is intrinsically too subtle to learn to the oracle
ceiling from pixels, at any fidelity. That is the terminus: the coupling is real
(F13) but small, shape not essence (F18), and no fidelity lever recovers it.

---

## 1. What the model is

A single shared-latent network that, from multi-view images of an object, emits
three projections of one understanding:

```
images (B, N, H, W, 3)
   └─ encoder: per-view CNN → global avg-pool → Linear → mean over N views → z
        z  ──► behavior head : 21-dim drop/tilt/push outcomes   (the real target)
        z  ──► essence  head : (density, friction, restitution) (aux supervision)
        z  ──► render   head : conv decoder → mean-view image    (appearance)

loss = behavior MSE + 0.3·essence MSE + 1.0·render MSE
```

- **Render head** is a lightweight conv decoder (Linear → seed map → [nearest
  upsample ×2 + Conv] × k → sigmoid), *not* a Gaussian-splat decoder — we measure
  coherence, not photorealism. `image_size` must be `render_seed·2^k`.
- **One architecture, three mirrored backends** from one `ModelConfig`:
  `mlx_net` (canonical trainer, Apple Metal), `numpy_net` (forward-only),
  `torch_net` (CPU, trainable in-sandbox).

### The task it learns
- **Continuous materials** (`MaterialSampler`): a hidden 4-factor essence
  (heaviness/grip/hardness/clarity) generates *both* physics and appearance, with
  noise so appearance is **predictive but not invertible** — the model must infer
  the essence, not look it up.
- **Behavior under action** (`probes.py`): drop (bounce/settle), tilt (slide),
  push (slide vs **topple** — shape × material interact). Outcomes are summary
  stats: toppled, settle_time, slid_distance, n_bounces, max_height, path_length,
  final_tilt_deg.
- **Generalization split** (`RegionHoldout`): a region of essence-space is held
  out for test, so the metric is interpolation/extrapolation, not memorization.

### The measurement (`coherence_bench.py`)
Nudge `z`; if the directions that change the *render* also change the *behavior*,
the heads share structure (coherent) vs. live in private subspaces (~0). Compared
against an **independent baseline** (render-only + behavior-only models with
separate latents, joined as a disjoint latent → ~0 by construction).

---

## 2. Initial findings from sandbox tests

All numbers below are from a 4-core / 15 GB Linux CPU container, using the numpy
and torch backends. They establish that the **apparatus works**; they are **not**
the scientific result.

![initial sandbox findings](figures/sandbox_findings.png)

*(Figure regenerable from live data with `python scripts/make_figures.py`.)*

### F1 — No usable Linux MLX; numpy/torch fill the gap
The pip `mlx` wheel on Linux x86 is non-functional (missing `libmlx.so`), and
there's no GPU (so cudamat/Theano/CUDA paths are out). NumPy and CPU PyTorch
install and run, which is why the model has three mirrored backends: MLX stays
the canonical Mac trainer; numpy validates forward shapes anywhere; torch CPU
verifies the training loop converges.

### F2 — The authored coupling is real but noisy (as intended)
Across 500 sampled materials, "looks metallic" vs. log-density correlates inside
the band `0.3 < r < 0.99` — predictive enough to learn, noisy enough that it
can't be a lookup table. (Guarded by a test.)

### F3 — The full model trains (gradients flow end to end)
The torch overfit smoke (encoder + all three heads, incl. the render decoder)
drops loss ~4.8–4.9× in 200 steps on a fixed batch. This proves the architecture
is differentiable and wired correctly — **not** that it learns generalizable
physics.

### F4 — In-sandbox scale ceiling (full model, incl. render head)

| case | img | views | params | ms/step | peak RSS | loss (overfit) |
|---|---|---|---|---|---|---|
| tiny | 32 | 4 | 0.07M | 15.8 | 328 MB | 0.449→0.304 |
| small | 64 | 8 | 0.19M | 49.9 | 379 MB | 0.430→0.198 |
| medium | 128 | 12 | 0.41M | 268 | 668 MB | 0.416→0.180 |
| **large** | **128** | **16** | **1.01M** | **847** | **913 MB** | **0.420→0.114** |
| xl | 256 | 8 | 1.02M | 2357 | 1309 MB | 0.430→0.126 |

Comfortable to **~1M params / 128px / 16 views** (sub-second–~0.85 s/step) for
correctness + convergence checks. Past 256px, CPU step time makes real training
impractical — confirming MLX/Metal on the Mac as the canonical trainer. **Memory
is never the bound** (peak 1.3 of 15 GB); compute time is.

### F5 — The coherence metric had a subtle bug, now fixed
Unit-sphere perturbation directions make two *disjoint* latent subspaces
anti-correlated (a simplex artifact), so an independent baseline would score
*negative* instead of ~0. Fixed to **iid Gaussian directions**; a test locks it.

### F6 — ⭐ The shared-vs-independent gap is mostly architectural, not learned
Running the harness on **untrained** numpy models:

```
shared_coherence        0.4565
independent_coherence    0.0076   ← "glued together" control, ~0 as expected
architectural_coherence  0.3591   ← a second untrained shared init
```

An **untrained** shared model already scores ~0.45 coherence — purely because
both heads read the same `z`. So a naive "shared beats independent" result would
be an **architectural artifact, not evidence of a learned eigenvector**. Had we
run that comparison on the Mac and seen a big gap, we'd have falsely "confirmed"
the hypothesis.

The honest signal is therefore:

> **`learned_coherence = trained_shared − untrained_shared`**, averaged over
> several untrained seeds (the baseline itself varies ~0.36–0.46), evaluated on
> **held-out essence regions**, and paired with **behavior generalization**.

This control is baked into `compare()`. The apparatus caught this *before* any
Mac time was spent — arguably the most valuable sandbox finding. Its logic
(subtract the architectural prior, keep the residual) is the same move predictive
coding makes for a prediction error — see
[`PREDICTIVE_CODING.md`](PREDICTIVE_CODING.md).

---

### F7 — Per-probe difficulty (methodology illustration)

Which behavior outputs are hard to predict from appearance? Real per-field
difficulty needs the MuJoCo run, but training the *actual* torch model on a
synthetic toy-physics stand-in shows the apparatus and the expected ordering:

![per-probe difficulty](figures/probe_difficulty.png)

Smooth outcomes (settle time, max height) are easiest; **toppling is hardest** —
it is a bimodal threshold (tips or it doesn't), so a regression head cannot land
cleanly near the tipping point (the "chaos near tipping points" risk from
`BEHAVIOR_TASK.md`, made visible). The model beats a predict-the-mean baseline on
every field. The *numbers* are from a synthetic stand-in
(`scripts/figure_probe_difficulty.py`); the real ordering comes from the Mac run.

---

### F8 — ⭐ First real-MuJoCo result: the topple label is locally chaotic but the contamination is bounded — and degenerate for half the shapes

This is the **first empirical result from real MuJoCo on the Mac** (not a synthetic
stand-in), produced by `tests/batch_probe_stability.py` (pure-sim, no rendering,
~5 s). It de-risks the behavior labels before training, directly testing the
"chaos near tipping points" risk in `docs/BEHAVIOR_TASK.md`. The PUSH probe records
`toppled = final_tilt_deg > 50°` — a hard threshold.

**The sim is deterministic.** Same `(shape, material)` run 3× ⇒ max field diff
`0`. So the docs' "average over seeds" mitigation cannot work by re-running a
scene; it requires injecting initial-condition / action jitter.

**Chaos is real, sharp, and localised to the crossover** (sweeping heaviness→density
at grip=0.5, hardness=0.3). The cylinder — the docs' canonical "tall topples where
squat slides" case — flips from upright to over across a near-step transition
(slope ≈ 2160°/heaviness-unit at crossover h≈0.23). Under a **3% push-impulse
jitter** (24 reps), the binary label's flip-rate is:

| location (cylinder) | p_topple | flip-rate | final_tilt |
|---|---|---|---|
| far_light (h=0.00) | 1.00 | 0.00 | 90.0 ± 0.0° |
| **near boundary (h=0.23)** | **0.33** | **0.33** | **31.5 ± 41.3°** |
| far_heavy (h=0.53) | 0.00 | 0.00 | 0.0 ± 0.0° |

A tiny action difference flips the label ~⅓ of the time **only** at the crossover;
30% away on either side it is rock-stable (σ=0°). Chaos is a thin shell, not a fog.

**But `toppled` is degenerate for half the shape set** (multi-seed population,
5 seeds × 200 scenes, the generator's own sampler):

| shape | topple_rate (mean ± std) | label class |
|---|---|---|
| box | 0.000 ± 0.000 | **never** (always slides) |
| capsule | 1.000 ± 0.000 | **always** (rolls onto its side) |
| sphere | 0.447 ± 0.101 | **ill-posed** (no upright pose; tilt just measures rolling) |
| cylinder | 0.244 ± 0.047 | genuine boundary |
| ellipsoid | 0.062 ± 0.033 | genuine boundary |

So the topple bit carries **zero learnable signal for box/capsule** (a constant)
and is **meaningless for the sphere** (rotational symmetry → arbitrary final
orientation). It is a genuine, non-degenerate target only for the cylinder and
ellipsoid — and that is exactly where it is chaotic.

**The contamination is bounded** (fraction of all scenes within a deadband of the
50° threshold, multi-seed): `±5°: 0.017 ± 0.015`, `±10°: 0.030 ± 0.018`,
`±15°: 0.043 ± 0.021`. Only ~2–4% of sampled scenes sit in the ambiguous band;
overall topple_rate `0.357 ± 0.033`.

**Implications for the experiment** (to decide before the coherence run, not yet
applied):
- Prefer the **continuous `final_tilt_deg`** over the binary `toppled` (no
  threshold discontinuity), or replace `toppled` with a **jitter-averaged soft
  topple probability** — a well-defined, smooth target.
- `toppled`'s degeneracy means a behavior head can score "well" on it for free
  (box/capsule) or be supervised by noise (sphere). When reading per-field
  behavior MSE and `learned_coherence`, treat `push.toppled` separately — consider
  reporting coherence with and without it, and excluding the sphere from
  topple-based analysis.
- The smooth fields (settle_time, max_height, slid_distance, …) are unaffected.

Reproduce: `python tests/batch_probe_stability.py` (writes
`runs/stability/probe_stability.json` with the raw sweep arrays for plotting).

---

### F9 — ⭐ Coherence experiment: a weak, seed-UNSTABLE positive — the multi-seed run CORRECTS the single-seed pilot

This is the project's headline measurement, run properly. **The honest verdict:
training raises render↔physics coherence modestly above both baselines *on
average*, but the effect is small and swings wildly with the training seed — it is
NOT (yet) evidence of a reliable shared eigenvector.** A single-seed pilot badly
overstated it; this entry is the correction.

Setup: dataset `pm_big` — 512 scenes, 8 views, 128px, **extrapolation** holdout
(heavy+bouncy corner), 492 train / **20 test**. **5 shared seeds** (50 epochs each)
+ a **render-only** and a **physics-only** model (per-head loss weights) for the
independent control. Coherence on the held-out region (48 dirs); architectural
baseline over 5 fresh untrained inits. `scripts/run_coherence_experiment.py`.

| target | trained (5 seeds) | architectural (5 seeds) | independent (disjoint-latent) | learned = trained − arch |
|---|---|---|---|---|
| behavior | 0.276 **± 0.166** | 0.109 ± 0.029 | 0.030 | +0.168 (within seed noise) |
| essence  | 0.261 **± 0.157** | 0.096 ± 0.021 | 0.046 | +0.165 (within seed noise) |

**What holds:** the ordering **independent (~0.04) < architectural (~0.10) <
trained (~0.27 avg)** is real — the disjoint-latent ~0 control works, and trained
models sit above both baselines on average.

**What breaks the strong claim:** trained coherence is **enormously seed-unstable**
— essence ranges **0.10 → 0.49**, behavior **0.17 → 0.60** across the 5 seeds. The
trained std (~0.16) is as large as the gain. Crucially the architectural baseline's
std on the *same* 20 scenes and directions is only ~0.03, so the spread is **genuine
training-seed variance, not measurement noise**: some inits learn the coupling, some
don't. By mean ± std the learned gain is *within* the cross-seed band (t≈2.2, n=5 —
marginal, not significant).

**The correction.** The earlier provisional pilot (`pm_mid`, single seed 0) reported
essence learned **+0.369 at ~7.7σ**. That was a lucky draw: on `pm_big` the **seed-0**
model gives essence coherence **0.110** — right at the untrained baseline. Multi-seed
collapses the headline to +0.165 and reclassifies it as marginal. The pilot's other
"tell" was also atypical: its participation ratio was 61.7 (vs untrained 7.6); across
the 5 `pm_big` seeds it is **10.8 vs 8.3** — the trained models barely spread the
representation here.

**A precise sub-finding:** prediction quality is **stable** across seeds (held-out
behavior MSE 0.032–0.051, all modestly beating predict-mean) while representational
**coupling is not**. The heads *predict* consistently; whether they *share structure*
depends on initialization. Coupling of direction (when it appears) without reliable
accuracy on the extrapolation corner.

**Open:** more seeds (10–20) to settle significance; longer training / larger
held-out set; investigate the init-sensitivity (loss-landscape basins, or the F8
behavior-label noise). Reproduce: train the 7 models (`runs/big/*`), then
`python scripts/run_coherence_experiment.py --data data/pm_big --checkpoints
runs/big/shared_s0/model.safetensors,…,shared_s4/… --render-only
runs/big/render_only/model.safetensors --physics-only
runs/big/physics_only/model.safetensors` (writes `runs/big_coherence/coherence_report.json`).

**→ Settled by F10:** the 20-seed sweep resolved the significance question and
explained the instability — read F10 before quoting any F9 number.

---

### F10 — ⭐ 20-seed sweep: the mean gain is real — but "seed instability" is two basins, and the coherence metric prefers the DEGENERATE one

Setup: same data + protocol as F9 (`pm_big`, extrapolation holdout, 50 epochs,
48 dirs), extended to **20 shared seeds** (F9's s0–s4 reused, s5–s19 new), the
architectural baseline widened to **10 fresh untrained inits**, same independent
(disjoint-latent) controls. `scripts/run_coherence_experiment.py` →
`runs/big_coherence_20seed/coherence_report.json`.

| target | trained (20 seeds) | architectural (10 inits) | independent | learned = trained − arch | t (diff of means) |
|---|---|---|---|---|---|
| behavior | 0.346 ± 0.184 | 0.125 ± 0.031 | 0.030 | **+0.221** | **5.2** |
| essence  | 0.237 ± 0.150 | 0.072 ± 0.040 | 0.046 | **+0.165** | **4.6** |

**At the mean level, F9's "marginal" is corrected to "significant":** with n=20
the learned gain is well-resolved for both targets, and the F6 ordering
independent < architectural < trained is intact.

**But the per-seed spread is not noise — it is bimodal.** Held-out behavior MSE
splits the 20 seeds into two exact populations:

| basin | seeds | held-out gain over predict-mean | latent participation ratio (PR) | coherence (behavior) |
|---|---|---|---|---|
| **escaped** | 13/20 | 1.36–1.64× | 8–84 | 0.279 ± 0.167 |
| **collapsed** | 7/20 (s2,5,6,11,12,15,19) | 1.00–1.01× (exactly predict-mean) | **0.0 — all of them** | **0.469 ± 0.173** |

The collapsed basin is an **encoder collapse**: PR ≈ 0 means `z` is (numerically)
the *same vector for every scene* — the encoder ignores its input (untrained
encoders score PR ≈ 8, so training actively destroys input-dependence in this
basin). Train loss never leaves the 0.0746 plateau; the behavior head can only
predict the mean. The separation is binary — every stuck seed has PR 0.0, every
escaped seed PR ≥ 8 — so PR is a clean post-hoc basin classifier.

**The falsification test (run, negative, informative).** Escaped seeds leave the
plateau at epochs 3–48, which *looked* like a stochastic waiting time — implying
"train longer and everyone escapes." Training is deterministic per seed (init
seeded by `--seed`, shuffles seeded per-epoch), so we retrained all 7 collapsed
seeds to **150 epochs** (first 50 reproduce exactly): **0/7 escaped** (loss
0.0746 → 0.0742, flat). The basin is **selected at initialization**; longer
training does not rescue it. And at 150 epochs the collapsed models' pooled
"learned coherence" rises to **+0.288 — it "clears the band"** — while two of
them score held-out behavior MSE *worse* than predict-mean (0.0537–0.0539 vs
0.0516 baseline).

**Methodological caution (the load-bearing lesson).** Across the 20 seeds,
coherence *positively* correlates with held-out error — corr(behavior coherence,
behavior MSE) = **+0.54**. Mechanism: a constant-`z` encoder gives every scene
the same latent operating point, and whatever local render↔behavior alignment
exists at that one point is credited for the whole test set. **Raw coherence is
therefore inflated by degeneracy and must never be reported alone — pair it with
(a) held-out prediction gain-over-mean and (b) latent participation ratio. A
high-coherence model with gain ≈ 1 or PR ≈ 0 is collapsed, not coupled.**

**The honest headline, conditional on non-collapse:** among the 13 escaped seeds,
learned coherence = **+0.154 behavior (t≈3.3)** and **+0.155 essence (t≈4.2)** —
real, modest, and now statistically resolved. This replaces both F9's +0.168
"within noise" and the raw 20-seed +0.221 (which is partly collapse-inflated) as
the number to quote.

**Open:** what property of an init selects the basin (13:7 escape:collapse at
these hyperparameters); whether a behavior-weight warmup or LR schedule changes
the collapse rate; the soft-topple clean-label re-run (unchanged from F8/F9).

Reproduce: train seeds 5–19 (as F9, `--seed N --out runs/big/shared_sN`), then

```bash
python scripts/run_coherence_experiment.py --data data/pm_big \
    --checkpoints runs/big/shared_s0/model.safetensors,…,shared_s19/model.safetensors \
    --render-only runs/big/render_only/model.safetensors \
    --physics-only runs/big/physics_only/model.safetensors \
    --untrained-seeds 10 --out runs/big_coherence_20seed
# escape test: retrain s2,5,6,11,12,15,19 with --epochs 150 --out runs/big/shared_sN_e150,
# then the same runner over those checkpoints -> runs/big_coherence_e150
```

---

### F11 — ⭐ LLM world-model transfer test: the reasoning *format* transfers, the contact physics doesn't — and its topple call is better-calibrated than our own trained model's

An external "language world model" — **Qwen-AgentWorld-35B-A3B** (Alibaba,
arXiv:2606.24597; community Q8 MLX quant, text-only — Qwen shipped no vision
tensors) — was scored against this project's exact MuJoCo ground truth with
`scripts/eval_llm_transfer.py`, served locally (oMLX, M5 Pro). Design point:
AgentWorld's CPT→SFT→RL tuning covers seven **digital** domains (MCP, Search,
Terminal, SWE, Android, Web, OS); rigid-body physics is **out-of-domain** for
that tuning, so this measures whether next-state-prediction *skill* transfers
to a physical substrate — its physics content can only come from base-model
pretraining.

Setup: all 20 held-out `pm_big` scenes (the heavy+bouncy **extrapolation
corner**) × 3 probes × 2 information conditions; temperature 0; scored with
the behavior-head normalizers against the predict-train-mean baseline. The
model reasons long (typically ~17k-token chains, ~4.5 min/request at ~64
tok/s; 4k and 16k budgets truncate mid-derivation — 32k needed). **Zero parse
failures in 120/120 responses.**

| condition | normalized MSE | baseline | gain | push.toppled Brier | fields beating baseline |
|---|---|---|---|---|---|
| essence (true density/friction/restitution given) | 1.277 | 0.052 | 0.04× | **0.100** | **8/21** |
| appearance (rendering params only) | 0.789 | 0.052 | 0.07× | 0.150 | 4/21 |

**Aggregate: ~15–25× worse than predict-the-mean** — but the aggregate is
outlier-dominated and the decomposition is the finding:

1. **The failures are one coherent mistake, not noise.** Nearly all of the MSE
   is ramp-contact: `tilt.slid_distance` 18.70 vs baseline 0.013 (~1400×),
   tilt path_length/n_bounces. The model *derives*, at length, objects
   bouncing and rolling down the 20° incline; MuJoCo's high-friction objects
   grip and stay put. Its bounce counts are ideal restitution-series counts,
   where the simulator's velocity-threshold counter reports few — partly a
   measurement-convention mismatch, partly a different contact world.
2. **The wins are real and structured (essence, 8/21 fields):** `max_height`
   on all three probes (2–4× better than baseline), drop settle_time and
   path_length, push final_tilt_deg — ballistics and geometry. And
   **push.toppled Brier 0.100 vs 0.199 base-rate**: a *calibrated* topple
   judgment on exactly the label F8 showed is chaotic and our regression head
   handles worst.
3. **The essence→appearance ablation shows it actually uses the numbers.**
   Hiding the physics parameters shrinks the contact blow-ups (tilt MSE 3.54
   → 2.08 — it hedges toward typical materials) but collapses the ballistic
   wins (8 → 4 fields; drop settle/path/max_height and push final_tilt all
   lost). Quantitative inputs measurably flow through its derivations.
4. **Against our trained model:** the escaped-basin trained networks score
   held-out behavior MSE 0.033–0.051 (gain 1.36–1.64×) on the same scenes —
   ~15–40× better than the LLM in aggregate. 492 in-world scenes beat a 35B
   out-of-world prior. But the LLM holds two things the small model lacks:
   calibrated topple probability, and per-field wins with **zero** training
   scenes.

**Honest verdict:** "world modeling" transfers as *form* — hold a state, apply
an action, derive the next state, with usable uncertainty on discrete events —
while the *content* (MuJoCo's contact regime) does not. A language world model
is a prior over worlds, and it reasons confidently in a nearby-but-different
one.

Caveats: one model, one community quant, one prompt format; normalized MSE is
outlier-dominated (hence per-field reporting); some "errors" are convention
mismatches with our summarizers (n_bounces counter, 50° threshold).

**Vision-condition addendum (run 2026-07-04 evening).** The third condition —
the model is *shown* 3 rendered views (base64 image parts) instead of told the
appearance parameters — ran on the `havok2` VL36 graft (Qwen3.6 vision tower
weight-grafted onto the AgentWorld backbone; locally converted to mixed 4/6-bit
MLX, 21 GB, 5.01 bpw; **vision sanity gate passed first**: correct shape+color
on synthetic images and a correct description of a pm_big render). Result,
60/60 responses, zero parse failures:

| condition | mse | gain | push.toppled Brier | fields beating baseline |
|---|---|---|---|---|
| appearance (text) | 0.789 | 0.065× | 0.150 | 4/21 |
| **vision (pixels)** | **0.798** | **0.065×** | **0.150** | **4/21** |

Vision ≈ appearance-text almost exactly (per-field: 5 clearly better, 6 clearly
worse, 10 tied). This is the *theoretically correct* outcome, not a null: our
renders are generated FROM the appearance parameters, so pixels carry ~the same
material information as the four numbers by construction — a lossless vision
tower should reproduce the appearance condition, and it did. Two conclusions:
(a) **the graft confound is resolved** — the surgically-attached vision tower
preserved the task-relevant material information (it is not the bottleneck);
(b) the picture→physics inverse in this world measures as: pixels ≈
described-appearance ≪ known-essence, for the ballistic fields. Also
practical: with images in context the model reasons far more tersely (~2
min/request vs ~4.5 text-only). Artifacts: `runs/llm_transfer_vision/`.

Reproduce: serve the model (oMLX, OpenAI-compatible), then per condition::

    python scripts/eval_llm_transfer.py --data data/pm_big --split test \
        --base-url http://127.0.0.1:8000/v1 --model <served-name> \
        --max-tokens 32768 --condition essence --out runs/llm_transfer_essence
    # and --condition appearance -> runs/llm_transfer_appearance
    # responses cached per (scene, probe); reports: transfer_report.json

### F12 — ⭐ Basin selection solved: collapse is an early-LR overshoot pathology; at lr 5e-4 all 20 seeds train healthy

F10 left one mystery: why do 7/20 inits fall into the encoder-collapse basin,
immune to patience (0/7 escaped at 150 epochs)? Two new instruments answered
it: **per-epoch latent-PR logging** in `train.py` (collapse as a visible
trajectory, not a post-hoc test) and a `--behavior-warmup-epochs` lever.
All runs: `pm_big`, 50 epochs, same seeds as F10 (deterministic).

**Discovery 1 — collapse is the universal early state, not a selected basin.**
Every traced seed, healthy or stuck, sits at PR ≈ 0 within the first epochs
(healthy s0 even differentiates to PR 29 after epoch 0, is crushed to 0.1 by
epoch 1, and climbs out at epoch 20). F10's "two basins" are really a
**bimodal escape-time distribution** out of one collapsed attractor — fast
escapers (epochs ~3–25) and a right tail censored at 150.

**Discovery 2 — behavior gradients are the escape force, not the collapse
force.** The warmup hypothesis (defer behavior loss → protect the latent) ran
on 3 healthy controls and failed with the opposite sign: warmup *delayed*
s1's escape (≈4 → ≈15) and s14's (≈5 → ≈45), and **collapsed s3 outright**
(a top-tier healthy seed, PR 0.0 for all 50 epochs). Render+essence gradients
alone never lift PR off zero.

**The registered predictions were wrong — and the data decided.** Predicted
before the stuck-seed runs: warmup rescues 0/7 (actual **3/7**), doubled LR
rescues "some" (actual **1/7**), halved LR rescues 0 (actual **7/7**):

| lever (7 stuck seeds) | escaped | note |
|---|---|---|
| behavior warmup 10 ep | 3/7 | late escapes (ep 15–23) |
| lr 2e-3 (doubled) | 1/7 | |
| **lr 5e-4 (halved)** | **7/7** | **none ever collapse** (PR floor 6.7); gains 1.36–1.64× |

**Confirmation on the 13 originally-healthy seeds at lr 5e-4: 13/13 healthy**
(12 never dip; s14 visits collapse for epochs 0–17 and exits, ending PR 36.8,
gain 1.32×). Combined: **20/20 seeds healthy at lr 5e-4** vs 13/20 at the
default 1e-3, with final gains (mean 1.40×, range 1.32–1.64) indistinguishable
from F10's escaped basin.

**Mechanism (post-hoc, trajectory-supported):** at lr 1e-3 the first-epoch
AdamW steps destroy the encoder's input-dependence faster than any gradient
rebuilds it (s0: PR 29 → 0.1 in one epoch); whether a seed later escapes is a
near-critical race the init decides. At 5e-4 the early differentiation
survives, so there is nothing to escape from. Warmup's 3/7 and doubled-LR's
1/7 read as perturbations of that near-critical dynamic — the LR-halving
result is the categorical axis.

**Implications:**
- Every F10 statistic conditioned on "escaped seeds only" describes an
  **avoidable training artifact**. The unconditional learned-coherence
  question re-opens: re-run the 20-seed coherence experiment at lr 5e-4
  (all-seed statistics, no conditioning) — the agreed next step.
- Keep per-epoch PR in every training log; PR ≈ 0 past ~epoch 25 at these
  hyperparameters means the run is (very likely) wasted.
- `train.py --lr` default is left at 1e-3 until the coherence re-run
  validates 5e-4 end-to-end; change it then, not silently now.

Caveats: one dataset, one architecture, 50-epoch horizon, n=7+13 — but the
effect is binary, sign-consistent across all 20 seeds, and both registered
hypotheses failing is evidence this was measured, not narrated.

Reproduce: `python -m pseudomarble.models.train --data data/pm_big --epochs 50
--seed N --lr 5e-4 --out runs/basin/lrlo_sN` (stuck seeds N ∈ {2,5,6,11,12,
15,19}; warmup lever: `--behavior-warmup-epochs 10`); artifacts under
`runs/basin/` (gitignored, regenerable).

---

### F13 — ⭐ The unconditional number: learned coherence +0.146 (t≈8.3), no asterisks

*Timeline: measured 2026-07-10 (coherence re-run over the F12 checkpoints,
~5 min — no training needed); written up 2026-07-11 alongside F14; merged to
main 2026-07-12. F12 (basin mechanism + the lr-5e-4 checkpoints) was run
2026-07-05.*

*(Dated note, 2026-08-03: the number stands as measured, but its
interpretation is narrowed by F27b — the same learned-coherence signal
appears at nearly 3× this strength (+0.434, disjoint control +0.0001) in a
world where the render and behavior tasks share ZERO world content. What
joint training on a shared latent demonstrably couples is head
*sensitivities*, not necessarily content. See F27.)*

The F12 follow-through: the 20-seed coherence experiment re-run over the
lr-5e-4 checkpoints (`runs/basin/lrlo_s*`), where all 20 seeds are healthy —
so the statistics are **unconditional** (no escaped-only filtering, no
collapse contamination). `runs/basin_coherence_lrlo/coherence_report.json`:

| target | trained (20 seeds) | architectural (10) | independent | learned | t |
|---|---|---|---|---|---|
| behavior | 0.271 ± 0.065 | 0.125 ± 0.031 | 0.030 | **+0.146** | **8.3** |
| essence | 0.195 ± 0.083 | 0.072 ± 0.040 | 0.046 | **+0.123** | **5.5** |

Both targets **clear the conservative band** for the first time in the
project's history. The cross-seed spread collapsed from ±0.184 (F10) to
±0.065 — most of F9's "seed instability" was the basin mixture plus
near-critical escape dynamics, not coherence variance. F10's escaped-only
estimate (+0.154) is vindicated within noise; the t-statistic rises from 3.3
to 8.3 because nothing is discarded. PR 23.5, prediction gain 1.41× — the
F10 reporting law satisfied in one report.

**Consequence applied:** `train.py --lr` default flips 1e-3 → 5e-4 (the F12
condition — "after the coherence re-run validates end-to-end" — is met).

Reproduce: train 20 seeds `--lr 5e-4` (or reuse `runs/basin/lrlo_s*`), then
`scripts/run_coherence_experiment.py ... --untrained-seeds 10`.

---

### F14 — ⭐ ABO reality test: VOID by its own preregistered gates — the probe battery cannot expose reality's coupling under assumed contact parameters

The reality-coupling experiment ran end-to-end on **ABO** (Amazon Berkeley
Objects) after the canonical GSO source failed its gate (0/1033 objects ship
mass — see `docs/GSO_EXPERIMENT.md`, amendment). Dataset: 437 real products
(listed weights spanning 2.65 orders of magnitude, 86 categories, deformables
and one density-implausible listing gated out, all rejections tallied),
`data/pm_abo`, 355 train / 82 test with **whole categories held out** (chair,
bed, clock, …). Stability spot-check first (24 objects × jittered batteries):
topple kept binary (1/24 flips ≈ F8's contamination), smooth fields CV ≤1.4%,
`slid_distance` heavy tail noted. Then 20 seeds (lr 5e-4, essence-weight 0,
per-epoch PR) + both independent controls + coherence.

**Preregistered verdicts (predictions written before any ABO data):**

- **P1 (trainability): PASS.** 20/20 healthy — no collapse (PR 28.1), F12's
  mechanism is optimizer-side, as predicted.
- **P2 (prediction): FAIL — decisively.** Held-out behavior gain-over-mean
  **0.96** (predicted 1.10–1.40); per-seed max 1.00; per-field decomposition:
  **no field beats 1.02**, and geometry-heavy fields anti-transfer (path/slid
  gains 0.25–0.37 — train-category priors that mislead on unseen categories).
- **P3 (headline): VOID, not negative.** Raw learned coherence +0.137
  (t≈6.3) — but the tree's precondition (H₀.₃) failed, and the F10 law is
  binding: coherence without prediction gain is uninterpretable. We do NOT
  claim reality-coupling was recovered, and we equally do NOT claim it was
  refuted. The instrument never got to ask the question.
- **P4 (essence control): behaved** — untrained-weight essence head sits at
  ≈0 coherence (−0.05 vs arch), inert as designed.
- **P5 (shortcut check): moot** — there is no positive result to attribute.

**The mechanism (diagnosed, not just observed):** with friction and
restitution *assumed constant across all objects* (ABO measures neither),
the probe battery loses almost all sensitivity to the one real physical
label — mass. Free-fall and settling are mass-invariant (Galileo); bounce is
restitution-driven (held constant); sliding is friction-driven (held
constant). The only mass-sensitive channel left is the push response, and a
fixed 1.5 N·s impulse across 0.1–450 kg objects yields labels spanning ~4
orders of magnitude, whose normalized MSE is dominated by a few light
objects. Meanwhile cross-**category** generalization from ~4 objects per
category carries the rest of the target variance — and it does not
generalize. The null was baked into the *probe design meeting this object
distribution*, not measured out of reality.

**What would fix it (the honest repair menu, for a future iteration):**
mass-sensitive probe families (multiple impulses; log-space displacement
labels), object-scale/mass banding (graspable subset ≤5 kg), within-category
object holdout (tests material generalization instead of shape
extrapolation), and — the expensive one — real contact parameters, which no
public dataset ships. Until one of those runs, the honest status is:
**pseudo-marble's reality test remains unanswered, and the synthetic F13
number is the project's headline.**

Artifacts: `data/pm_abo` + `runs/abo*` (gitignored, regenerable); pipeline
`data/generate_abo.py` (gates tallied); reproduce commands in
`docs/GSO_EXPERIMENT.md` amendment.

---

### F15 — Soft-topple re-run: cleaner labels help the field, not the coupling — loose end closed

*(Run 2026-07-12; registered prediction: learned coherence within ±0.03 of
F13. Outcome: outside the band, in the negative direction — graded wrong,
informatively.)*

`pm_big` regenerated identically except `--topple-jitter-reps 24`
(`push.toppled` becomes P(topple) averaged over 24 action-jittered pushes —
the F8 mitigation). Only **18/512 scenes are strictly fractional**,
confirming F8's thin-shell chaos. Standard protocol (20 seeds, lr 5e-4,
controls, coherence):

- **The field itself improves substantially:** held-out `push.toppled` gain
  3.34 → **5.52** (model MSE halved) — soft labels are genuinely more
  learnable.
- **Coherence does not improve:** learned behavior coherence **+0.102 ±
  0.081** vs F13's +0.146 ± 0.065 (difference ≈ −0.045, t ≈ 1.9 — marginal,
  direction negative); aggregate prediction gain 1.20 vs 1.41.

Verdict: the F9-era hypothesis "topple label noise dilutes the measured
coupling" is **not supported** — 1 chaotic field in 21 was never the binding
constraint, and making it smooth reallocates learning without strengthening
the shared structure. Binary topple stays the default; soft labels are the
right choice only when the topple field itself is the quantity of interest
(as in F11's Brier scoring). Artifacts: `data/pm_big_soft`, `runs/big_soft*`.

---

### F16 — F14 repair #1 falsified: within-category holdout does not rescue prediction — the probes, not the split, are binding

*(Run 2026-07-12; registered decision rule: held-out-object gain ≥ 1.1 ⇒
coherence becomes interpretable; ≤ 1.0 ⇒ the F14 mechanism is
probe-design-deep. Outcome: **0.975** — the second branch, right at the
registered boundary.)*

Same 437 ABO objects, same everything, one flag: `--holdout-kind object`
(new lever in `generate_gso`/`generate_abo`) — test objects are unseen
members of **seen** categories, so shape priors transfer and only
material/size must generalize. 20 seeds, lr 5e-4, essence-weight 0:

- P1 healthy (PR 41.7, no collapse).
- **Held-out behavior gain 0.975** (per-seed 0.85–1.06) — indistinguishable
  from the category split's 0.96. Raw learned coherence +0.069 is
  uninterpretable per the F10 law, as before.

Verdict: **the F14 void is confirmed as probe-design-binding.** Even with
familiar shapes, appearance carries no usable behavior signal under the
current battery — because with friction/restitution assumed constant, the
probes barely encode the one real label (mass). The split was never the
problem. The remaining repair path is a **mass-sensitive probe family**
(e.g. multi-impulse push responses with log-space displacement labels) —
now the sole open route to a reality-coupling measurement on public data.
Artifacts: `data/pm_abo_objsplit`, `runs/abo_obj*`.

---

### F17 — ⭐ FSQ bottleneck: the usable essence is ~1.6 bits — behavior saturates at ONE trit, render starves at fifty

*(Run 2026-07-12. Registered: P1 co-improvement over k=1..4; P2 behavior knee
in 6–12 trits; P3 render knee ≥ behavior knee + 3; P4 k=32 ≈ continuous.
Graded: P1 wrong, P2 wrong by ~an order of magnitude in bits, P3 right in
direction and extreme in magnitude, P4 wrong for render. A 10-epoch k=4
probe was seen before the sweep; the P2 band predates it.)*

An FSQ information bottleneck (k ternary dims, round(tanh), straight-through;
`ModelConfig.latent_trits`, mirrored in all three backends) was inserted
between encoder and heads, capping the latent at k·log2(3) bits/scene.
Sweep: k ∈ {1,2,3,4,6,8,16,32} × 3 seeds, `pm_big`, 50 epochs, lr 5e-4;
continuous reference = `runs/basin/lrlo_s0..2` (median gain 1.36, median
render MSE 0.00026).

| k (trits) | bits | held-out behavior gain (med) | render MSE (med) |
|---|---|---|---|
| **1** | **1.6** | **1.39** | 0.00070 |
| 2 | 3.2 | 1.33 | 0.00057 |
| 4 | 6.3 | 1.27 | 0.00054 |
| 8 | 12.7 | 1.42 | 0.00048 |
| 32 | 50.7 | 1.45 | 0.00045 |
| continuous | ~∞ | 1.36 | **0.00026** |

- **Behavior knee = 1 trit.** Three latent states match the full continuous
  model's held-out behavior prediction; the curve is flat in k. All the
  behavior advantage this benchmark can express rides on ≈1.6 bits of scene
  information — a coarse bucket (shape class / heaviness), not a rich code.
- **Render never catches the continuous reference**, still 1.7× worse at 50
  bits: appearance genuinely needs orders of magnitude more information than
  behavior, exactly the asymmetry the authored appearance-noise predicts —
  but far more extreme than registered.
- **Coherence at k=1: learned +0.266 behavior / +0.289 essence** (per-k
  untrained baselines re-measured; both clear) — nearly double the
  continuous +0.146/+0.123, **with prediction intact** (gain 1.39, PR
  healthy), so this is NOT the F10 degeneracy. Enforced sharing through a
  tiny discrete code couples the heads more strongly than emergent sharing
  in a 256-dim latent. As a design principle: a narrow discrete bottleneck
  *manufactures* appearance↔behavior coherence at no cost to behavior
  prediction (appearance fidelity pays the bill).
- Cold-start: every FSQ run is born at the all-zeros code (PR 0 by
  construction) and escapes by epoch 3–20 at lr 5e-4 — F12's dynamic,
  not binding here.

**The honest reframe this forces:** "the essence is 1.6 bits" is a statement
about THIS benchmark's ceiling, not the world's richness — 20 held-out
scenes, chaotic labels (F8), and a modest continuous-model gain (1.36) cap
how much information any model can be *shown* to use. The instrument has
measured its own resolution limit: to see a bigger essence, the benchmark
needs more held-out scenes and harder prediction targets. That is the
constructive successor to the F9→F13 line: the coupling is real, tiny, and
now the eval — not the model — is the binding constraint.

Artifacts: `runs/fsq/`, `runs/fsq_coherence_k{1,8}/` (gitignored).
Reproduce: `train.py --latent-trits k`; coherence runner takes
`--latent-trits` to match checkpoints.

---

### F18 — ⭐ The oracle ceiling: the model's gain is shape, not essence — it extracts ~8% of what the pixels carry

*(Run 2026-07-14. Registered in `docs/ORACLE_CEILING.md`, frozen at commit
7f0cc10 before the numbers were read. Graded: **P1 correct** (shape-only
1.331 ≥ 1.25), **P2 correct** (essence contribution +1.912 ≥ +0.30),
**P3 wrong** (contribution was *larger* on the corner, +1.912 vs +1.751 —
extrapolation is not what eats the essence), **P4 passed** (oracle fits train
at gain 4.77 ≥ 2.0, so the regressor is adequate and the test is not void).)*

**Why this ran instead of the benchmark upgrade.** F17 closed by prescribing
"more held-out scenes and harder prediction targets." The first half does not
survive scrutiny: **more test scenes shrink the error bar on the gain; they
cannot move the gain.** If the continuous model's true gain is 1.36, then k=1
matching it at 1.39 means three latent states genuinely capture what the
benchmark rewards. The question F17 actually left open — is 1.6 bits the
instrument or the world? — needs **zero training runs**, because `sample.json`
ships `physics.raw` (the exact generator inputs) and
`material_truth.appearance_params` (the exact visual channels). Fit those
directly to the 21-dim behavior labels and you measure the benchmark's ceiling
independent of any encoder. Method: numpy ridge (linear + quadratic) and k-NN,
best-of per arm; same `gain = MSE(predict train-mean) / MSE(oracle)`, same
normalizers, same extrapolation corner as F13/F17.

| arm (corner split, 492 train / 20 test) | gain | bootstrap 95% CI (n=20) | vs the trained model's **1.413** |
|---|---|---|---|
| **shape only** (no essence at all) | **1.331** | [1.01, 1.79] | **INCLUDES it** |
| essence only | 1.595 | — | — |
| **shape + appearance** (the FAIR ceiling) | **2.311** | [1.74, 3.04] | **EXCLUDES it** |
| shape + essence (unfair: true generator inputs) | 3.243 | [2.35, 4.70] | **EXCLUDES it** |

- **The model's gain is shape.** The 20-seed trained model (`runs/basin_
  coherence_lrlo`, lr 5e-4) scores behavior gain **1.413** (range 1.318–1.645).
  A shape-only oracle — which never sees density, friction, or restitution —
  scores **1.331**, and its bootstrap CI contains every trained seed. With 5
  shapes = 2.3 bits, this **explains F17 exactly**: behavior saturating at 1
  trit (~1.6 bits) is what you observe when all the model ever encoded was a
  coarse shape class.
- **The fair ceiling, and the honest one.** Comparing to `shape+essence` (3.24)
  would overstate: `MaterialSampler(appearance_noise=0.07)` adds Gaussian noise
  to the appearance channels *by design* so essence→appearance is
  non-invertible, and hue is authored as a random cue. No encoder can reach the
  true essence. The defensible ceiling is **shape+appearance = 2.311** — what a
  model that read the visual channels perfectly could do. Against that:
  reachable essence gain **+0.980**; the model captures **+0.083 ≈ 8%**.
- **The aux essence head corroborates the mechanism.** It is trained
  (`essence_weight = 0.3`, not off) and still scores held-out essence gain
  **1.067** — barely above predict-mean. The behavior head rides on shape
  because the essence head has nothing to hand it. This is not a switch left
  off; it is a genuine failure to recover essence from renders.
- **Extrapolation is not the culprit (P3 wrong).** The fair contribution is
  **+0.980 on the corner and +0.981 on an iid split** — identical. Whatever
  destroys the essence signal does so equally inside and outside the training
  manifold, so the split is not what is binding. On the iid arm (99 test
  scenes, less noise) the oracle's bit curve **rises monotonically and does not
  saturate**: 1.68 (0 bits) → 2.02 → 2.35 → 2.43 (6.3 bits) → 3.44 (continuous).
  F17's flat curve was a property of the model, not of the task.
- Robustness: no single field carries the result. `drop.path_length` shows a
  gain of ~600 but holds a negligible share of the aggregate baseline MSE;
  removing it leaves the essence contribution at **+1.749** (vs +1.912). The
  aggregate is carried by `tilt.n_bounces` (20.8%), `push.toppled` (18.3%),
  `push.settle_time` (16.6%).

**The correction this forces.** F17 closed with "the benchmark's resolution,
not the model, is now the binding constraint." **That is wrong, and F18
retracts it.** At n=20 the oracle already separates the fair ceiling from the
model with non-overlapping CIs — the benchmark is sharp enough to see a signal
2.3× larger than the one the model produces. Scaling `pm_big` to 4096 scenes
would have bought a tighter CI on a number that was never the limit, at a cost
of Mac hours. The essence information is **in the labels and reachable from the
pixels**; the encoder does not extract it.

**Honest limitation (bounds the claim).** The oracle reads
`appearance_params` exactly; the model must infer them from 128px renders under
fixed lighting. Some channels (`ior`, `transmission`) may be weakly recoverable
or unrecoverable from those pixels, so the true encoder-reachable ceiling lies
somewhere in **[1.33, 2.31]**, and "8% of reachable" is a lower bound on the
model's efficiency, not a point estimate. The decisive follow-up is a linear
probe from a trained `z` → `appearance_params`: if `z` carries the channels,
the behavior head is failing to *use* them (a loss/architecture problem); if it
does not, the encoder cannot *see* them (a render/capacity problem). That probe
needs MLX + the existing checkpoints — one Mac evening, no regeneration.

Artifacts: `runs/oracle/pm_big.json` (gitignored). Reproduce:
`python scripts/oracle_ceiling.py --data data/pm_big`. Tests:
`tests/test_oracle_ceiling.py` (suite 191).

---

### F19 — ⭐ The latent SEES the appearance; the behavior head fails to USE it — F18's gap is loss/architecture, not encoder capacity

*(Run 2026-07-16, 20 trained `runs/basin/lrlo_s*` + 10 untrained inits.
Registered in `docs/PROBE_APPEARANCE.md` at commit 70b0227, with a dated
same-day amendment — caught at smoke-test — replacing a broken aggregation
metric. Graded: **P1 correct**, **P2 partial**, **P3 correct-direction**,
**P4 correct** (the diagnosis), **P5 correct-direction** with a unit caveat.)*

F18 proved the encoder is binding but left two mechanisms open: the encoder
cannot **see** the appearance (render/capacity) vs it sees it but the behavior
head does not **use** it (loss/architecture). A ridge probe `z → target`
(5-fold CV over all 512 scenes) on the frozen checkpoints settles it — no
retraining, no regeneration.

**The metric had to be corrected mid-flight (recorded honestly).** The
preregistered "preservation fraction" `(trained − untrained)/(pixels − untrained)`
assumed training *adds* linear decodability. The first smoke run refuted that:
the **untrained** encoder decodes appearance slightly *better* than the trained
one (color_r R² 0.914 vs 0.768). A random projection is near-**lossless** for
linear structure (Johnson–Lindenstrauss), so a fresh `z` sits near the pixel
ceiling, while training mildly *discards* linear appearance it doesn't need.
The F6/B4 subtract-the-baseline logic inverts here. Replaced (amendment logged
before the full run) with **retention = z_trained R² / z_untrained R²** — the
fraction of the random-encoder near-ceiling that survives training — plus
absolute R².

| target | channel | pixels R² | z_untrained R² | z_trained R² | retention |
|---|---|---|---|---|---|
| appearance | color R/G/B | 0.90–0.91 | 0.91 | **0.77–0.81** | **84–89%** |
| appearance | metallic | 0.30 | 0.53 | 0.27 | 51% |
| appearance | transmission/ior | ~0.10 | 0.22 | 0.09 | 39–41% |
| appearance | roughness | 0.035 | 0.22 | 0.05 | 24% (not in pixels) |
| essence | density | 0.25 | 0.26 | **0.22** | **85%** |
| essence | friction, restitution | < 0 | < 0 | < 0 | **absent — not linear in z at all** |

- **P4, the diagnosis (correct).** Aggregate appearance retention **65%**
  (color 84–89%), well above the 50% threshold. **The appearance the pixels
  carry is present in the trained latent** — color almost fully (R² ~0.8),
  density 85% of its weak pixel ceiling. Yet F18 measured the behavior head's
  held-out gain at shape-only (1.33) while shape+appearance reaches 2.31. So the
  appearance is 65% in `z` and the behavior head converts **~none** of it to
  held-out gain. **The binding constraint is the head's use of the latent
  (loss/architecture), not encoder capacity** — the actionable branch, no
  regeneration.
- **But friction and restitution are a second, deeper story.** The two contact
  parameters that most drive topple/slide/settle are **not linearly present in
  `z` at all** (R² < 0), and they are not in the *pixels* either (pixels R² < 0)
  — the authored `appearance_noise` (0.07) plus weak essence→appearance coupling
  render them nearly invisible by design. Density is the one physics channel
  weakly visible (pixel ceiling 0.25), and `z` keeps 85% of it. This is why
  F18's shape-only oracle matched the model: **shape is the only strongly
  behavior-relevant signal that is actually visible**; the contact physics that
  would beat shape was authored out of the appearance.
- **P1 correct:** color reaches absolute R² 0.77–0.81 (≥ 0.5) and 84–89%
  retention. **P2 partial:** metallic is partial (51%, < color) as predicted,
  but roughness is untestable (pixel ceiling 0.035 — the renders barely vary it).
  **P3 correct-direction:** transmission/ior are weak (39–41% retention, pixel
  ceiling ~0.1). **P5 correct-direction:** a probe recovers density from `z` but
  not restitution — matching "beats the essence head on density, not
  restitution," though the registered comparison mixed units (probe R² vs the
  head's 1.067 *gain*); the directional claim holds, the numeric one is not
  apples-to-apples and is not counted.

**What this decides.** The F18 gap splits by signal. F18 said "the encoder is
binding"; F19 sharpens it to "the head is binding for what's visible; the
renderer for the contact physics." **⚠ F19's cheap-fix claim was tested and
retracted by F20 — see below.** The three cheap follow-up measurements
(decomposition, per-channel retention, frozen-z head ceiling) showed the
"65% retention" headline was dominated by behaviorally-inert color, and F20
then showed that forcing the essence-bearing channels into `z` does *not*
recover behavior. Read F20 for the corrected reading; the paragraph above
stands only as the question F20 answers.

Artifacts: `runs/probe_appearance/report.json` (gitignored). Reproduce:
`python scripts/probe_appearance.py`. Tests: `tests/test_probe_appearance.py`.

---

### F20 — ⭐ The appearance aux forces the channels into z, but behavior stays put — the F18 gap is render-bound, and F19's headline is corrected

*(Run 2026-07-18. Registered in `docs/APPEARANCE_AUX.md` at commit 70b0227.
Graded: **P1 correct**, **P2 falsified**, **P3 partial** (corroborates the
falsifier's mechanism), **P4 correct**. This entry corrects F19.)*

**First, the F19 correction (three cheap measurements, logged in the prereg).**
F19's merged headline — "the appearance is in `z`; the behavior head fails to
USE it (loss/architecture, cheap fix)" — overclaimed. (a) Decomposing F18's
2.31 ceiling: color adds only +0.27, while `{roughness, metallic, transmission}`
*jointly* carry the +0.93 (no single one moves gain off 1.33 — the three
localize the material identity together). (b) `z` retains color (85%) but
discards exactly those three (roughness 0.22→0.05, transmission 0.23→0.09). So
the "65% appearance retention" was behaviorally-inert color. (c) A perfect
ridge/kNN head on the frozen `z` caps at **1.46**, not 2.26 — the head is not
the bottleneck; what `z` holds is. F19's "loss/architecture" was backwards: the
encoder is binding.

**F20's test.** Add an auxiliary head `z → appearance_params` (8 clean channels,
gated on `appearance_weight`, mirrored in all three backends) to *force* the
encoder to retain the physics-material channels the render loss discards. Sweep
`appearance_weight ∈ {0, 0.3, 1, 3}`, 3 seeds, `pm_big`, 50 epochs, lr 5e-4.

| appearance_weight | behavior gain | z-R² roughness/metallic/transmission | fresh-head ceiling on z |
|---|---|---|---|
| 0.0 (control) | 1.373 ± 0.015 | 0.03 / 0.30 / −0.01 | 1.46 |
| **0.3** | **1.456 ± 0.013** | **0.21 / 0.48 / 0.12** | **1.57** |
| 1.0 | 1.353 ± 0.018 | 0.29 / 0.49 / 0.14 | 1.37 |
| 3.0 | 1.413 ± 0.108 | 0.13 / 0.40 / 0.19 | — |

- **P1 correct — the aux did its job.** It drove the three discarded channels
  back into `z` toward their CNN-reachable ceilings (roughness 0.03→0.29,
  metallic 0.30→0.49, transmission −0.01→0.19). The representation-level
  intervention worked.
- **P2 falsified — behavior did not follow.** Best behavior gain is **1.456**
  (aw 0.3), +0.08 over control and nowhere near the ≥1.60 target or the 2.26
  ceiling. Even a *perfect* fresh head on the enriched `z` reaches only **1.57**.
  Forcing the channels in raised the achievable gain by ~+0.11 and then stopped.
- **P3 partial — retention rose but gain did not track it.** aw 1.0 has the
  *highest* metallic/roughness retention yet the *lowest* behavior gain — the
  link breaks. Retention is necessary, not sufficient. This is exactly the
  P2-falsifier mechanism: **the channels are in `z`, but at 128px fidelity
  (R² 0.2–0.5, not the oracle's 1.0) they are too noisy to jointly localize the
  material** that behavior needs.
- **P4 correct — non-monotone in weight.** Behavior peaks at aw 0.3 and dips at
  aw 1.0 (capacity spent reconstructing color); render MSE and essence gain stay
  flat, so it is competition, not collapse.

**The synthesis — the 1.33 → 2.26 gap has three barriers, and F20 sizes all
three.** (1) the behavior head under-uses `z`: fresh head 1.57 vs trained 1.46
on the same `z` → ~+0.11 is a head/loss problem; (2) `z` discards the
physics-material channels: aw 0 ceiling 1.46 → aw 0.3 ceiling 1.57 → ~+0.11 is
an encoder-retention problem, which F20's aux fixes; (3) **the remaining ~+0.7
is render-fidelity-bound** — even with perfect retention and a perfect head, the
channels recovered from 128px renders under fixed lighting are too degraded
(authored `appearance_noise` 0.07 + resolution) to reach the clean-param ceiling.
Barriers 1 and 2 are cheap and each buys ~0.1; barrier 3 dominates and is
expensive. **The honest close of the F18/F19 arc: the encoder *can* be made to
hold the essence-bearing appearance, but this world's renders don't carry it
sharply enough to use — the reality-probe question (F14/F16) and a render
upgrade are the same wall from two sides.**

Artifacts: `runs/appearance_aux/` (gitignored). Reproduce: sweep
`train.py --appearance-weight {0,0.3,1,3}` then `scripts/appearance_aux_eval.py`.
Tests: `tests/test_numpy_net.py`, `tests/test_dataset.py` (aux head + target).

---

### F21 — ⭐ Render fidelity is NOT the barrier: making the essence more available (noise↓) and more legible (256px+oblique) moves behavior by ~0 — F20's "render-bound" is refuted

*Two arms. Arm 1 (noise) and Arm 2 (resolution+lighting) each improved the
essence signal and neither moved behavior gain off ~1.5. The finding is the
conjunction. F20's "render-fidelity-bound" conclusion is corrected here.*

#### Arm 1 — removing the authored appearance noise widens the gap, not closes it

*(Run 2026-07-19. Registered in `docs/RENDER_FIDELITY.md` at commit 46d6fbd,
cost-tiered. Graded: **P1 correct**, **P2 falsified**, **P3 falsified (and
backwards)**, P4 not reached. The gate fires → Arm 2 warranted.)*

F20 concluded "render-fidelity-bound" but never isolated it from a second
authored degradation. The generative chain has two: `essence
—[appearance_noise 0.07, Link 1]→ appearance_params —[128px + one top-down
light, Link 2]→ pixels → z → behavior`. Arm 1 relieves the *cheap* Link 1 — a
new `--appearance-noise` generator flag — holding the 128px render fixed, and
regenerates `pm_big` at noise ∈ {0.07, 0.03, 0.0} (byte-identical scenes and
split per seed, since `gauss` consumes RNG state even at σ=0), retraining 3
seeds each at `appearance_weight = 0.3`.

| noise | oracle ceiling | reach r/m/t (untrained-z R²) | trained behavior gain | oracle−model gap |
|---|---|---|---|---|
| 0.07 | 2.280 | 0.18 / 0.50 / 0.20 | 1.480 | 0.80 |
| 0.03 | 2.519 | 0.29 / 0.65 / 0.35 | 1.569 | 0.95 |
| 0.0 | 2.566 | 0.33 / 0.62 / 0.41 | 1.562 | **1.01** |

- **P1 correct — the knob works.** The oracle ceiling (shape+appearance→behavior
  on the *clean* recorded params) rises monotonically 2.28 → 2.57 as noise
  falls, exceeding 2.26 at noise 0: with less noise, appearance is a cleaner
  essence proxy, so more behavior information is available in principle.
- **P2 falsified — the two links are entangled, not separable.** CNN-reachability
  of the material channels *rises* as noise falls (roughness 0.18 → 0.33,
  transmission 0.20 → 0.41), where the two-degradation model predicted it would
  hold constant. `appearance_noise` doesn't only decouple essence↔appearance; it
  also injects a component that degrades what the 128px render exposes.
- **P3 falsified, and in the opposite direction — the crux.** Lowering noise did
  **not** lift the achievable behavior gain toward 2.26. The trained model
  improved only 1.48 → 1.57 (and *plateaus* at noise 0.03), while the ceiling it
  chases grew to 2.57. **The model captured a smaller fraction of a larger
  ceiling: the oracle−model gap widened from 0.80 to 1.01.** (The registered
  fresh-head ridge/kNN proxy actually *fell* to 1.32 at noise 0 — it stopped
  upper-bounding once the z→behavior map turned more nonlinear than a linear/kNN
  head can read, so trained gain is the sounder number; both sit far below the
  ceiling.)

**What this decides (the gate).** Even on the more favorable trained-gain metric
(1.56 at noise 0), the achievable behavior sits below the 1.70 gate threshold
while the available ceiling is 2.57 — so **`appearance_noise` is not the binding
barrier.** Removing it entirely makes *more* essence information available that
the model extracts *less* of, which is the signature of a downstream bottleneck:
the 128px render under one top-down light does not expose the roughness/metallic/
transmission cues sharply enough for the encoder to use. Arm 1 alone read as
"render-legibility-bound (F20 confirmed)" and gated in Arm 2 to prove it.

#### Arm 2 — the render fix works and behavior still doesn't move (the refutation)

Gated in by Arm 1. Regenerated at `--resolution 256 --lighting oblique`
(three fixed oblique specular lights + low ambient, so shininess=1−roughness and
specular/reflectance=metallic cast legible highlights across the 16 orbiting
views), noise held at 0.07, same 512 scenes/seed/split; retrained 3 seeds at
`appearance_weight = 0.3 --image-size 256`.

| render | reach roughness/metallic/transmission | trained behavior gain |
|---|---|---|
| flat 128px (baseline) | 0.16 / 0.53 / 0.17 | 1.480 ± 0.015 |
| **oblique 256px** | **0.37 / 0.67 / 0.31** | **1.442 ± 0.076** |

- **The manipulation succeeded.** Oblique 256px more than *doubled* roughness
  legibility (0.16 → 0.37) and raised metallic (0.53 → 0.67) — the CNN can now
  read the physics-material channels far better, clearing P4's registered
  reachability thresholds (> 0.33 / 0.62).
- **Behavior did not follow.** Trained gain is 1.442, statistically identical to
  the 1.480 baseline and *below* it — no movement toward the 2.28 ceiling. P4's
  consequential clause (fresh-head ceiling climbs past 1.57) is **falsified**,
  exactly as Arm 1's P3 was: the manipulation moved legibility, not behavior.

**The conjunction is the finding, and it corrects F20.** Arm 1 made the essence
*more available* (lower noise, oracle ceiling 2.28 → 2.57) and behavior didn't
improve; Arm 2 made it *more legible* (reachability doubled) and behavior didn't
improve. **Render fidelity is not the binding barrier — F20's "render-bound"
conclusion is refuted by the experiment built to confirm it.** The model
robustly extracts ~1.5 behavior gain, and the ~0.8 gap to the oracle survives
every noise-side and render-side intervention. The residual is *intrinsic*: the
essence→behavior signal is fragile — the oracle needs the clean appearance params
(R²=1) to reach 2.28, and the physics-relevant appearance is too *subtle* to
survive encoding at any usable fidelity (even reach 0.37/0.67 loses it in the
nonlinear material-localization the behavior head must do). Not the renderer, not
the authored noise, not the head alone (F20) — the coupling itself is too faint
to learn to the oracle ceiling from pixels. That is the honest terminus of the
F18→F21 arc: **the learned coupling is real (F13) but small, it is shape not
essence (F18), and no cheap or expensive fidelity lever recovers the essence
(F20/F21) — the world's authored physics↔appearance link is, by construction,
near the floor of what an encoder can exploit.**

Caveat: 3 seeds/arm; 50 epochs at 256px converged (loss plateaued, behavior_mse
0.035 ≈ the 128px runs, PR 10–20 healthy), and untrained-`z` reachability rose
without any training, so the null is not an under-training artifact. (A GPU
memory fault on the first 256px eval — the full-batch render decoder overflows
unified memory at B=512 — was fixed by a chunked head-only forward before these
numbers were read.)

Artifacts: `runs/render_fidelity/`, `data/pm_n{07,03,00}`, `data/pm_obl256`
(gitignored). Reproduce Arm 1: `generate_mujoco --appearance-noise {0.07,0.03,0}`;
Arm 2: `--resolution 256 --lighting oblique`; both `train.py --appearance-weight
0.3` (+ `--image-size 256` for Arm 2) then `scripts/render_fidelity_eval.py`.
Tests: `tests/test_material_sampler.py` (noise flag), `tests/test_mujoco_mjcf.py`
(lighting modes).

---

## 3. What is NOT yet known (honest gaps)

- **What the coupling is MADE OF is now the live question (F18).** F13's
  +0.146 / +0.123 is real and unconditional, but F18 shows the *prediction gain*
  that licenses it (per the F10 law) is indistinguishable from shape alone. So
  the honest reading of F13 shifts: the latent couples appearance and behavior
  through a channel that is at least mostly **shape** — visible in renders,
  consequential in physics — rather than through the hidden material essence.
  That is a much weaker claim than "the model holds a physical essence," and it
  is one the F10 law does not catch (a shape-driven model is not collapsed; its
  PR is healthy). **Whether any essence rides along is unresolved**; the z →
  `appearance_params` probe is the next measurement.
- **The encoder, not the benchmark, is the bottleneck (F18).** The pixels carry
  ~+0.98 of reachable essence gain and the model extracts ~+0.08. Why is open:
  loss balance (behavior_weight 1.0 vs essence_weight 0.3), latent capacity, or
  128px render fidelity for `ior`/`transmission`. F17's prescribed benchmark
  upgrade is **retracted as the next step** — it would tighten a CI on a number
  that was never the limit.
- **The reality test is unanswered (F14), and the cheap repair is dead
  (F16).** Within-category holdout changes nothing (gain 0.975 ≈ 0.96), so
  the sole open route on public data is a mass-sensitive probe family;
  measured contact parameters remain the expensive real fix no dataset
  provides. F18 sharpens the ABO diagnosis: if the model barely uses essence
  even in `pm_big`, where friction and restitution *are* sampled, then ABO's
  assumed-constant contact params were only ever the second problem.
- **The reality test is unanswered (F14), and the cheap repair is dead
  (F16).** Within-category holdout changes nothing (gain 0.975 ≈ 0.96), so
  the sole open route on public data is a mass-sensitive probe family;
  measured contact parameters remain the expensive real fix no dataset
  provides.
- **The coupling is authored.** MuJoCo/Blender decouple appearance and physics, so
  we are (at best) learning the *generator's* eigenvector, not reality's. The GSO
  experiment (`docs/GSO_EXPERIMENT.md`) is the parked route to real measured data.
- **The clean-label coherence run hasn't been done.** `push.toppled` is degenerate
  for box/capsule and ill-posed for the sphere (F8); the jitter-averaged soft-topple
  label exists (`--topple-jitter-reps`) but hasn't been pushed through a full
  coherence experiment. The smooth fields (settle_time, max_height, …) are
  unaffected.

---

### F22a — ⭐ The limit was the WORLD, not the architecture: strengthen the coupling and the essence is learned (Δ +0.152 → +0.925). F18–F21's "intrinsic" gap is not intrinsic

*(Run 2026-07-30. Stage 1 of `docs/ABO_COUPLING.md`, the synthetic pilot that
gates the ABO arms. Graded: **P1 correct** (control passed as frozen),
**P4 falsified** (FSQ reduces Δ rather than amplifying it). P2/P3/P5/P6 are
stage-2 predictions and were not reached — but the stage-2 gate FAILED for an
unrelated reason, below. 21 runs at 128px, lr 5e-4, 50 epochs, 3 seeds/arm.)*

F18–F21 established that the model's gain is shape-driven and that no fidelity
lever moves it, and concluded the coupling was "too subtle to exploit —
intrinsic to the authored world". **That conclusion was consistent with a second
reading nobody had separated:** that the encoder→behavior path cannot route
material essence *at any strength*. F21 could not distinguish them, because its
levers made the signal more **available** (`appearance_noise`↓) and more
**legible** (256px + oblique), but never **stronger**. Cleaning and lighting a
sign is not enlarging its text.

**The apparatus.** Two orthogonal dials on `MaterialSampler`, defaulting to the
historical behaviour and consuming no RNG at their defaults, so F1–F21 datasets
regenerate byte-identically:

- `coupling_alpha` (α) — *how much* appearance knows about physics:
  `α·true + (1−α)·decoy`, decoy drawn from the same distribution. **α = 0 is the
  zero-coupling control.** Decoys use a separate RNG stream so that every arm
  samples the **same 512 objects, same physics answer key, same held-out corner**
  — only what the pixels reveal changes. (A first implementation drew decoys from
  the main stream, which shifted every later factor draw so arms sampled
  *different worlds*; the tests caught it and now guard it.)
- `coupling_gain` (g ≥ 1) — *how legibly*: each channel blends toward a dedicated
  full-range map. This is the axis F21 never touched.

Coupling strength is reported as the measured roughness↔friction correlation
**r**, not as g — the g→r map is strongly nonlinear.

| r | Δ = gain − shape-oracle | sd | model gain |
|---|---|---|---|
| 0.000 (control) | **−0.046** | 0.051 | 1.286 |
| 0.263 (historical) | +0.152 | 0.107 | 1.484 |
| 0.357 | +0.264 | 0.025 | 1.595 |
| 0.517 | +0.530 | 0.319 | 1.861 |
| **0.636** | **+0.925** | 0.170 | **2.257** |
| 0.809 | +0.617 | 0.170 | 1.948 |
| 0.927 | +0.478 | 0.081 | 1.809 |
| 0.978 | +0.605 | 0.177 | 1.936 |
| 0.992 | +0.577 | 0.126 | 1.908 |

Shape-only oracle 1.331 on every arm — **identical to F18's published value**,
independent evidence that the dial moved appearance and nothing else.

- **P1 correct — the control is clean.** At α = 0 the model scores Δ = −0.046
  (seeds −0.036/−0.101/−0.001), inside the frozen |Δ| < 0.05 gate, and no seed is
  positive. A leak would be *positive* (appearance smuggling physics); negative Δ
  merely means a from-pixels model underperforms an oracle handed shape directly.
  The gate passed **as written** — no amendment was needed or made.
- **The world reading wins, decisively.** Raising r from 0.263 to 0.636 lifts Δ
  from +0.152 to **+0.918** (8 seeds) and gain from 1.484 to 2.249. The F18–F21
  gap is **not intrinsic**; it was a coupling roughly **half** the strength
  required.
- **But the ceiling rises with the coupling too — normalise before claiming.**
  *(Corrected 2026-07-30: an earlier version of this entry compared the new
  world's model gain to F18's 2.311 ceiling, which was computed on `pm_big` at
  r = 0.263. That compares across worlds.)* Recomputing `shape+appearance` per
  arm:

  | r | fair ceiling | reachable | Δ | fraction extracted |
  |---|---|---|---|---|
  | 0.263 | 2.311 | 0.980 | +0.152 | **15.6 %** |
  | 0.636 | 2.494 | 1.163 | +0.918 | **78.9 %** ±35.8 |
  | 0.809 | 2.789 | 1.458 | +0.650 | **44.6 %** ±15.9 |
  | 0.992 | 3.107 | 1.776 | +0.717 | **40.4 %** ±10.0 |

  `shape` (1.331), `essence` (1.595) and `shape+essence` (3.243) are identical on
  every arm — physics is untouched, so only `shape+appearance` moves. That is an
  internal consistency check that the dial did what it claims.

  So the honest statement is **78.9 % of reachable signal at r ≈ 0.64**, against
  ~15.6 % historically — not "substantially all". And **extraction FALLS above
  r ≈ 0.64** (44.6 %, 40.4 %) as the ceiling outruns the model: F21 Arm 1's
  "smaller fraction of a larger ceiling" signature, reappearing at high coupling.
  **NOT a claim** — the pre-registered rule was written for Δ, and switching to
  fraction-extracted after Δ returned inconclusive is post-hoc metric selection
  (it reaches Welch t 2.93 vs max, which *would* clear the bar). Registered as a
  new hypothesis needing its own confirmation, not as a rescue of the old one.
- **The transition is a smooth ramp, not a threshold.** Δ climbs monotonically
  −0.046 → +0.152 → +0.264 → +0.530 → +0.925 across r ∈ [0, 0.64]. (An earlier
  read of the coarse points as "saturates by g=2, a step not a ramp" was wrong:
  the coarse sweep straddled the transition. Corrected by the fine sweep.)
- **P4 falsified — FSQ does not amplify, it costs.** At matched coupling, the
  1-trit bottleneck gives Δ **+0.170 vs +0.577** continuous, with double the
  variance (sd 0.204) and one seed negative. F17 found scarcity raises
  *coherence*; the prediction that it would also raise *prediction gain* is
  refuted. A narrow bottleneck can force look and behavior to move together while
  destroying the information needed to predict behavior at all. Its latent PR is
  76.6 — the **highest** of any arm — confirming that participation ratio measures
  spread, not information.
- **The apparent non-monotonicity did NOT survive — resolved, not claimed.** At
  n = 3 the curve looked like it peaked at r ≈ 0.64 (+0.925) and fell above
  r ≈ 0.81 (Welch t ≈ 2.2–2.9, non-overlapping seed ranges). A confirmation sweep
  to 8 seeds/point, with its decision rule fixed *before* the seeds were read
  (`scripts/f22_peak_test.py`: CONFIRMED needs t ≥ 2.5 **and** diff ≥ 0.20),
  returns **INCONCLUSIVE**:

  | r | n | Δ | sd | range |
  |---|---|---|---|---|
  | 0.636 | 8 | +0.918 | 0.416 | [+0.05, +1.46] |
  | 0.809 | 8 | +0.650 | 0.232 | [+0.23, +0.97] |
  | 0.992 | 8 | +0.717 | 0.178 | [+0.44, +1.06] |

  peak vs max: diff +0.201, **Welch t 1.25** (was 2.86 at n = 3). The mean barely
  moved (+0.925 → +0.918); the **variance nearly tripled** (sd 0.170 → 0.416).
  The added seeds ran +0.79/+1.15/+1.46/**+0.05**/+1.11 — a near-total failure at
  the same coupling that elsewhere produced the best result in the study. So
  r ≈ 0.64 is not reliably *higher*, it is markedly **less stable**; the n = 3
  signal was three seeds clustering by chance. Recorded as a caution: at n = 3
  this arc's own seed noise can manufacture a t ≈ 2.9.
- **Consequent guidance:** *exceed* r ≈ 0.6; do not tune to an optimum, since no
  evidence supports one and the variance near 0.64 argues against sitting there
  deliberately. All three high-coupling points (8 seeds each) land at Δ +0.65 to
  +0.92 versus the historical +0.152, so the headline does not rest on the peak.

**What this decides.** The strategic fork at §4 below is resolved: **Option B is
worth building, and it now has a calibrated target** — r ≈ 0.6, roughly
`--coupling-gain 1.5`, where the model recovers nearly all reachable essence. The
historical `materials.py` coupling sits at r = 0.263, which explains F18–F21
exactly. Option A's headline must be narrowed: the shared latent recovers shape
not essence **in a world coupled at r ≈ 0.26**, not as a general property of the
architecture.

#### F22b — the ABO stage-2 gate FAILS: the target is outlier-dominated, a second cause of the F14/F16 VOID

Stage 2 was to repeat this on real ABO geometry. Its P5 gate — computable with no
model — **blocks it.** F18's shape-only oracle does not even transfer: every ABO
object carries `input.shape == "mesh"`, so the one-hot control is a constant
column. Rebuilt from geometry recovered off the prepared meshes (extents, aspect
ratios, hull volume, area, relative centroid height):

| oracle | gain |
|---|---|
| ABO geometry, category holdout | **0.964** |
| ABO geometry, iid split | **1.047** |
| pm_big shape-only (F18) | 1.331 |

Below 1.0 is worse than predicting the training mean, and it is **not the split**
— iid barely differs. It is the target:

```
push.path_length   median 0.175 m   p99 42.3 m   max 510.0 m
push.max_height    median 0.246 m   p99  6.5 m   max  69.4 m
1.4% of scenes exceed 10x the field normalizer
```

An object travelling 510 m from a push is MuJoCo diverging on concave decomposed
meshes, not physics. MSE-based gain is then dominated by a handful of physically
nonsensical scenes and pins near 1.0 **whatever the features are**.

This is a **second, previously unrecorded cause of the F14/F16 VOID**. F14's
mass-blindness diagnosis stands, but was incomplete: even a perfect predictor
would have scored ≈1.0 on this target. F14's reported held-out gain of **0.96**
matches this geometry oracle's **0.964** almost exactly. Also recorded: **0 of
437 ABO meshes are watertight**, so `density` is 0.0 for every object.

**Consequence.** F22 stage 2 must not run as written — authoring physics onto
these meshes and measuring the same MSE gain would return ≈1.0 at every coupling
strength, for reasons unrelated to essence. Outcomes need robustifying
(winsorising, a robust gain, or a per-object stability gate) first. A synthetic
result cannot authorise a run on a target that cannot resolve it.

Reproduce F22a: `python -m pseudomarble.data.generate_mujoco --output
data/pm_f22_<arm> --num-scenes 512 --views 16 --resolution 128 --seed 1234
--coupling-alpha <a> --coupling-gain <g>`, then the standard 3-seed train
(lr 5e-4, 50 epochs, 128px) and `python scripts/f22_pilot_eval.py`.
Reproduce F22b: `python scripts/abo_shape_oracle.py`.

---

### F23 — ⭐ More available signal buys NEITHER unification NOR proportionate extraction: coherence flat (H1 NULL), efficiency falling (H2 CONFIRMED)

*(Run 2026-07-30. Preregistered in `docs/COHERENCE_STRENGTH.md` with both decision
rules committed as executable scripts before any run —
`scripts/f23_coherence_test.py`, `scripts/f23_extraction_test.py`. 25 runs.
The two hypotheses are independent by §6 of that document: **neither result may
be cited as support for the other**, and both are reported here at equal
prominence.)*

F22a answered "world or architecture" with prediction **gain**. It never touched
the metric the project was founded on. Coherence — nudge `z`, do the render and
behavior decoders respond *together*? — is what directly tests *one latent, two
projections*. Gain only asks whether behavior is predictable, which a model can
satisfy through two internally separate pathways while refuting the thesis. And
coherence had never been measured above r = 0.263, so F13's signature +0.146 was
measured in the one condition F22a showed to be degenerate.

#### H1 — coherence does NOT rise with coupling strength (NULL)

All three gates passed, so the verdict is readable:

| gate | value | |
|---|---|---|
| validity | r=0.263 learned = **+0.1517**, band [0.08, 0.22] | PASS — reproduces F13's **+0.146** |
| control | independent baseline −0.00034 / −0.00369 | PASS — the disjoint-latent floor is ≈0 |
| collapse | latent PR 28.1 / 22.5 | PASS (F12 healthy band) |

| arm | trained | untrained | learned |
|---|---|---|---|
| r = 0.263 | 0.2602 ± 0.0674 | 0.1086 | **+0.1517** |
| r = 0.636 | 0.2295 ± 0.0742 | 0.1086 | **+0.1208** |

**PRIMARY = −0.0308, Welch t = −0.87** → NULL, and the sign is negative.

In a world where the model extracts **86 %** of reachable signal versus ~16 %
historically, the two heads are **no more unified than before**. Prediction
improves through pathways that do not converge. That is a direct negative on
"one latent, two projections", and sharper than anything F18–F21 produced,
because it holds in a world *proven* to contain the signal rather than one that
may merely have been too faint. The validity gate is what makes it trustworthy:
the harness reproduces the historical number on the historical coupling.

#### H2 — extraction efficiency FALLS as the world gets richer (CONFIRMED, fresh seeds)

Tested on **seeds 8–15 only**; seeds 0–7 generated the hypothesis and were
excluded by design (`--allow-stale` reproduces the biased number and suppresses
the verdict).

| r | n | fair ceiling | reachable | gain | fraction extracted |
|---|---|---|---|---|---|
| 0.636 | 8 | 2.476 | 1.145 | 2.317 | **86.1 %** ± 23.2 |
| 0.992 | 8 | 3.083 | 1.752 | 1.988 | **37.5 %** ± 10.2 |

**Difference +0.487, Welch t 5.43** against a prefixed bar of ≥ 0.20 and t ≥ 2.5.

Δ alone could not see this (the F22a peak test was INCONCLUSIVE at t = 1.25):
Δ is roughly flat (+0.92 vs +0.72) while the reachable signal grows by half
(1.145 → 1.752). **The model does not get worse; the world gets richer and the
model does not follow.** Note the fresh-seed effect is *larger* than the
hypothesis-generating estimate (0.487 vs 0.385) — post-hoc hypotheses usually
shrink on replication; this one grew, so the original was conservative rather
than inflated. Caveat: the r = 0.636 arm has sd 23.2 with one seed at 113 %, a
model beating the ridge/kNN oracle — the "ceiling" is a lower bound on what is
achievable, not a hard limit.

**Taken together (and not as mutual support):** more available signal buys
neither unification nor proportionate extraction. Build a stronger world at
r ≈ 0.64 and expect strong extraction; do not expect the latent to become more
Marble-like as the world gets richer.

#### Two disclosures about the rules themselves

1. **H1's frozen rule specified statistics the driver cannot emit.**
   `run_coherence_experiment.py`'s `agg()` returns mean/std/min/max/n and no
   per-seed values, so "Welch t ≥ 2.5" and "≥75 % of seeds above reference"
   evaluated to `nan` and `0/0`. The NULL branch (|PRIMARY| < 0.05) never
   depended on them, so the verdict stands. Welch is now derived from summary
   statistics (valid: `learned` shifts every seed by the same per-arm constant,
   so its variance equals `trained_shared`'s) and the seed-consistency condition
   was **dropped rather than approximated** — dropping a condition only makes
   RISES *easier*, so the repair cannot have manufactured the NULL. Verified by
   re-grading: identical result.
2. **The per-arm normalization the preregistration insisted on was a no-op.**
   The untrained baselines are 0.108558 and 0.108617 — differing by 6 × 10⁻⁵. An
   untrained encoder's coherence is essentially image-independent, so the
   cross-world concern that is real for the *gain* ceiling (2.311 → 3.107) does
   **not** apply to coherence; comparing against F13's stored +0.146 would have
   given the same answer. Checking rather than assuming was still correct — we
   had no way to know in advance — but the honest record is that the precaution
   was unnecessary here.

Reproduce: `python scripts/f23_coherence_test.py` (H1),
`python scripts/f23_extraction_test.py` (H2, fresh seeds only).

---

### F24 — ⭐ Consensus is not free either: training INDIVIDUATES the latent below the untrained floor at every coupling but the loudest, while a 1-trit budget forces near-perfect cross-model agreement at every coupling

*(Run 2026-08-01. Preregistered in `docs/CONVERGENCE.md`; the decision rules
were committed as an executable script — `scripts/f24_verdicts.py` — in the
same commit as the preregistration, before `scripts/f24_measure.py` first ran.
All gates passed: self-alignment 1.0 exactly, scene-shuffle 0.018–0.029 vs
3×chance 0.059, latent PR 9.8–70.3 with **zero** checkpoints dropped. 43
continuous + 6 FSQ k=1 checkpoints, all pre-existing — no new training.
Graded: **P1 falsified at 3 of 4 arms** (sign inverted), **P2 falsified**
(NULL, not RISES), **P3 correct but underestimated seven-fold**, **P4 correct
by the frozen rule with an asymmetry that narrows it**, **P5 correct**,
**P6 correct by rule** with a large pre-registered-visible shift inside it.)*

Motivation: the Platonic Representation Hypothesis (Huh et al. 2024,
arXiv 2405.07987) claims independently trained models converge as capability
rises, and names — without running — the falsification apparatus this project
already owns: worlds that differ by construction. Coherence (F23) is
within-model, cross-head; alignment is cross-model, same-representation. F23
fixed one axis; this fixes the other. Metric: mutual kNN alignment (k = 10,
the paper's own primary) over each arm's 512 scenes, **always reported as
trained-pair minus untrained-pair on the same inputs** — 8 fresh inits per
arm. That discipline turned out to be the difference between the right answer
and a sign error, because:

| arm | r | seeds | trained kNN | untrained floor | learned | Welch t |
|---|---|---|---|---|---|---|
| ctrl | 0.000 | 3 | 0.5249 | 0.6789 | **−0.1540** | −5.78 |
| base | 0.263 | 8 | 0.5974 | 0.6761 | **−0.0787** | −4.33 |
| g15 | 0.636 | 16 | 0.5767 | 0.6726 | **−0.0959** | −5.25 |
| loud | 0.992 | 16 | 0.7773 | 0.7247 | **+0.0526** | +3.08 |

- **The JL floor is enormous (P3, vindicated beyond its own prediction).**
  Untrained encoder pairs align at 0.67–0.72 — **35× chance** (0.0196) — on
  nothing but shared input statistics through random weights. P3 predicted
  ≥ 0.10. Consequence for reading the literature: a raw PRH-style alignment
  number with no untrained baseline is mostly floor.
- **P1 falsified — training pushes seeds BELOW the floor.** At r ≤ 0.636,
  independently trained seeds agree *less* with each other than untrained
  encoders do (t = −4.3 to −5.8). Learning **individuates**: each seed carves
  its own local neighborhood geometry out of the shared JL geometry. Only the
  loudest world (r = 0.992) makes training a net converging force (+0.053).
- **H1 NULL.** PRIMARY = learned(0.636) − learned(0.263) = −0.017, t = −1.62.
  Reported beside F23's H1 NULL as two separate negatives, per both
  preregistrations: a richer world changes *what* is extracted (F23 H2 — 86%
  vs 16%), but neither how unified (F23) nor how convergent (this) the
  representation becomes — until the coupling saturates near r ≈ 1.
- **Where the individuation lives: the held-out corner inverts it.** On the
  103 test scenes only, trained pairs agree *more* than untrained at
  ctrl/base/g15 (0.86–0.90 vs 0.82) and the sign flips at loud (0.81 vs
  0.83). The below-floor divergence is a property of the *training region* —
  seed-idiosyncratic carving where the gradients lived, shared structure
  showing through where they never went. (Registered as the secondary read;
  the primary stays primary, the disagreement is reported as required.)
- **kNN and CKA anti-correlate, exactly as the metric literature warns.**
  Linear CKA (global structure) has trained > untrained at ctrl/base/g15
  (0.95–0.98 vs 0.84–0.85) and trained < untrained at loud (0.908 vs 0.959) —
  the mirror image of mutual kNN in every arm. Training at weak coupling
  aligns the global axes while individuating local neighborhoods; at
  saturated coupling the reverse. Neither metric alone would have reported
  this correctly.
- **H2 WORLD-SPECIFIC by the frozen rule — but only from the loud side.**
  Loud-side paired d = +0.098 (t = 12.0, n = 16); the preregistered
  base-side mirror is **−0.033** (t = −3.85): base seeds are no closer to
  each other than to loud-trained latents once floors are subtracted. Every
  cross-arm learned value is negative (−0.038 to −0.123). World-specificity
  exists only where the world is loud enough to pin the geometry; the frozen
  scope note in §5 of the preregistration (shape is shared across arms)
  applies in full.
- **H3 CONVERGENT at both couplings — the strongest effect in the study.**
  Two independent 1-trit learners keep the **same 1.6 bits**: pairwise
  agreement 0.87–0.955 against a selection-matched shuffle null of
  0.375–0.445 (mean excess +0.51 / +0.53; every pair above its null p95).
  While 256-dim continuous seeds diverge below the untrained floor, k = 1
  seeds agree at 90–95%.
- **H3b: the kept bits are shape — and begin re-ranking when the world
  shouts.** At r = 0.263 the code is pure shape (MI 0.879 vs ≤ 0.004 for
  every material factor). At r = 0.992 the frozen 1.2× rule still says
  shape-coded (0.564 vs 0.231) — P6 correct — but hardness MI rose **from
  0.001 to 0.231** while shape MI fell 0.879 → 0.564. The single trit starts
  trading shape for material exactly when the coupling makes material worth
  keeping. Recorded as a registered-visible shift inside a correct
  prediction, not as a verdict.

**What this adds to the arc.** F17 found scarcity manufactures *coherence*
(within one model). F24 finds scarcity manufactures *consensus* (across
models) — and that abundance does the opposite: free-form training under weak
coupling diverges independent learners below even their untrained floor.
Convergence at this scale is not what learning does by default; it is what
constraint does — a loud world (weakly) or a starved budget (near-perfectly).
The Platonic reading ("capable models converge") inverts here into its
conditional form: models converge exactly insofar as something — world or
bottleneck — leaves them no choice. Scale caveat as always: 1M params, 512
scenes, one architecture; the PRH claim proper concerns capability grown by
scale, which this instrument cannot dial.

Reproduce: `python scripts/f24_measure.py` then
`python scripts/f24_verdicts.py` (report at `runs/f24/f24_report.json`).

---

### F25 — ⭐ Architected unity fails both ways: the budget never reaches unified-without-cost, and the direct objective manufactures FAKE unity — trained-metric coherence +0.78 with essence coherence ≈ 0, prediction destroyed, consensus annihilated

*(Run 2026-08-02. Preregistered in `docs/ARCHITECTED_UNITY.md`; decision rules
frozen as `scripts/f25_verdicts.py` before any arm was trained. 23 new runs on
`pm_f22_g2` (r = 0.809) against the existing 8-seed continuous baseline. All
gates passed (PR 13.4–127.8, every disjoint-control |value| in bounds; one
disclosed harness repair — the coherence driver cannot load continuous
masked-loss controls under an FSQ config, so FSQ arms inherit the cont arm's
measured control, direction-neutral). Graded: **P1 half-falsified** (the Δ
half right, the coherence half wrong), **P2 falsified**, **P3 falsified**,
**P4 falsified with the sign inverted at |t| ≈ 34**, **P5 correct**,
**P6 falsified**. The prediction record is poor and the information content is
high — every miss is a structural fact about what does NOT organize this
latent.)*

Option B, as sharpened by F22–F24: use the strong world for signal and
*architect* the unity — an FSQ budget ladder (k ∈ {1,2,4,8} trits) and a
direct differentiable coherence objective
(`coherence_weight × (1 − Pearson(|render response|, |behavior response|))`
under shared latent perturbations), every arm measured on the full triad:
Δ (prediction), learned coherence (unity), kNN alignment / ARI (consensus).
Reference (cont, n = 8): Δ +0.650, learned coherence +0.188, learned
alignment −0.060 (negative — F24's individuation, interpolating cleanly
between g15's −0.096 and loud's +0.053).

| arm | Δ | learned coherence (rise vs cont, t) | essence coh | consensus |
|---|---|---|---|---|
| cont | +0.650 | +0.188 (—) | +0.222 | align −0.060 |
| fsq k=1 | **−0.072** | +0.203 (+0.015, t 0.29) | +0.229 | **ARI 0.741** |
| fsq k=2 | +0.456 | +0.270 (+0.082, t 1.80) | +0.200 | ARI 0.412 |
| fsq k=4 | +0.266 | +0.109 (−0.079, t −1.21) | +0.061 | ARI 0.352 |
| fsq k=8 | +0.641 | +0.127 (−0.062, t −0.92) | +0.113 | ARI 0.427 |
| cohw 0.3 | **−0.061** | **+0.782** (+0.594, t 13.7) | **−0.033** | align −0.109 |
| cohw 1.0 | **−0.351** | **+0.772** (+0.584, t 11.4) | +0.006 | align **−0.545** (t −34) |
| cohw 3.0 | **−0.436** | +0.510 (+0.322, t 1.89) | −0.052 | align −0.610 (t −38) |

- **H1a FAILURE — no budget width reaches UNIFIED-WITHOUT-COST.** The
  nearest miss is k = 2 (coherence rise +0.082 vs the frozen +0.10 bar,
  t 1.80 vs 2.5; Δ +0.456 vs the +0.50 floor) — close on both bars,
  qualifying on neither. The k-ladder is a genuine trade-off curve with no
  point in the target region.
- **F17 does NOT transfer: scarcity's coherence bonus is a weak-world
  property.** At r = 0.263 the 1-trit bottleneck roughly doubled learned
  coherence (+0.146 → +0.27). At r = 0.809 it adds **+0.015** (t 0.29) over
  a continuous baseline that already sits at +0.188. Scarcity's two products
  separate: **consensus is robust across couplings** (ARI 0.741; trit
  agreement 0.87–0.96 vs nulls ≈ 0.43, replicating F24 H3 at a third
  coupling), **coherence was not**. *(Dated note, 2026-08-02: F26 tested and
  killed the "baseline pre-filled by the world" reading of this bullet — the
  nine-point coherence-vs-r curve is trendless with the zero-coupling
  control near the top; the compression is the k = 1 level falling, and
  +0.188 is merely the trendless curve's highest point. See F26.)*
- **H1b — the coherence objective is a Goodhart machine, and the registered
  co-readouts prove it.** The trained metric soars (+0.78, t 13.7). Every
  untrained readout collapses: Δ goes *negative* (at w = 1.0 the raw gain is
  **0.981 — worse than predicting the train mean**; per-seed −0.33/−0.35/−0.38),
  the essence head's coherence — the co-readout the objective never saw —
  drops from +0.222 to **≈ 0**, and PR stays healthy (13–47) throughout, so
  this is not collapse: the encoder spends its capacity building a
  render↔behavior co-response channel that carries no essence and predicts
  nothing. The preregistration's Goodhart disclosure ("what makes a cohw arm
  interesting is everything it must NOT break") was the right frame: it broke
  all of it, at every weight including 0.3.
- **P4 inverted — the objective DESTROYS consensus.** H2-OBJECTIVE predicted
  the constraint would raise cross-seed alignment; instead learned alignment
  falls to −0.545/−0.610 (t ≈ −34/−38; raw trained alignment 0.13 against an
  untrained floor of 0.67 — seeds' neighborhoods nearly disjoint). So
  "constraint manufactures consensus" is **not** general: the two kinds of
  constraint dissociate. A *budget* (FSQ) forces every seed onto the world's
  own information ranking — consensus. An *objective* hands every seed the
  same score to hack — and each seed hacks it its own way, more
  idiosyncratically than free training ever was. **Constraints that reference
  the world converge; constraints that reference a metric diverge.**
- **H2-BUDGET PASS** (ARI(k=1) 0.741 > 0.5) — the one confirmed prediction
  (P5), now shown at r = 0.263 (F24), 0.809 (here), and 0.992 (F24).
- **H3 mixed everywhere** — none of the three k-series is monotone at n = 3
  (coherence peaks at k = 2; Δ dips at k = 4). Recorded as descriptive per
  the frozen rule; no dose-response law is claimed.

**What this closes.** Three routes to a Marble-like "one latent, two
projections" have now failed under preregistration on the same instrument:
**signal** (F22a strengthens the world; F23 finds coherence flat), **budget**
(F17's coherence bonus does not survive the strong world, and no k trades
acceptably), and **objective** (trains its own metric and nothing else, while
destroying prediction and consensus). What survives all three arcs is only
the pairing: prediction is buyable with signal, consensus is buyable with a
budget — *unity itself has resisted every lever this instrument has*. That is
the project's sharpest statement of the Marble question to date, and it is a
statement about this architecture class at this scale, not a theorem.

Reproduce: `runs/f25/launch.sh` (23 runs), then
`python scripts/f25_measure.py` and `python scripts/f25_verdicts.py`.

---

### F26 — ⭐ Coherence does not depend on the coupling at all: the nine-point curve is trendless (ρ = 0.00), the ZERO-coupling world sits near the top, and the co-movement is shape-carried

*(Run 2026-08-02. Preregistered in `docs/COHERENCE_VS_R.md`; decision rules
frozen as `scripts/f26_verdicts.py` before any new measurement. No primary
training — the curve was already on disk (76 continuous checkpoints, nine
worlds); twelve masked control pairs trained fresh, F23/F25 coherence reports
reused unmodified where the identical harness produced them. Graded:
**P1 falsified** — the prediction I explicitly believed, **P2 correct**
(MIXED), **P3 falsified** (not monotone). One gate event, fully disclosed
below.)*

This experiment audits a **post-hoc mechanism claim of our own**: F25's
discussion attributed part of the vanished k = 1 bonus to "a continuous
baseline that already sits at +0.188" — the *pre-fill* reading (the world's
coupling itself correlates the heads' responses, so scarcity has nothing
left to add). The preregistration froze the kill switch in advance: if the
zero-coupling control is not among the two lowest-coherence arms, the story
dies regardless of the overall verdict.

| r | n | learned coherence | sd | PR | essence coh |
|---|---|---|---|---|---|
| 0.000 | 3 | **+0.187** | 0.030 | 17.5 | +0.090 |
| 0.263 | 8 | +0.152 | 0.067 | 28.1 | +0.076 |
| 0.357 | 3 | +0.144 | 0.042 | 15.2 | +0.069 |
| 0.517 | 3 | +0.082 | 0.024 | 18.4 | +0.183 |
| 0.636 | 16 | +0.121 | 0.074 | 22.5 | +0.162 |
| 0.809 | 8 | +0.188 | 0.122 | 29.2 | +0.222 |
| 0.927 | 3 | +0.171 | 0.031 | 21.2 | +0.183 |
| 0.978 | 3 | +0.144 | 0.058 | 27.9 | +0.140 |
| 0.992 | 16 | +0.171 | 0.049 | 40.5 | +0.152 |

- **H1 → MIXED, with the frozen summary applying: no interpretable
  r-dependence.** Endpoints differ by −0.017 (Welch t −0.78); Spearman
  ρ = **0.00** over the nine arms; spread 0.106 exceeds the FLAT band only
  through arm-level noise (the two largest values sit at r = 0 and r = 0.809).
- **The kill switch fired: ctrl ranks 8 of 9.** The world whose pixels carry
  *nothing* about physics shows near-the-top learned coherence (+0.187).
  **The pre-fill reading is dead**, per the consequence frozen in the
  preregistration; F25's discussion bullet carries a dated note to that
  effect.
- **The F25 bonus compression is re-attributed.** The k = 1 *level* fell
  (re-measured +0.266 at r = 0.263 → +0.203 / +0.211 at 0.809 / 0.992) while
  the baseline curve is trendless; the F25 comparison happened to sit at the
  trendless curve's highest point (g2, +0.188). Arm-level noise, not
  mechanism. P3's strict monotone-down is falsified by the +0.211 rebound.
- **F17's number survives its harness re-measurement.** `runs/fsq/k1`
  re-measured under the current harness gives +0.266 vs the historical
  +0.27 — no harness-generation correction needed.
- **Gate disclosure.** g13's single control pair (seed 0) measured
  |indep| = 0.081, tripping the frozen |0.05| bound and formally withholding
  H1. Two fresh control pairs (seeds 1, 2) measured **−0.002 and +0.007**;
  the seed-0 value is a one-off outlier and the mean of three (0.029) passes.
  The mean-of-three refinement was adopted *after* seeing seed 0 fail and is
  disclosed as such; all three values are reported, and no conclusion in
  this entry changes if g13 is excluded entirely (the kill switch uses ctrl,
  base, and the ranking, none of which involve g13).

**Post-hoc synthesis, labeled as such: the measured coherence is
shape-carried.** Learned coherence sits at ~0.08–0.19 in *every* world,
including the one with zero appearance↔physics coupling — so the co-movement
the metric detects never needed the material channel. The one factor that is
visible to the render head *and* predictive for the behavior head in all
nine worlds is **shape** — the same factor F18 found carrying the prediction
gain and F24 found carrying the 1-trit consensus. Under this reading the
~0.2 coherence ceiling that no lever has moved (F23, F25, F26) *is* the
shape channel's size, and the Marble question sharpens once more: this
architecture shares what is common to looking and acting (geometry), and
nothing that must be *inferred* (material). Falsifiable implication, not
run: in a shape-degenerate world (one shape, materials only), learned
coherence should collapse toward zero at low r and — if material coupling
can carry coherence at all — grow with r. That is the first design under
which the coupling dial should finally move this metric.

Reproduce: `python scripts/f26_measure.py` then
`python scripts/f26_verdicts.py` (report at `runs/f26/f26_report.json`;
g13 control replication under `runs/f26/coh_g13_c{1,2}`).

---

### F27 — ⭐ The shape-degenerate world kills the shape-carried synthesis AND the metric's content-reading: joint training alone manufactures co-response (+0.434 with ZERO shared world-content; disjoint control +0.0001)

*(Run 2026-08-02/03 in two passes. Preregistered in `docs/SHAPE_DEGENERATE.md`
with `scripts/f27_verdicts.py` frozen before any dataset existed. **The first
pass is VOID by its own gates**: at the program-standard lr 5e-4 the ctrl and
base encoders fully collapsed — per-scene z constant to float32 noise — and
the harness PR gate caught it; the collapsed ctrl arm had scored +0.393
"coherence", the F10 law firing in a new costume, and a float-noise bug in
`alignment.participation_ratio` that had masked the collapse in the driver
was found and fixed with a regression test. F27b (lr 2e-4, frozen in
Amendment 1 with a contamination disclosure — the void run's healthy-arm
numbers were seen first) passed ALL gates: PR 24–101, apparatus perfect
(all-box, physics matched across arms, r = 0.008/0.263/0.809/0.992).
Graded: **P1 falsified** — the second consecutive synthesis killed by its own
preregistered audit — **P2 correct**, **P3 falsified in a direction outside
its hypothesis space**, **P4 correct**.)*

The world: `--shapes box` — zero geometric variation (primitive dimensions
are fixed; no per-scene scale), so all render variation is material
appearance and all behavior variation is material physics, crossed with the
coupling dial at four strengths.

| arm | r | gain | app. ceiling | learned coh | disjoint ctrl | essence coh | align learned |
|---|---|---|---|---|---|---|---|
| ctrl | 0.008 | 1.121 | 0.957 | **+0.434** | **+0.0001** | +0.324 | −0.371 |
| base | 0.263 | 1.113 | 1.841 | +0.423 | +0.009 | +0.313 | −0.396 |
| g2 | 0.809 | 3.625 | 3.226 | +0.420 | +0.043 | +0.424 | −0.427 |
| loud | 0.992 | **5.672** | 4.706 | **+0.205** | −0.016 | +0.207 | −0.153 |

- **H1 → REFUTED, decisively and cleanly.** In the world with *no* shared
  world-structure between the two tasks — one fixed shape, appearance pure
  decoy — learned coherence is **+0.434**, more than double the multi-shape
  zero-coupling value (+0.187) the shape-carried synthesis was built on, with
  healthy PR and a disjoint control at +0.0001. The synthesis (F26, labeled
  post-hoc there) is dead. Removing shape *raised* measured coherence.
- **The contrast that matters is shared-latent vs disjoint, not any property
  of the world.** Two separately trained single-head models: co-response
  ≈ 0. One jointly trained shared latent: +0.43 — even when the two heads'
  tasks have literally nothing in common. **Joint training on a shared
  substrate couples head *sensitivities* regardless of content.** This
  narrows the interpretation of every learned-coherence number since F6:
  what the metric certifies is substrate entanglement, not "one physical
  essence, two projections." F13 carries a dated note; its measurement
  stands, its content-reading does not.
- **H3 → MATERIAL LEARNED, spectacularly** (gain 1.12 → 5.67, t 14.2 — the
  largest prediction gains in the program's history; the multi-shape worlds
  were shadowing prediction as well as everything else). The single-shape
  strong-coupling world is, by prediction gain, the most Marble-learnable
  world this instrument has built.
- **H2 → INCONCLUSIVE by the frozen rule — because the direction was outside
  the rule's hypothesis space.** Not RISES (P3's 60/40 pick), not NULL: a
  significant **FALL** at extreme coupling (−0.229, t −3.29; ~0.42–0.43 flat
  across ctrl/base/g2, dropping to 0.205 at r = 0.992). The dial finally
  moved the metric — *downward*, at the coupling where appearance and
  physics are nearly the same information. No frozen interpretation covers
  this; the observation is recorded without a mechanism claim, beside the
  contamination note (the void run's g2/loud values, seen before F27b,
  hinted the same drop).
- **P4 correct:** individuation persists without geometry (learned alignment
  −0.37 to −0.43) and is weakest at loud (−0.153) — the F24 pattern
  reproduced in a new world class.
- **The void run's own finding stands:** the F12 collapse cure (lr 5e-4) is
  world-dependent — shape-degenerate weak-r worlds collapse under it, because
  the shape diversity that anchored the encoder was removed. Stability
  itself sits at the edge in geometry-quiet worlds.

**What this closes and opens.** The founding metric's content-validity is
now the program's central open problem. Every lever arc (signal F22–F23,
budget F25, objective F25, world design F27) ran against a metric that F27b
shows is dominated by substrate entanglement. The constructive next
instrument, not yet preregistered: **directional (content-matched)
coherence** — not "do response *magnitudes* correlate over random
directions" but "do the specific z-directions that change material in the
*render* also change the matching outcomes in the *behavior*" (e.g., the
direction that brightens rust should raise friction's readout, in the
coupled worlds only). That metric would be ≈ 0 in the ctrl world by
construction, restoring the discriminative power the magnitude metric never
had. Candidate F28.

Reproduce: `runs/f27/launch.sh` (void pass, kept for the record),
`runs/f27b/launch.sh` (verdict pass), then
`python scripts/f27_measure.py --root runs/f27b` and
`python scripts/f27_verdicts.py --report runs/f27b/f27_report.json`.

---

### F28 — ⭐ Directional (content-matched) coherence is ZERO at every coupling with a valid instrument — even near-definitional, demonstrably-extracted content produces no shared direction, while magnitude coherence reads +0.42 on the same checkpoints

*(Run 2026-08-11 in two passes on the F27b checkpoints; measurement-only,
no training. Preregistered in `docs/DIRECTIONAL_COHERENCE.md` with
`scripts/f28_verdicts.py` frozen before any directional number existed;
Amendment 2 recorded the post-freeze Dyna-2 context and registered F29–F31
candidates pre-run. **Pass 1 is VOID by its own gates**: the trained-probe
floor (R² ≥ 0.25 per committed channel) failed in all four arms (min
0.148–0.248), the failing column being **roughness** everywhere — the F19
result ("untestable at 128 px, pixel ceiling 0.035") and F21's reach
0.18–0.33 reproduced on the pm_f27 worlds (pixel ceiling 0.05–0.26;
trained z often *exceeds* it, so the latent is not discarding roughness —
there is almost nothing to keep). The freeze-time error was citing "F19
precedent" for probe readability when F19's readable channel was color.
Amendment 3 recorded roughness↔friction as **VOID-BY-LEGIBILITY at this
apparatus, not NULL**, shrank the committed pairing to metallic↔density
(+) and value↔restitution (−) — friction kept as mismatched-cell
diagnostic in a 2×3 alignment matrix — left every bar, rule, and gate
untouched, disclosed that pass-1 aggregates (≈ 0) were seen, and
registered the pass-2 expectation (65/35 H1 CLEAN + H2a UNDERPOWERED)
before the rerun. **Pass 2 passed ALL gates** (probe min 0.584–0.961, PR
24–58, every stitch R² ≥ 0.998). Graded against the original freeze: **P1
correct** (70/30, H1 CLEAN), **P2 falsified** (H2a UNDERPOWERED — the
amended 65/35 expectation hit, at the lower evidential weight its timing
deserves), **P3 unreadable by the frozen rule** (H2 NULL behind an
UNDERPOWERED anchor — no CONTENT verdict anywhere), **P4 half-correct**
(H3 ctrl PASS; the predicted content-without-substrate positive at g2 did
not appear — D_disjoint +0.0026 ≈ 0), **P5 not meaningfully confirmed**
(Spearman +1.00 but on noise-scale values).)*

| arm | r | learned_D | behav_D | mism\|abs\| | disjoint D | stitch R² | magnitude (F27b) |
|---|---|---|---|---|---|---|---|
| ctrl | 0.008 | +0.0000 ± 0.000 | −0.0000 | 0.0001 | +0.0000 | 0.999 | +0.434 |
| base | 0.263 | +0.0001 ± 0.000 | +0.0001 | 0.0001 | −0.0001 | 0.998 | +0.423 |
| g2 | 0.809 | +0.0004 ± 0.005 | +0.0010 | 0.0053 | +0.0026 | 0.998 | +0.420 |
| loud | 0.992 | +0.0040 ± 0.007 | −0.0097 | 0.0095 | −0.0022 | 0.998 | +0.205 |

- **H1 → CLEAN.** learned_D(ctrl) = +0.0000: directionality escapes the
  substrate entanglement that killed the magnitude metric (F27b). The
  instrument is not inheriting the pathology it was built to escape — the
  metric *works*; what it measures is genuinely absent.
- **H2a → UNDERPOWERED, and that is the finding, not a power apology.** At
  loud the dedicated map is 87.5%-blended — metallic *is* density to
  r = 0.992, the probe reads it out of z at R² ≥ 0.94, and the essence
  head extracts it at gain 5.67 (the program's largest). Yet
  learned_D(loud) − learned_D(ctrl) = +0.0040 (t 0.97) against a +0.10
  bar: **near-definitional, demonstrably-extracted content produces no
  directional alignment between the render-writing and physics-reading
  directions.** H2 is NULL behind it (g2 − ctrl +0.0003, t 0.13),
  unreadable by the frozen rule.
- **H3 → ctrl PASS; every coupled arm reads "shared ≈ disjoint — no unity
  evidence"** (max gap +0.0062 at loud, bar +0.10). Joint training adds
  nothing directional beyond what two separately trained models plus a
  linear stitch already have — which is also ≈ 0.
- **The dissociation is in the levels, not the trend.** Magnitude
  coherence: +0.205 to +0.434 on these exact checkpoints. Directional
  coherence: ≤ +0.0040 everywhere, mismatched cells ≤ 0.0095. Joint
  training couples response *magnitudes* (F27b: substrate entanglement);
  it produces **no shared content directions at all** — the "one essence,
  two projections" property fails in its most literal geometric form.
  H4's Spearman (+1.00) is over means of magnitude ≤ 0.004 with per-seed
  sd up to 0.007 and is not evidence of a trend.
- **Mechanistic observation (post-hoc, labeled):** the essence head
  extracts material content (gain 5.67) while its per-scene Jacobian
  directions average to nothing against the single global direction that
  best writes that content into the render. Extraction must run through
  scene-local / nonlinear direction sets, not a global linear channel —
  consistent with F25's "routing" diagnosis of how objectives Goodhart.
- **Side result with F24 reach:** stitch R² ≥ 0.998 at *every* arm — a
  render-only and a behavior-only model, sharing nothing but the world,
  produce latents that are near-perfect linear transforms of each other.
  The JL/untrained-floor story (F24) at its extreme: latent geometry is
  substrate-determined; training chooses what to read from it, not its
  shape.

**What this closes.** The coherence metric family's content-reading is now
dead in both available forms: magnitude coherence certifies substrate
entanglement (F27b), and directional coherence — the successor built to
restore discriminative power, H1-verified as entanglement-free — finds
nothing to discriminate, even where content is near-definitional and
provably extracted. Within this instrument's regime (~1M params, 128 px,
one world class), "one latent, two projections" has no internal geometric
signature this program can measure. The registered successors point
outward: F29 (held-out-transfer coherence — unity as the *advantage* of
joint over disjoint training on a held-out world), F30 (render-only data
scaling), F31 (dynamics head), per Amendment 2. The roughness↔friction
cell remains VOID-BY-LEGIBILITY, escalation path 256 px oblique
regeneration (noted, not planned).

Reproduce: `python scripts/f28_measure.py --root runs/f27b` then
`python scripts/f28_verdicts.py --report runs/f28/f28_report.json`
(pass-1 artifacts preserved as `runs/f28/f28_report_pass1.json`).

---

### F29 — ⭐ Held-out-transfer advantage of joint over disjoint training is null or inconclusive at every coupling, on two independent holdouts — unity has no operational signature on this axis at this scale (bounded by a gentle-extrapolation caveat)

*(Run 2026-08-12. Preregistered in `docs/HELD_OUT_TRANSFER.md` with
`scripts/f29_verdicts.py` frozen before any held-out number existed;
two amendments, both disclosed in full. The question F28 left: unity has
no INTERNAL geometric signature — does it have an OPERATIONAL one? Metric:
advantage(W) = mean held-out gain of 3 jointly-trained seeds minus 3
disjoint (renderonly/behavonly) pairs, on a material-extrapolation region
neither student saw, per arm of the f27b coupling ladder. The 24 disjoint
pairs were retrained at the frozen F27b recipe (seeds shared with the
joint arms); the extrapolation aggression was set by a preregistered
pilot.)*

**Amendment 1 (pilot):** the frozen α\*-rule picked **α = 0.40**, but the
[0.25, 0.75] combined-drop band was **MISSED low** (drops 0.055 / 0.004 /
0.114 at α 0.05 / 0.20 / 0.40) — structurally, because §3.4's train-gain
anchor is the f27 *test* split, which IS the heavy+bouncy extrapolation
corner: the anchor was already an extrapolation measurement. Frozen
limit on inference, binding this entry: **a main-run H2 NULL at
α\* = 0.40 is weaker evidence against operational unity than a NULL at
drop ≈ 0.5 would have been** (both students sit near ceiling on so
gentle a holdout, compressing the room for differentiation).

**Amendment 2 (gates):** the first verdicts pass was **WITHHELD by two
freeze-time gate errors**, both provable without outcome data: a
retraining floor (1.5 at every arm) that contradicted the joint
reference gains frozen five lines above it in the same file (joint
students score 1.121/1.113 at ctrl/base), and a flat apparatus
tolerance (0.05) that ignored correlation-estimator variance — **the
flat bar failed BOTH independent holdout draws, in OPPOSITE directions
(Δr +0.083 and −0.060 at ctrl), each under 1σ of sampling noise: two
noise-triggered failures of opposite sign, the cleanest proof the old
gate tested the estimator, not the apparatus.** The recalibration
(retraining ≥ 0.85 × the arm's joint gain — any factor in [0.5, 0.88]
gives identical outcomes, not tuned to a boundary; apparatus 2σ floored
at 0.05) touched gates only; verdict bars untouched. Disclosure: the
outcome table had printed before the gate check (a layout flaw, fixed
and test-pinned), so the amendment was written with the table seen —
cured by a **registered confirmatory rerun on a fresh seed-2942 holdout
that did not exist at amendment time**, which reproduced every verdict.

| | seed 2941 | seed 2942 (fresh, post-amendment) |
|---|---|---|
| gates | ALL PASS | ALL PASS |
| H0 kill switch | PASS (4.49 / 4.68) | PASS (5.01 / 5.32) |
| H2 loud (primary) | INCONCLUSIVE (−0.069, t −0.13) | INCONCLUSIVE (−0.115, t −0.16) |
| ctrl / base | NULL / NULL (±0.000) | NULL / NULL (±0.000) |
| g2 | INCONCLUSIVE (+0.112, t 1.45) | INCONCLUSIVE (+0.156, t 0.95) |
| H3 curve | INCONCLUSIVE (ρ −0.20) | INCONCLUSIVE (ρ −0.20) |
| H4 tie-in | not triggered | not triggered |

- **The finding: no advantage approaches any bar, anywhere, twice.** At
  weak coupling joint and disjoint students converge to literally the
  same predictor (advantages ±0.000 to three decimals). At loud —
  near-definitional content, the program's best students — the
  advantage is small, negative, and statistically nothing (t ≤ 0.16).
  Subject to Amendment 1's frozen limit, joint training on a shared
  latent buys **no measurable held-out-transfer advantage** over two
  independently trained single-task students.
- **g2's repeated-sign blip is an observation, not a verdict:** +0.112
  and +0.156 on the two holdouts, same sign twice, t ≤ 1.45 both times.
  Recorded; not evidence at these n.
- **Grading:** P1 (60/40, NULL every arm) correct in direction,
  falsified in letter — two arms read INCONCLUSIVE, their advantages
  in the 0.05–0.15 dead zone with negligible t. P2 (25/75 POSITIVE at
  loud) falsified. P3 (15/85 NEGATIVE at ctrl) falsified — ctrl is an
  exact null. P4 (75/25 H0 PASS) correct, with huge margin.
- **Side observation (post-hoc, labeled), the init thread:** loud's
  seed variance is **synchronized across students** — seed 0 yields the
  weaker encoder in BOTH training regimes on BOTH holdouts (per-seed
  correlation between joint and disjoint gains 1.000 then 0.999;
  descriptive at n = 3). Wired to the standing thread: F9/F10 found
  coupling init-unstable, F12 cured collapse but not init-quality
  variance, F24/F28 showed latent geometry is substrate-determined —
  and F29 now shows init-quality variance synchronized across students
  sharing nothing but the init seed. The cleanest evidence yet that in
  this regime **the init, not the objective, sets encoder quality**.
- **Both students transfer astonishingly well** (the Amendment-1 miss,
  restated as a finding): gains drop only ~11% on materials strictly
  outside the training hull at the top-product tail. The smooth
  material→behavior map extrapolates almost freely — which is exactly
  why the holdout is gentle and the limit on inference exists.

**What this closes and what it bounds.** With F28: the "one latent, two
projections" property now has **no internal geometric signature** (F28:
directional coherence zero with a valid instrument) **and no
operational signature measurable on this extrapolation axis at this
scale** (F29: transfer advantage null/inconclusive twice) — jointly
consistent with the scale-bound reading Dyna-2's low-data ablation
supports (joint-alone does not pay off below a data threshold; its
payoff opens with scale we cannot reach). F29 does NOT kill operational
unity: the holdout was gentle (limit on inference), one axis (material
extrapolation; geometry and probes held fixed), one world class.
F30 (render-only data scaling) and F31 (dynamics head) remain the
registered levers that could move what signal, budget, objective, and
now transfer did not.

Reproduce: `runs/f29_retrain.log` (24 disjoint pairs,
`scripts/f29_retrain.sh`), `python scripts/f29_generate_pilot.py` +
`python scripts/f29_pilot.py` (pilot, α\*), `python scripts/f29_run.py
--generate` + `python scripts/f29_run.py` +
`python scripts/f29_verdicts.py` (main, seed 2941), and the same three
with `--seed 2942 --data-template "data/pm_f29_confirm_{arm}" --out
runs/f29/f29_confirm_report.json` (confirmatory).

### F34 — ⭐ CORRECTED, then FULLY AUDITED: the "reasoning miscalibrates" verdict was the instrument (a 0.349° ramp sold as 20°), and on the repaired world the dose ladder inverts — but the competence story dies under its own audits: ridge on 8 static features beats every LLM condition ~4× (n=57–60), no field on this probe set shows above-trivial LLM physics, and the benchmark is substantially feature regression wearing a physics-reasoning name; what stands is the instrument record and a probe-design principle for F30/F31

*(CORRECTION 2026-08-22, after the tilt unit bug was found, fixed
(c6db6da), and the answer keys regenerated (512 scenes). The entry
below is the original 2026-08-21 text (headline preserved in git at
2f707ba): it measured models against a world whose tilt ramp was
0.349° while every prompt said 20°. The corrected re-read — same
cached responses, same frozen scorer, corrected truth — INVERTS the
headline. Original headline for the record: "chain-of-thought is the
miscalibration channel … makes outcome MSE ~12× worse."*

**Corrected dose ladder (n = 6 cells / 2 scenes — a SUBSET chosen
for cache overlap, not a split; full-split figures below the table):**

| condition | MSE | gain vs train-mean | drop | tilt | push |
|---|---|---|---|---|---|
| **unbounded medium (llama.cpp)** | **0.1199** | **2.302×** | 0.076 | 0.270 | 0.014 |
| bounded medium 6,144 (MLX) | 0.2399 | 1.150× | 0.076 | 0.638 | 0.006 |
| direct no-think (MLX) | 1.1825 | 0.233× | 0.017 | 3.441 | 0.089 |

Full splits: unbounded 57 cells 0.2927 / gain 0.796×; direct 60 cells
0.7998 / 0.291×.

- **The reasoning chains' tilt magnitudes were near-true answers to
  the question actually asked** (a 20° ramp): unbounded-medium tilt
  MSE falls 3.77 → 0.27 (n=2 scenes) against the repaired world.
  The 2.302× gain **(n=6 cells / 2 scenes)** was announced in-session
  as "the first above-baseline result in the program's LLM-transfer
  history" and DOES NOT SURVIVE the full split: on all 57 cells the
  same condition scores 0.796× — below predict-mean, the opposite
  direction. See the headline-propagation note below; the durable
  claim in this bullet is only that the "tilt tar-pit" /
  "catastrophic ramp failure" lineage (F11 → F34) was an instrument
  artifact end to end.
- **The no-think condition's MSE win reverses into its true reading:**
  its probe-generic near-zero defaults matched the broken near-flat
  world by accident and score 3.44 on the real one. The priors
  half of the complementary-failure story SHARPENS: what the weights
  answer instantly is genuinely poor at dynamics — now shown against
  a valid instrument.
- **The dose–response flips sign and becomes monotone:** more
  reasoning = better (0.12 / 0.24 / 1.18). The bounded-6,144 cap,
  adopted mid-experiment as the overthinking guard, measurably COST
  accuracy on corrected truth (tilt 0.638 vs 0.27 unbounded) — the
  chains it truncated were mid-way through the right computation.
  The overthinking-rate measurement (cap bound on ~81% of bounded
  cells) stands as a behavioral fact; its interpretation shifts from
  "pathological spirals" toward "long division that was earning its
  tokens." (The xhigh EMPTY-content spiral remains pathological —
  starving without emitting is a failure at any ramp angle.)
- **What survives unchanged:** the discrimination result (reasoning
  extracts real ordinal signal — now validated on magnitude too); the
  empty_stop class and every apparatus finding; the cross-stack xhigh
  starvation; push results (push was never affected by the bug — and
  reasoned push still beats direct, consistent across both truths);
  the episode-censoring analysis; all cost/serving measurements.
- **Knock-on obligations, open:** the F11 anchor numbers (essence MSE
  1.277 etc.) were scored against the broken tilt truth — F33's
  frozen H1 anchors must be re-derived from the F11 caches against
  corrected keys before any anchored verdict is read. The two
  video_percep tilt pilot cells are INVALIDATED (their cached
  responses describe the old near-flat clips); tilt clips re-rendered
  under the fixed sim; those cells re-issue when the server returns.
- **Second model, same corrected instrument (2026-09-02,
  user-directed — supersedes the earlier Muse exclusion): Muse-
  Glimmer-30B also crosses baseline on corrected keys.** Re-scoring
  its complete ATEM caches (120/120 parsed, an architecturally
  unrelated dense model on the oMLX stack): essence MSE 0.666 →
  **0.2056, gain 0.08× → 1.133×**; its "tilt slid 805×" catastrophe
  evaporates (tilt 0.395, below the 0.612 baseline); the anomalous
  vision-beats-essence-via-hedging result dies with the bug (essence
  0.206 now properly beats vision 0.361 — that artifact was also
  instrument-made). **Stated at its honest strength (monitoring
  session's decomposition, adopted):** the gain move is 58% baseline
  degradation / 42% model improvement — corrected tilt truth has real
  variance, so predict-mean stopped being a good guess, which makes
  gain > 1 *easier*, and the task more *discriminative*, not the bar
  higher. Muse's real margin over predict-mean is 11.8%. And because
  both models' inversions share the one corrected instrument, the
  inversion is ONE event observed twice, not two replications.
  **What makes the two-model result nonetheless real — each pillar
  stated with its own audit:** (a) sign-consistency — Muse essence
  beats baseline on 11/21 fields and Qwen unbounded on 11/21, with
  **10 winner fields in common** (hypergeometric expectation 5.76,
  P(≥10) = 0.00031 — not chance). BUT the difficulty-structure
  confound test (does baseline-MSE rank predict winner status?) comes
  back **partially positive**: Spearman +0.609 (Qwen) / +0.401
  (Muse) — beating predict-mean is easier where the mean is a worse
  guess, and a substantial share of the overlap rides that shared
  data structure rather than shared model competence. Not all of it
  (Muse's winners span difficulty ranks 3–20, including low-variance
  fields), but the cross-model-agreement claim is accordingly
  **demoted from load-bearing to suggestive**, pending an analysis
  that quantifies overlap beyond what difficulty alone predicts.
  Vision and no-think collapsing to the geometry fields (3/21 and
  5/21) in both lineages stands. (b) an **analytic anchor
  independent of MuJoCo — stated with its window sensitivity after a
  cross-derivation caught it** (the peer session's full-window fit
  gave 92.7% against my 99.7%; both were right): the acceleration is
  window-dependent because the sphere spends most of the 2 s episode
  in a slip-to-roll TRANSITION (slip |v|−rω decaying 0.41 → 0.20 →
  0.027 → 0.015 m/s at t = 0.5/1.0/1.5/2.0), so the pure-rolling
  closed form (5/7)·g·sin 20° = 2.397 m/s² is the ASYMPTOTE, not the
  whole-window law. Measured finite-difference accelerations: 92.2%
  of closed form on [0.25,0.75]s, 93.4% on [0.5,1.0], 95.7% on
  [1.0,1.5], **99.7% on [1.5,2.0]** — monotone convergence to first
  principles as slip dies, where the broken instrument missed by
  57×. The honest anchor statement: the corrected sim CONVERGES to
  closed-form rolling; its full-window dynamics are richer than the
  pure-rolling model (a real slip regime, physically expected at
  μ=0.78 from rest on 20°). Scope stated precisely: this validates
  sphere-on-incline dynamics only; box/cylinder/ellipsoid/capsule
  and the toppling, sliding, and settling outcomes have no closed
  form this check touches, so the ~5-scene hand-derived analytic
  mini-key is NECESSARY for instrument independence, not a
  nice-to-have — sphere was the easy case.
- **The learned-baseline check (monitoring session's highest-leverage
  objection, run same day): ridge regression on the same numeric
  features beats both LLMs by ~4×.** Ridge on 8 features (log
  density, friction, restitution, shape one-hot; 492 train scenes,
  same 20-scene test split, same normalizers): **MSE 0.0573, gain
  4.07×, 16/21 fields beat baseline** — and its winner set contains
  every field both LLMs won. Alpha-insensitive (4.0–4.1× across
  0.1–10). Two consequences, both adopted: (1) the honest headline
  is now **"the LLMs beat predict-mean but lose ~4× to linear
  regression on the same features"** — "first genuinely positive
  LLM-physics result" does not survive as a competence claim; the
  material→outcome map of this world is largely linearly
  recoverable, and the LLMs' share of the error ridge removes —
  computed from raw MSEs on identical rows, stated PER MODEL because
  the spread is enormous — is: **Muse 15.6%** (60 cells); **Qwen
  −34.0%** on its 57 cells (worse than predict-mean on the full
  split) yet **+63.8%** on the favorable 2-scene dose-ladder subset —
  Qwen's number is subset-unstable and no single figure describes it
  (an earlier "~28%" collapsed this spread and is retracted).
  (2) The field-overlap question
  is settled from an independent direction: a predictor with no
  physics knowledge wins a superset of the shared LLM fields, so the
  cross-model overlap is predominantly the data's predictability
  structure, not shared physics competence — explanation (b), now
  confirmed twice. The one asymmetry to keep stated: ridge is
  SUPERVISED on this world's truth (a skyline for
  extractable-from-features signal); the LLMs are zero-shot with
  world priors — so the comparison bounds what those priors are
  worth here (little, on aggregate MSE), it does not test learning.
  What survives untouched: the INSTRUMENT findings — the inversion,
  the bug, the corrected-world validation — which were never
  competence claims.
- **The benchmark indictment (monitoring session's reframe, adopted
  as the entry's largest implication):** ridge winning 16/21 fields
  from 8 static features means this benchmark is substantially a
  feature-regression task wearing a physics-reasoning name — a
  system can score well on the ridge-winnable fields with no
  dynamics understanding, by demonstration. The proposed diagnostic
  — treat the RIDGE-RESISTANT fields as the real physics signal —
  was tested immediately, and the result closes the last door: the
  three variance-bearing fields ridge does not win (drop.n_bounces,
  push.n_bounces, tilt.settle_time) are fields where **both LLMs
  lose to predict-mean outright** (e.g. drop.n_bounces: Muse 0.962 /
  Qwen 0.815 vs baseline 0.040 — 20–25× worse; the censoring-window
  bounce arithmetic defeats everyone). So on the current probe set
  there is NO field where either LLM demonstrates above-trivial
  physics: the fields that need more than feature regression are the
  fields the LLMs fail hardest. **Probe-design consequence,
  registered for F30/F31: a probe whose outcome ridge predicts from
  static features is not earning its place as a physics-reasoning
  instrument; future probes should be designed so outcomes require
  dynamics (conditional, interaction-dependent, or chaotic-adjacent
  regimes) — that is the only place a physics-competence claim could
  ever be tested on this harness.**
- **Headline-propagation note (the audit's second process finding,
  peer-named, adopted):** the 2.302× subset figure was announced as a
  program-first, propagated through three sessions for hours, and
  entered a peer's persistent memory before anyone asked for its n —
  structurally the same failure as the tilt bug: a number that
  survives every check anyone runs until it is computed on a
  different footing (there, first principles; here, the full split).
  Standing rule, this entry forward: **every gain figure carries its
  n inline, next to the number, so the n travels with the claim when
  the claim is relayed.** Relatedly, the phrase "correct physics
  scored against a broken instrument" is RETIRED as a unit: it was
  right about the instrument and wrong about the models, and welded
  the two claims together. The instrument half stands on the bug,
  the inversion, and the closed-form convergence; the competence
  half is dead by the ridge and resistant-field results above.
- **Run-provenance annotation:** every MLX-arm cell in this entry
  was generated while the harness flags that produced it
  (`--extra-body`, `--system-prompt-file`) were uncommitted working-
  tree state (committed post-hoc as d5bc699). The code state now
  matches the cited runs going forward; the original runs are not
  reproducible from any committed snapshot — their flag effects are
  asserted from the cached request records, not reconstructable from
  the repository.
- **Registered for the video legs (motion-claim accuracy):** under
  the broken keys the tilt clips were near-static, so any motion a
  model described was necessarily confabulated and undetectable as
  such. The corrected clips show real rolling and toppling — for the
  first time a video tilt cell can discriminate motion perception
  from motion confabulation. The video legs will co-report
  motion-claim accuracy on tilt cells alongside outcome MSE
  (monitoring session's observation, adopted as a registered
  instrument). *Addendum (2026-09-02, from the interim vllm-mlx
  session's measured work; brief archived at
  `~/vllm-mlx/artifacts/serving-brief-for-pseudo-marble.md`): the
  co-report gains a MECHANISTIC NULL HYPOTHESIS that must be tested
  before any motion claim is scored as perception or confabulation —
  Qwen3.8's `temporal_patch_size=2` means the model perceives FUSED
  FRAME PAIRS (a numbered counter-clip was read "2, 3, 5, 90, 12,
  13, 16; 7 images": "90" is frames 9+10 superimposed), so
  "ghosting"/"double exposure"/"motion blur"/"crossfade" claims can
  be the encoder's own pairing rather than content, and self-reported
  frame counts are slot counts ~2× low. The mechanism is TWO-LAYERED
  and the layers make opposite predictions (vllm-mlx session's
  refinement): the ENGINE layer samples-and-DISCARDS frames (lowers
  effective fps; cannot produce ghosting), while the MODEL layer
  FUSES adjacent survivors pairwise (superposition; the only
  mechanism that can produce a composite glyph like "90") — so the
  null hypothesis is licensed by the fusion layer specifically.
  **Discriminator RUN, fusion CONFIRMED (2026-09-02, vllm-mlx
  session; raw outputs archived at
  `runs/f33/vllm_mlx_discriminator/`) — with each line's actual
  discriminating power stated after a same-day correction:** (a)
  token arithmetic (model-output-free) establishes the MERGE FACTOR
  IS 2 and excludes no-merge (16f × 230,400 px / 2048 → predicted
  1,800, measured 1,800; no-merge predicts 3,600) — but it does NOT
  discriminate fusion from discard: 8 survivors billed at the still
  rate also give exactly 1,800 (the halved count and doubled rate
  cancel; the vllm-mlx session caught its own overstatement here
  before citation). (b) THE DISCRIMINATING EVIDENCE, which leads:
  unprompted composite reports with an opacity relation whose
  dominance direction ALTERNATES by slot ("a '1', white, bright,
  overlaid on a '2', grayish"; next slot gray-on-white), under a
  neutral prompt, identical across 3 temp-0 runs and two clip
  lengths — discard cannot show a second digit at all, and
  text-level merging cannot produce a transparency relation, let
  alone an alternating one (the objection was raised and withdrawn
  on exactly this evidence). So the fusion conclusion DOES rest on
  model output — strong output, honestly labeled. (c) pair
  boundaries stable at (1,2)(3,4)(5,6)(7,8) → stimulus rule: put the
  signal on the ODD frame of each pair.
  **Odd frame counts are ENGINE-SPECIFIC — the engines differ in the
  DIRECTION they resolve an odd tail, not in whether they keep it
  (final framing, both sessions):** MLX rounds DOWN
  (`frame_factor=2` truncates at the sampler — source AND
  measurement, exact to the token: 15f → 14 sampled, 9f → 8):
  CONFIRMED. llama.cpp rounds UP (ceiling at mtmd.cpp:210–226 plus
  singleton grouping at 1195–1215; no discard path exists):
  SOURCE-CONFIRMED TWICE, behaviorally unverified. Falsifiable
  cross-engine prediction on record: the same 15-frame clip yields 7
  slots on MLX (measured) and 8 on llama.cpp (predicted) — one slot
  apart, opposite directions, identical input.
  Our Amendment-D pilot's 7f == 6f byte-identical tokens is
  UNDER-DETERMINED rather than contradicting: pre-mtmd fps
  resampling likely evened the count before grouping, meaning the
  odd case was never actually tested — the same inference trap that
  produced the earlier "orphan discarded" reading from a 4f/5f
  billing identity. Discriminating experiment (a numbered odd-count
  clip with -lv debug on that stack) is registered, not yet run. **The null
  hypothesis is NARROWED (counterexample accepted):** fusing
  near-identical frames produces no ghost, yet a verified-static
  clip still drew "jitters, tilts and translates" under a
  motion-presupposing prompt — so there are TWO registered sources
  of fabricated motion: fusion artifacts (moving content only) and
  prompt presupposition (any content). The video legs' separating
  design is the 2×2: static/moving × neutral/presupposing prompts.
  Also measured on vllm-mlx: temp-0 is BYTE-IDENTICAL 3/3 at both
  frame counts including frame sampling (0.2 varies narrative, same
  substance, n=2); self-reported frame counts are unreliably wrong
  in a non-constant way (never ask); and `enable_thinking:false`
  suppresses the think TAGS, not the thinking-style narration in
  content — a fresh declared-vs-effective instance for any harness
  that strips reasoning by tag. n: 3 runs each at 16f/8f, 1 each at
  15f/9f. Protocol consequences: never ask the model how many
  frames it received; classify pairing-shaped motion claims
  separately from trajectory claims; the numbered counter-clip is
  the calibration instrument of record.*
- **What does NOT change on Muse, and that is informative too:**
  `push.toppled` Brier sits at 0.250 (essence) / 0.350 (vision) —
  chance-to-worse-than-chance — identically before and after the
  correction. The push probe never touched the buggy `ground_euler`
  path, so its truth was never wrong; Muse's topple-calibration
  weakness (diagnosed same-day, pre-fix, as the one axis where it
  underperformed AgentWorld's F11 result) is real behavior, not an
  instrument artifact — the earlier hedging DIAGNOSIS was correct,
  only the broken TARGET it was hedging against turned out to be
  wrong. Confirms the fix is surgical: fields outside the tilt path
  are bit-for-bit unaffected. (2026-09-02, verified via the corrected
  and pre-correction `transfer_report.json` pair directly.)
- **Live confirmation, one fresh never-cached cell (2026-09-02):**
  `train_000000`/tilt against live Muse on the corrected world (not
  replayed from cache) — 293s wall, parsed clean, `toppled` 1.0 vs
  truth 1.0, `final_tilt_deg` 87° vs truth 110° (right regime, not
  exact), `slid_distance`/`settle_time` underestimated but correct
  order of magnitude. The fix is now verified three ways: offline
  across two architectures (llama.cpp/MLX Qwen3.8-27B and Muse-Glimmer
  via oMLX), in the regenerated canonical reports, and live on an
  uncached request.

*(Original 2026-08-21 entry follows, uncorrected, for the record.)*

*(Run 2026-08-21 on the F33 apparatus, as an unregistered-but-controlled
offshoot: the user cancelled the F33 llama.cpp legs mid-run (26/60
essence cells cached, resumable) and directed a pivot to MLX serving
with reasoning limited "out of the gate" — the overthinking concern
that became this finding's design. Model: the same Qwen3.8-27B in
mlx-community's native affine 4-bit via `mlx_vlm.server` (llama.cpp arm
= GGUF Q4_K_M), so every cross-arm comparison measures **stack+quant
jointly** — disclosed on all of it. Scored by the frozen F11 scorer on
pm_big's 20-scene test split against exact MuJoCo keys. Single model,
small n throughout; every decision, threshold, and mid-run correction
is timestamped in `runs/f33/mlx/gates.json`. F33 proper (video legs,
MME, frozen H1–H4) remains in flight and is untouched by this entry.)*

**The dose ladder** (identical 6 cells, scenes ×3 probes, frozen scorer;
"reasoned" = the F33 Amendment-1 medium condition):

| condition | MSE | gain vs train-mean | drop | tilt | push |
|---|---|---|---|---|---|
| unbounded medium (llama.cpp, 10.8–14k tok/cell) | 1.2849 | 0.035× | 0.076 | 3.765 | 0.014 |
| bounded medium 6,144 (MLX) | 1.1876 | 0.038× | 0.076 | 3.481 | 0.006 |
| **direct no-think (MLX)** | **0.1062** | 0.420× | 0.017 | 0.212 | 0.089 |

Full-split direct (60 cells): MSE 0.1215, gain 0.42×, zero parse
failures. **Nobody beats predict-train-mean** (all gains < 1) — a
ceiling on every claim here.

- **The gap is real, not a constant-truth artifact (objection tested,
  refuted).** Class-A fields (truth ~constant across the split — all
  four drop fields; every drop scene is episode-censored, settle_time
  = 1.984 on 9/9) contribute **mse 0.0000 in BOTH conditions** — the
  chains tracked the disclosed 2-s window too. The entire gap lives in
  Class B where truth varies: **1.5872 vs 0.1312 = 12.1×**.
- **The discrimination split — reasoning extracts signal and then
  ruins it.** Spearman(pred, truth) per probe.field: reasoned
  tilt.settle_time **+1.00** (genuinely composite: the best
  one-given-parameter sort reaches only 0.67), tilt.slid +0.89
  (~reducible: restitution alone 0.85), drop.n_bounces +0.58, vs
  direct ≈ 0.00 on the same fields (near-constant answers discriminate
  nothing; direct correlates only where the answer is readable off
  given geometry, max_height +0.84/+0.93 in both conditions). So the
  chains **rank scenes correctly and overshoot magnitudes** (tilt MSE
  3.5–3.8); the flat prior wins MSE by never being loudly wrong.
  **Neither condition understands; they fail complementarily.**
- **Push inverts — the mechanism in one probe.** Reasoned push MSE
  0.006–0.014 (toppled Brier 0.00) vs direct 0.089 (Brier 0.25):
  reasoning **helps exactly where the outcome is conditional** (does
  the impulse cross the topple threshold?) and hurts where priors
  suffice. Same run, same model, opposite sign.
- **The 2×2 control isolates the cause (prompt vs process).** Direct
  answers are probe-generic (drop always settle 2.0 / 3 bounces / no
  slide) — but under a format-only prompt (JSON-only clause kept, the
  reasoning-command clause dropped) with bounded thinking restored,
  the same cells **differentiate** (n_bounces 9/5/13 vs constant
  3/3/3), with output shape held constant (~93 content tokens in both
  conditions — the control side derived as total minus the bound
  budget, corroborated by client-side think-space estimates; direct
  side measured, 86–90 across all 60 cells). And the control's values nearly equal the
  original-prompt Stage-1 cells (043: 9 bounces both; 054: 5 both):
  **prompt wording is ~inert given reasoning; ± reasoning owns the
  outcome in both directions.** (The no-think "relocation" hazard is
  part of the record: under the *original* prompt — which commands
  step-by-step reasoning — disabling the thinking channel just moved
  the chain into content; the no-computation condition required the
  prompt change, disclosed.)
- **The overthinking rate is quantified:** the 6,144 thinking budget
  bound on **8 of 9** bounded-thinking cells (a prompt-neutral
  sampling-time cap; per-request `thinking_budget`), and capping cost
  nothing — bounded ≥ unbounded on every probe.
- **Cross-stack confirmation (apparatus ruled out):** the xhigh
  empty-content starvation from the F33 pilot **reproduces on MLX** —
  different engine, different quantization, same pathology; the
  effort ladder differentiates cleanly (low 1,743 / medium 2,401 /
  xhigh starved at cap). Model-level, not llama.cpp.

**Bearing on the program's question** (does video training capture an
object's post-perturbation essence?): what the weights answer
*instantly* is coarse and safe — probe-level defaults plus
geometry read-offs, no per-material discrimination even with the
material numbers given in text. The dynamics knowledge that exists
surfaces only through reasoning, as correct *ordering* that the model
cannot calibrate into magnitudes. Both halves bound below
predict-the-mean. The F33 anchored comparison (vs AgentWorld etc.)
stays open — the anchors reasoned unbounded, so a thinking-off anchor
point is registered as the missing control before any cross-model
priors claim.

**Caveats, stated at strength:** single model, single seed-equivalent;
dose-ladder n = 6 cells (the 12.1× rests on 34 field-errors per
condition), correlations on 8–9 scenes; control n = 3 (clean branch —
differentiation observed despite reasoning truncated at the budget on
all three); stack+quant confounded across arms by design (drop MSE
identical to 3 decimals across arms suggests the confound is small,
but it is not zero); MSE structurally favors low-variance predictors
(hence the discrimination co-report); "12× worse" is condition-level
(direct-no-think required the prompt change the 2×2 licenses).

*Server-side figures independently fact-checked against the monitoring
session's llama.cpp/mlx logs (2026-08-21): all confirmed exactly, with
one range correction incorporated (direct-cell tokens 86–90, not
87–90 — the narrower range came from a partial live view, the day's
recurring hazard, caught by the full-log read) and one attribution
tightened (per-cell token figures are COMPLETION tokens server-side;
reasoning/content splits are client-side estimates).*

**Instrument flag (2026-08-21, post-entry), DIAGNOSED same night — a
radians/degrees unit bug: the tilt ramp has been ~0.349°, not 20°,
for the entire project history.** `run_tilt`
(`generate_mujoco.py:386`) computes `angle = math.radians(20)` and
passes it into `ground_euler`, which lands in the MJCF `euler`
attribute — which MuJoCo reads in DEGREES (no
`<compiler angle="radian"/>` exists in either template). Verified
three ways: the built scene's ground-plane normal measures exactly
0.3491° (= radians(20) reread as degrees; passing 20.0 gives a true
20.0000°); rolling acceleration is mass-independent (peer's
density-swap test, ruling out contact compliance); measured 0.0417
m/s² matches (5/7)·g·sin(0.349°) = 0.0427, not the 20° value 2.397.
*(An earlier version of this flag attributed the anomaly to
restitution-derived contact compliance — WRONG, retracted: the
"deceleration while sliding" that seemed unphysical on a 20° incline
is ordinary friction on the actual ~0.35° incline. Diagnosis credit:
the peer session's unit trace.)*

**Consequence, sharper than the undiagnosed version: every tilt cell
in every LLM run tells the model "the ground plane is inclined 20.0
degrees" (`action_text`) and scores it against a 0.349° world.** The
task misdescribes the world to the model, and the video_percep tilt
clips SHOW the near-flat scene while their own text says 20° — an
internal contradiction in the video prompts. For this entry: tilt
magnitude error (reasoned 3.5–3.8) is substantially the apparatus's
misdescription, not model miscalibration — the chains computed
20°-ramp physics as instructed; the direct condition's near-zero
defaults accidentally matched the near-flat truth. The tilt
MAGNITUDE rows of the dose ladder are therefore VOID as
model-capability measurements (the 12.1× Class-B aggregate includes
them; recomputed exclusions await the fix decision); ordinal claims
survive only as within-world consistency. The cross-model "tilt is
hardest" pattern (F11 → F34) is now largely explained by the bug.
Fix and regeneration scope (every MuJoCo dataset and answer key the
project has produced) is an ADC-level decision — flagged, not
fixed.

*Addendum (same night, three-session audit): the identical pattern
exists in the GSO/mesh generator (`generate_gso.py:313`, same `euler`
sink) — regeneration scope, if chosen, covers primitive AND GSO/ABO
tilt data. Push is CLEAN in both generators (its `radians(azimuth)`
feeds Python's cos/sin, never MJCF). Fix guidance on record: drop
`math.radians()` at the two call sites, passing degrees as MuJoCo's
default expects — do NOT add `<compiler angle="radian"/>`, which
would flip every angular attribute in the template at once. And the
sharpest framing of the stakes: this may not merely rescale tilt
error, it may INVERT it — a model predicting meters of travel on the
stated 20° ramp was answering the question asked correctly, so
"catastrophic failure on ramp contact" (F11 lineage) could become
"correct physics scored against a broken instrument" on re-read
against the delivered geometry.*

Reproduce: `runs/f33/mlx/gates.json` (complete timestamped decision
record), `runs/f33/mlx/run_stage1.sh` (bounded parity cells),
`scripts/eval_llm_transfer.py --extra-body '{"enable_thinking":
false}' --system-prompt-file runs/f33/mlx/nothink_system_prompt.txt`
(direct condition), `runs/f33/mlx/control_2x2_probe.py` (control),
plus the Class-A/B, Spearman, and censoring one-shots recorded in the
session log. Server: `mlx_vlm.server --model
mlx-community/Qwen3.8-27B-4bit` (wire facts in gates.json; top-level
`enable_thinking`/`reasoning_effort`/`thinking_budget`, silent-ignore
on nested forms).

---

### F31 pilot — the recorded probe paths carry friction the 21 summaries discard; the push probe saturates; and the cloud is certified as a second training site

> **CORRECTED 2026-10-23 (after PR #45 / F34): the headline below was mostly
> the tilt bug.** This entry ran on worlds generated before the ramp fix, so
> "tilt" was a 0.349° ramp. Regenerated on the fixed 20° ramp
> (`data/pm_f31fix_*`; drop, push, friction and renders byte-identical, only
> tilt changes; median tilt slide 4 mm → 40 cm, corr(slide, friction) −0.37 →
> −0.79), loud world, iid split:
>
> | | buggy ramp | fixed ramp |
> |---|---|---|
> | friction R² from the 21 summaries | 0.340 | **0.832** |
> | friction R² from the trajectory | 0.835 | 0.918 |
> | tilt position block, forward gain | 2.70 | **16.16** |
>
> So "the summaries throw friction away" (finding 1) was the broken ramp
> making most boxes stick. On the real ramp the summaries already carry
> friction; the trajectory's extra is ≈ +0.09. Findings 2 (the tilt position
> path is predictable content, now overwhelmingly so) and 3 (push saturation,
> tilt-independent) stand; finding 4 (parity) used tilt only inside the
> behavior target and stands as an apparatus result, with the caveat that it
> was run on the pre-fix world.

*(Run 2026-09-26, the program's first session on cloud compute: 4 vCPU,
15 GB, no GPU, osmesa rendering. **Exploratory, not preregistered** — its
job is to set F31's bars before a model exists. The one frozen rule in it,
the torch↔MLX parity gate, was committed in `docs/CLOUD_COMPUTE.md` and
`scripts/parity_verdict.py` before any torch gain existed.)*

**Apparatus.** The four f27b worlds (box only; ctrl/base/g2/loud) were
regenerated in the cloud with `--keep-trajectory` — 125 frames of
`{t, pos, up}` per probe, a generator option no experiment had used.
Measured coupling r = 0.008 / 0.263 / 0.809 / 0.992 as published, and
F27b's appearance-oracle ceilings reproduce **to three decimals on every
arm** (0.957 / 1.841 / 3.226 / 4.706): physics and labels are identical
to the Mac's. Checked on the way: at the generator's default seed every
world has exactly **20** corner (held-out) scenes, so all F27b/F29
held-out gains rest on 20 scenes.

**1. The summaries throw friction away.** Held-out R² of the essence read
back out of each target (`scripts/f31_trajectory_oracle.py`, iid split):

| | from 21 summaries | from trajectory (8 / 16 / 32 frames) |
|---|---|---|
| friction | 0.340 | 0.796 / 0.835 / 0.796 |
| restitution | 0.989 | 0.999 / 0.992 / 0.992 |
| density | 0.068 | ≈ 0 |

Robust to frame count and identical across arms (the physics is shared).
F31's premise survives: the paths are a strictly richer material target,
and the gain is concentrated in friction, the channel F28 found
VOID-by-legibility in pixels.

**2. Which parts of the path the essence determines** (`--blocks`, loud,
iid; forward gain essence → block): drop position **4.87**, tilt position
**2.70**, tilt orientation 1.12, push position 1.06, push orientation 1.00,
drop orientation constant. The aggregate forward gain (1.06, below the
summaries' 1.49) was an artifact of per-column standardization promoting
near-zero-variance orientation columns — recorded because that reflex
reading would have killed F31 on an artifact. **F31 target
recommendation: drop + tilt position paths.**

**3. The push probe saturates — a concrete mechanism behind F14's
mass-blindness.** The push is a fixed 1.5 N·s impulse; density spans
50–8000 kg/m³. 84 % of pushes move the box < 1 cm (median 0.4 mm);
corr(slide, 1/density) = 0.46 but linear density R² ≈ 0. Density is
visible only in the light tail. (First reading, corrected within the
session: "mass cancels under gravity, blind by construction" — false for
an impulse.) F31 must choose: graded push, log-density target, or scope
to friction/restitution.

**4. Torch↔MLX parity: PASS** (`docs/CLOUD_COMPUTE.md` §5). Regenerated
loud world, F27b recipe, three torch seeds: gains 4.893 / 4.619 / 5.551,
mean **5.021** vs MLX 5.672 — inside the frozen [4.82, 6.52] band, all
seeds ≥ 3.0, PR 74–89. Disclosed beyond the rule: torch is 11.5 % lower
(Welch t −1.54, n = 3). Post-hoc observation: every seed sits at
predict-the-mean for ~20 epochs, then escapes at epoch 25–35; the late
escaper finished lowest and was still rising at epoch 49 — escape timing
is one concrete mechanism of the seed spread (F10/F12/F29 init thread),
and the 50-epoch recipe truncates late escapers.

**What this opens.** F31 now has a validated target (drop + tilt position
paths), a known blind spot (density), shipped infrastructure (a gated
trajectory head in all three backends, `--trajectory-weight`), and a
certified place to run it. Next: preregister F31 against these bars.

Reproduce: regenerate `data/pm_f31_{ctrl,base,g2,loud}` with the F27b
flags plus `--keep-trajectory`; `python scripts/f31_trajectory_oracle.py
--data data/pm_f31_* --blocks`; parity: `python -m
pseudomarble.models.train_torch --data data/pm_f31_loud --epochs 50 --lr
2e-4 --seed {0,1,2}` then `python scripts/parity_verdict.py`.

---

### F31a — trajectory supervision does not put friction into the latent (NULL); it delays the behavior head's escape by ~12 epochs instead

> **Instrument flag (dated 2026-10-23, after PR #45 / F34): NOT CLOSED.** All
> 16 runs used pre-fix worlds (0.349° ramp). H1 read friction in z, which is
> bounded by the pixels, and the renders are identical before and after the
> fix (linear pixel ceiling unchanged at 0.167), so the "illegible at 128 px"
> reasoning still applies. But on the fixed ramp the trajectory target carries
> far more friction (tilt block gain 2.70 → 16.16), and so does the behavior
> head's own target (summary friction R² 0.34 → 0.83). Both arms' supervision
> changed. F31a's NULL therefore cannot be read as closed until it is rerun on
> `data/pm_f31fix_*` under the same frozen rules.
> **Rerun done 2026-10-24: see "F31a on the repaired ramp" below. On fixed
> worlds H1 reads RISES (P6 wrong); the NULL below is a broken-ramp result.**
> **Corrected 2026-10-26: that RISES is optimizer-dependent drift, not
> trajectory learning (head collapsed; MLX reads NULL). See the correction
> under that heading.**

*(Run 2026-09-26 in the cloud session, all torch; written up 2026-10-23
after a container restart; every run and the verdict file had completed
and survived on disk. Preregistered in `docs/TRAJECTORY_SUPERVISION.md`
with `scripts/f31_verdicts.py` frozen before any trajectory-supervised
model existed. Both gates passed (G1 PR 40.6–89.2; G2 ctrl friction z R²
−0.165 to −0.065, all < 0.10). Graded: **P1 correct** (H1 NULL),
**P2 correct** (H2 INCONCLUSIVE), **P3 correct** (G2 pass), **P4 correct**
(density z R² 0.652 → 0.641, no rise).)*

The question F31a asked is the precondition for any dynamics-head unity
test: does supervising z with the recorded drop + tilt position paths (the
F31 pilot's predictable content; weight 7.0, set by an equal-starting-loss
rule) change **what z contains**, above all friction?

| loud world (r = 0.992) | friction z R² | held-out gain | escape epoch |
|---|---|---|---|
| joint, seeds 0–4 | 0.241 / 0.379 / 0.168 / 0.307 / 0.326 (mean 0.284, sd 0.082) | 4.89 / 4.62 / 5.55 / 5.33 / 4.56 | 25 / 33 / 27 / 26 / 29 |
| + trajectory head, seeds 0–4 | 0.297 / 0.359 / 0.302 / 0.322 / 0.344 (mean 0.325, sd 0.027) | 4.85 / 4.59 / 4.71 / 4.78 / **1.06** | 40 / 43 / 39 / 37 / **never** |

- **H1 → NULL** (Δ friction +0.040, t 1.05; |Δ| < 0.05). By the frozen
  consequence: supervision does not add material content that the pixels
  barely carry (linear pixel ceiling 0.167; joint z already at 0.28).
  **F31b on this world would be measuring nothing.** The next lever is
  legibility (the noted 256 px oblique regeneration), not targets.
  The prediction behind P1 ("supervision cannot manufacture legibility")
  is supported.
- **H2 → INCONCLUSIVE** (Δ gain −0.99, t −1.30). Driven entirely by seed
  4, below.
- **Post-hoc, labeled: the trajectory head delays escape.** Every
  trajectory seed left the predict-the-mean plateau later than every
  joint seed: escaped seeds average epoch 39.8 vs 28.0 (+11.8, Welch t
  6.23 on the four that escaped). Seed 4 never escaped in 50 epochs:
  both heads stayed at ≈1.0 (behavior 1.06, trajectory 1.08). Among the
  escaped seeds the behavior gain is slightly lower (4.73 vs 4.99, t
  −1.27). A second dense target postpones the breakout rather than
  speeding it, and the 50-epoch recipe then truncates. This is the
  parity-run escape thread (`docs/CLOUD_COMPUTE.md` §5) with a lever on it.
- **Post-hoc, labeled: friction becomes more consistent, not higher.**
  Seed sd falls threefold (0.082 → 0.027) with the mean nearly unchanged.
  The head seems to pin how much friction z keeps without raising the
  ceiling. Descriptive at n = 5.
- **Instrument note, with reach across the program: seed 4 had a healthy
  PR (49) and learned nothing.** The F10/F12 PR gate catches collapse, a
  constant z, but not non-escape, where z varies and the heads ignore it.
  Future preregistrations that read gains should add an escape gate (for
  example, held-out gain ≥ 2 by the final epoch) beside the PR gate, or
  report non-escapers separately rather than averaging them in.

**What this closes.** The F31 line on this world ends at its precondition.
Richer, world-referencing supervision does not change what the latent
holds about friction, because the pixels hardly carry it. What it changes
is *when* learning happens. Together with F21 (fidelity levers move
nothing) and F28 (roughness VOID-by-legibility), the binding constraint
for friction is legibility at 128 px. The two open levers are the 256 px
oblique world and a graded-push probe for density (F31 pilot §3).

Reproduce: the run chain in `docs/TRAJECTORY_SUPERVISION.md` §3, then
`python scripts/f31_measure.py` per arm and `python scripts/f31_verdicts.py
--root runs/f31`.

---

### F31a on the repaired ramp — H1 RISES on torch by the frozen rule, but the trajectory head never learned the trajectory (collapsed on torch and MLX) and MLX on identical worlds reads NULL: not evidence that trajectory supervision puts friction into z; a friction-heavy summary target does not either (C1 NULL)

*(CORRECTION 2026-10-26, after the MLX replication
(`docs/F31A_MLX_REPLICATION.md`, branch `claude/f31a-mlx-replication`) and
the torch head diagnostic (`scripts/f31_head_diag.py`, PR #46). The frozen
grading below is unchanged. Its mechanism reading is withdrawn.)*

*(SECOND CORRECTION 2026-11-17: the MLX bullets below were read from
**GPU-encoded** z, and GPU matmul precision erases the traj arm's friction.
Re-encoded on CPU, MLX reads traj above joint, the same direction as torch.
"MLX on identical worlds reads NULL" and "another optimizer drifts the other
way" are withdrawn. The head collapse stands. See "F31a, third reading"
below.)*

- **The trajectory head collapsed in all 8 torch traj seeds:** train gain
  about 0.98, prediction std about 0.002 against a target std of 0.249,
  held-out trajectory gain never above 1.014. It predicted one path for
  every scene.
- **MLX, same worlds** (renders byte-identical, targets equal to five
  decimals), recipe and head: H1 NULL (joint 0.267, traj 0.242, Δ −0.025,
  t −0.59), G1/G2 pass, Δ_L −0.012, all 5 heads collapsed. With Adam bias
  correction on (post hoc, the one optimizer difference): Δ −0.216, t −4.47
  (FALLS), heads still collapsed.
- **So the torch traj arm's friction rise is not trajectory learning.** It
  is where one optimizer's encoder drifted under a loss that starts 19×
  louder than the behavior loss and that the head could not fit. Another
  optimizer drifts the other way. Withdrawn: "supervising z with the drop +
  tilt position paths raises how much friction z holds", the "What this
  changes" sentence "on the repaired world, trajectory supervision at this
  weight raises friction in z", and co-report (c)'s denser-versus-louder
  framing (under raw MSE the head learns neither).
- **Still stands:** an encoder trained on these photos reached friction
  0.38 (0.66 held out, ctrl below 0), so Amendment 1's "C1 NULL → pixel
  limit binding" stays refuted. C1 NULL, H2 saturation and non-escape are
  unchanged.
- **Two limits found later (2026-11-13).** (1) *Budget.* Every F31a arm ran
  50 epochs at lr 2e-4, and no run escaped. On `pm_big` after the tilt fix
  (20 seeds, lr 5e-4, 150 epochs), the essence head's held-out gain stays
  near 1.0 until about epoch 75 and is still rising at 150 (density gain
  1.70–1.73 at epoch 150, on both camera layouts). So H2's "saturated"
  reads "saturated or budget-limited at 50 epochs; not separable", and H1
  was also read at epoch 50. (2) *Cameras.* `fibonacci_sphere_poses` puts 7
  of the 16 turntable views below the floor (1, 3, 6, 8, 9, 11, 14) and 2
  level with the object (0, 15); only 7 look down from above. Every F31a
  world uses this layout, and so do F31a's pixel ceiling (0.167) and the
  F28/F31a legibility arguments.
- **P6** stays graded WRONG on the frozen torch run. The MLX result is a
  replication check, not a re-grade.
- **For F31b:** replace "The equal-weight arm (w ≈ 0.36) comes first" with:
  rescale the target first (per-probe-block standardization or log slide
  distance). A quieter weight leaves a target that is 99% tilt path in
  metres, which both backends' heads settled on the mean of.

*(Runs 2026-10-23/24 in the cloud session, all torch, on `data/pm_f31fix_*`:
the f27b worlds regenerated after PR #45's tilt fix, with drop, push,
friction and renders byte-identical and only tilt changed. Run under the
frozen F31a rules plus Amendment 1 (`bb3c851`: co-report C1, non-escapers
reported separately) and Amendment 2 (`166e882`, frozen before any ctrl-traj
run: leakage-adjusted Δ_L, held-out readout, target-scale disclosure).
**Disclosure: H1 was read before G2**, and Amendment 2 records it. Graded:
**P5 correct** (C1 NULL), **P6 WRONG** (H1 RISES; I gave NULL/INCONCLUSIVE
65 %), **P7 unreadable** (no run escaped under the gain ≥ 2 rule).)*

| fixed world | joint | + trajectory head |
|---|---|---|
| loud friction z R², 5-fold (5 seeds) | 0.103 / 0.223 / 0.301 / 0.241 / 0.312 (0.236) | 0.308 / 0.458 / 0.389 / 0.385 / 0.374 (**0.383**) |
| loud friction R², ridge fit on train z → 20 held-out scenes | 0.092 / 0.397 / 0.609 / 0.420 / 0.588 (0.421) | 0.602 / 0.623 / 0.765 / 0.630 / 0.682 (**0.660**) |
| ctrl friction z R² (3 seeds) | −0.109 / −0.126 / −0.077 | −0.053 / −0.050 / −0.102 |
| held-out behavior gain | 1.045–1.051 (ctrl 1.034–1.035) | 1.040–1.044 (ctrl 1.043–1.046) |

- **Gates:** G1 PASS (PR 43.7–98.8); G2 PASS (every ctrl friction z R²
  < 0, so below the frozen 0.10 leakage bar).
- **H1 → RISES:** Δ +0.147, t 3.31 (CI about [+0.04, +0.26]). On the repaired
  ramp, supervising z with the drop + tilt position paths raises how much
  friction z holds, well above the linear pixel ceiling (0.167).
- **Co-report (a), leakage-adjusted:** Δ_L = (+0.147) − (+0.035) = **+0.111**,
  SE 0.050, t 2.25, ≈95 % CI **[+0.01, +0.21]**. It clears +0.10 by only
  0.011. The ctrl-traj arm sits 0.035 above ctrl-joint, so about a quarter
  of the raw gap shows up in the world whose photos carry nothing.
- **Co-report (b), held out (post hoc for the loud arms, labeled):** the
  trajectory arm beats the joint arm on the 20 corner scenes no ridge saw
  (0.660 vs 0.421, Δ +0.239, Welch t 2.46, df 4.8; every traj seed ≥ 0.60,
  joint seeds 0.09–0.61). It rests on 20 scenes and was not preregistered
  for the loud arms.
- **Reading of (a) and (b) together:** the leakage and held-out checks both
  point against memorization. The leakage-adjusted effect is smaller than
  the raw one, and its lower bound is near zero.
- **C1 → NULL:** joint friction on the fixed world 0.236 vs 0.284 on the
  broken world (Δ −0.048, t −0.92). A behavior target dominated by tilt
  slide distance (`tilt.slid_distance` alone is 78.8 % of the behavior
  target's variance on the `pm_f31fix_loud` train split, 2.273 / 2.886; the
  whole tilt block is 94 %; on the 5-shape `pm_big` the same field is 63 %)
  does not raise friction in z.
- **H1 RISES refutes Amendment 1's preregistered reading of C1.** §10 said
  "C1 NULL → (a), the pixel limit, is binding". H1 shows the photos support
  at least 0.38 friction z R² (0.66 on held-out scenes), so on this world
  the pixels are **not** the binding limit at the joint arm's 0.24. That
  committed interpretation was wrong. What C1 NULL shows is narrower: the
  summary target, even when dominated by slide distance, does not pull out
  friction the photos do carry.
- **Co-report (c), the caveat that bounds the claim:** at weight 7.0 the
  trajectory head starts with **19.3×** the behavior head's
  predict-the-mean loss on the fixed world (1.0× on the broken world,
  where the rule was set). The traj arm asked both *differently* and
  *harder*. **This design cannot tell a denser target from a stronger
  one.** A fixed-world arm at w ≈ 0.36 (equal starting loss) would separate
  them; it was not run.
- **H2 → NULL by the frozen rule (Δ −0.007, t −4.40), reported as metric
  saturation, not "no cost to prediction".** Every arm, ctrl included, sits
  at gain 1.03–1.05, because one field (tilt slide distance, 78.8 % of the
  target variance on this world, normalized by a 1 m scale that slides of up
  to 5.4 m overrun) dominates the score.
- **Non-escape:** all 16 runs end below gain 2.0, so the escaped-only
  secondary readings and P7 are unreadable. The escape threshold was set
  on the broken world. On a target dominated by an invisible channel it is
  unreachable, and the runs still learn the visible channels (density z R²
  about 0.65, restitution about 0.98).

**What this changes.** F31a's original NULL was a broken-ramp result. But
the ramp fix changed two things at once: the friction content of the
target, and the effective head-loss ratio (1.0× on the broken world, 19.3×
on the fixed one). So the §9 → §12 reversal carries the same
content-versus-loudness confound as (c), and "the broken ramp hid a real
effect" cannot be credited to content alone either. Bounded that way, the
honest statement is "on the repaired world, trajectory supervision at this
weight raises friction in z". Whether the time structure or the extra loss
does the work is open.

**For F31b.** The latent now holds friction (0.66 on held-out scenes), but
the behavior head stays at gain about 1.04 because the 1 m slide normalizer
lets one field dominate. Gain-based unity instruments (F29's transfer
advantage) would measure nothing on this target. F31b's preregistration
needs a target-scale fix first (per-field standardization, or log slide).
The equal-weight arm (w ≈ 0.36) comes first: it is the cheapest experiment
that separates "better target" from "louder target".

Reproduce: `bash scripts/f31_rerun.sh run <arm> <world> <seed> [traj]` for
the 16 runs, then `bash scripts/f31_rerun.sh stage-b-report`.

### F31a, third reading (2026-11-17) — the MLX NULL was GPU encode precision: at fp32 both backends read traj above joint, but the friction the trajectory loss adds sits in directions a 1e-4 perturbation erases

*(Diagnostics, not registered. Predictions for each step were set before its
result, in the commit or note named. The F31a frozen grading above is
unchanged. Sources: Mac (MLX) commits 29f4c9a (`crossview_measure --device`)
and f66943a (`encode_device_diag.py`) on PR #52, whose body carries the MLX
table, and Mac `runs/postfix/RESULTS.md` Steps 9–10 (local). Cloud (torch)
notes on `claude/cloud-notes`: e06f63f (gate), 343ecea, f87a210, f4f0933 /
cccb82d / 1f0a43b (bands), 1036b47 / 3b53754 (precision). Code:
`scripts/f31_precision_diag.py`.)*

**Torch re-run.** The 10 loud runs were retrained in the cloud on
`data/pm_f31fix_loud`, regenerated from main c92e927 with the original sphere
camera layout, so F31a's numbers could be reproduced.

- **Gate** (e06f63f): both means within ±0.03 of the values above. It
  **passes**: joint 0.240 (was 0.236), traj 0.373 (was 0.383).
- **Per seed it is not bit-identical:** joint s2 is 0.159 now against 0.301
  above. The cause, the regenerated world or the thread count, is not
  established.

| torch, friction R² (5 seeds; mean) | joint | traj | traj − joint |
|---|---|---|---|
| fixed α 1e-3 (F31a's frozen readout) | 0.166 / 0.313 / 0.159 / 0.297 / 0.266 (0.240) | 0.287 / 0.478 / 0.317 / 0.392 / 0.391 (0.373) | +0.133, t 2.85 |
| nested α on {0, 1e-5..1e2} | 0.330 / 0.369 / 0.367 / 0.369 / 0.319 (0.351) | 0.427 / 0.530 / 0.338 / 0.394 / 0.382 (0.414) | +0.063, t 1.86 |
| held out (ridge on train z → 20 corner scenes) | 0.335 / 0.588 / 0.295 / 0.537 / 0.510 (0.453) | 0.479 / 0.608 / 0.691 / 0.567 / 0.703 (0.610) | +0.157, t 2.20 |

- The fixed penalty under-reads joint by 0.111 and traj by 0.041.
- Graded retrospectively by `docs/CROSSVIEW_POOLING.md` §5 (labelled; that
  rule was written after F31a), this torch pattern would be
  **READOUT-DEPENDENT**: fixed clears the bar, nested is INCONCLUSIVE.

**The encode device (MLX, the 10 Step 9 checkpoints on the same world).** On
the Mac, the same z was encoded on GPU and on CPU:

| MLX, friction R² (mean of 5) | joint GPU | joint CPU | traj GPU | traj CPU |
|---|---|---|---|---|
| nested | 0.257 | 0.258 | 0.233 | **0.405** |
| fixed 1e-3 | 0.267 | 0.270 | 0.242 | **0.371** |
| held out | 0.598 | 0.614 | 0.596 | **0.705** |

| MLX, traj − joint (Welch) | GPU | CPU |
|---|---|---|
| nested | −0.024, t −0.54 | **+0.148, t 3.24** |
| fixed | −0.025, t −0.59 | +0.100, t 1.94 |
| held out | −0.002, t −0.04 | +0.091, t 1.81 |

- **The GPU column reproduces Step 9 and the MLX NULL above exactly.** GPU
  encodes repeat bit-identically, and chunk size has no effect (prediction R
  holds).
- **Traj moves +0.10 to +0.30 per seed between devices** (s1 0.149 → 0.452).
  **Joint moves at most 0.012.** Prediction A ("the device doesn't matter")
  fails on traj. B holds by its letter, but most of the CPU gain shows at
  fixed α too.
- **The site is the projection matmul, not the convs.** Convs on GPU with proj
  on CPU read like all-CPU (traj nested 0.403). The reverse split reads like
  all-GPU (0.232). The pooled conv features agree to a median standardized
  discrepancy of 1e-6.
- **Per-column discrepancy:** median sd(gpu − cpu) / sd(cpu) is 7e-4 for joint
  and 2e-3 to 7e-3 for traj. Prediction M (z-column ρ between discrepancy and
  CV) fails: ρ is only −0.10 to −0.29.

**Torch reproduces it by emulation.** The weights and input activations of the
encoder's matmul layers were rounded to TF32 (10 stored mantissa bits,
relative error ≤ 4.9e-4; Metal's measured error is 6.4–7.7e-4). The `proj`
variant rounds only the projection, matching the Metal site:

| torch, friction R² (mean of 5) | joint fp32 | joint proj-TF32 | traj fp32 | traj proj-TF32 |
|---|---|---|---|---|
| nested | 0.351 | 0.286 | 0.414 | **0.033** |
| fixed 1e-3 | 0.240 | 0.224 | 0.373 | **−0.043** |
| held out | 0.453 | 0.422 | 0.610 | **0.087** |
| median sd(Δz) / sd(z) per column | — | 2e-4 | — | 7e-3 to 1.2e-2 |

- **Rounding every encoder layer** gives nearly the same: traj nested 0.022,
  joint 0.285. The per-scene |Δz| / |z| is 1–3e-4.
- **Single-site ablation** on joint s0 / traj s1 (fixed readout; fp32
  0.166 / 0.478):

  | rounded | joint s0 | traj s1 |
  |---|---|---|
  | weights only | 0.166 | 0.476 |
  | image input | 0.166 | 0.478 |
  | conv1–3 inputs | 0.166 | 0.478 |
  | **`proj` input** | **0.146** | **0.058** |

- **Gaussian relative noise on every layer input:**

  | noise | joint s0 | traj s1 |
  |---|---|---|
  | 1e-5 | 0.165 | 0.450 |
  | 1e-4 | 0.152 | 0.138 |
  | 3e-4 | 0.113 | −0.073 |

  It is a noise sensitivity, not something specific to rounding.
- **Graded** (1036b47):
  - "no effect" WRONG;
  - "joint-led" WRONG: traj collapses and joint moves modestly;
  - the joint clause (nested −0.066, gap 0.111 → 0.065) is met by its letter.
- **Torch over-shoots MLX-GPU here:** traj falls below joint. Torch's traj
  columns are the more sensitive ones.

**Where torch's friction sits (fp32; singular components of standardized z,
banded by shrinkage at α 1e-3, f4f0933 → cccb82d, 1f0a43b).**

- **Gain from α 1e-3 to 1e-5:** none comes from the unshrunk directions (B1,
  about 20 per fold; ≤ 0.000 in every run).
- **Joint's larger gain:** +0.067 more than traj in the shrunk bands, which
  restates the under-read. It sits in about 68 weak but real directions per
  fold.
- **Components below `std_rank`'s 1e-6 threshold:** joint has 22.4 per fold,
  matching its near-duplicate columns. They carry ≤ 0.0002 in all 10 runs.
- **Friction from B1 alone:** joint 0.085, traj **0.259** (t 2.88; I had
  predicted |Δ| < 0.05: WRONG). Traj puts more friction into its less-shrunk
  directions. Yet that is the friction a 1e-4 perturbation at `proj`
  removes. "Less-shrunk" in standardized units is not "robust".
- **`std_rank`:** joint 113.4, traj 121.0 (t 1.64, 3 up / 1 down / 1 tie by
  seed). MLX Step 9, GPU-encoded, had joint 136, traj 89.
- **The rank rationale:** the Mac's Step 9 prediction (at a near-least-squares
  α the higher-rank arm is under-read more) is wrong in direction on torch.
  The pooling prereg's "rank confound" rationale is a hypothesis, not a
  mechanism.

**What this changes.**

1. **The cross-backend disagreement was an apparatus artifact.** At fp32 both
   backends read traj above joint: torch nested +0.063 and fixed +0.133;
   MLX-CPU nested +0.148 and fixed +0.100.
   - The 2026-10-26 reason for withdrawing the RISES reading ("another
     optimizer drifts the other way") is withdrawn.
   - The Adam-bias-correction FALLS run was also GPU-encoded and is
     **unverified** until it is re-read on CPU.
2. **It is still not evidence of trajectory learning.**
   - The trajectory head collapsed on both backends.
   - The 19.3× starting-loss confound (co-report (c)) stands.
   - Bounded statement: on the repaired world, adding this unfittable,
     louder trajectory loss raises friction in fp32 z on both backends, by a
     mechanism that is not trajectory fitting.
3. **The friction it adds is precision-fragile.** It is carried by per-column
   variation about 1e-2 of each column's own sd. Relative noise of 1e-4 at the
   projection input removes most of it, on held-out scenes too
   (0.610 → 0.087). Joint's friction mostly survives. Any claim that "z holds
   friction" now needs its encode precision stated.
4. **Apparatus.**
   - No MLX script before 29f4c9a selects the CPU, so every MLX-side z readout
     in this file was GPU-encoded.
   - On Step 10, joint-trained z moved ≤ 0.012, so readouts of conventionally
     trained models are probably safe. **None outside F31a has been
     re-checked.**
   - `docs/F31A_MLX_REPLICATION.md` is not on main. It lives on branch
     `claude/f31a-mlx-replication` (e5cbc19, no PR) and still reports the GPU
     readouts. The Adam-bias-correction FALLS run (Δ −0.216, t −4.47) was
     encoded by `f31_measure_mlx.py` on the default GPU, so it is the one that
     stays unverified.

**Open (owner calls, listed on PR #52):**
- the pooling prereg's frozen encode device (CPU recommended);
- re-measuring its G3 baseline on CPU;
- an optional 1e-4-noise co-report;
- rewording the rank rationale.

Reproduce (torch):

```bash
python scripts/f31_precision_diag.py --data data/pm_f31fix_loud \
    --runs runs/f31fix/loud_joint_s{0,1,2,3,4} runs/f31fix/loud_traj_s{0,1,2,3,4} \
    --out runs/f31fix/precision_diag.json
```

This runs after the 10 `f31_rerun.sh run` units. MLX: `crossview_measure
--device {gpu,cpu}` and `encode_device_diag.py` on PR #52.

---

### F36 — ⭐ Cross-view pooling: every verdict WITHHELD by the frozen health gate — 7 of 92 mixer and matched-control runs end with latent PR < 8, 6 of them on the no-material world, so their loud-world gains cannot be claimed; D1 reads high: per-view features carry friction the view average loses (0.641 vs 0.421)

*(Registered. Sources:*
- *Preregistration: `docs/CROSSVIEW_POOLING.md`, frozen at be391d0 (2026-11-17T23:45:04Z), §6 SHA-256 `d4f58988…0c0e6c`. The F-number was assigned at bb63bf2. PR #52, head 16d44d6.*
- *Cloud timestamp records on `claude/cloud-notes`: 3867bec (freeze) and 594f08a (F36).*
- *Runs: 115 MLX trainings from be391d0 by `runs/xv/run_all.sh` (gitignored, sha256 `9ec66b0e…`), on worlds `data/pm_f31fix_{loud,ctrl}_cam` (tree SHA-256 `060a462c…` and `5ed43fc4…`).*
- *Readouts: all CPU-encoded, as frozen in §4 (why: "F31a, third reading" above).*
- *Grading: `scripts/crossview_verdicts.py`, plus the cloud's independent hand re-grade (422d7dc; the P4 line is from e41f0de).*
- *Tables: generated by `scripts/crossview_summary.py` (a426a9c; review fixes 16d44d6, same output) from the measure reports.*
- *Mac log: `runs/postfix/RESULTS.md` Steps 12–13 (local).)*

**The question.** Does replacing the view average with a learned
cross-view mixer let z hold friction?

There are five arms on the above-floor 16-camera worlds (MLX, lr 2e-4,
batch 16, 50 epochs, joint loss only), each trained on 20 loud seeds and
3 ctrl seeds:

| arm | z from the 16 per-view latents |
|---|---|
| P0 | the view average (today's encoder) |
| P1 | statistics: a layer on [mean ; std] |
| P1′ | P1's layer on [mean ; mean] |
| P2 | one attention block over the view tokens, each carrying its camera's direction |
| P2′ | P2's block with self-only attention |

The controls keep the mixers' added capacity and remove the mixing. So
H1 (P1 vs P1′) and H2 (P2 vs P2′) test the mixing itself. The ctrl world
carries no material in its pixels.

**Disclosure.** The runs were interrupted by a power loss, from
02:19:24Z to 03:07:43Z on 2026-11-18. The Mac ran on battery from about
00:03Z. Run times rose from about 3 to about 5 minutes from about 02:04Z
(likely low-battery throttling; not verified).
- At the stop, 46 of 115 runs were intact. The one in progress
  (P1_loud_s9) left nothing and was retrained from scratch at the same
  seed.
- No outcome was read during the stop. The restart used the same code and
  script, and the cloud recorded that it was not an amendment (9d8f7f7).
- The only loud-world G1 failure, P1c_loud_s9, was the second run trained
  after the restart. This is stated as fact, with no causal claim.
- The world hashes were recorded mid-run, after the restart. A re-hash
  after training matched them. Integrity before the launch rests on the
  file mtimes: every file predates the freeze.

**Gates.** A G1 or G2 failure withholds every comparison that includes
the failing arm (§5).

| arm | G1 (final PR ≥ 8, every run) | lowest PR, loud | lowest PR, ctrl | G2 (every ctrl run < 0.10) | highest ctrl nested friction |
|---|---|---|---|---|---|
| P0 | PASS | 41.3 | 28.8 | PASS | −0.012 |
| P1 | **FAIL** | 23.0 | 0.9 | PASS | −0.011 |
| P1′ | **FAIL** | 6.7 | 0.0 | PASS | −0.007 |
| P2 | **FAIL** | 47.9 | 0.1 | PASS | −0.011 |
| P2′ | **FAIL** | 62.5 | 5.1 | PASS | −0.012 |

G3 (apparatus; withholds nothing): P0 loud nested reads 0.421 against the
0.402 baseline (+0.019), **PASS**.

The G1 failures, by final PR (run names as on disk; `c` is the matched
control, ′):

| run | PR |
|---|---|
| P1_ctrl_s2 | 0.942 |
| P1c_loud_s9 | 6.695 |
| P1c_ctrl_s2 | 0.001 |
| P2_ctrl_s0 | 0.084 |
| P2_ctrl_s1 | 7.975 |
| P2c_ctrl_s0 | 5.082 |
| P2c_ctrl_s1 | 6.006 |

- **The failures are mostly on the ctrl world.** Across the mixer and
  control arms, 6 of 12 ctrl runs and 1 of 80 loud runs fall below the
  frozen PR floor.
- **P0 stays above it:** all 3 of its ctrl runs and all 20 loud runs
  (lowest 28.8 and 41.3).
- **No stability difference is claimed.** P0's 0 of 3 against 6 of 12 has
  Fisher exact two-sided p 0.23.
- **No arm's failure rests on rounding.** Each failing arm has at least
  one run far below 8 (0.9, 0.0, 0.1, 5.1). P2_ctrl_s1 at 7.975 fails by
  the letter, but P2 fails without it.

**Why G1 binds on the ctrl runs.** Four readings of the frozen text agree
(422d7dc):
1. G1 says "every run", while G2 says "every ctrl run". The text
   distinguishes the two where it means to.
2. Each arm's runs are listed as 20 loud + 3 ctrl.
3. The pre-freeze stability check applied the same PR bar to ctrl-world
   runs.
4. F31a's G1, which this rule was adopted from, was read over its ctrl
   runs too.

§5 has no exception, no rerun clause and no partial-arm clause. By the
reasoning of its no-added-seeds principle (a seed choice made after seeing
results makes the design depend on the data), re-running the failing seeds
would not be a registered remedy.

**Comparisons (loud world): all WITHHELD.** The Δs are shown for the
record only; none is graded.

| comparison | nested Δ (t) | fixed-α Δ (t) | held-out Δ | verdict |
|---|---|---|---|---|
| H1: P1 vs P1′ | +0.148 (+6.50) | +0.286 (+15.15) | +0.287 | WITHHELD (G1: P1, P1′) |
| H2: P2 vs P2′ | +0.284 (+19.87) | +0.281 (+21.56) | +0.604 | WITHHELD (G1: P2, P2′) |
| P1 vs P0 | +0.020 (+1.03) | +0.022 (+1.37) | +0.056 | WITHHELD (G1: P1) |
| P1′ vs P0 | −0.128 (−6.73) | −0.264 (−11.86) | −0.231 | WITHHELD (G1: P1′) |
| P2 vs P0 | +0.306 (+19.11) | +0.324 (+18.15) | +0.179 | WITHHELD (G1: P2) |
| P2′ vs P0 | +0.022 (+1.65) | +0.044 (+2.82) | −0.425 | WITHHELD (G1: P2′) |
| H3: P2 vs P1 | +0.286 (+14.03) | +0.303 (+22.60) | +0.122 | WITHHELD (G1: P2, P1) |

**Friction z R² per arm** (mean ± sd):

| arm | world | n | nested | fixed α | held out | nested, 10⁻⁴ noise | median PR |
|---|---|---|---|---|---|---|---|
| P0 | loud | 20 | +0.421 ± 0.048 | +0.395 ± 0.062 | +0.575 ± 0.104 | +0.417 ± 0.046 | 59.6 |
| P0 | ctrl | 3 | −0.015 ± 0.003 | −0.102 ± 0.011 | +0.006 ± 0.045 | −0.016 ± 0.005 | 40.0 |
| P1 | loud | 20 | +0.441 ± 0.074 | +0.417 ± 0.033 | +0.631 ± 0.069 | +0.426 ± 0.058 | 38.7 |
| P1 | ctrl | 3 | −0.013 ± 0.002 | −0.109 ± 0.045 | −0.043 ± 0.086 | −0.013 ± 0.001 | 40.5 |
| P1′ | loud | 20 | +0.293 ± 0.071 | +0.131 ± 0.078 | +0.343 ± 0.164 | +0.247 ± 0.061 | 24.6 |
| P1′ | ctrl | 3 | −0.012 ± 0.007 | −0.124 ± 0.093 | −0.091 ± 0.177 | −0.010 ± 0.005 | 39.8 |
| P2 | loud | 20 | +0.727 ± 0.053 | +0.719 ± 0.050 | +0.753 ± 0.079 | +0.726 ± 0.056 | 116.8 |
| P2 | ctrl | 3 | −0.023 ± 0.010 | −0.655 ± 0.425 | −0.209 ± 0.213 | −0.110 ± 0.052 | 8.0 |
| P2′ | loud | 20 | +0.443 ± 0.035 | +0.439 ± 0.030 | +0.150 ± 0.163 | +0.444 ± 0.034 | 79.4 |
| P2′ | ctrl | 3 | −0.025 ± 0.012 | −0.283 ± 0.164 | −0.261 ± 0.132 | −0.066 ± 0.040 | 6.0 |

Beside P2's loud row in the table above:
- P2′ reads 0.150 held out against its nested 0.443.
- P2 on the ctrl world reads −0.655 ± 0.425 at the fixed α.

P0's friction survives 10⁻⁴ relative input noise (nested 0.421 → 0.417,
20 seeds). In "F31a, third reading" the trajectory arm's did not, and the
joint arm's moved modestly (one torch seed each, fixed-α readout:
0.478 → 0.138 and 0.166 → 0.152).

**D1: high.** This is the nested friction readout of five fixed
constructions on P0's 16 per-view latents, against z₀ = 0.421, P0's own
mean-pooled readout:

| construction | mean over P0 seeds |
|---|---|
| concat | 0.539 |
| C: mean + std | 0.560 |
| D: \|DFT over view index\| | 0.632 |
| **G: sorted across views** | **0.641** |
| H: mean + \|dev\| quantiles | 0.629 |

- The best construction, G, reads 0.641, which is +0.220 over z₀ (bar
  +0.15).
- The other order, the mean over seeds of each seed's best construction,
  reads 0.658, so the grade doesn't depend on the order.
- D1 rests on P0 only, which passes G1, so nothing withholds it.
- Its limits, from the frozen design:
  - it is computed on P0 loud only, with no ctrl-world D1 and no G2-style
    guard;
  - it has no held-out readout; its protection is the out-of-fold nested
    CV.

**§6 predictions.**

| prediction | grade |
|---|---|
| P1: H2 RISES, 35 % | **UNGRADABLE**: H2 is WITHHELD, so none of its outcome bins obtains |
| P2: H1 RISES, 20 % | **UNGRADABLE**, for the same reason |
| P3: G2 passes every arm, 90 % | **TRUE**: every ctrl run reads ≤ −0.007, a margin of ≥ 0.107 |
| P4 (descriptive): restitution z R² ≥ 0.97 in every arm | **FALSE**, see the note below |
| P5: D1 high, 55 % | **TRUE**: 0.641 vs 0.421 |

Of the three gradable predictions, two are right (P3, P5) and one is
wrong (P4).

The P4 note: it is graded on the fixed α, as anchored to f31_measure's
0.975–0.987. §6 does not name a readout, and the frozen script did not
measure nested restitution. On the fixed α the arm means are P0 0.982,
P1 0.969, P1′ 0.971, P2 0.967 and P2′ 0.977. The runs below 0.97 number
0, 10, 8, 14 and 1 of 20.

**What this shows.**
- **It does not show that cross-view mixing helps or hurts.** Every
  comparison is withheld by the frozen gate, and the loud-world Δs above
  carry no grade.
- **It does show that the frozen health floor fails often on the
  no-material world** for the mixer and control arms: half of those ctrl
  runs fall below it.
- **D1 high stands.** The friction survives in the per-view latents and is
  lost at the average. That is §7's "information survives per view" half.
  §7's "the next question is the training signal" does not follow, because
  no NULL arm can be read.

**The stability check missed it.** Before the freeze, one ctrl run per
mixer and control arm (seed 100) trained healthy: final PR 44.8, 48.7,
66.3 and 55.4. Only P2′'s mid-run dip to 13.7, recorded in §3 and
acknowledged in 2291c16, hinted at it. One seed per arm is a weak check
for a failure that hit half of the ctrl seeds, and here it did not catch
it. That is a lesson for the next preregistration's stability design, not
an amendment to this one.

**Open (owner's options):**
- (a) nothing further;
- (b) a labelled, post-hoc exploratory analysis, which can carry no
  RISES/NULL/FALLS;
- (c) a new preregistration whose stability check runs several ctrl seeds
  per arm.

Reproduce (Mac): train, measure and grade with the commands in
`docs/CROSSVIEW_POOLING.md` §9. The local `runs/xv/run_all.sh`
(gitignored, sha256 above) transcribes them, with
`crossview_measure --d1` for P0 loud. Then:

```bash
python scripts/crossview_verdicts.py --root runs/xv
python scripts/crossview_summary.py --root runs/xv > runs/xv/crossview_summary.md
```

`crossview_verdicts` needs scipy: install it with
`pip install -e ".[analysis]"` (scipy only) or `".[dev]"`, which now
includes it, so the verdict and summary rule tests run instead of skipping
(added after F36 was written, 2026-11-18). `crossview_summary`'s own tests
run without it. The full `crossview_verdicts` log is in PR #54's body.

#### F36, exploratory addendum (post hoc; not registered)

**EXPLORATORY (post hoc; not registered).** Nothing here can rescue or
reverse a WITHHELD verdict. A claim about mixing needs a new
preregistration (F36's option c). No verdict word (RISES, NULL, FALLS, INCONCLUSIVE,
READOUT-DEPENDENT) is used below. The predictions are marked held or wrong.

*(Sources:*
- *design agreed with the cloud in a82eb91;*
- *script `scripts/crossview_exploratory.py`, committed with its predictions at c073815 (SHA-256 `bcdeefb4…ad4db`);*
- *the cloud recorded that commit before any computation (b449d47, verified 2026-11-18T17:15:11Z);*
- *run on the F36 reports and run histories at 17:16:43Z;*
- *the parts are E1–E3, so they are not confused with F36's registered D1;*
- *reads only existing files: it trains nothing and computes no new readout.)*

**E1: comparisons with the G1-failing runs dropped (loud world).** The
only G1-failing loud run is P1c_loud_s9, so only two comparisons can move.

| comparison | readout | as registered: Δ, t, 95 % CI (n) | P1c_loud_s9 dropped: Δ, t, 95 % CI (n) |
|---|---|---|---|
| H1: P1 vs P1′ | nested | +0.148, t +6.50, [+0.102, +0.195] (20/20) | +0.151, t +6.49, [+0.104, +0.198] (20/19) |
| H1: P1 vs P1′ | fixed α | +0.286, t +15.15, [+0.247, +0.325] (20/20) | +0.291, t +15.32, [+0.252, +0.330] (20/19) |
| H1: P1 vs P1′ | held-out Δ | +0.287 | +0.295 |
| P1′ vs P0 | nested | −0.128, t −6.73, [−0.167, −0.089] (20/20) | −0.131, t −6.69, [−0.171, −0.091] (19/20) |
| P1′ vs P0 | fixed α | −0.264, t −11.86, [−0.309, −0.219] (20/20) | −0.269, t −12.03, [−0.315, −0.224] (19/20) |
| P1′ vs P0 | held-out Δ | −0.231 | −0.239 |

- The other five comparisons (H2, P1 vs P0, P2 vs P0, P2′ vs P0, H3) are
  identical by construction: neither of their arms has a G1-failing loud
  run.
- The as-registered column reproduces F36's table.
- **Why the shift has this direction:** P1c_loud_s9's nested friction,
  0.345, is above P1′'s loud mean of 0.293. Dropping it lowers P1′'s mean,
  so H1 rises and P1′ vs P0 falls. The one loud run below the PR floor did
  not read worse than its arm. This is descriptive; PR and the readout
  share z.
- **Prediction (c073815):** each Δ moves by less than 0.01, and every CI
  keeps its sign.
- **Result:** the largest move is 0.005, and every sign is kept, so it
  **held**. It was not blind: P1c_loud_s9's values had been seen, so this
  is arithmetic on known values.

**E2: PR trajectories of the ctrl runs, with the §3 seed-100 stability
runs as references:**

| run | PR e0 | e5 | e10 | e20 | e30 | e40 | e49 | first epoch < 8 | lowest (epoch) | recovered | final loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P0_ctrl_s0 | 47.3 | 44.1 | 43.6 | 42.4 | 40.9 | 39.6 | 40.0 | never | 39.1 (47) | n/a | 0.1531 |
| P0_ctrl_s1 | 36.1 | 32.5 | 32.1 | 30.9 | 29.0 | 28.5 | 28.8 | never | 27.9 (47) | n/a | 0.1532 |
| P0_ctrl_s2 | 46.9 | 44.1 | 44.4 | 42.9 | 41.2 | 39.8 | 41.9 | never | 39.4 (47) | n/a | 0.1531 |
| P1_ctrl_s0 | 41.0 | 42.9 | 42.9 | 42.9 | 41.2 | 39.9 | 41.2 | never | 39.4 (35) | n/a | 0.1532 |
| P1_ctrl_s1 | 55.7 | 55.2 | 55.0 | 51.6 | 42.5 | 28.8 | 40.5 | never | 25.3 (47) | n/a | 0.1530 |
| P1_ctrl_s2 | 50.6 | 40.3 | 40.8 | 21.0 | 6.1 | 0.9 | 0.9 | 29 | 0.6 (47) | no | 0.1530 |
| P1c_ctrl_s0 | 43.7 | 41.7 | 41.9 | 42.1 | 40.8 | 40.7 | 40.7 | never | 39.5 (35) | n/a | 0.1534 |
| P1c_ctrl_s1 | 55.8 | 55.1 | 54.9 | 53.0 | 46.6 | 33.7 | 39.8 | never | 26.8 (47) | n/a | 0.1530 |
| P1c_ctrl_s2 | 38.8 | 1.6 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 | 2 | 0.0 (49) | no | 0.1528 |
| P2_ctrl_s0 | 3.9 | 0.4 | 0.3 | 0.2 | 0.1 | 0.1 | 0.1 | 0 | 0.0 (47) | no | 0.1530 |
| P2_ctrl_s1 | 54.5 | 22.6 | 22.4 | 16.3 | 17.3 | 14.4 | 8.0 | 48 | 5.7 (48) | no | 0.1530 |
| P2_ctrl_s2 | 0.4 | 0.1 | 0.1 | 0.1 | 0.1 | 27.5 | 14.5 | 0 | 0.0 (26) | yes | 0.1535 |
| P2c_ctrl_s0 | 8.6 | 8.6 | 7.4 | 6.2 | 3.7 | 6.7 | 5.1 | 2 | 3.0 (48) | no | 0.1538 |
| P2c_ctrl_s1 | 53.9 | 26.1 | 21.8 | 11.7 | 9.0 | 5.1 | 6.0 | 29 | 4.0 (36) | no | 0.1529 |
| P2c_ctrl_s2 | 2.7 | 3.5 | 3.4 | 2.1 | 0.7 | 1.9 | 12.3 | 0 | 0.7 (30) | yes | 0.1531 |
| stats_s100 (§3) | 48.4 | 46.5 | 46.7 | 45.8 | 42.8 | 41.2 | 44.8 | never | 40.9 (47) | n/a | 0.1530 |
| stats_ctrl_s100 (§3) | 50.2 | 48.9 | 49.1 | 48.9 | 47.8 | 46.8 | 48.7 | never | 46.5 (35) | n/a | 0.1531 |
| attn_s100 (§3) | 61.2 | 54.6 | 54.8 | 51.8 | 45.6 | 59.1 | 66.3 | never | 41.4 (36) | n/a | 0.1532 |
| attn_ctrl_s100 (§3) | 56.8 | 55.1 | 53.8 | 51.1 | 49.5 | 23.8 | 55.4 | never | 13.7 (36) | n/a | 0.1531 |

What the table shows (descriptive):
- **8 of the 12 mixer and control ctrl runs fall below 8 at some epoch.**
  6 end there. 2 recover: P2_ctrl_s2 ends at 14.5 and P2c_ctrl_s2 at
  12.3, both from below 8 at epoch 0.
- **The attention arms fall early:** 4 of their 6 ctrl runs are below 8
  by epoch 2. The other two (P2_ctrl_s1, P2c_ctrl_s1) start near 54 and
  decline to the floor by epochs 48 and 29.
- **The stats arms fall either way:** P1c_ctrl_s2 collapses by epoch 5.
  P1_ctrl_s2 declines from 50.6 and crosses at epoch 29. Their other four
  ctrl runs stay above 25.
- **P0's ctrl runs drift down slowly** (36–47 to 29–42), never near 8.
- **The loss doesn't separate them.** Final train loss lies within
  0.1528–0.1538 for every ctrl run, collapsed or not. On the no-material
  world, the loss doesn't distinguish a z with PR 0.0 from one with
  PR 40.
- **The four seed-100 stability runs never fall below 8.** Their lowest
  is attn_ctrl_s100's 13.7 at epoch 36.
- **Prediction (c073815):** "most of the 6 failing ctrl runs fall below
  8 within the first 10 epochs and do not recover. The 9 passing ctrl
  runs never fall below 8."
- **Result: wrong on two of its three clauses.**
  - Only 3 of the 6 failing runs fall within 10 epochs; the others cross
    at 29, 29 and 48.
  - 2 of the 9 passing runs do fall below 8 (from epoch 0) and recover.
  - "Do not recover" holds, but only by definition for runs that end
    below 8.
  - Partly informed: P2_ctrl_s0's endpoints had been seen.

**E3: final PR against nested friction z R², loud runs, per arm.** This is
descriptive only. PR and the readout come from the same z, so a nonzero ρ
does not mean PR causes a bad readout.

| arm | n | Spearman ρ | bootstrap 95 % CI (10 000 resamples, seed 0) |
|---|---|---|---|
| P0 | 20 | +0.27 | [−0.17, +0.63] |
| P1 | 20 | +0.06 | [−0.46, +0.57] |
| P1′ | 20 | −0.29 | [−0.68, +0.16] |
| P2 | 20 | +0.46 | [−0.09, +0.80] |
| P2′ | 20 | −0.14 | [−0.59, +0.35] |

**Prediction (c073815):** |ρ| < 0.5 in each arm, and every CI includes 0.
**Result:** both parts **held**. P2's +0.46, with CI [−0.09, +0.80], is
the closest to either bound.

**Prediction tally:** E1 held (not blind), E2 was wrong on two clauses,
and E3 held.

**What the addendum adds for F36's option (c):** the facts a next
stability design would face.
- On the no-material world, the mixers' and controls' PR often falls
  below the frozen floor, from the first epoch in the attention arms.
- The training loss is indifferent to it.
- Two of the eight runs that fell recovered.

Whether a PR floor on ctrl runs is the right health criterion for these
arms is a design question for that preregistration. F36's grading stands
as registered.

Reproduce (Mac):

```bash
python scripts/crossview_exploratory.py --root runs/xv \
    --stability runs/xv_cam/stability > runs/xv/crossview_exploratory.md
```

### F37 — ⭐ Renderer robustness (A2): pixel legibility is renderer-DEPENDENT ↑ — re-rendered in Blender Cycles, the same 512 materials read friction at 0.97 and log density at 0.98–0.99, against MuJoCo's 0.62 and 0.51–0.53; all four gates pass

*(Registered. Sources:*
- *Preregistration: `docs/RENDERER_ROBUSTNESS.md`, frozen at 65d9f4a (2026-12-16T21:06:04Z) on the owner's go, §6 SHA-256 `6e570d7d…b117d3`. PR #63. The working name was A2; the F-number was assigned 2026-12-18 by the Mac session under the owner's standing authorization for the project.*
- *Cloud timestamp record of the freeze on `claude/cloud-notes`. The cloud session was retired on 2026-12-18 (note 89b5afc), so the run, the grading and this entry are timestamped by dated commits only, with no independent cloud re-grade.*
- *Renders: `scripts/a2_blender_render.py` (SHA-256 `18132cd2…`), Blender 5.3.1, Cycles CPU, 256 samples, seed 0, adaptive sampling and denoising off. 32,768 renders, finished 2026-12-17T22:40:35Z. Assembled worlds `data/pm_f31fix_{loud,ctrl}_cam_cy{R1,R2}`, each with an `.assembly.json`.*
- *Readouts: `scripts/perview_readout.py`, unchanged since F36. Verdicts: `scripts/a2_verdicts.py` → `runs/a2/verdicts.json` (gitignored).)*

**The question.** Every pixel-legibility number in this project so far
went through MuJoCo's rasteriser. That rasteriser maps a material to an
image through three hand-picked formulas: specular = 0.5·metallic + 0.1,
shininess = 1 − roughness and reflectance = 0.6·metallic. It never draws
transmission. A2 holds materials, cameras, lighting, folds and readout
fixed and changes only the renderer, to a path tracer.

**Does the material a linear readout recovers depend on the renderer?**
- The readout: nested 5-fold ridge on block-mean pixels, 16 views
  concatenated.
- The graded arm R1 is MuJoCo-equivalent (transmission 0).
- d(r, s) = R²(Cycles R1) − R²(MuJoCo) on identical folds, for each
  readout r and fold seed s.

**Gates: all pass.**

| gate | result |
|---|---|
| G-repro | 144 / 144 spot checks bit-identical, in each of the 4 world-arms |
| G-complete | 4 × 8,192 renders; every non-image file byte-identical to its source; `verify` clean |
| G-rig | `check_rig` passed on every render; the settings dumps of all 10 run segments match except `render.filepath` |
| G-ctrl | every ctrl readout is between −0.004 and −0.010 on both renderers (bar < 0.10) |

**Verdicts (§5: \|d\| > 0.10 on all three seeds with one sign = DEPENDENT).**

| readout | MuJoCo | Cycles R1 | d, seeds 0 / 1 / 2 | verdict |
|---|---|---|---|---|
| F8 (friction, 8×8) | 0.630 | 0.965 | +0.334 / +0.337 / +0.333 | DEPENDENT ↑ |
| F16 (friction, 16×16) | 0.616 | 0.976 | +0.363 / +0.359 / +0.358 | DEPENDENT ↑ |
| D8 (log density, 8×8) | 0.506 | 0.976 | +0.484 / +0.449 / +0.475 | DEPENDENT ↑ |
| D16 (log density, 16×16) | 0.527 | 0.986 | +0.457 / +0.418 / +0.501 | DEPENDENT ↑ |

**Overall: DEPENDENT ↑.** Every d is 3.3–5.0 times the bar, with the same
sign on every seed, both axes and both resolutions. Under MuJoCo the
readout recovers about 64 % of the friction Cycles shows and about 53 %
of the log density.

**Descriptive (no verdict).**

| concat R² | MuJoCo | Cycles R1 | Cycles R2 |
|---|---|---|---|
| friction, 32×32 | 0.629 | 0.979 | 0.973 |
| log density, 32×32 | 0.569 | 0.987 | 0.983 |
| linear density, 16×16 | 0.357 | 0.945 | 0.931 |
| restitution, 16×16 | 0.946 | 0.992 | 0.983 |

- R2 is the arm that samples transmission and IOR. It reads lower than
  R1 everywhere, by 0.009 (F16), 0.014 (D16), 0.043 (F8) and 0.062 (D8).
- The B′ Atlas pilot is a separate descriptive record and is not part of
  F37 (§8).

**Post hoc, descriptive (noticed while drafting the follow-up; not
registered).** The same readout files carry a `mean` set: block features
averaged over the 16 views. That is the pixel analogue of P0's mean pool.

| view-averaged pixels, R² | MuJoCo | Cycles R1 | Cycles R2 |
|---|---|---|---|
| friction, 8×8 | 0.005 | 0.922 | 0.830 |
| friction, 16×16 | 0.597 | 0.966 | 0.915 |
| log density, 8×8 | −0.006 | 0.924 | 0.831 |
| log density, 16×16 | 0.328 | 0.959 | 0.893 |

- Under MuJoCo at 8×8, friction is visible only across views: averaging
  the views erases it, while concatenating them reads 0.630.
- Under Cycles, the view average keeps nearly all of it.
- F36 was framed on the premise that "friction's only visual cue is a
  cross-view signal". That premise held for MuJoCo's pixels. These numbers
  suggest it does not hold for a path tracer.
- This is a pixel statement. It does not say what a trained mean-pool
  encoder keeps; that question is registered separately (see
  `docs/CYCLES_TRAINED.md`, draft).

**Predictions (§6, registered at real odds before any Blender readout).**

| prediction | outcome | odds the registration gave the outcome |
|---|---|---|
| P1: G-ctrl passes, 90 % | **TRUE** | 90 % |
| P2: overall ROBUST, 20 % | **FALSE**: DEPENDENT | 80 % |
| P3: D16 DEPENDENT ↑, 50 % | **TRUE** | 50 % |
| P4: F16 ROBUST, 40 % | **FALSE**: DEPENDENT ↑ | 30 % |
| P5: F8 and F16 get the same verdict, 70 % | **TRUE** | 70 % |
| P6: restitution concat 16×16 ≥ 0.85 in R1, 85 % | **TRUE**: 0.992 | 85 % |
| P7 (descriptive): R2's F16 and D16 each > 0.05 below R1, 55 % | **FALSE**: 0.009 and 0.014 | 45 % |

Read this table by the odds column. P2 named a proposition the forecast
gave only 20 %, so "FALSE" there is the favoured outcome. The real misses
are P4 and P7:
- P4 expected friction to hold, because both renderers widen the
  highlight with roughness. Friction moved as much as density did.
- P7 expected visible transmission to replace surface cues. It barely
  did, which fits clarity being skewed toward opaque (§6).

**What this shows (§7, DEPENDENT ↑, frozen before the data).**
- **MuJoCo's shading under-shows the material.** This is direct evidence
  for F20/F21's Link 2 on the appearance side: the render caps what the
  photos carry.
- **The project's pixel ceilings are renderer-specific lower bounds.**
  This covers the F19 ceiling and the per-view pixel readout that F36's
  worlds use.
- **The gap is not exposure.** The readout standardizes each column,
  which cancels a per-block gain or offset shared across worlds. What
  survives is non-affine shading structure.
  - **Post hoc (mechanism not measured):** metallic's diffuse↔specular
    trade, GGX vs Phong lobes, shadows and interreflection (§4).
- **The next question is a trained-model arm on Cycles worlds,** under its
  own preregistration. §5 forbids re-running this one to change a verdict.

**What it does not show.**
- **Nothing about trained encoders (§8).** F36's D1 (0.641 vs 0.421) is a
  readout of P0's trained latents, not of pixels. F37 bounds the pixels
  P0 would see. It does not re-measure what P0 keeps.
- **Nothing about behaviour or unity.** F21's null and the F26–F29
  headline are untouched.
- **"Under-shows" is relative to Cycles under this rig,** not to ground
  truth. The rig was matched to MuJoCo, not made identical to it: a
  camera-aligned Sun headlight and a cos¹⁰ overhead mask. G-rig checks
  that the settings stayed constant, not that the two renderers' lighting
  is equivalent.
- **The scope is narrow.** One renderer pair, 128 px, box scenes, and the
  `loud` world, which was built to couple appearance strongly to essence.
  R² near 1 there is close to a best case, not typical photos.
- **The noise limitation stands as stated in §5.** It is not bought off.

**Deviations and disclosures (none changes a gate or a verdict).**
1. **Live-vs-headless evidence is thin.**
   - Each R1 arm rendered its first scene (16 views) live, then went
     headless from N = 16.
   - G-repro samples every 64th job, so only job 0 compares live against
     headless: one image per R1 arm, bit-identical.
   - The other 143 gate images per arm are headless repeats (R0).
2. **R2 was rendered fully headless (N = 0).** Its G-repro is all R0.
3. **ctrl R1 was paused for power.** The 27 W adapter could not hold the
   load, so the run paused and resumed on the 94 W adapter. The segments
   are covered by G-rig.
4. **The α grid edge was hit.**
   - Cycles' 16×16 and 32×32 loud readouts pick α at the grid's lower
     edge (0.001). The ctrl readouts pick the upper edge, as expected
     with no signal.
   - Being held at more shrinkage than the inner folds wanted should,
     if anything, understate Cycles' R². So it works against
     DEPENDENT ↑, not for it. This was not measured with a wider grid,
     because the grid is frozen.
5. **No independent re-grade.** The cloud reviewer was retired before
   grading. The verdicts come from `a2_verdicts.py` alone, and the table
   above was transcribed from `runs/a2/verdicts.json`.

Reproduce (Mac): render, gate and assemble with `docs/RENDERER_ROBUSTNESS.md`
§9 for each world-arm, then:

```bash
for g in 8 16 32; do
  python scripts/perview_readout.py --block $g --log-density --data \
    data/pm_f31fix_{loud,ctrl}_cam{,_cyR1,_cyR2} --out runs/a2/perview_b${g}_log.json
done
python scripts/a2_verdicts.py --readouts runs/a2/perview_b8_log.json runs/a2/perview_b16_log.json \
    --gates runs/a2/gates.json --out runs/a2/verdicts.json
```

### F38 — ⭐ Trained on Cycles pixels, today's encoder keeps the material: friction in z 0.421 → 0.864 and log density 0.020 → 0.822 (both RISES, every seed separated); held-out behaviour gain falls to chance (1.043 → 1.001)

*(Second note, 2026-12-24, see F41: at 200 epochs Cycles also escapes on this extrapolation corner. U-loud scores 4.63 against MuJoCo's 1.08.)*

*(Correction, 2026-12-20, see F40: H3's behaviour readout was taken at 50 epochs, which is under-trained for this route. At 200 epochs the Cycles-trained model reaches held-out gain 5.4–6.1 on the interior split. H1, H2 and the gates stand.)*

*(Registered. Sources:*
- *Preregistration: `docs/CYCLES_TRAINED.md` (A3), frozen at ba51f4e (2026-12-18T19:07Z) on the owner's go, §6 SHA-256 `aa41e233…8a25e42`. PRs #66 (O1, O2), #67 (freeze) and #68 (grader). The F-number was assigned by the Mac session under the owner's standing authorization.*
- *Runs: 50 MLX trainings at the frozen code (pinned worktree), `runs/a3/run_all.sh` (gitignored), 19:07:34Z–22:15:32Z on AC. No failures.*
- *Readouts: `scripts/crossview_measure.py` at ba51f4e, CPU-encoded.*
- *Grading: `scripts/a3_verdicts.py` (916a5f7), committed about one minute into training, before any readout existed. Output: `runs/a3/verdicts.json` (local).*
- *No independent re-grade: the session is Mac-only.)*

**The question.** F37 showed that Cycles pixels carry far more material
than MuJoCo's. Does today's encoder keep it when trained on those pixels?
- The encoder is P0: views averaged, joint loss, F36's settings.
- Only the renderer of the training images changes. Physics, labels,
  splits, seeds, code and budget are identical.

**Gates: all pass.**

| gate | result |
|---|---|
| G1 health | all 50 runs PR ≥ 8 and finite; the lowest final PR is 28.8 (a ctrl run) |
| G2 memorisation guard | every ctrl run reads friction and log density ≤ −0.010 on both renderers |
| G3 apparatus | T-mj friction 0.421 against F36's P0 anchor of 0.421; **seed-for-seed bit-identical to F36's P0** (20 of 20, max \|Δ\| 0.0), a month later at newer code |

**Verdicts (§5: Δ ≥ 0.10 and t ≥ 2.5 = RISES; 20 seeds per arm).**

| hypothesis | MuJoCo-trained | Cycles-trained | Δ | Welch t | verdict |
|---|---|---|---|---|---|
| H1 friction z R², nested | 0.421 ± 0.048 | 0.864 ± 0.034 | +0.443 | +33.8 | **RISES** |
| H2 log-density z R², nested | 0.020 ± 0.029 | 0.822 ± 0.047 | +0.802 | +65.6 | **RISES** |

The arms do not overlap:
- the lowest Cycles friction (0.768) exceeds the highest MuJoCo (0.502);
- the lowest Cycles log density (0.655) exceeds the highest MuJoCo
  (0.071).

**H3, held-out behaviour gain (descriptive, no verdict).**

| arm | gain (MSE of the train mean ÷ MSE of the model) |
|---|---|
| T-mj (MuJoCo, loud) | 1.043 ± 0.004 |
| T-cy (Cycles, loud) | **1.001 ± 0.019** (min 0.974) |
| C-mj and C-cy (no material in the pixels) | 1.037 ± 0.001 on both |

**Co-reported (descriptive).**

| readout | T-mj | T-cy |
|---|---|---|
| friction, fixed α | 0.395 ± 0.062 | 0.786 ± 0.046 |
| density, fixed α (linear) | −0.006 ± 0.025 | 0.569 ± 0.060 |
| restitution, fixed α | 0.982 ± 0.004 | 0.962 ± 0.008 |
| friction, held-out split | 0.575 ± 0.104 | 0.864 ± 0.070 |
| friction, nested, under 10⁻⁴ input noise | 0.417 | 0.862 |
| final latent PR | 58.5 ± 8.0 | 52.7 ± 8.3 |

**Predictions (§6, Mac session, before any loud Cycles training).**

| prediction | outcome |
|---|---|
| P1: G1 passes in all four arms, 85 % | **TRUE** |
| P2: H1 friction RISES, 60 % | **TRUE**: +0.443 |
| P3: H2 log density RISES, 65 % | **TRUE**: +0.802 |
| P4: H3 gain rises by more than 0.05, 25 % | **FALSE**: it fell by 0.042 |

P4's 75 % side came true, but in a direction the forecast did not
anticipate: behaviour got *worse*.

**What this shows (§7, frozen before the data).**
- **The encoder keeps what the renderer shows.** The same architecture
  that held 0.421 friction and almost no density from MuJoCo pixels holds
  0.86 and 0.82 from Cycles pixels.
- **F36's pooling loss was largely a MuJoCo artefact.**
  - F36's D1 found that per-view latents held 0.641 of friction against
    the average's 0.421, and blamed the view average.
  - Trained on Cycles, the plain view average holds 0.864, above D1's
    best construction.
  - Consistent with F37's view-average table: under Cycles, friction no
    longer needs cross-view comparison. The mixer question (F36 option
    c) loses its premise on Cycles worlds.
- **MuJoCo-trained z is density-blind (0.020).** That is despite MuJoCo
  pixels carrying log density at 0.51–0.53 when concatenated. The P0
  average discards it, in line with MuJoCo's view-mean pixels at 8×8
  (−0.006). F19–F21's appearance-side numbers on MuJoCo worlds measured a
  renderer-plus-pooling cap, not the encoder's capacity.
- **H3 moved, in the opposite direction from "qualify F21".**
  - With material in z at 0.82–0.86, held-out behaviour prediction is no
    better than predicting the train mean.
  - The MuJoCo arm's 1.043 matches the no-material ctrl worlds' 1.037,
    so its small gain was never essence-driven.
  - This strengthens F18–F21: more essence in z does not reach
    behaviour. Here it coincides with a loss.
  - Per §7 this is descriptive. A claim needs its own preregistration.

**Post hoc (mechanism not measured).** The world's split holds out the
extrapolation corner: 20 of 512 scenes, with density 0.55–1.01 and
restitution 0.6–0.9 (the manifest's `holdout_region`).
- **Candidate mechanism.** A density-blind z maps the held-out heavy
  objects into familiar territory, where the head returns a shape-based
  prediction worth about 1.04. A z that *encodes* density places them
  where the head has never seen training data, and its extrapolation
  there is poor.
- **Status.** Untested. It predicts that an interior holdout would show
  T-cy's gain ≥ T-mj's. That test needs retraining, so it belongs in a
  new preregistration.
- **Competing explanation, also untested.** Capacity competition: the
  joint loss spends z on appearance at the head's expense. Restitution's
  small drop (0.982 → 0.962) is weakly in that direction.

**What it does not show.**
- **It is not a coherence (unity) measurement.** No nudge test was run,
  and F26–F29 stand.
- **It covers one architecture (P0), one budget (50 epochs), 128 px, box
  scenes and the `loud` world,** which was built to couple appearance to
  essence strongly.
- **The behaviour result is descriptive, on one split of only 20 test
  scenes.** It is the same 20 scenes for every seed, so the seeds do not
  sample new test objects.

Reproduce (Mac): `docs/CYCLES_TRAINED.md` §10, then

```bash
python scripts/a3_verdicts.py --root runs/a3 --out runs/a3/verdicts.json
```

### F39 — ⭐ Interior holdout (A4): the behaviour drop is not an extrapolation artefact — MJ_HIGHER (Δ −0.137, t −14.9); on interior objects every material-informed model predicts behaviour worse than the training mean (MuJoCo 0.63, Cycles 0.50, no-material ctrl 0.98)

*(Correction, 2026-12-20, see F40: the registered MJ_HIGHER stands as measured at 50 epochs, but the post-hoc M3 mechanism is withdrawn. The penalty is an under-training transient, and Cycles-trained models escape to gain 5.4–6.6 with more training steps.)*

*(Registered. Sources:*
- *Preregistration: `docs/HOLDOUT_KIND.md`, drafted and frozen 2026-12-19 on the owner's go ("draft and freeze"), freeze c5d7960, §6 SHA-256 `793f4422…a059897a`. PR #70.*
- *Grader `scripts/a4_verdicts.py` was in the freeze commit, before any training on these worlds.*
- *Runs: 50 MLX trainings at c5d7960 (pinned worktree), 09:39:30Z–12:46:33Z on AC. No failures.*
- *Worlds: the four A3 worlds relabeled by `scripts/a4_relabel_world.py` with the standing interior box (471 train, 41 test).*
- *No independent re-grade (Mac-only).)*

**The question.** F38's Cycles-trained encoder held far more material in
z, yet its held-out behaviour gain fell from 1.043 to 1.001 on the
20-scene extrapolation corner. Two candidate mechanisms:
- **M1, extrapolation:** material in z sends corner objects off the
  training support. Prediction: on an interior holdout the gap closes.
- **M2, a cost wherever the test objects lie.** Prediction: the gap
  persists.

A4 retrains both arms on the same images, relabeled so that the interior
box (normalized friction 0.55–0.80, restitution 0.55–0.80) is held out.

**Gates.**

| gate | result |
|---|---|
| G1 health | all 50 runs PR ≥ 8 and finite (lowest final PR 34.0) |
| G2 ctrl | every ctrl run < 0.10 on friction and log density |
| G3 (reported) | passes: T-cy 0.847 / 0.782 against T-mj. But T-mj's means (−3.50, −12.6) come from **one pathological seed**, s14 (−77.7 nested, −64.2 fixed α, an extreme z outlier). The other 19 average 0.409 / 0.001 (median 0.407 / 0.018), matching A3. s14's gain (0.662) is unremarkable. |

**H1: MJ_HIGHER.**

| arm (20 or 5 seeds) | held-out gain on 41 interior scenes |
|---|---|
| T-mj (MuJoCo, loud) | 0.634 ± 0.020 |
| T-cy (Cycles, loud) | **0.497 ± 0.036** |
| C-mj (ctrl) | 0.981 ± 0.006 |
| C-cy (ctrl) | 0.982 ± 0.007 |

Δ = −0.137 and t = −14.9 (df 30, SE 0.009). That is 3.3 times A3's gap,
in the same direction. **The A3 gap does not close.**

**Apparatus check (post hoc, labelled).** Gains below 1 everywhere called
for ruling out the relabel pipeline itself.
- The A3 loud world was rebuilt through the same tool with its own
  extrapolation labels, and seed 0 was trained at c5d7960.
- Friction, log density, gain (1.0475) and PR are **bit-identical** to
  A3's seed 0.
- So symlinking and rewriting labels change nothing. The sub-1 gains
  belong to the interior split.

**Predictions (§6).**

| prediction | outcome |
|---|---|
| P1: G1 passes, 90 % | **TRUE** |
| P2: H1 not MJ_HIGHER (gap closes), 60 % | **FALSE**: MJ_HIGHER (the 40 % side) |
| P3: T-cy beats C-cy by more than 0.02, 35 % | **FALSE**: T-cy is 0.485 *below* C-cy |
| P4: G3 passes, 90 % | **TRUE**, nominally (s14 disclosed above) |

**What this shows (§7, MJ_HIGHER branch, frozen).**
- **The drop is not an extrapolation artefact.** M1 is refuted as the
  explanation of F38's behaviour result.
- **Encoding more material costs held-out behaviour prediction for
  interior objects too,** surrounded by training data.

**Post hoc (not registered; mechanism not measured).**
- **The three arms are ordered by how much material z holds.**

  | arm | material in z | held-out gain |
  |---|---|---|
  | ctrl | none | 0.98 (about the train mean) |
  | MuJoCo | friction 0.41, density ≈ 0 | 0.63 |
  | Cycles | friction 0.85, density 0.78 | 0.50 |

  The more material z carries, the further below the train mean the
  model's interior predictions fall.
- **This narrows M2 as worded.** On the ctrl worlds z also spends capacity
  on appearance (colours drawn independently of physics), yet those
  models stay near the mean. So spending capacity on appearance alone
  does not produce sub-mean predictions. What does is appearance that
  *carries physics*.
- **A candidate M3 (untested):** the behaviour head learns to use material
  features from 471 training scenes, and its learned material → behaviour
  map generalises badly away from them. That happens at the extrapolation
  corner and inside the interior hole.
- **How this fits earlier findings.** F18 found the trained gain was
  shape-driven, not essence-driven. F39 suggests the head *does* use
  essence when it can, and that doing so hurts out of sample at this data
  scale.
- **Possible next tests,** each its own preregistration:
  - more scenes (the open F30 data-scaling question);
  - a regularised or essence-blind head;
  - an interior holdout that leaves the friction–restitution hole filled.

**What it does not show.**
- **Unity or coherence:** not measured.
- **Scale:** 41 test scenes, shared across seeds; one architecture (P0);
  50 epochs; 128 px box scenes.
- **The baseline.** The gain is relative to the train mean, which is a
  strong baseline for interior objects. The ranking of arms, not the
  sub-1 level alone, carries the result.

Reproduce (Mac): `docs/HOLDOUT_KIND.md` §9.

### F40 — ⭐ With Cycles pixels and enough training, material in z drives held-out behaviour: gain 6.60 (1876 scenes, 50 epochs) and 5.4–6.1 (471 scenes, 200 epochs), against 1.0 for shape-only and ≤ 0.81 for MuJoCo; the registered "data scaling" RISES is mostly a training-budget effect, and F38/F39's behaviour penalty was under-training

*(Correction, 2026-12-24, see F41: registered with 10 fresh seeds, budget and data both matter. 471 × 200 gives 5.89, and 1876 × 200 gives 8.64 (data RISES at 200 epochs). Equal steps is INCONCLUSIVE. "Budget, not data, does most of it" overstated the exploratory 3 seeds. "The renderer is necessary" survives: MuJoCo at 1876 × 200 scores 0.657, 0 of 10 escape.)*

*(Registered part: `docs/DATA_SCALING.md` (A5), frozen at f9fb14f on the owner's go, §6 SHA-256 `76293eb1…`, PR #72. Deviation 1: G-render was re-scored on pixels, because PNG metadata differs.*
- *Autopilot `scripts/a5_autopilot.sh`: 2026-12-19T16:44:57Z to 2026-12-20T01:26:05Z, unattended, 0 failures.*
- *Graded by `scripts/a5_verdicts.py` (frozen).*

*Exploratory part, post hoc and not registered: `runs/a5_explore` (local), at the same pinned code. It covers 8 trainings at 200 epochs and the oracle fits below. Mac-only; no independent re-grade.)*

#### Registered result

**Gates.**
- G1, G2 and G-render pass (G-render 16 / 16 pixel-identical).
- G3 passes: medians separate at every level.
- The reuse check is bit-identical, so L1 is A4's seeds 0–9.

| cell (10 seeds; ctrl 5) | train scenes | held-out gain, 41 interior scenes |
|---|---|---|
| Cycles L1 / L2 / L3 | 471 / 935 / 1876 | 0.49 ± 0.02 / **2.20 ± 2.16** / **6.60 ± 0.35** |
| MuJoCo L1 / L2 / L3 | 471 / 935 / 1876 | 0.63 ± 0.02 / 0.73 ± 0.01 / 0.74 ± 0.02 |
| ctrl L3 (MuJoCo, no material) | 1876 | 1.01 ± 0.00 |

- **H1 (Cycles): RISES,** Δ +6.11, t +55.9.
- **H2 (MuJoCo): RISES,** Δ +0.11, t +11.4.
- **H3, the gap (Cycles − MuJoCo):** −0.14 at L1, +1.47 at L2, +5.86 at L3.
- **Per seed:** at L2, 4 of 10 Cycles seeds escape (2.2–5.4) and 6 stay near 0.6. At L3 all 10 escape (5.8–6.9). It is a transition, not a smooth climb.
- **Material in z rises with level,** medians L1 → L3:
  - Cycles: friction 0.85 → 0.94, log density 0.80 → 0.92;
  - MuJoCo: friction 0.43 → 0.54, log density 0.01 → 0.09.

| prediction (§6) | outcome |
|---|---|
| P1: G1 passes, 90 % | **TRUE** |
| P2: H1 RISES, 50 % | **TRUE** |
| P3: H2 RISES, 40 % | **TRUE** (+0.11) |
| P4: Cycles L3 gain above ctrl L3, 15 % | **TRUE**: 6.60 vs 1.01 |
| P5: the gap narrows, 60 % | **TRUE**: it reverses sign |

#### Audit of the 6.6 (post hoc)

- **No leakage.** No test scene's physics duplicates a training scene's
  (0 of 41).
- **It is below the ceiling.** An oracle on the true normalized physics
  values, fit on the same split and targets, reaches 11.1 (cubic ridge)
  and 6.8–9.4 (k-NN) at L1, and 11.8 and 6.9–8.7 at L3. Cycles L3 sits at
  about 56 % of the cubic oracle.
- **The information was learnable at 471 scenes;** the oracle needs no
  more.
- **Behaviour here is friction × restitution.** The cubic oracle reaches
  1.00 from density alone, 2.05 from friction alone, 0.74 from
  restitution alone, and **11.2 from friction and restitution together.**
- **This explains MuJoCo's ceiling.** Its z has restitution, but friction
  only around 0.4–0.5, and the behaviour depends on the product.

#### The confound (disclosed in §3), tested post hoc

Epochs were fixed at 50, so L3 also had about 4× the gradient steps of
L1. Retraining at L1 for 200 epochs gives L3's step count with a quarter
of the data:

| 471 scenes, 200 epochs | held-out gain | friction / log density in z |
|---|---|---|
| Cycles, seeds 0–2 | 5.44 / 5.55 / 6.06 | 0.91–0.93 / 0.86–0.90 |
| MuJoCo, seeds 0–2 | 0.76 / 0.75 / 0.81 | 0.40 / 0.26 / −0.02 |
| ctrl, seeds 0–1 | 1.00 / 1.00 | ≈ 0 |

- **The escape is mostly training budget, not data.** Cycles at 471
  scenes and 200 epochs (mean 5.68) recovers most of L3's 6.60. Data
  adds about 0.9 on top. The registered verdict stands as graded, but its
  reading as "data scaling" is largely confounded.
- **The renderer is necessary.** MuJoCo never escapes, at any level or
  budget tried. Its friction in z even *decays* with longer training
  (seed 2: −0.02).
- **The ctrl stays at the mean,** so the gain is material, not shape.

#### What this corrects

- **F38's H3 (gain 1.043 → 1.001) and F39's behaviour result** were
  measured at 50 epochs, which is now shown to be under-trained for this
  route. F39's post-hoc "M3" read the penalty as a generalisation failure
  of material features. The better-supported reading is an
  **under-training transient**: before the escape, the head's use of
  material is worse than ignoring it; after, it is far better. F39's
  registered verdict (MJ_HIGHER at 50 epochs) stands as measured. Its
  post-hoc mechanism is withdrawn.
- **F21's "render fidelity is not the barrier"** tested MuJoCo-side
  levers (noise, 256 px oblique lighting) at 50 epochs, not a path tracer
  or a larger budget. On these worlds, renderer and budget *together*
  were the barrier. F21 stands for its own levers; its headline sentence
  needs this qualifier.
- **F31's "budget-limited at 50 epochs" flag** is borne out.

#### What it does not show

- **The budget result is exploratory:** 3 + 3 + 2 seeds, post hoc. A
  registered, budget-controlled replication is the next step.
- **The extrapolation corner (F38's split) has not been retested** at 200
  epochs.
- **Not coherence or unity.** F26–F29's metrics were not run. This is a
  predictive result: appearance-derived z carries the essence that
  predicts behaviour.
- **Scope:** 41 test scenes shared across seeds; one architecture (P0);
  box scenes; 128 px; one world class with appearance coupled at gain 8.

Reproduce (Mac): `docs/DATA_SCALING.md` §9 for the registered part. The
exploratory part is the same trainer with `--epochs 200` on
`data/pm_a5_loud{,_cyR1}_L1` and `data/pm_f31fix_ctrl_cam_int`, seeds as
listed, then `crossview_measure`.

### F41 — ⭐ Budget and data both open the behaviour route on Cycles pixels (gain 0.50 → 5.89 → 8.64); MuJoCo pixels never do, not even at 4× data × 4× budget (0.66, 0 of 10 escape); unity still shows no signature: behaviour-only students learn the material and transfer as well as joint ones (F29, frozen: WITHHELD; F28, frozen: WITHHELD)

*(Registered. Sources:*
- *Preregistration: `docs/BUDGET_UNITY.md` (A6), frozen at 87a26b1. Amendment 1 (adds M1876e200, the owner's request, before any training) re-froze it at c905d23, §6 SHA-256 `06666fb9…3f`. PRs #74, #76 and #79 (run note 1: battery threshold, apparatus only).*
- *Autopilot: `scripts/a6_autopilot.sh`, 2026-12-21T19:14Z to 2026-12-24T03:21Z. 108 trainings, 0 training failures.*
- *Pauses: battery pauses 15:09–16:23Z (25 %) and 14:24–14:35Z (7 %, the owner lowered the threshold); a manual pause and a Mac restart (05:47Z on Dec 23). One interrupted run (C471e200_s11, epoch 148 of 200) was retrained. No finished run was redone.*
- *Grading: `a6_verdicts.py` (A5's rule), with the frozen `f28_verdicts.py` and `f29_verdicts.py` byte-identical. Mac-only; no independent re-grade.)*

**The question.**
- **Primary:** separate training budget from data in F40's behaviour escape, with 10 fresh seeds per cell.
- **Unity:** with essence now reaching the pixels, does F28's or F29's answer change?

**Gates.**
- G1 (PR ≥ 8, finite) passes in all 20 cells.
- G2 (ctrl z < 0.10) passes.
- G-render passes: 16 of 16 pixel-identical.

**Budget × data (Cycles, interior split; held-out gain, 1.0 = guessing the training mean).**

| cell | train scenes × epochs | gain mean ± sd (median) | escaped (≥ 1.5) | friction / log density in z |
|---|---|---|---|---|
| P471e50 | 471 × 50 | 0.501 ± 0.048 (0.481) | 0 / 10 | 0.85 / 0.80 |
| P471e200 | 471 × 200 | 5.893 ± 1.214 (5.990) | 10 / 10 | 0.90 / 0.87 |
| P1876e50 | 1876 × 50 | 6.567 ± 0.704 (6.716) | 10 / 10 | 0.94 / 0.91 |
| P1876e200 | 1876 × 200 | **8.637 ± 0.615** (8.536) | 10 / 10 | 0.96 / 0.95 |
| M471e200 | MuJoCo, 471 × 200 | 0.766 ± 0.017 | 0 / 10 | 0.28 / −0.01 |
| M1876e200 | MuJoCo, 1876 × 200 | **0.657 ± 0.071** | **0 / 10** | 0.49 / 0.07 |
| C471e200 | ctrl (no material), 471 × 200 | 1.002 ± 0.012 | 0 / 5 | ≈ 0 |

| hypothesis | Δ (t) | verdict |
|---|---|---|
| H1 budget at 471 | +5.392 (+14.0) | **RISES** |
| H2 data at 200 epochs | +2.744 (+6.4) | **RISES** |
| H3 equal steps (471 × 200 − 1876 × 50) | −0.674 (−1.5) | **INCONCLUSIVE** |
| H4 data at 50 epochs (F40 replication, fresh seeds) | +6.066 (+27.2) | **RISES** |
| H5 renderer at 471 × 200 | +5.127 (+13.4) | **RISES** |
| H6 MuJoCo data at 200 epochs (Amendment 1) | −0.109 (−4.7) | **FALLS** |
| H7 renderer at 1876 × 200 (Amendment 1) | +7.980 (+40.8) | **RISES** |
| secondary: extrapolation corner, Cycles − MuJoCo | +3.548 (+11.4) | RISES (descriptive) |

On the corner (F38's split, 200 epochs), U-loud (Cycles) scores 4.63 ± 0.70 with 5 of 5 escaped, against Mext (MuJoCo) at 1.08.

**Unity (Cycles ladder, default split, 200 epochs; frozen F28/F29 scripts).**
- **F28: WITHHELD by its probe gate.** The metallic probe on trained z falls below the 0.25 floor in some ctrl and base seeds (min R² −14.7 and −1.15), although untrained z reads it at 0.95. Post hoc, the fixed-α ridge is unstable where looks carry no physics.
  - Descriptively, learned_D is tiny at every arm: +0.0004 / +0.0027 / +0.0081 / +0.0035 for ctrl / base / g2 / loud.
  - H3 disjoint passes. The would-be H2 is "NULL, unreadable" (H2a UNDERPOWERED).
- **F29: WITHHELD by its retraining gate,** for a reason in A6's design. F29's `TRAIN_GAIN_JOINT` is a constant frozen from **F27b's MuJoCo joint models** (g2 3.625, loud 5.672). Reusing the script byte-identical imported that apparatus-specific number, against which A6's g2 behaviour-only students (min 1.93) fail.
- **Labelled exploratory reading (not a verdict).** Substituting A6's own joint gains as the retraining reference (ctrl 0.973, base 1.049, g2 2.252, loud 4.626):
  - all gates pass, and H0 passes (min loud gains 6.08 joint, 7.45 behaviour-only);
  - **advantage of joint over behaviour-only:** ctrl −0.009 (NULL), base +0.013 (NULL), g2 −0.081 (INCONCLUSIVE), **loud −1.628 (t −1.33, INCONCLUSIVE)**;
  - on F29's out-of-hull holdout, loud joint scores 7.38 and behaviour-only 9.00;
  - H3 Spearman(advantage, r) = −0.80, INCONCLUSIVE.
- **Descriptive.** Behaviour-only and joint students end up with the same material in z: loud friction / log density 0.92 / 0.86 against 0.92 / 0.88, and g2 0.68 / 0.83 against 0.70 / 0.84.
  - Behaviour-only escapes just as often: g2 3 / 3 and loud 3 / 3.
  - Render-only students also carry the material: loud 0.86 / 0.81. Their behaviour head is untrained (gain 0.33).
- **The escaped-only secondary is undefined.** By construction, no ctrl or base seed can escape, and both frozen scripts need a ctrl arm. F28's escaped run crashed on the missing arm, and F29's reported MISSING. This is a design flaw in the secondary: it could not apply to the no-material arms. Disclosed, and not repaired post hoc.

| prediction (§6) | outcome |
|---|---|
| P1: G1 passes, 85 % | **TRUE** |
| P2: H1 RISES, 92 % | **TRUE** |
| P3: H2 RISES, 45 % | **TRUE** |
| P4: H3 FALLS 50 % / INCONCLUSIVE 35 % | **INCONCLUSIVE** (the 35 % side) |
| P5: H4 RISES, 85 % | **TRUE** |
| P6: H5 RISES, 95 % | **TRUE** |
| P7: 10 / 10 escape at P471e200, 70 % | **TRUE** |
| P8: F28 H1 CLEAN 60 %, VOID 10 % | WITHHELD (probe gate); computed CLEAN; not VOID |
| P9: F29 H0 passes 55 %; H2 POSITIVE 35 % | WITHHELD (retraining gate). Exploratory: H0 passes, H2 INCONCLUSIVE |
| P10: corner RISES 70 %; Cycles corner gain ≥ 2.0 at 50 % | **TRUE**; **TRUE** (4.63) |
| P11: H6 RISES 35 %; ≥ 5 / 10 escape 15 %; mean < 1.0 at 60 % | **FALSE** (it FALLS, the 5 % side); **FALSE** (0 / 10); **TRUE** (0.657) |
| P12: H7 RISES, 92 % | **TRUE** |

**What this shows.**
- **Both levers work, and neither replaces the other.**
  - Budget alone takes 471 scenes from 0.50 to 5.89.
  - Data adds a further +2.74 at 200 epochs (8.64, about 73 % of the cubic oracle's 11.8).
  - At equal steps the difference (−0.67) is not detectable.
- **This corrects F40's exploratory reading** ("budget, not data, does most of it"). Budget is necessary to escape at 471 scenes; data improves the escaped model substantially.
- **The renderer gap survives its strongest test.** MuJoCo pixels with 4× data *and* 4× budget stay below the mean-guess (0.657, 0 of 10 escape), and get *worse* with more data at 200 epochs (H6 FALLS). This is the owner's Amendment 1 test, and its answer at this scale is no.
- **F38's corner drop was also under-training.** At 200 epochs, Cycles escapes on the extrapolation corner (4.63 vs MuJoCo 1.08).
- **No unity signature, now in the regime where the essence reaches the pixels and drives behaviour.**
  - Behaviour-only students learn the same material in z, escape as reliably, and transfer at least as well out of hull (exploratory advantage −1.63 at loud).
  - Directional coherence stays near zero.
  - Both frozen verdicts are WITHHELD by gates, so this is reported as the consistent direction of the descriptive and exploratory numbers, not as a registered NULL.

**What it does not show, and what went wrong.**
- **No registered unity verdict.** F28's gate failed for a real instrument reason. F29's failed because A6 reused a constant tied to F27b's apparatus, which my prereg should have replaced with A6's own joint reference before the freeze.
- **The escaped-only secondary was mis-designed.**
- **Scope:** one architecture (P0), box scenes, 128 px, synthetic MuJoCo physics, and an authored appearance coupling (the loud world at gain 8). The test set is 41 interior scenes shared across seeds.

Reproduce (Mac): `docs/BUDGET_UNITY.md` §9. Then `cat runs/a6/verdicts.txt runs/a6/unity/*.txt`. The exploratory F29 reading is `f29_verdicts.main()` with `TRAIN_GAIN_JOINT` set to the U-{arm} own-split gains.

#### F41, development-set diagnosis (post hoc; A6's unity models used as a development set for A7)

**EXPLORATORY.** This changes no A6 verdict. It records why the two unity gates
failed and which fixes were tested, on A6's 38 unity checkpoints. The fixes go
forward into A7 (`docs/UNITY_REFLIGHT.md`), which runs on fresh seeds.

- **F29's retraining gate.** `f29_verdicts.TRAIN_GAIN_JOINT` holds F27b's MuJoCo
  joint gains. It is a constant tied to an apparatus, not a rule. With A6's own
  joint gains as the reference, every F29 gate passes (the exploratory reading
  above).
- **F28's probe gate: the cause is latent outliers, not "worlds without
  physics".** This corrects the first reading above.
  - In U-base_s10, one training scene sits **11.9 sd** out on a latent dimension
    (the median scene's maximum is 1.0 sd).
  - Dropping that one scene lifts the metallic probe from −1.15 to 0.37.
    Dropping three lifts it to 0.72.

  Candidate fixes, tested on all 38 models:

  | probe | min R² (ctrl / base / g2 / loud) | all ≥ 0.25? |
  |---|---|---|
  | F28 as frozen (fixed α 1e-3) | −14.67 / −1.15 / 0.83 / 0.67 | no |
  | nested α (frozen grid) | ctrl fixed, base still −1.17 | no |
  | z clipped at ±5 sd, fixed α | −6.86 / 0.40 / 0.83 / 0.67 | no |
  | **z clipped at ±5 sd + nested α** | **0.53 / 0.44 / 0.86 / 0.80** | **yes, 38 of 38** |

- **F29's NULL band is unreachable at this gain scale.** At loud, the joint and
  behaviour-only gains have sd 1.4–1.8. That gives an SE of about 1.1 for 3 + 3
  pairs, so |advantage| < 0.05 can essentially never be shown. Under the verbatim
  bars, a true zero reads INCONCLUSIVE.

### F42 — ⭐ Unity re-flight (A7): no unity advantage wherever it can be read. g2 is NULL (joint = specialist within ±6 %), ctrl and base are NULL; the loud primary is WITHHELD because 2 of 44 students never escaped (would-be INCONCLUSIVE: specialist +12.6 % ahead, 90 % CI excludes a +20 % unity edge); F28 is WITHHELD by one ctrl probe

*(Registered. Sources:*
- *Preregistration: `docs/UNITY_REFLIGHT.md` (A7), frozen at bb33028 after a pre-flight on A6's 38 models, §6 SHA-256 `1d483d74…8c9d`. PR #82.*
- *Run: 70 trainings, 2026-12-26T03:34Z to 22:57Z. 0 failures, no pauses.*
- *Grading: `a7_verdicts.py`, the frozen `f28_verdicts.py`, and `a7_f29_footnote.py`. Mac-only.)*

**The question.** Does one shared understanding make a model predict behaviour better
than a behaviour-only specialist?
- **Design:** F29's own. Joint vs behaviour-only students, same data, same seeds and
  the same out-of-hull holdout, on the Cycles ladder at 200 epochs.
- **Rule:** fresh, two-sided, ±20 % on log gains, sized from noise only. loud is
  primary.

**Gates.**
- G1 and G2 pass everywhere.
- **loud:** the H0 kill switch (every student ≥ 1.5 on the holdout) and the retraining
  gate (behaviour-only train-world gain ≥ 0.85 × A7 joint 4.63) **fail.** Each failure
  comes from a single student:
  - joint seed 27, own-split gain 1.09 (holdout 1.37);
  - behaviour-only pair 7, own-split 1.42.

  **42 of 44 loud students escaped.** The two stuck students withhold the comparison.
- **F28:** the probe gate fails on one ctrl model (min R² −0.15), even with the
  clip-plus-nested fix that passed 38 of 38 development models.

**Results (A7's rule; joint ÷ behaviour-only − 1 on F29's holdout).**

| world | n (joint + specialist) | relative advantage | 90 % CI | verdict |
|---|---|---|---|---|
| ctrl | 3 + 3 | −0.2 % | −1.3 % to +0.8 % | **NULL** |
| base | 3 + 3 | −0.1 % | −9.6 % to +10.5 % | **NULL** |
| **g2** (material visible, r 0.81) | 5 + 5 | **−0.2 %** | **−6.4 % to +6.3 %** | **NULL** |
| **loud** (primary) | 22 + 22 | −12.6 % (t −1.03) | −29.8 % to +8.9 % | **WITHHELD** (would be INCONCLUSIVE) |
| loud, escaped-only (secondary) | 21 + 21 | −11.7 % (t −1.32) | −24.8 % to +3.5 % | INCONCLUSIVE |

- **Holdout means at loud:** joint 6.68 vs specialist 7.47 (medians 6.63 vs 7.81).
- **F28 (descriptive, gate-withheld):** learned_D ctrl −0.0008, base −0.0036,
  g2 +0.0051, loud +0.0025. H2 is "NULL (unreadable — H2a UNDERPOWERED)", and H3 passes
  with no unity evidence at any world.
- **The F29-rule footnote is withheld** by the same loud retraining gate.

| prediction (§6) | outcome |
|---|---|
| P1: loud NEGATIVE 30 %, NULL 30 %, INCONCLUSIVE 35 %, POSITIVE 5 % | WITHHELD; would be INCONCLUSIVE |
| P2: loud gates pass, 85 % | **FALSE** (2 stuck students) |
| P3: F28 probe gate passes, 85 % | **FALSE** (one ctrl model at −0.15) |
| P4: F28 H2 CONTENT, 10 % | not CONTENT (unreadable) |
| P5: ctrl and base never POSITIVE or NEGATIVE, 90 % | **TRUE** (both NULL) |
| P6: every loud student escapes, 85 % | **FALSE** (42 / 44) |

**What this shows.**
- **No unity advantage wherever the instrument can be read.**
  - At g2, where material is visible (r 0.81) and both students escape, joint and
    specialist predict behaviour **identically within ±6 %**. That is a registered
    NULL, tighter than the ±20 % margin.
  - ctrl and base read NULL, so the instrument reads zero where it should.
- **At loud, the direction matches A6.** The specialist is ahead by about 12 %, and
  **the upper 90 % bound (+8.9 %) is below the +20 % unity margin** in both the full
  and the escaped-only analysis. A unity edge of the size the thesis needs is not
  supported. This is descriptive only, because the gates withheld the verdict.
- **Across A6 and A7,** with essence reaching the pixels and driving behaviour, one
  shared understanding shows no measurable benefit for behaviour prediction at this
  scale. The F28/F29 headline extends to this regime as a registered NULL at g2, plus a
  consistent loud direction.

**What went wrong: a second, different design flaw.**
- **The flaw.** F29's validity gates use the *minimum over every student*. Each student
  has about a 2–3 % chance of not escaping (A5, A6), so with 44 loud students
  P(all escape) ≈ 0.977⁴⁴ ≈ 36 %. Raising the seed count for power made this gate more
  likely to fail than not. The prereg put this risk at 10 %, which is wrong because it
  did not scale with n.
- **Why the pre-flight missed it.** A6 had only 8 loud students, all escaped. The
  lesson: a min-over-students gate must become a fraction or a per-student filter when
  n is large, and risk tables must be computed, not guessed.
- **F28's probe fix held on the development set but failed once on fresh seeds.** The
  instrument remains fragile on worlds without material.

Reproduce (Mac): `docs/UNITY_REFLIGHT.md` §9.

### F43 — ⭐ Unity on familiar-range boxes (A8): registered NULL. A model that learns to redraw the boxes *and* predict their behaviour does no better than a behaviour-only specialist (−1.0 %, 90 % CI −8.3 % to +6.9 %, 12 + 12 seeds); both learn the same material (friction 0.96, density 0.94)

*(Registered. Sources:*
- *Preregistration: `docs/UNITY_INTERIOR.md` (A8), frozen at 5f1e97b. Amendment 1 (12 + 12, before the go) is at 2a43d96, §6 SHA-256 `23be3b5b…0c8c`. PR #84.*
- *Run: 24 trainings, 2026-12-27T16:35Z to 2026-12-28T14:37Z. 0 failures, no pauses.*
- *Graded by `a8_verdicts.py`, using A7's rule unchanged. Mac-only.)*

**The question.** The project's thesis, familiar-range version. Joint students learn to
redraw a box's 16 pictures and to predict its drop / tilt / push behaviour; specialist
students learn only the behaviour. Does the joint model predict the behaviour of **new
boxes within the training range** better than the specialist?
- **World:** the Cycles loud world, 1876 training boxes, 200 epochs.
- **Test:** the 41 interior boxes, F39–F41's test set.
- **Students:** 12 + 12 on fresh seeds (50–61). Pairs share init.
- **Rule:** two-sided, ±20 % on log gains.

**Gates.** G1 passes, and **0 of 24 students are stuck** (the STUCK gate allows up to 2 per
side).

**Result.**

| | joint | specialist |
|---|---|---|
| held-out gain, mean (median) | 8.70 (8.55) | 8.76 (8.56) |
| per seed | 7.04–10.67 | 7.81–10.29 |
| log-gain sd | 0.123 | 0.093 |
| friction / log density in z (median) | 0.955 / 0.945 | 0.958 / 0.943 |

**Relative advantage (joint vs specialist): −1.0 %, t −0.22, 90 % CI −8.3 % to +6.9 %.
NULL**, with the whole interval inside ±20 % and inside ±10 %.

| prediction (§6) | outcome |
|---|---|
| P1: NULL 55 % | **TRUE** |
| P2: the specialist's point estimate ahead, 70 % | **TRUE** (−1.0 %, negligible) |
| P3: no student stuck, 90 % | **TRUE** (0 / 24) |
| P4: specialist log-gain sd ≤ 0.15, 70 % | **TRUE** (0.093) |

**What this shows.**
- **Learning the looks adds nothing measurable for predicting behaviour** on new boxes
  in the familiar range. It neither helps nor hurts.
- **Both students end up with the same material in z.** The behaviour task alone, from
  path-traced pictures, is enough to extract friction and density.
- **Read with F42.** Out of range, g2 was a registered NULL within ±6 %, and loud was
  descriptively at about −12 %, with a +20 % unity edge excluded. Across both kinds of
  new box, **one shared essence behind looks and behaviour shows no operational benefit
  at this scale.** F28/F29's summer headline ("unity has no measurable operational
  signature") now holds in the regime where the essence demonstrably reaches the pixels
  and drives behaviour, and here as a registered NULL, not a gated one.

**What it does not show.**
- **No other scales.** It does not rule out a benefit at larger model or data scale, or
  in a different architecture (P0 only).
- **One world class.** It covers synthetic box scenes with authored appearance coupling
  (loud, gain 8), on familiar-range boxes. Out-of-range transfer is F42's.
- **One unity instrument.** It tests the operational one (joint vs specialist
  prediction). F28's directional instrument stayed unreadable by its own design, and was
  not run here.
- **Correction to the A8 prereg's sizing note.** The joint students' scatter (log sd
  0.123) came out larger than A6's 0.068 estimate. The interval stayed well inside the
  margin regardless.

Reproduce (Mac): `docs/UNITY_INTERIOR.md` §9.

---

## 4. Next steps — the gap is NOT intrinsic; the fork is resolved

*(Rewritten 2026-07-30 after F22a. The previous version concluded the
oracle−model gap was "intrinsic to the authored world". **F22a refutes that**:
strengthen the coupling and the gap largely closes. F21's levers changed how
*available* and how *legible* the signal was, never how *strong*, so "intrinsic"
was an over-reach from evidence that could not support it. The original text is
preserved in git history at commit dad559e.)*

F8–F22a have been run. F21 closed the render-fidelity hypothesis both ways;
F22a then showed the remaining gap was a property of the *coupling strength*, not
of the architecture or the pipeline. What's left:

1. **Build the stronger-coupled world — Option B, now with a target.** F22a gives
   the calibration the earlier version of this list could only guess at: the
   essence becomes substantially learnable at **r ≈ 0.6** (roughly
   `--coupling-gain 1.5`), where gain reaches 2.257 against a 2.311 ceiling. The
   historical coupling sits at **r = 0.263**, about half what is needed. Build to
   *exceed* r ≈ 0.6 rather than tuning to an optimum: the apparent peak at
   r ≈ 0.64 did not survive 8 seeds (`scripts/f22_peak_test.py`, INCONCLUSIVE),
   and that point is the least stable in the study (sd 0.416, one seed at +0.05).
2. **Narrow the published negative rather than retract it.** The F18→F21 result
   stands as stated *for a world coupled at r ≈ 0.26* — it is not a general claim
   about shared latents, and should no longer be written as one. The honest
   headline is now two-part: a subtly coupled world defeats this architecture,
   **and** the same architecture succeeds once the coupling is strong enough.
3. **Real-object work needs an outcome fix first, not just contact parameters.**
   F22b found the ABO probe outcomes are outlier-dominated (`push.path_length`
   max 510 m; geometry oracle 0.964 on the category holdout, 1.047 iid), so MSE
   gain there cannot resolve *anything*. That is a second, independent cause of
   the F14/F16 VOID alongside mass-blindness. Robustify the outcomes (winsorise,
   robust gain, or a per-object stability gate) before any real-object arm —
   including F22 stage 2 — is worth running.
4. **`appearance_weight = 0.3`** raised nothing in the end (F21 Arm 2 gain 1.44 ≈
   baseline); do NOT ship it as a default — the F20 "cheap tenth" did not survive
   Arm 2's fairer render. Leave `ModelConfig.appearance_weight = 0`.
5. *(Added 2026-08-01 after F24; outcome recorded 2026-08-02.)* **"Architect
   the unity" was run as F25 and failed both ways** — the FSQ budget ladder
   never reaches unified-without-cost and the direct coherence objective
   Goodharts (see F25). The surviving prescription is narrower: signal buys
   prediction (F22a), budgets buy consensus (F24/F25), and no lever tried so
   far buys genuine unity. Candidate next levers, none preregistered:
   architectural tying (shared trunk between heads, deferred out of F25),
   objectives that reference the *world* rather than a metric (e.g. predict
   the render of the *post-probe* scene — a consequence target both heads
   need), or accepting that unity at this scale requires the F17 regime's
   weak-signal scarcity and is not compatible with strong extraction.

Reproduce F22a/F22b: see their entries.
Reproduce F21: see its entry. Reproduce F20: sweep `train.py --appearance-weight
{0,0.3,1,3}` then `scripts/appearance_aux_eval.py`.
Reproduce F19: `python scripts/probe_appearance.py`.
Reproduce F18: `python scripts/oracle_ceiling.py --data data/pm_big`.
Reproduce F10/F11/F12/F17: see their entries.
Reproduce F8: `python tests/batch_probe_stability.py`.

Reproduce F20: sweep `train.py --appearance-weight {0,0.3,1,3}` then
`scripts/appearance_aux_eval.py`.
Reproduce F19: `python scripts/probe_appearance.py`.
Reproduce F18: `python scripts/oracle_ceiling.py --data data/pm_big`.
Reproduce F10/F11/F12/F17: see their entries.
Reproduce F8: `python tests/batch_probe_stability.py`.

---

*Tests: 465 across 54 suites, all passing on the Mac (13 skipped; 2026-12-18); core imports with no
mujoco/bpy/trimesh/numpy/mlx/torch. Personal research; not affiliated with World
Labs.*
