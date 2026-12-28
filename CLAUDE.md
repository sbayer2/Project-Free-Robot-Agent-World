# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**pseudo-marble** — a small empirical instrument testing the claim behind World
Labs' Marble: that a model can hold one *physical essence* of an object from
which both appearance and behavior are projected, rather than two outputs glued
together. A ~1M-param shared-latent model (multi-view renders → z → render head
+ behavior head + aux essence head), a MuJoCo world with exact answer keys, and
a **coherence metric** (nudge z; do look and behavior move together?).
Personal research; not affiliated with World Labs.

**The empirical record lives in `docs/FINDINGS.md` (the F-numbered entries), not here.** Read it
before making claims about what the project has shown. The vault note
`wiki/pseudo-marble.md` (ai-research vault, via MCP) maps findings to the wider
research threads. Do not restate findings in this file — link to them.

Other docs, in reading order: `README.md` (motivation), `docs/BEHAVIOR_TASK.md`
(task design), `docs/ARCHITECTURE.md` (decisions + limitations),
`docs/HARDWARE.md` (why unified memory shapes the code), `docs/HOWTO.md`
(setup/usage), `docs/GSO_EXPERIMENT.md` (real-object runs, preregistered).

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core + pytest/ruff + scipy (core has ZERO required deps)
pip install -e ".[mujoco]"         # primary data generator
pip install -e ".[mlx]"            # Mac only: canonical trainer
pip install -e ".[gso]"            # real-object (GSO/ABO) pipeline
pip install -e ".[analysis]"       # scipy only: grading scripts (crossview_verdicts)

python -m pytest                   # full suite
python -m pytest tests/test_model.py            # one suite
python tests/test_materials.py                  # suites also run standalone, no deps
ruff check src tests

# generate → train → measure (the whole experiment; Mac)
python -m pseudomarble.data.generate_mujoco --output data/pm_big \
    --num-scenes 512 --views 16 --resolution 128
python -m pseudomarble.models.train --data data/pm_big --out runs/exp --seed 0
python scripts/run_coherence_experiment.py --data data/pm_big

# LLM world-model transfer test (needs a local OpenAI-compatible endpoint, e.g. oMLX)
python scripts/eval_llm_transfer.py --condition essence --max-tokens 32768
```

## Architecture (the big picture)

- **Pure-Python core, lazy heavy deps.** `src/pseudomarble/` imports with no
  mujoco/bpy/trimesh/numpy/mlx/torch installed; heavy deps import lazily inside
  the functions that need them. Keep it that way — it's what lets every test
  run in any session.
- **One data contract.** All generators (`data/generate_mujoco.py` primary,
  `generate_blender.py`, `generate_gso.py`/`generate_abo.py` for real objects)
  emit the same `sample.json` schema (v2, defined in `data/samples.py`):
  renders + 21-dim `behavior_vector()` (`probes.py`, drop/tilt/push × 7 fields)
  + hidden material essence (`materials.py`). Downstream code never knows which
  generator ran.
- **Three mirrored backends from one `ModelConfig`** (`config.py`):
  `models/mlx_net.py` (canonical, Mac/Metal only), `models/numpy_net.py`
  (forward-only, any session), `models/torch_net.py` (CPU-trainable in-sandbox
  smoke test, NOT canonical). Architecture changes must land in all three, with
  cross-backend tests. The pip `mlx` wheel is non-functional on Linux x86 —
  MLX runs only on the user's Mac.
- **The measurement** (`models/coherence.py` + `models/coherence_bench.py`):
  honest signal is `learned = trained_shared − untrained_shared` (an untrained
  shared latent scores ~0.45 for free). Never report coherence without
  gain-over-mean and participation ratio — collapsed encoders score *higher*
  raw coherence (F10).
- **Splits with teeth** (`splits.py`): default holdout is the extrapolation
  corner (heavy+bouncy), not interior interpolation; GSO/ABO use category or
  object holdout (`--holdout-kind`).
- **Unified-memory-aware parallelism** (`data/parallel.py`): render (GPU-bound,
  few workers) and sim (CPU-bound, many) run as separate process-parallel
  phases with opposite auto widths. Read `docs/HARDWARE.md` before touching
  anything performance-shaped. Don't run LLM eval while MLX training uses the
  GPU — one shared memory pool.

## Working conventions

- Feature branch → draft PR → user reviews → merge. Don't push to `main`.
- Every behavioral change gets a test; tests encode design decisions.
- Empirical claims: preregister predictions where possible, multi-seed always,
  negatives published at equal prominence. A single-seed result is a smoke test.
- `runs/`, generated datasets, and `MUJOCO_LOG.TXT` are gitignored and
  regenerable — never commit them.
- Some sessions are Linux containers without the Mac: write and test MLX/Metal
  code there (pure-Python cores + numpy/torch mirrors), defer execution to the
  Mac. Do not retarget away from MLX.
- Keep this file minimal. New findings go in `docs/FINDINGS.md`; update the
  one-line status below and nothing else here.
- **graphify extraction always runs on in-session Claude subagents** (Agent tool,
  `subagent_type="general-purpose"`). Ignore the skill's "if `GEMINI_API_KEY` or
  `GOOGLE_API_KEY` is set, use the Gemini backend" branch — those keys live in
  `~/.zshrc` for other tools, not for this repo. Never route extraction through
  Gemini, OpenAI, or any metered API; `.claude/settings.json` blanks both keys
  here so a headless `graphify` run fails loudly rather than picking one
  silently.

**Status (2026-10-23):** F1–F29 merged (PR #43); F33/F34 merged (PR #45).
**F34 instrument flag:** a radians/degrees unit bug meant the tilt ramp ran
at 0.349° (not 20°) for the project's entire history; fixed on `main` (3
call sites, `scripts/repro_tilt_bug.py`); `scripts/regen_tilt_outcomes.py`
rewrites stored tilt outcomes in place (no trajectories). Any result that
reads tilt must be re-derived on fixed worlds. F33 (Qwen3.8-27B video
baseline, `docs/VIDEO_BASELINE.md`) in flight; F11 anchors need
re-derivation against corrected keys. **PR #44** (`claude/beautiful-dirac-xdzmii`,
first cloud-compute session, 4 vCPU / 15 GB / no GPU; setup in
`docs/CLOUD_COMPUTE.md`): torch↔MLX parity PASSED (torch 5.02 vs MLX 5.67,
−11.5 % disclosed; apparatus result, run on pre-fix worlds). Re-measured
on the fixed ramp (`data/pm_f31fix_*`): the F31 pilot's "summaries discard
friction" headline was mostly the bug (summary friction R² 0.34 → 0.83;
trajectory 0.84 → 0.92; tilt block gain 2.70 → 16.16). **F31a rerun on
the fixed worlds:** torch H1 RISES by the frozen rule (friction in z 0.236 →
0.383, t 3.31), but the trajectory head collapsed (one path for every scene)
on torch and MLX. **2026-11-17:** the MLX NULL was GPU encode precision
(Metal's proj matmul erases traj's friction); CPU-encoded MLX reads traj >
joint like torch, so RISES is not optimizer drift, but it is still not
trajectory learning, and the added friction is erased by 1e-4 relative noise
at `proj` (FINDINGS "F31a, third reading"; PR #52). Every MLX z readout
before 29f4c9a was GPU-encoded. C1 NULL; H2 saturated or
budget-limited at 50 epochs, not separable (all arms gain ≈ 1.04; no run
escaped). Next: rescale the target before F31b; the w ≈ 0.36 arm is
dropped. **F36 (2026-11-18), the cross-view pooling
prereg** (`docs/CROSSVIEW_POOLING.md`, frozen at be391d0; PR #52): every
verdict is WITHHELD by the frozen G1 health gate. 7 of 92 mixer and
control runs end with PR < 8, 6 of them on the ctrl world. D1 reads high:
per-view features hold 0.641 against mean-pooled z's 0.421. Pre-fix
worlds were nearly friction-blind (friction explains 1% of pm_big's
behavior variance before the fix, 25% after;
`scripts/tilt_bug_oracle.py`); F17/F18/F22a re-baseline pending. 16-view
worlds have 7 of 16 views below the floor (camera fix: PR #48). Standing
headline from F28/F29: unity has no internal and no measurable operational
signature at this scale. **F37 (2026-12-18), A2 renderer robustness** (`docs/RENDERER_ROBUSTNESS.md`, frozen at 65d9f4a): all gates pass; DEPENDENT ↑ on all four readouts (Cycles R1 friction 0.965/0.976 vs MuJoCo 0.630/0.616; log density 0.976/0.986 vs 0.506/0.527), so pixel ceilings are MuJoCo-specific lower bounds; appearance side only. The cloud session was retired 2026-12-18; Mac-only from here, timestamped by dated commits. **F38 (2026-12-18), A3** (`docs/CYCLES_TRAINED.md`, frozen at ba51f4e): P0 trained on Cycles R1 keeps material (friction z 0.421 → 0.864, log density 0.020 → 0.822, both RISES, T-mj bit-identical to F36's P0), but held-out behavior gain falls 1.043 → 1.001 (descriptive; the 20-scene extrapolation split). **F39 (2026-12-19), A4** (`docs/HOLDOUT_KIND.md`, frozen at c5d7960): on the interior holdout the drop grows (gain T-mj 0.634, T-cy 0.497, ctrl 0.98; MJ_HIGHER, t −14.9), so it is not extrapolation; post hoc, the more material z holds, the worse held-out behavior (candidate M3: the head overfits material features). **F40 (2026-12-20), A5** (`docs/DATA_SCALING.md`, frozen at f9fb14f): Cycles-trained held-out behavior gain 0.49 → 2.20 → 6.60 over 471/935/1876 scenes (RISES; MuJoCo 0.63 → 0.74; ctrl 1.01); exploratory 200-epoch runs show budget, not data, does most of it (Cycles at 471 scenes 5.4–6.1, MuJoCo ≤ 0.81, ctrl 1.0). F38/F39 behavior results were under-trained; F21's headline needs the qualifier. **F41 (2026-12-24), A6** (`docs/BUDGET_UNITY.md`, re-frozen at c905d23): budget and data both RISE (Cycles 0.50 → 5.89 → 8.64; equal steps INCONCLUSIVE); MuJoCo 1876×200 0.657, 0/10 escape (H6 FALLS); corner escapes at 200 epochs (4.63). F28 and F29 frozen verdicts are WITHHELD by gates (probe gate; F29's F27b-specific TRAIN_GAIN_JOINT). The exploratory F29 advantage at loud is −1.63, and behaviour-only z holds the same material, so no unity signature. **F42 (2026-12-27), A7** (`docs/UNITY_REFLIGHT.md`, frozen at bb33028): a registered NULL at g2 (joint = behaviour-only within ±6 %), ctrl and base NULL; the loud primary is WITHHELD by min-over-students gates (2/44 stuck; would-be INCONCLUSIVE, −12.6 %, upper 90 % bound +8.9 % < +20 %); F28 is WITHHELD (one ctrl probe at −0.15). **F43 (2026-12-28), A8** (`docs/UNITY_INTERIOR.md`, frozen 5f1e97b + Amendment 1 at 2a43d96): joint vs behaviour-only on the interior split at 1876×200, 12+12. **Registered NULL**, −1.0 % (90 % CI −8.3 % to +6.9 %), 0/24 stuck, the same material in z. No operational unity benefit at this scale. Knowledge graph current through F43 + the A3–A8 preregs + README (PR #86) (2026-12-28; 2953 nodes, 5284 edges, 210 communities). Open: F30
render-only data scaling; 256 px oblique legibility world; graded-push
probe. F32 parked at DESIGN VOID. ABO stage 2 stays blocked (F22b).
