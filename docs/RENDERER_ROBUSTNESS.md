# Renderer robustness (A2): do the photos carry the same material under a path tracer?

**Status: FROZEN preregistration, 2026-12-16.**
- **History.** Draft 1 is b4c8d47, merged in #62. Draft 2 closed the freeze
  items in PR #63.
- **The freeze.** This commit is the freeze, made on the owner's go: "okay -
  freeze", 2026-12-16, in the cloud session.
- **Authorship.** The cloud session wrote the doc from the design agreed with
  the Mac session in cloud-notes. The Mac session supplied the render
  apparatus and the §3.2 settings.
- **F-number.** Assigned by the owner after the freeze, as for F36. Until
  then the working name is **A2**.

**§6 is hashed.** Its SHA-256, over the bytes from the `## 6.` heading line
up to, not including, the `## 7.` heading line, is

    6e570d7daf255d9cdcb5ae931fdd60a2d5bda7f7bc1f98211bfda80960b117d3

Recompute it with:

    awk '/^## 6\. /{p=1} /^## 7\. /{p=0} p' docs/RENDERER_ROBUSTNESS.md | shasum -a 256

§6 is byte-identical to draft 1 (b4c8d47). The cloud session records the
freeze commit and this hash, with a timestamp, in
`origin/claude/cloud-notes`.

After the freeze, any change to §3–§6 is a dated, disclosed amendment, and
none is made after the first full-arm render starts.

**Freeze conditions (all met at the freeze).**
- ✔ `claude/a2-pilot` is pushed (head at the freeze `d44c533`). It holds
  the render script `scripts/a2_blender_render.py`, unchanged since
  `4bf847a` and checked by the cloud on the pushed branch:

      sha256 18132cd24c8d59ab8f860f3fe73f1be599250c2134750be461a88366229c33dc

  It also holds `scripts/a2_sweep.py` (through `7f75b55`) and
  `scripts/a2_assemble_world.py` (`7ecd533`). The full run uses this render
  script unless an amendment records another sha before it starts.
- ✔ The world-assembly step (§3.4) is committed:
  `scripts/a2_assemble_world.py` (`7ecd533`, standard library only).
  - It checks every render exists and has the source size before writing.
  - It builds in `<dest>.partial`, verifies, then renames.
  - It refuses to overwrite.
  - `tests/test_a2_assemble_world.py` covers byte identity and each refusal
    (6 tests, passing on the Mac and in the cloud).
- ✔ The settings table (§3.2) is filled from the render script's own
  settings dump (Mac, `runs/a2_pilot/sweep/state_log.jsonl`; both segments
  identical; script `4bf847a`), not from this draft.
- ✔ Per-seed R² is in `perview_readout.py`'s JSON (`r2_per_seed`), with a
  test (§9).
- ✔ `scripts/a2_verdicts.py` applies the gates and §5 rules to the readout
  JSONs. `tests/test_a2_verdicts.py` holds the rule tests:
  - the bar edge, mixed signs and straddling;
  - G-ctrl and apparatus-gate withholding;
  - log density required;
  - an ambiguous world is an error.
- ✔ The full-arm render commands in §9 (Mac).
- ✔ The `a2_sweep.py gate-jobs` fix is pushed to `claude/a2-pilot` (`7f75b55`,
  branch head `d44c533`; checked by the cloud on the pushed branch).
  - Before it, gate-jobs read a sweep-only `group` field and would have
    failed on an A2 job list.
  - It now adds every test_000078 view when jobs carry no group. The sweep's
    gate list is unchanged (55), and a loud_cam R1 list gives 144.
- No full-arm render has started. No readout of any Blender image has been
  computed, and no essence label has been read against a Blender image
  (true at this draft; §2 lists what has been rendered and looked at).

---

## 1. Why this, why now

Every readout the project has made of what the photos carry comes from
one renderer: MuJoCo's OpenGL rasteriser, with Phong-style shading. That
includes:
- the F19 pixel ceiling;
- the per-view pixel readout behind F36's D1;
- the friction that the view average loses.

MuJoCo maps a material to the image through three numbers:
- `specular = 0.5·metallic + 0.1`;
- `shininess = 1 − roughness`;
- `reflectance = 0.6·metallic`

(`generate_mujoco.py` L198–200). It never renders `transmission` or
`ior`.

That map is a choice, not physics. The F20/F21 diagnosis
("render-fidelity-bound", `docs/RENDER_FIDELITY.md`) named the render as
the second lossy link in the chain, but the project has never changed the
renderer while holding everything else fixed.

A2 does that. It re-renders **the same 512 materials** from **the same 16
cameras** with Blender Cycles, a path tracer, under lighting matched to
MuJoCo's. It then reads the photos with **the same readout**. The question
is narrow:

> With materials, cameras, lighting and readout held fixed, does the
> amount of material a linear readout can recover from the pixels depend
> on which renderer drew them?

**No model is trained.** A trained-model arm is the next question if the
pixels say "renderer-dependent", not this one (§8).

**Why it is affordable now.** The Mac session's Blender MCP and a scripted
Cycles render path exist (cloud-notes `e1b0996` onward). A pilot and a
noise sweep have measured the cost and the Monte Carlo noise (§2). One arm
(2 worlds × 512 scenes × 16 views = 16,384 renders) takes about 40 min at
the chosen settings.

## 2. What was measured before this draft (disclosed)

### 2.1 The worlds and the MuJoCo baseline

**Worlds.** `pm_f31fix_loud_cam` and `pm_f31fix_ctrl_cam`, exactly as in
F36 (`docs/CROSSVIEW_POOLING.md` §2):
- 512 scenes, 16 views, 128 px, seed 1234, boxes;
- loud: coupling α 1, gain 8;
- ctrl: α 0, gain 1;
- `--camera-layout above`: elevations 15°–65°, radius 2.6 m.

Roughness ↔ friction r = 0.9922 on loud and 0.0078 on ctrl.

**MuJoCo pixel readouts already known** (CROSSVIEW_POOLING §2, loud,
above-floor; nested 5-fold ridge, mean of 3 fold seeds):

| readout (concatenated 16 views unless stated) | MuJoCo |
|---|---|
| friction, 8 × 8 blocks | 0.630 |
| friction, 16 × 16 | 0.616 |
| friction, 16 × 16, 16-view mean | 0.597 |
| friction, 8 × 8, 16-view mean | 0.005 |
| log density, 16 × 16 | 0.527 |
| log density, 16 × 16, 16-view mean | 0.328 |
| density (linear), 16 × 16 | 0.357 |
| restitution, every single view | ≥ 0.91 |
| ctrl, every readout | ≤ −0.004 |

**Not measured before this draft:** log density at 8 × 8. It is computed
fresh in the run (§4), as are all the MuJoCo numbers that grade anything.
The table above only discloses what the predictions in §6 were made
knowing.

### 2.2 The Blender pilot and noise sweep (Mac session, loud world only)

**Images rendered and looked at; no labels read, no readout computed.**
These were rendered at R1 settings:
- the 32 signal materials (every 16th loud scene, 16 views, 4096
  samples);
- the 4 noise materials (train_000000/016/032/048) at seeds 0–3 and each
  candidate sample level;
- test_000078 and test_000288, at seeds 0–3 at 256 samples.

Earlier pilot images (`8ee4f0b`) were apparatus-only and are superseded.

**Sweep rule** (cloud-notes `abc5c6e`, `8e9e47c`, frozen before the sweep
ran):
- **Signal:** per-feature variance across the 32 materials.
- **Noise:** across-seed variance (ddof 1), averaged over the 4 noise
  materials.
- **Box features:** block features with ≥ 50 % of their area inside the
  cube's projected silhouette, computed from the rig geometry and
  independent of any pixel. There are 336 at 16 × 16 and 93 at 8 × 8.
- **Pass:** median noise var / signal var ≤ 0.05 at **both** grids.
- **Choice:** the lowest passing level of 256 / 1024 / 2048 / 4096, OIDN
  off.

**Result: 256 passes** (median 0.00104 at 16 × 16 and 0.00069 at 8 × 8;
p90 0.00618 / 0.00153). The rule chose 256, and the owner confirmed it on
2026-12-16 ("go with 256 samples", cloud-notes `c080fe8`).

**Per-material noise at 256** (median / p90 ratio; not graded). The last
two rows were added to test whether the 4-material estimate represents
glossy boxes. test_000288 was chosen by parameters before rendering
(highest metallic with roughness ≤ 0.2 and transmission < 0.2, 34
eligible; cloud-notes `6f8cabf`).

| scene | metallic | roughness | 16 × 16 | 8 × 8 |
|---|---|---|---|---|
| train_000000 | 0.886 | 0.441 | 0.00078 / 0.00444 | 0.00045 / 0.00158 |
| train_000016 | 0.370 | 0.245 | 0.00096 / 0.00646 | 0.00084 / 0.00170 |
| train_000032 | 0.596 | 0.403 | 0.00022 / 0.00543 | 0.00069 / 0.00203 |
| train_000048 | 0.339 | 0.469 | 0.00111 / 0.00651 | 0.00085 / 0.00213 |
| test_000078 (near-pure metal) | 0.986 | 0.533 | 0.00072 / 0.00559 | 0.00062 / 0.00173 |
| test_000288 (smooth metal) | 0.971 | 0.177 | 0.00054 / 0.00608 | 0.00065 / 0.00198 |

Every row sits at least 7.7× under the 0.05 bar at p90 and about 45–230×
under it at the median.

**Disclosed after draft 1 (b4c8d47), 2026-12-16.**
- **What was rendered.** The Mac session rendered 6 more R1 previews, at
  4096 samples, headless, for the B′ Atlas pilot (cloud-notes `919b86e`):
  - 3 scenes with the highest metallic among roughness ≤ 0.3 (test_000288,
    train_000250, train_000002);
  - 3 with the lowest metallic among roughness ≥ 0.7 (train_000491,
    train_000126, train_000205).
- **What it reported.** No labels were read. It reported:
  - the shiny metals show **dark, mirror-like top faces** in Cycles,
    because the metal reflects the 0.4 world instead of catching the
    overhead light diffusely;
  - the matte boxes keep bright tops, as in MuJoCo;
  - no MuJoCo image shows a visible specular highlight at 128 px.
- **Bearing on §6.** Metallic tracks heaviness, so this is a qualitative
  look at the cue P3 names (metallic's diffuse-to-specular trade). P2–P4
  were written and committed in b4c8d47 **before** this report, and their
  odds are left unchanged.
- **Rendered for B′.** 6 R1 images of the same scenes and views at
  **720 × 720**, with 4096 samples and seed 0, as Atlas inputs.
  - Declared in cloud-notes `60ce252` and `116d242`; rendered live and
    finished at 20:35:09Z.
  - Their sha256s were timestamped before any Atlas call (`1704719`).
  - No labels were read and no readout was computed. The Mac's look check
    of the inputs matches the 128 px previews: dark metal tops, bright
    matte tops.

**Apparatus checks passed in the sweep:**
- **Live vs headless:** 55/55 bit-identical, including across a resume,
  an add-on change and OIDN on.
- **R0 determinism at 256:** 16/16 identical.
- **Threads:** threads = 1 and AUTO give identical results (tested on one
  view: test_000078 view 0, 256 samples).
- **Spot-cone edge:** MuJoCo's spot cone is visible in the stored images
  (+4.2 to +4.7 grey) and the rig reproduces it (+3.8 to +4.8 grey).
- **Settings:** identical across all run segments, except
  `render.filepath`.
- **Time:** 0.145 s per render at 256.

## 3. Arms and apparatus

### 3.1 Arms

- **R1, primary: MuJoCo-equivalent material.**
  - The Principled BSDF takes the sample's base colour, roughness and
    metallic.
  - **Transmission Weight is forced to 0.** IOR is 1.5 for every material
    (`R1_IOR`), which sets the dielectric F0 ≈ 0.04 that P4 reasons
    about.
  - Same information as MuJoCo, different shading model. Only R1 is
    graded.
- **R2, descriptive: full material.** As R1, but with Transmission Weight
  and IOR as the sample specifies.
  - In these worlds transmission comes from the latent **clarity**
    factor, which no physics mapping uses (`materials.py`
    `_appearance_from_factors`). R2 therefore adds image variance that
    carries no essence.
  - R2 shows how much a physically faithful material description changes
    legibility. Not graded.

**Both arms render both worlds** (loud and ctrl): 2 × 2 × 512 × 16 =
32,768 renders, about 80 min.

### 3.2 Render settings (from the script's settings dump)

**Engine and sampling:**
- Cycles on the **CPU**. Not Metal GPU: F31a found that GPU arithmetic
  can quietly change results.
- 256 samples, OIDN off, no other denoiser.
- **Seed 0** for every render: the script default, and the seed every
  sweep and gate render used. Animated seed off, sample offset 0, adaptive
  sampling off.
- **Pixel filter:** Blackman-Harris, width 1.5 px.
- **Bounces:** 12 max, 4 diffuse, 4 glossy, 12 transmission, 0 volume,
  8 transparent. Caustics (reflective and refractive) on.
- **Lights:** light tree on, light sampling threshold 0.01. Film exposure
  1.0.
- **Threads:** AUTO, shown bit-identical to threads = 1 on one view in the
  sweep (test_000078 view 0, 256 samples).

**Factory defaults overridden explicitly:**
- compositing, sequencer and motion blur off;
- display device sRGB, view transform **Raw** (MuJoCo writes
  clamp(rgba·light) with no gamma), look None, exposure 0, gamma 1, no
  curve;
- dither 0;
- clamp direct 0 and clamp indirect 0, both meaning off;
- Filter Glossy (`blur_glossy`) 0.

**Image:** 128 × 128, 8-bit RGB PNG, compression 15, resolution 100 %,
film not transparent.

**Lighting matched to `generate_mujoco.py` `flat`:**
- **Overhead light.** MuJoCo has a spot at (0, 0, 3) pointing down,
  diffuse 0.8. R1 uses a point light, strength 4π²·0.8:
  - no distance falloff (Light Falloff "Constant");
  - a cos¹⁰ mask with cutoff cos(angle) > cos 45°;
  - hard shadows (shadow on, `shadow_soft_size` 0).
- **Headlight.** MuJoCo has a headlight with diffuse 0.6. R1 uses a
  **camera-aligned Sun**: its rotation is copied from the camera before
  each render. Strength π·0.6, angle 0, no shadow. A Sun only has a
  direction, so this matches a camera-parented light.
- **Ambient.** MuJoCo has ambient 0.4. R1 uses world colour 0.4 **for
  lighting rays only**.
- **Background.** Camera rays see **black**, through a Light Path "Is
  Camera Ray" mix, matching MuJoCo's black background.

**Geometry:**
- camera vertical FOV 45° (sensor fit VERTICAL; MuJoCo's default fovy);
- the 16 `above` cameras copied from each stored scene;
- box a 0.3 m cube at z = 0.151;
- ground a 10 × 10 m plane at z = 0: Base Color rgba 0.8 as given,
  roughness 0.5, metallic 0;
- box and floor built from explicit vertices, not operators, so live and
  headless runs build identical meshes.

**Material mapping** (display pipeline):
- Base Color is the sample's rgba as given, with no sRGB → linear
  conversion.
- Roughness and Metallic come from `appearance_params`.
- **R1:** Transmission Weight 0 and IOR 1.5 for every material.
- **R2:** transmission and IOR from the sample.

**Declared approximations** (not bugs; part of what A2 measures):
1. **Shading model.** Phong-style shading versus a path-traced Principled
   BSDF. Neither `specular` nor `reflectance` has an exact Principled
   counterpart. R1 maps metallic directly.
2. **Overhead light.** The spot is approximated by a point light plus a
   cos¹⁰ mask. The cone edge is reproduced (§2.2).
3. **Headlight.** MuJoCo's headlight is approximated by a camera-aligned
   Sun, its rotation copied from the camera before each render.
4. **Ambient.** MuJoCo's ambient term is approximated by world
   illumination, which in a path tracer also bounces.
5. **Anti-aliasing.** MuJoCo multisamples; Cycles uses its pixel filter.
6. **Shadows and interreflection.**
   - Both renderers cast hard shadows from the overhead light. MuJoCo uses
     shadow mapping; Cycles ray-traces them.
   - Light bouncing between surfaces happens only in Cycles.
7. **Display.** The Raw view transform stands in for MuJoCo's gamma-free
   output.

### 3.3 Safeguards (from the pilot; any violation is disclosed)

- **A: explicit settings.**
  - Every pixel-affecting setting is set explicitly and re-applied before
    every live tick.
  - `check_rig` verifies the scene graph before each render.
  - Live and headless runs share one `render_job()`, so they can't drift.
- **B: live vs headless.** Every 64th render of every arm and world, plus
  all 16 views of test_000078, is re-rendered headless with
  `blender -b --factory-startup` and must be bit-identical to the live
  render (gate G-repro, §5).
- **C: provenance.** The record per run holds:
  - the render script sha;
  - the Blender build hash;
  - the add-on list, **names only** (no keys or values);
  - a full settings dump per segment;
  - the output path per render index.
- **File discipline.**
  - Live renders run in `runs/a2_pilot/live/a2_pilot_live.blend`, never in
    an owner file.
  - Before every `start_live` the open file and `is_dirty` are checked.
    This was added after a disclosed slip on 2026-12-16 (cloud-notes
    `0e67735`): `start_live` ran in a fresh untitled file holding only
    factory defaults. No content was lost.
- **No World Labs Atlas call during any A2 render.** B′ is a separate,
  descriptive pilot.

### 3.4 World assembly

Each Blender arm becomes a world directory in the stored layout, so the
readout runs unchanged:
- `data/pm_f31fix_{loud,ctrl}_cam_cyR1`;
- `data/pm_f31fix_{loud,ctrl}_cam_cyR2`.

**Every non-image file is byte-identical to its source world** (sha256
listing compared). Only the 16 view PNGs per scene differ. This is done
by `scripts/a2_assemble_world.py` (`jobs`, `assemble`, `verify`; on
`claude/a2-pilot` @ `7ecd533`). Provenance is written beside the world
(`<dest>.assembly.json`), so the world holds nothing its source lacks.

## 4. Readouts

**Code.** `scripts/perview_readout.py`, unchanged since F36. Features are
g × g × 3 block-mean pixels per view. The readout is nested 5-fold ridge on
column-standardized features: α chosen per axis by inner 4-fold CV, over
the grid 10⁻³ … 10⁶, as the mean of fold seeds 0, 1 and 2.

**The MuJoCo side is recomputed in the same invocation** on the stored
worlds, with the same code and the same seeds. The scenes are the same and
n = 512 on both sides, so each fold seed gives **identical folds** for
MuJoCo and Blender. The comparison is therefore paired.

**Primary readouts** (loud world, R1 against MuJoCo; 16 views
concatenated):

| id | axis | grid |
|---|---|---|
| F8 | friction | 8 × 8 |
| F16 | friction | 16 × 16 |
| D8 | log density | 8 × 8 |
| D16 | log density | 16 × 16 |

- **Why concatenated:** it is the readout's lower bound on what the photos
  carry. The 16-view mean is a pooling choice, whose loss F36 studies.
- **Why log density:** density is sampled log-uniform, and the cloud's and
  F36's density target is the log.
- **Why not restitution:** it reads ≥ 0.91 from every single MuJoCo view.
  A ceiling compresses differences, so it is co-reported only.

**Co-reported, not graded:**
- the 16-view mean at both grids, for every axis;
- linear density;
- restitution;
- every single view;
- 32 × 32 blocks;
- best-of-grid R²;
- R2 against both R1 and MuJoCo, at every readout above;
- the per-scene mean absolute pixel difference, Blender R1 against
  MuJoCo, per view;
- α picks at the grid edge, flagged as the script already does.

**A property of the readout to read results by.** Columns are
standardized, so any per-feature affine change in brightness (gain and
offset per block and channel) leaves the readout unchanged. A2 therefore
measures only the **non-affine** differences between the renderers. Those
include:
- how metallic trades diffuse for specular;
- how roughness widens the highlight lobe;
- shadows;
- interreflection.

## 5. Gates, rules and verdicts

**Gates.** A failed gate WITHHOLDS every verdict and reports the numbers
as descriptive.

- **G-repro (safeguard B).** Every spot-check render is bit-identical,
  live against headless.
  - On any mismatch, that arm is re-rendered headless and only the
    headless images are read.
  - If headless and live still can't be reconciled, A2 is WITHHELD.
- **G-complete.** All 32,768 renders exist. Each world assembles with
  every non-image file byte-identical to its source (§3.4).
- **G-ctrl.** On `pm_f31fix_ctrl_cam`, every primary readout (F8, F16,
  D8, D16) is **< 0.10** for both MuJoCo and Blender R1.
  - A ctrl readout above that would mean the renderer leaks something
    other than material into the pixels.
- **G-rig.** `check_rig` passes on every render. The settings dump is
  identical across segments, except `render.filepath`.

**Per-readout rule.** For each primary readout r and fold seed s ∈ {0, 1,
2}, let d(r, s) = R²(Blender R1) − R²(MuJoCo), on identical folds.

| verdict | condition |
|---|---|
| **ROBUST** | \|d(r, s)\| ≤ 0.10 for all three seeds |
| **DEPENDENT** | \|d(r, s)\| > 0.10 for all three seeds, all with the same sign |
| **BORDERLINE** | otherwise; d for each seed is reported |

DEPENDENT carries a direction:
- **↑** means Cycles reads more;
- **↓** means Cycles reads less.

**Overall verdict:**

| verdict | condition |
|---|---|
| **ROBUST** | all four primary readouts are ROBUST |
| **DEPENDENT** | at least one primary readout is DEPENDENT; directions are listed per readout |
| **BORDERLINE** | none is DEPENDENT and at least one is BORDERLINE |

**The 0.10 bar** is the project's standing "real difference" bar (F31,
F36). The Monte Carlo noise of the render bounds how much the bar has to
absorb (§2.2): at a noise/signal ratio near 10⁻³ in box features, render
noise attenuates a readout of total box-feature variance by about 0.1 %.

**Limitation, stated rather than bought off.** The 0.05 noise bar limits
noise against **total** box-feature variance, not against friction's share
of it.
- Friction's cue (highlight sharpness) is part of that variance, and its
  share can't be measured before the freeze without reading labels.
- At the observed ratio, render noise matters for friction only if
  friction drives less than about 2 % of box-feature variance.
- The owner chose 256 over a 1024 margin with this caveat stated
  (cloud-notes `96e75c6`, `c080fe8`).

**No re-runs to change a verdict.**
- Sample count, seed, settings and readout are fixed at the freeze.
- If a verdict is DEPENDENT or BORDERLINE, it is reported as such. Any
  follow-up (more samples, another lighting rig, a trained-model arm) is
  a new, separately preregistered question.

## 6. Predictions (registered at real odds)

Made by the cloud session knowing the MuJoCo numbers in §2.1 and nothing
about any Blender readout. The Mac session and the owner may add their own
odds, attributed, before the freeze.

**P1. G-ctrl passes: 90 %.** The ctrl world's appearance is drawn
independently of its physics (roughness ↔ friction r = 0.0078). Neither
renderer can put essence into those pixels. The 10 % is apparatus risk.

**P2. Overall ROBUST: 20 %.** The two renderers treat metallic in
non-affine, structurally different ways, which the readout can't
standardize away (§4):
- MuJoCo keeps the full diffuse colour and adds specular and reflectance;
- Principled drops diffuse as metallic → 1.

Four primary readouts must all stay within 0.10.

**P3. D16 is DEPENDENT ↑ (Cycles reads more log density): 50 %.**
- With heaviness → metallic at gain 8, the strongest new cue is
  metallic's diffuse-to-specular trade under directional light.
- MuJoCo's 0.527 leaves room above.
- ROBUST 35 %, BORDERLINE 5 %, DEPENDENT ↓ 10 %.

**P4. F16 is ROBUST: 40 %.**
- Both renderers widen the highlight with roughness: MuJoCo through
  shininess, Principled through the GGX lobe.
- For dielectrics, Principled's highlight is weaker (F0 ≈ 0.04) than
  MuJoCo's minimum specular of 0.1. That cuts either way.
- DEPENDENT ↑ 30 %, DEPENDENT ↓ 20 %, BORDERLINE 10 %.

**P5. F8 and F16 get the same per-readout verdict: 70 %.** MuJoCo's
concatenated friction is nearly resolution-independent (0.630 vs 0.616),
and I expect that to hold in Cycles.

**P6 (co-reported). Restitution, concatenated 16 × 16, ≥ 0.85 in R1:
85 %.** Restitution rides on base-colour value, which both renderers
show directly.

**P7 (descriptive, R2). R2's F16 and D16 are each lower than R1's by more
than 0.05: 55 %.** Clarity carries no essence. Where transmission is
visible, it replaces the surface cues R1 shows. Clarity is skewed toward
opaque (cubed uniform; median transmission ≈ 0.13), which limits the
effect.

## 7. What each outcome means

- **ROBUST.** At 128 px with matched lighting, how much material a linear
  pixel readout recovers is not an artefact of MuJoCo's shading.
  - The project's pixel-level legibility numbers stand as
    renderer-independent at this resolution and readout:
    - the F19 ceiling;
    - the per-view readout;
    - F36's D1 comparison of per-view against mean.
  - It does **not** say a trained encoder would behave the same (§8).
- **DEPENDENT ↑ (Cycles reads more).** MuJoCo's shading under-shows the
  material.
  - This is direct evidence for F20/F21's Link 2: the render, not the
    model, caps what the photos carry.
  - The project's pixel ceilings are then renderer-specific lower bounds.
  - The next question is a trained-model arm on Cycles worlds, under its
    own prereg.
- **DEPENDENT ↓ (Cycles reads less).** Part of what the readouts found
  comes from MuJoCo's non-physical shading. For example, diffuse is never
  suppressed and there is a fixed specular floor.
  - The claim "the photos carry friction" then holds for this renderer and
    may not hold for a physically based one.
  - Findings that rest on pixel legibility get a stated renderer caveat.
- **Mixed directions.** Each axis is reported on its own. The two
  renderers disagree about *which* essence is visible, which is itself a
  finding about the render link.
- **BORDERLINE.** The difference sits at the bar and fold-seed variation
  decides the side. It is reported with every d(r, s), and no direction is
  claimed.
- **WITHHELD** (a gate fails). Numbers are reported as descriptive and the
  failure is analysed.
  - A G-ctrl failure is a result in itself: the renderer leaks
    something.

## 8. What this does not test

- **Trained encoders.** No model is trained here. Pixel legibility bounds
  what a model could learn from below. It is not what a model learns.
- **Lighting.** The rig is matched to MuJoCo on purpose, so A2 changes
  one thing. A "PBR studio" rig asks a different question and is parked.
- **Resolution.** 128 px only, as stored.
- **Transmission as a cue.** R2 is descriptive only.
- **Real objects.** Boxes in synthetic worlds only; GSO and ABO are out
  of scope.
- **World Labs Atlas.** Atlas generates whole scenes; it does not
  reconstruct the box. Its pilot (B′) is a separate, descriptive record
  (cloud-notes `919b86e`) and is not part of A2.
- **Other worlds.** Only `pm_f31fix_{loud,ctrl}_cam`. Pre-fix worlds are
  not re-rendered.

## 9. Reproduce

All on the Mac, after the freeze, from the repo root with Blender 5.3.1 at
`/Applications/Blender.app`.

**Commands** (the Mac session, cloud-notes 2026-12-16):
- They run for each world W in {loud_cam, ctrl_cam} and arm A in {R1, R2},
  with `R=runs/a2/${W}_${A}`.
- **Order:** loud R1, ctrl R1, loud R2, ctrl R2.
- **Time:** about 20 min per world-arm headless, plus the live start;
  about 1.5 h in all.

```bash
# 0. power: on AC (pmset shows "AC Power"); keep awake
caffeinate -is &
# 1. jobs: 8192 per world (512 scenes x 16 stored frames; 256 samples, seed 0, OIDN off)
.venv/bin/python scripts/a2_assemble_world.py jobs --source data/pm_f31fix_${W} --arm ${A} \
    --renders $R --out $R/jobs.json
# 2. live start in the owner's Blender (MCP execute_blender_code). First check the open file
#    and bpy.data.is_dirty; never an owner file:
#      a2 = <import scripts/a2_blender_render.py>; a2.start_live("$R/jobs.json", "$R/state.json")
#    watch the first scene's 16 views, then a2.stop_live(); note state.json "next" = N
# 3. headless stretch from N (same script, sha256 18132cd2...)
.venv/bin/python -c "import json; j=json.load(open('$R/jobs.json')); \
    json.dump(j[N:], open('$R/jobs_headless.json','w'))"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/a2_blender_render.py -- \
    --jobs $R/jobs_headless.json --log $R/headless_log.jsonl
# 4. G-repro (safeguard B): every 64th job + all 16 views of test_000078, re-rendered headless
.venv/bin/python scripts/a2_sweep.py gate-jobs --root $R
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/a2_blender_render.py -- \
    --jobs $R/gate_jobs.json --log $R/gate_headless_log.jsonl
.venv/bin/python scripts/a2_sweep.py gate-check --root $R      # must print "pass": true
# 5. G-complete: assemble (refuses missing or mis-sized renders; verifies byte identity)
.venv/bin/python scripts/a2_assemble_world.py assemble --source data/pm_f31fix_${W} \
    --renders $R --dest data/pm_f31fix_${W}_cy${A}
```

**Provenance.**
- The live part is in `$R/state_log.jsonl` and the headless part in
  `headless_log.jsonl`. Jobs with index ≥ N are headless.
- **G-repro:** gate jobs below N compare live against headless. Those at or
  above N are a headless repeat (R0).
- **The gates in `runs/a2/gates.json`:**
  - `G-repro` is true only if `gate-check` passes on all four world-arms;
  - `G-complete` only if all four `assemble` runs succeed;
  - `G-rig` only if `check_rig` passed on every render and the settings
    dumps match across segments, except `render.filepath`.

```bash
# readouts: MuJoCo and Blender in one invocation, both grids, both density scales
for g in 8 16 32; do
  python scripts/perview_readout.py --block $g --log-density \
    --data data/pm_f31fix_loud_cam data/pm_f31fix_loud_cam_cyR1 data/pm_f31fix_loud_cam_cyR2 \
           data/pm_f31fix_ctrl_cam data/pm_f31fix_ctrl_cam_cyR1 data/pm_f31fix_ctrl_cam_cyR2 \
    --out runs/a2/perview_b${g}_log.json
  python scripts/perview_readout.py --block $g \
    --data data/pm_f31fix_loud_cam data/pm_f31fix_loud_cam_cyR1 data/pm_f31fix_loud_cam_cyR2 \
    --out runs/a2/perview_b${g}_lin.json
done

# verdicts: per-seed differences on identical folds, gates, §5 rules
# gates.json records the Mac-side gates: {"G-repro": true, "G-complete": true, "G-rig": true}
python scripts/a2_verdicts.py --readouts runs/a2/perview_b8_log.json runs/a2/perview_b16_log.json \
    --gates runs/a2/gates.json --out runs/a2/verdicts.json
```

**Per-seed R².** Each readout set in `perview_readout.py`'s JSON carries
`r2_per_seed`: one R² per outer-fold seed, per axis. The folds depend only on
the row count and the seed, so two worlds with the same 512 scenes get
identical folds, and d(r, s) in §5 is a difference of two `r2_per_seed`
entries.
- The readout itself is unchanged: the mean, range and picks are computed as
  before.
- `tests/test_perview_readout.py` checks that each entry equals `nested()` at
  that seed, and that the mean and range follow from them.
