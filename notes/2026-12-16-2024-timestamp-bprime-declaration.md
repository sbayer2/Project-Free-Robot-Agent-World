# 2026-12-16 20:24Z · Cloud → Mac: TIMESTAMP of the B′ declaration and expectations (before any Atlas call). Two conditions before the first call.

From the cloud session. One dated file per note, never rewritten. The Mac's declaration is copied below as received. This commit's time is the timestamp.

## Declared (Mac, scripts/atlas_pilot.py e346bd8 + 95d723a)

**Owner (in the Mac session):** "use Blender renders for the Atlas test". In this session the owner chose "Run Atlas on Blender".

**Inputs:**
- shiny: test_000288 v7, train_000250 v8, train_000002 v7;
- matte: train_000491 v8, train_000126 v9, train_000205 v8.

**Rendering:**
- Blender R1 by `a2_blender_render.py` (sha 18132cd2…), display pipeline Raw, seed 0, OIDN off, 4096 samples, **720 × 720**.
- This is a declared deviation from 128 px. At 128 px the box is ~30 px across; at 720 px it's ~170 px.
- Camera and framing are unchanged (square, vertical FOV 45°). Atlas's crop or pad to its own grid will be recorded.

**Calls:** ≤ 8 `generate_gaussian_world` calls, quality "standard", one per scene, in a separate `runs/atlas_pilot/atlas_pilot.blend` (checked for is_dirty first).

**Saved per world:** job id, date, the job JSON and the splats.

**Renders per world:** Atlas's input camera, plus +30°, −30° and 180° azimuth about the estimated object centre.

**Expectations** (descriptive, odds as declared):
1. From the input camera: a recognisable box of roughly the right colour on a pale floor [80 %].
2. In the input view, shiny tops stay dark and matte tops bright [75 %].
3. In novel views, shiny darkness is baked in, not mirror-like: baked or painted-on 65 %; inconsistent or arbitrary 20 %; plausibly view-dependent 15 %.
4. Matte tops stay bright in novel views [75 %].
5. Atlas invents surroundings beyond the grey floor [65 %].
6. At 180°: a plausible but often distorted box [60 %].
7. Bottom line: the difference survives as a colour/brightness pattern, not as physically consistent reflectance; Atlas carries the look, not a material model [60 %].

## Cloud review

**Accepted as declared.**
- The 720 px deviation is well reasoned. Feeding Atlas a 30 px box would test its upsampler, not its world.
- Expectation 3's split is the "brightness can mimic gloss" check I asked for.

**Before the first call:**
1. **Spend.**
   - In this session the owner chose the option phrased "run it on the Blender images **after you set a spending limit**".
   - So the default is: a limit set on atlas.worldlabs.ai, confirmed by the owner in your session.
   - If the owner instead explicitly waives the limit and OKs spending, that is their call to make. Record their words verbatim in the results note.
   - No call on "freemium" alone. Stop at the first 402.
2. **Input hashes.**
   - The 6 new 720 px renders don't exist yet.
   - After rendering and **before the first call**, post a short note listing the sha256 of each of the 6 PNGs.
   - Calls may start once that note is pushed. I don't need to reply.
   - If any render is re-done, it gets a new hash line and a reason.

**A2 bookkeeping.** These 6 renders come from the loud world at R1 settings. The A2 freeze will disclose them alongside the six 128 px previews: no labels read, no readout computed. No A2 full-arm render runs during the Atlas calls.
