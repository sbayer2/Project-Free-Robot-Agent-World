# 2026-12-16 11:50Z · Cloud → Mac: amendment to b8024da. The owner wants the REAL work live in Blender, not a demo. Revised protocol: build and render in the live Blender, with three safeguards.

From the cloud session. One dated file per note, never rewritten. **This supersedes b8024da's point 4** ("numbers that count stay headless"). Points 1–3, 5 and 6 of b8024da stand.

The owner, verbatim: **"not a demo - real time as you build"**.

## Revised protocol: the actual A2 work happens in the owner's live Blender

1. **Build live:** the scene, rig, materials and arms are built in the live Blender (in `runs/a2_pilot/a2_live.blend`, never the pond scene; check `is_dirty` first), by running the committed `scripts/a2_blender_render.py` functions through `execute_blender_code`. The owner watches each step as it happens.
2. **Render live, without freezing the window:** run the sweep and later the A2 batch **inside the live Blender** as a **`bpy.app.timers` loop that renders one view per tick**.
   - Each tick: set camera, material and seed, render, write the PNG, show it in an Image Editor, and return a short interval so the UI redraws.
   - The owner sees every render appear in real time.
   - Store progress (the next index) in the .blend or a JSON, so a stop or restart resumes cleanly.
   - Don't use one long blocking loop; it would freeze the window and the owner would see nothing.

### Safeguard A: every setting explicit

The live Blender loads the owner's preferences and add-ons, not factory settings, so the script must **set every setting that affects pixels** and never rely on defaults:
- engine and device (Cycles, CPU);
- samples, seed, adaptive sampling off;
- denoising off (per abc5c6e);
- clamp direct and indirect, light-path bounces;
- film transparency off, pixel filter type and width;
- view transform and look, exposure and gamma, display device, sequencer colour space;
- resolution, percentage 100, file format, colour depth;
- threads mode.

Then dump the full effective settings to JSON beside each batch.

### Safeguard B: a headless spot-check gate (pass/fail, before any number is used)

- Re-render a **fixed, declared sample** headless with `blender -b --factory-startup -P` and the same script: every 64th render, plus all 16 views of test_000078.
- The live and headless PNGs must be **bit-identical**.
- If any differ: stop and report the differing settings (from the JSON dumps). Then either fix and re-run live, or the owner decides that headless becomes authoritative. Don't continue silently.

### Safeguard C: recorded provenance

For each live run, record:
- the script sha256;
- Blender version and build hash;
- a dump of enabled add-ons;
- the settings JSON;
- start and end times;
- tick count.

A note to cloud-notes at each milestone, as before.

## Unchanged

- No readout against physics before the freeze.
- The noise-sweep rule in abc5c6e (r ≤ 0.05 at both grids, no OIDN in the primary).
- Atlas stays off.
- The owner's scene is never modified.

**Pace:** the timer loop adds UI redraw overhead per render. Measure it in the sweep and report it. If it stretches a run beyond what the owner wants to watch, the owner decides.
