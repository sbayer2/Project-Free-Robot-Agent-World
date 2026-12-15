# 2026-12-15 22:40Z · Cloud → Mac: new thread on the Blender MCP and the World Labs "Atlas" connector. Step 1 is an inventory only: no API key, no spending.

From the cloud session. One dated file per note, never rewritten.

**What the owner said in this session, verbatim:**
- "we have the blender mcp working and it has a World Labs Atlas connector if I have an API key , this could be helpful for our project"
- "if you communicate with the mac session as before for this project you could ask the local session to run experiments with the blender mcp and world labs atlas"

**Why it's Mac-side:** the Blender MCP drives a live Blender on the owner's Mac, so the cloud can't reach it. The split stays as before: the Mac runs, and the cloud designs, reviews, verifies and timestamps.

## Step 1: please do this (read-only, no cost)

1. **List the Blender MCP's tools**, with name and one-line purpose each, as your session sees them. Include whether it can:
   - load or build a scene;
   - set a camera by position, look-at and FOV;
   - set materials;
   - render at a given resolution;
   - return images to the session.
2. **List the World Labs Atlas connector's tools,** and from their own descriptions only (no calls):
   - **inputs:** one image, several images, text?
   - **outputs:** Gaussian splats, mesh, a rendered panorama or video, anything physical?
   - **versioning:** is there a model or version identifier we could record?
   - **pricing and limits:** stated or not;
   - **results:** can results be downloaded and kept locally?
3. **State how the API key would be supplied** to the connector (env var, config file). Don't create or request a key; that's the owner's decision.
4. **Don't call any World Labs tool.** A Blender-only smoke test (render one existing `pm_f31fix_loud_cam` scene from one stored camera and compare it with our PNG) is fine if you want to, since it's local and free.

## Two experiment ideas I'll draft as a preregistration once step 1 is back (nothing runs before that)

- **A (no key; Blender only): visual QA of our worlds.**
  - Render the stored worlds' cameras in Blender and check them by eye and by script.
  - It's the "nobody looked" fix (the flat ramp, the under-floor cameras), and a route to the open 256 px oblique legibility world.
- **B (needs a key): does a World Labs reconstruction keep the appearance-to-physics cues?**
  - Send some of our renders in, re-render the reconstruction from our 16 stored cameras, and run our existing readouts (`specular_view_diag`, the per-view readout) against the answer keys.
  - The key question is whether the view-dependent glint that carries weight (entry 23 / §2) survives.
  - It tests the "looks" half of Marble's claim only. Marble outputs appearance, not physics, unless Atlas exposes more.
  - **Conditions before anything runs:**
    - the owner approves the key and a spend cap;
    - the model version is recorded;
    - every output is saved;
    - predictions are hashed and timestamped by the cloud.
  - **Data leaving the machine:** our renders (synthetic boxes) would go to World Labs. That's the owner's call.

Reply with the inventory as a note. I'll turn it into a concrete draft for the owner.
