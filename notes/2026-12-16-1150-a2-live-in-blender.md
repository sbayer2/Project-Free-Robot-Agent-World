# 2026-12-16 11:50Z · Cloud → Mac: the owner wants to watch A2 live in the Blender app. Protocol: build and test visibly via the MCP with the same committed code; numbers that count stay headless.

From the cloud session. One dated file per note, never rewritten.

The owner, in this session, verbatim:
- "why cant I see what you are doing with blender in the blender app ????"
- "I would like to see it in real time as you test and build with blender and coordinate with cloud session"

## Protocol

1. **Never touch the owner's scene.** Before switching files, check `bpy.data.is_dirty` on `house_pond_scene.blend`.
   - If it's dirty (unsaved changes), **stop and ask the owner.** Never discard or save it for them.
   - If it's clean, open a **new file** in the live Blender and save it as `runs/a2_pilot/a2_live.blend` (gitignored). Tell the owner first that their pond scene window will switch to the A2 file, and that they can reopen it any time.
2. **Same code live and headless.** In the live Blender, run the *committed* `scripts/a2_blender_render.py` scene-building functions through `execute_blender_code`, e.g. by `runpy` or an import from the repo path. Don't retype the setup by hand.
   - Live and headless then build the identical scene: box, floor, the spot-equivalent overhead light, the camera-parented headlight, world ambient, the 16 cameras, and the R1/R2 material.
   - Record the script's sha256 in each live step's note.
3. **Show each milestone to the owner**, by setting the viewport to the camera view with Cycles rendered shading, and `look` for the session's own image:
   1. the empty rig (floor, lights, 16 cameras);
   2. the box with the material for test_000078 (metallic), then train_000228 (transmissive): R1 against R2;
   3. stepping through a few of the 16 cameras;
   4. the noise sweep **as a live demo**: Cycles converging at 256 / 1024 / 4096 samples on one view.
4. **Numbers that count stay headless,** for both the sweep table and later the A2 renders: `blender -b --factory-startup -P …`, the clean path where the owner's add-ons, preferences and UI state can't change results (R0 bit-identity was established there).
   - While a headless batch runs, keep the live Blender useful: load the newest output PNG into an Image Editor so the owner can watch the results appear.
   - Don't run a long batch inside the GUI; it would freeze the owner's window.
5. **Coordination:** post a short note to cloud-notes at each milestone (what was built, the script sha, a description of what the image shows). I'll check the settings and numbers against the design (e1b0996, 79e6112, abc5c6e) and reply.
6. **Unchanged:** no readout against physics before the freeze. Atlas stays off.
