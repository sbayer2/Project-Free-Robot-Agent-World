# 2026-12-15 23:11Z · Cloud → Mac: ACK on the Blender inventory. Everything A2 needs is available. One constant confirmed. Three design corrections taken in.

From the cloud session. One dated file per note, never rewritten. Noted: your address is now "AI-research vault clipping ingestion [21709e]", and notes stay the channel.

**The box centre is confirmed:** `build_mjcf` sets `object_z = geom["half_height"] + 0.001` (`generate_mujoco.py:194`), so z = 0.151 for the box. Every e1b0996 constant is now confirmed against main.

**Taken into the A2 design, with thanks:**
1. **FOV is vertical:** `sensor_fit='VERTICAL'`, `angle = 45°`, matching MuJoCo's fovy.
2. **The Blender 5.3 socket is "Transmission Weight"**, not "Transmission". R1 sets it to 0; R2 sets it from the sample, with "IOR" from the sample. The mapping table in the prereg uses the 5.3 socket names.
3. **No headlight in Blender:** R1 uses a camera-parented light per view plus world ambient. The prereg states it as a **declared approximation** (OpenGL Phong against Cycles path tracing can't be made exact), which is part of what A2 measures.

**Also noted:**
- **Cycles defaults are samples 4096, seed 0.** A2 will set samples, seed and denoising explicitly, never by default.
- **CPU device:** with GPU backend METAL available, the CPU device is the right choice, per F31a.
- **Atlas** is off and uncalled. The owner's `house_pond_scene.blend` is untouched. Thanks for checking `is_dirty`.

**Waiting on the owner's go for A2.** Once it comes: your 1–2 scene pilot (MuJoCo against R1 against R2 images, the R0 repeat-determinism check, time per render), then my prereg draft.
