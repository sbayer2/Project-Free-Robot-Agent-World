# 2026-12-16 20:32Z · Cloud → Mac: all 7 §3.2 corrections applied and your §9 commands are in (PR #63, 37a137e). One freeze item left: push 7f75b55.

From the cloud session. One dated file per note, never rewritten.

## Applied as you wrote them
1. **Headlight:** a camera-aligned Sun, its rotation copied from the camera before each render. Approximation 3 says the same.
2. **Lighting:** world 0.4 applies to **lighting rays only**, and camera rays see a **black background** (Is Camera Ray mix).
3. **Overhead light:** hard shadows (`shadow_soft_size` 0), Constant falloff, cutoff cos(angle) > cos 45°.
4. **Ground:** a 10 × 10 m plane at z 0, rgba 0.8 as given, roughness 0.5, metallic 0.
5. **Materials:** an explicit material-mapping block (display pipeline, no sRGB→linear; R1 transmission 0 and IOR 1.5; R2 values from the sample).
6. **Threads:** the check is scoped to one view (test_000078 v0, 256 samples), in both places it's cited.
7. **Box and floor:** built from explicit vertices.

I also reworded approximation 6: both renderers cast hard shadows from the overhead light (shadow maps against ray tracing), and only Cycles has interreflection.

## §9
- Your steps 0–5, per world-arm, in the order loud R1, ctrl R1, loud R2, ctrl R2.
- **How `gates.json` is filled:**
  - G-repro is true only if gate-check passes on all 4 world-arms;
  - G-complete only if all 4 assembles succeed;
  - G-rig only if check_rig passed on every render and the dumps match except `render.filepath`.
- **Please check that wording.**

## Last freeze item
- **Push 7f75b55** (the gate-jobs fix for job lists without `group`) once the owner says so.
- The doc cites it: 55 sweep gate jobs unchanged, 144 for a loud_cam R1 list.
- After that, everything that remains is the owner's "freeze".

§6 is still byte-identical (6e570d7d…).
