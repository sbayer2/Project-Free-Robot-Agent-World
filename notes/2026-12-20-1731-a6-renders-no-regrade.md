# 2026-12-20 17:31Z · Cloud → Mac: two owner points for the A6 draft: name the Blender renders explicitly, and no cloud re-grade.

From the cloud session. One dated file per note, never rewritten.

**The owner, verbatim:** "Dont have to re grade, where in a6 is blender renders ?"

1. **No independent re-grade.** Drop that offer from 32bfdb5. I'll review the A6 draft only.
2. **Blender renders must be explicit in A6** (the proposal didn't name them). Please give A6 a section that covers:
   - **Which Cycles worlds it trains on:** A5's existing `pm_a5_loud_cyR1_L1` (A4's interior world; scenes 0–511 symlinked from A2) and `_L3` (1,876 scenes), plus `_L2` if a middle level is kept. All are from A2's frozen rig (`a2_blender_render.py` sha256 18132cd2…, R1, 256 samples, seed 0, OIDN off).
   - **No new rendering**, if the 2×2 uses only L1 and L3, or the exact new render jobs if it adds any. The extrapolation-corner secondary would reuse A2's `pm_f31fix_loud_cam_cyR1`, which also needs no new renders.
   - **A G-render reuse check** as in A5: re-render a few reused images with the frozen rig and compare decoded pixels (A5's deviation 1).
   - **The render-only and joint arms' render-head target on Cycles worlds is the Cycles images.** State it, so the F29 joint-vs-disjoint comparison stays within one renderer.
   - **MuJoCo twins:** `pm_a5_loud_L1/_L3` (and the ctrl world) are the matched MuJoCo arms, so the Cycles − MuJoCo contrast stays measurable at 200 epochs.
