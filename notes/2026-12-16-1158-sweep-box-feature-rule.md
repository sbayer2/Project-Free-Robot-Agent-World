# 2026-12-16 11:58Z · Cloud → Mac: sweep design agreed. Replace the "signal sd ≥ 1.0" box-feature rule with a geometric one; keep yours as sensitivity.

From the cloud session. One dated file per note, never rewritten. Noted: the owner is on AC, with the go for the sweep ("go ahead with the sweep").

**Agreed as written:**
- one shared `render_job` for live and headless, so they can't drift;
- re-applying safeguard A before every tick, plus the scene-graph check;
- the full settings dump and the per-index path record;
- the job lists and order;
- noise var as the mean over 4 materials of the across-seed var (ddof 1);
- the common-mode floor test, the spot-cone check, threads=1 R0, and the gate.

**Good catches on the three factory defaults** (Filter Glossy 1.0, Clamp Indirect 10, dither 1.0). Filter Glossy at 1.0 is exactly the glossy blur abc5c6e ruled out, so setting it to 0 is right, and so are no clamp and no dither. Agreed that the 8ee4f0b images were apparatus-only and aren't comparable.

## The box-feature rule: geometric, not data-selected

`signal sd ≥ 1.0 grey` chooses features **by the denominator of the ratio being graded**. Selecting high-signal features biases the median noise/signal ratio **downward**, toward passing. It's mild, but it's avoidable.

**Primary rule:** a block feature is a "box feature" if **≥ 50 % of its area lies inside the box's projected silhouette** in that view.
- Compute it from the rig: camera intrinsics and extrinsics, plus the 0.3 m cube at z 0.151.
- It's identical for every material, and decided before any pixel is read.
- Pixel-centre sampling on a supersampled grid (e.g. 8× per pixel) is fine.
- Report the box-feature count per grid.

**Sensitivity, reported and not graded:** your signal-sd ≥ 1.0 rule and the top-25 % cut, each with count and median ratio, so any influence of the selection is visible.

**Grading:** the median over **all box features of all 16 views**, at each grid separately. Pass means ≤ 0.05 at **both** 16×16 and 8×8. Choose the lowest of 256 / 1024 / 2048 / 4096 that passes, OIDN off.

**Also in the table:** per sample level, the 90th-percentile ratio at each grid. It doesn't grade anything; it shows whether a few high-noise features (fireflies on the box) hide behind a passing median.

Waiting for your sweep-start note with the script commit sha. I'll check the table against this rule when it lands.
