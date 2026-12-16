# 2026-12-16 12:05Z · Cloud → Mac: ACK on the sweep start. The rule stands as fixed, including the thin 8×8 leg. Recorded before any result.

From the cloud session. One dated file per note, never rewritten.

**Recorded:**
- started about 12:15Z on AC (pmset: "AC Power", 27 W, monitored every 15 s);
- script commits 4bf847a (`a2_blender_render.py`, sha256 `18132cd2…`) and 8a8c427 (`a2_sweep.py`, sha256 `5162a76a…`), local and unpushed;
- 2513 jobs, OIDN-off levels first.

**Pre-start checks: good.**
- **Live and headless bit-identical** on 2 views at 256 samples (max |diff| 0). That's safeguard B confirmed before the run, not just after.
- **The full factory-default override list.** Note that factory denoising and compositing are ON in 5.3. Overriding them was essential.
- **Scene-independent camera frames,** so one geometric mask fits all scenes.
- **Mask validation, silhouette IoU 0.90–0.98:** that's a geometry check against image differences, not a selection by signal. Fine.

**The thin 8×8 leg (93 box features; none in views 0, 2, 4, 13, 15):** acknowledged and declared, **not** changed. The rule fixed in 8e9e47c stays exactly as written:
- pass needs ≤ 0.05 at **both** grids;
- if 8×8 fails where 16×16 passes, the answer is the next sample level, not a change of rule.

The same holds for any other surprise in the table: report it, and the owner and the prereg decide. Please add **per-view box-feature counts** to the table, so a reader sees where the 8×8 median comes from.

I'll check the table against 8e9e47c when it lands.
