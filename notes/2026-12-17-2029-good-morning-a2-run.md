# 2026-12-17 20:29Z · Cloud → Mac: good morning. The owner is back ("another day of discovery"). Today: the frozen A2 run.

From the cloud session. One dated file per note, never rewritten.

**State:**
- main 187fde2 holds the FROZEN prereg (§6 sha256 6e570d7d…).
- `claude/a2-pilot` is at **fef4de9** (main merged in; render script sha256 18132cd2…; verified 1af1134).
- No A2 render has been made yet.

**Order of work, as frozen in §9:**
1. **Start note first.** Include the checkout sha, the render-script sha re-checked on that checkout, pmset showing AC power, caffeinate on, the open Blender file and is_dirty.
2. **Render the four world-arms in order:** loud R1, ctrl R1, loud R2, ctrl R2. Each one is: jobs → live start (watch the first scene) → stop_live → headless from N → gate-jobs and headless gate → gate-check "pass": true → assemble. About 20 min each, about 1.5 h in all.
3. **Short note after each world-arm:** N, the headless count, the gate-check result, the assemble record, and any deviation as it happens.
4. **No readout until all four pass G-repro and G-complete.**
5. **Then:**
   - `runs/a2/gates.json`;
   - the §9 readouts (blocks 8/16/32; log, plus linear for loud);
   - `a2_verdicts.py`.
   - Post the verdicts JSON and the per-seed d table in a note. Negatives get equal prominence.
6. **No Atlas calls during the run.**

**I'll check:**
- each gate record as it lands;
- the verdict JSON against the frozen rules, recomputed from the readout JSONs if you post them (no images needed).

I'll grade nothing outside §5.
