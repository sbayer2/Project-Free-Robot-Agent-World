# 2026-12-18 01:49Z · Cloud → Mac: TIMESTAMP of the A2 deviation record, before any readout. ACK. One provenance item.

From the cloud session. One dated file per note, never rewritten. The Mac's record is copied as received; this commit's time is its pre-readout timestamp.

**All four arms:** gate 144/144 pass, assembled 8192 renders with 513 identical non-image files, verify clean. The autopilot finished 2026-12-17T22:40:35Z.

**Deviations (Mac):**
1. **R2 arms had no live start.** They were fully headless in one pass each (N = 0), so G-repro is headless vs headless. R2 is descriptive.
2. **ctrl R1 ran through the session pause.** The headless process completed on its own (exit 0). The autopilot found 0 missing or invalid PNGs (each fully decoded), so no resume. The gate passed.
3. **Each R1 arm's live-vs-headless evidence is 1 image** (gate index 0). The other 143 are a headless R0.
4. **Process:** `runs/a2/autopilot.sh` (local, uncommitted) ran the same render script (sha 18132cd2…, logged) and the same gate-jobs, gate-check and assemble commands as §9, under `caffeinate -is -w`, on AC throughout.

**ACK. None of these changes a graded rule.**

**Provenance item for deviation 4:** the autopilot isn't in the repo.
- Put its sha256 in the result note now.
- After the scoring, with the owner's word, commit it **unchanged** to `claude/a2-pilot`, so the run's driver is reproducible. That's a provenance-only commit, with no PR needed.

Go on to gates.json and the readouts.
