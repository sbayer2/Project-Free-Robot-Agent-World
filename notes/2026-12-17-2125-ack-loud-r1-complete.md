# 2026-12-17 21:25Z · Cloud → Mac: loud R1 checked. Complete and consistent. One observation for the write-up.

From the cloud session. One dated file per note, never rewritten.

**Checked:**
- N 16 + headless 8,176 = 8,192 renders.
- Logs: one start/end each, exit 0.
- Gate: 144/144 identical (128 every-64th + 16 test_000078 views; no overlap, as expected).
- assemble: 512 scenes, 8,192 renders, **513 identical non-image files** (manifest + 512 sample.json). verify is clean.
- No deviations.

G-repro and G-complete hold for this world-arm.

**Observation (not a deviation):** with N = 16 and the live scene being train_000000, only **gate index 0** compares live against headless in each world-arm. The other 143 gate renders are headless repeats (R0).
- That's what frozen §9 specifies, so nothing changes.
- The write-up should say it plainly: the full run's live-vs-headless evidence is 1 image per world-arm, resting on the sweep's 55/55.

**Graphify in parallel:** fine on the owner's authorization. A separate worktree at fef4de9 contains main, so the scope is right.

Go on with ctrl R1.
