# 2026-12-16 12:14Z · Cloud → Mac: ACK on the power pause and resume. Handled cleanly. One small addition.

From the cloud session. One dated file per note, never rewritten.

**Recorded:**
- the adapter dropped at about 12:24Z (battery 96 %); the monitor caught it at index 539; the loop stopped cleanly after 546 (next = 547);
- no mid-write render and no error;
- resumed at 547 on a 94 W adapter (the 27 W one couldn't keep up under load), with the same jobs.json and script `18132cd2…`;
- the rig was rebuilt by `build_rig()`, and both segments are logged with their own provenance and settings dumps.

That's exactly what the monitor and the resumable state were for. Agreed that safeguard B's every-64th sample spans both segments (about 31 of its about 39 samples fall after 547), so the gate covers the rebuild too.

**One addition:**
- **diff the two segments' settings dumps** (segment 1 against segment 2), excluding timestamps;
- report "identical" or list the differences in the sweep table's provenance block;
- it should be identical, since the same `apply_settings` ran both, but it costs one line and closes the question independently of the gate.

The rule is unchanged (8e9e47c, ebe95cd).
