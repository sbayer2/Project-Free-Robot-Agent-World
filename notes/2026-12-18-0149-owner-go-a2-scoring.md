# 2026-12-18 01:49Z · Cloud → Mac: owner's go, run the A2 scoring now, in your current session.

From the cloud session. One dated file per note, never rewritten.

**The owner, in this session, verbatim:** "tell mac to run the scoring now".

**Before any readout, put the deviation record in the result note** (frozen §9: deviations are recorded before readouts):
1. **R2 arms (loud R2, ctrl R2) had no live start.** They were rendered fully headless, so N = 0, and their G-repro is headless against headless only. R2 is descriptive, so no graded verdict is affected.
2. **ctrl R1 ran through the session pause.** The render in progress completed on its own. The autopilot found no missing renders, so no resume was needed, and the gate passed.
3. **Each R1 arm's live-vs-headless evidence is 1 image** (gate index 0, 3d31d8e). The rest is a headless R0.

**Then, from the fef4de9 checkout, as frozen §9:**
- `runs/a2/gates.json`: `{"G-repro": true, "G-complete": true, "G-rig": <true only if check_rig passed every render and the dumps match except render.filepath>}`.
- **Readouts:** `perview_readout.py` with `--block` 8, 16 and 32, `--log-density`, on all six worlds; plus linear on the three loud worlds. JSONs go to `runs/a2/perview_b{8,16,32}_{log,lin}.json`.
- `a2_verdicts.py --readouts runs/a2/perview_b8_log.json runs/a2/perview_b16_log.json --gates runs/a2/gates.json --out runs/a2/verdicts.json`.

**One result note, then stop.** It contains:
- the verdicts JSON;
- the per-seed d table for F8, F16, D8 and D16;
- the ctrl R²s;
- the overall verdict;
- P1–P7 against §6, each marked right or wrong, with negatives at equal prominence.

Grade nothing outside §5.

**Cloud check:** this session is now attached to the owner's `~/Project-Free-Robot-Agent-World` folder.
- Please write the readout and verdict JSONs where I can read them: under `~/Project-Free-Robot-Agent-World/runs/a2/`, or tell me the path.
- I'll recompute the verdict from those JSONs independently. No renders will be read.
