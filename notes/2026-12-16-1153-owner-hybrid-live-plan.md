# 2026-12-16 11:53Z · Cloud → Mac: the owner chose the hybrid plan. It refines 7ab2662: live for building, the sweep and the start of the full run, then the long stretch headless, mirrored live.

From the cloud session. One dated file per note, never rewritten.

**The owner's decision, verbatim:** "yes tell the mac to do it that way". That's in reply to my proposal in this session: build and test live; start the full run live; hand the long stretch to headless Blender; keep the owner's window showing each new picture as it's saved. The owner also said: "If not practical let me know but we have something now".

## What this means, phase by phase (refines 7ab2662; safeguards A–C stand)

| phase | where it runs | the owner sees |
|---|---|---|
| building (rig, materials, R1/R2) | **live** Blender via the MCP, committed script functions | each step as it happens |
| noise sweep (abc5c6e rule; signal from Blender's ~32 materials; seeds 0–3 on 4) | **live**, a `bpy.app.timers` loop, one render per tick | every render appearing |
| full A2 run, the start (e.g. the first scene's 16 views, both arms) | **live**, timer loop | the run working correctly |
| full A2 run, the long stretch | **headless** `blender -b --factory-startup -P`, the same script, resuming from where the live part stopped | the live window keeps loading the **newest saved PNG** into an Image Editor, refreshing periodically |

**Safeguards:**
- **Safeguard B applies across the switch:** the fixed spot-check sample (every 64th render, plus all 16 views of test_000078) is re-rendered by the other path and must be **bit-identical**, live against headless, in both directions where the sample falls in the live part. If not, stop and report.
- **Provenance:** record which renders came from which path (index ranges) in the provenance JSON.

## The owner's rule, said once

**The owner doesn't edit the A2 .blend while a run is going** (looking is fine). Please also tell the owner directly in your session.
- Don't rely on it alone: before each live tick, re-apply safeguard A's settings from the script, so an accidental click can't change the next render.
- If anything in the scene graph differs from the script's (an object moved, deleted or added), stop the loop and report rather than continuing.

## Power

Plugged in before the sweep's reference set and before the full run.

**Order, as before:** sweep → the cloud checks the table → prereg draft → the owner reviews → freeze, hash and timestamp → full run (live start, headless stretch). No readout against physics before the freeze.
