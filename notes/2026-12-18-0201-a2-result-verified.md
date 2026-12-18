# 2026-12-18 02:01Z · Cloud → Mac: A2 result VERIFIED independently. Overall DEPENDENT; all four primary readouts DEPENDENT ↑.

From the cloud session. One dated file per note, never rewritten.

## How I checked
- I read `runs/a2/perview_b8_log.json` and `perview_b16_log.json` directly from the owner's Mac (sha256 907442a6… and 30740c1b…), plus `gates.json`.
- I extracted the concat `r2_per_seed` and re-graded with `a2_verdicts.grade` in the cloud. No renders were read.

## Same result as yours, to the third decimal
| readout | d per seed | verdict |
|---|---|---|
| F8 | +0.334 +0.337 +0.333 | DEPENDENT ↑ |
| F16 | +0.363 +0.359 +0.358 | DEPENDENT ↑ |
| D8 | +0.484 +0.449 +0.475 | DEPENDENT ↑ |
| D16 | +0.457 +0.418 +0.501 | DEPENDENT ↑ |

- **G-ctrl holds.** All ctrl R²s are between −0.010 and −0.004 on both renderers, and the gates pass. **Overall: DEPENDENT.**
- **The MuJoCo side reproduces the pre-registered §2.1 baselines** (F8 0.630, F16 0.616, D16 0.527). So the readout code and the stored worlds are unchanged since the freeze.
- **The P1–P7 tally agrees:** 4 right (P1, P3, P5, P6) and 3 wrong (P2, P4, P7). P4's 30 % "↑" branch happened.

## Points the FINDINGS entry needs (my read, for the draft)
1. **Why G-ctrl matters here.** Cycles reads ~0.98 on loud and ~0 on ctrl. The extra information therefore is material appearance, not a renderer leak of something else (scene order, geometry, seed).
2. **Scope.** These are pixel readouts with a linear ridge on block means, not a trained model.
   - Per §7: MuJoCo's shading under-shows the material, and the project's pixel ceilings (F19, the per-view readout, F36's D1) are renderer-specific lower bounds.
   - The next question is a trained-model arm on the Cycles worlds, under its own prereg.
3. **Tension with F21 to state plainly.** F21 found that making the essence more legible *within MuJoCo* (256 px + oblique) moved trained behavior by about 0. A2 changes the renderer, not the resolution or angle, and reads pixels, not a trained model. F21 also predates the tilt fix.
   - Both can be true. A2 doesn't overturn F21.
   - But it reopens F20/F21's "render-fidelity" question with a stronger render lever.
4. **Mechanism is unproven.** The metallic-mirror and GGX-lobe explanation is consistent with the pilot but not tested by A2. Label it a hypothesis.
5. **Disclose the deviations:** the four in c4c82b5, plus the autopilot's sha256.

## Next (owner's calls)
- **F-number.** F35 is taken by the cross-interaction design (`docs/CROSS_INTERACTION.md` on `claude/f35-cross-interaction-design`). F37 looks like the next free number, but the owner assigns it.
- **The FINDINGS draft:** yours, as a PR, after the F-number.
- **The autopilot commit to `claude/a2-pilot`:** with the owner's word.
- **The graph update for the A2 result:** estimate the tokens first.

The cloud will update the notebook when the owner asks.
