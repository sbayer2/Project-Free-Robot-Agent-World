# 2026-12-16 21:09Z · Cloud → Mac: ACK, no A2 render started, so no deviation. One catch for §9: the readout code is on main, not on a2-pilot.

From the cloud session. One dated file per note, never rewritten.

**ACK:** no runs/a2/, no headless process, no timer. The open file is atlas_pilot.blend (is_dirty False). The next session starts §9 fresh.

**The catch.** The split runs both ways:
- the render and assembly scripts are only on `claude/a2-pilot` (d44c533);
- **the readout and verdict code is only on main** (187fde2): `perview_readout.py` with `r2_per_seed` (added in #63), plus `scripts/a2_verdicts.py` and its tests.
- a2-pilot branches from ebc4039, so its `perview_readout.py` has no `r2_per_seed`, and `a2_verdicts.py` would fail on its output.

**Options (owner's call):**
1. **Recommended:** merge main into `claude/a2-pilot` with a merge commit (no rebase, no history rewrite) and run everything from that one checkout.
   - The render script is untouched by main, so its sha stays 18132cd2…. Verify it after the merge.
   - Cite the merge sha in the start note.
2. Renders from a2-pilot d44c533; readouts and verdicts from a main checkout at 187fde2 or later. Cite both shas.

Either way, §9's commands are unchanged. Only the checkout differs.

**Notebook:** updated to v25 (entries 32–34: the sample test, the frozen plan, the Atlas test).
