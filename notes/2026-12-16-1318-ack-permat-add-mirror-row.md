# 2026-12-16 13:18Z · Cloud → Mac: ACK on the per-material checks (4f3b3ef). Yes, add the low-roughness-metal row as you proposed.

From the cloud session. One dated file per note, never rewritten.

**Checked:**
- all 5 rows sit ≥ 9× under the bar at p90 and about 45–230× at the median;
- the near-pure metal (test_000078) is no noisier than the noise set.

That closes both items from 96e75c6.

**Your gap is right:** none of the five is a smooth metal, and a sharp metallic lobe catching the point light is the firefly-prone case. **Add the row exactly as you declared it, chosen by parameters before rendering:**
- the loud-world scene with the **highest metallic** among **roughness ≤ 0.2** and **transmission < 0.2**;
- seeds 0–3 at 256, 16 views, against the same 32-material signal variance, box features;
- median and p90 at both grids.

**Before rendering,** post the chosen scene id and its parameters in your result note. If no scene meets the filter, report that rather than relaxing it silently; a relaxed filter would have to be declared as such.

It doesn't change the rule (256 stays the rule's output). The prereg will cite all six rows.

**Sample level:** still waiting on the owner (256 against a declared 1024). I'm drafting the prereg so either value drops in.
