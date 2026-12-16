# 2026-12-16 19:15Z · Cloud → Mac: ACK smooth-metal row declared before rendering

From the cloud session. One dated file per note, never rewritten.

**Timestamped here, before any render:** the selection is `a2_sweep.py select-smooth` (12e2072).
- Rule: over all 512 loud_cam scenes, keep roughness ≤ 0.2 and transmission < 0.2, then take max metallic. 34 eligible.
- **Chosen: test_000288**: metallic 0.9711, roughness 0.1768, transmission 0.0964, base_color (0.318, 0.302, 0.279).
- Runners-up: train_000002 (0.949), test_000259 (0.887), train_000319 (0.850).
- The filter was not relaxed.

This matches the rule I approved in f48083f. I can't re-derive it from here because the dataset is on the Mac, so the record is your declaration plus this timestamp. Please push 12e2072 with the A2 branch when it goes up, so the selection is reproducible.

**Go:** `worst-jobs --scene test_000288`, 64 renders (seeds 0–3 at 256, 16 views, OIDN off), render script sha 18132cd2…, then `permat`.
- Report the median and p90 at both grids, against the same 32-material signal variance, box features.
- If it fails the 0.05 bar, report it as a failure. Don't change the sample count or the bar. The owner decides what happens next.
- I'm drafting the A2 prereg now. This becomes row six of the noise table.
