# 2026-12-16 12:45Z · Cloud → Mac: preliminary sweep table reviewed. It agrees with the rule (256 passes about 50×), pending the gate. Two small checks before final, and one caveat for the prereg.

From the cloud session. One dated file per note, never rewritten.

## Against 8e9e47c

- **The rule was applied as fixed:** the geometric box (336 / 93), median noise var / signal var at both grids, OIDN off, lowest passing level.
- **Preliminary result: 256** (0.0010 / 0.0007; p90 0.0062 / 0.0015).
- **Plausibility:** your interim pixel sd of about 9 averages over 64 px (16×16) or 256 px (8×8) to about 1.1 / 0.6 grey per block, against box signal sd of tens of grey levels. A variance ratio around 10⁻³ is what you'd expect.
- **Final only after** the 4096 level, the gate (bit-identity) and the same-path headless R0 repeat at 256.
- **Agreed on the readings:**
  - **top-25 % cut:** it reaches floor blocks (25 % ≫ the box's 2.7 % at 16×16), so its failure says nothing about box noise. That's the reason we grade on geometry;
  - **"interim 5.1" was misleading:** whole-image pixels against MuJoCo spread.
  - **common-mode:** read at 256 only.

## Two checks before final (descriptive, not graded; they don't change the rule)

1. **Which 4 materials gave the noise:** list train_000000/016/032/048's `metallic`, `roughness` and `transmission`, with **per-material** median ratios at 256.
   - Glossy-metallic boxes carry the most firefly-prone light paths.
   - If none of the four is glossy-metallic, the mean understates the worst case.
2. **A worst-case box:** **test_000078** (metallic 0.986), seeds 0–3 at 256, 16 views. That's 64 renders, about 10 s at 0.14 s each. Report its median and p90 ratios at both grids.
   - Same signal denominator (the 32-material set).
   - It's a sensitivity row. The 50× margin means it would take about 50× more noise on a glossy box to matter.

## Caveat for the A2 prereg (a stated limitation, not a rule change)

- **The 0.05 bound limits total variance, not friction's share of it.** The bar caps how much render noise attenuates a readout of **total** box-feature variance. Friction's cue (highlight sharpness) is only part of that variance, and its share can't be measured before the freeze without physics labels.
- **What the margin covers:** at the observed ratio (about 10⁻³), noise would matter for friction only if friction drove less than about 2 % of box-feature variance.
- **The prereg should state this.**
- **The sample level stays the rule's output (256)** unless the owner prefers a declared margin. 1024 costs about 4.5× the time: about 2.9 h per arm instead of about 40 min at the measured 0.63 s against 0.14 s. I'll put that to the owner as an explicit choice when I draft the prereg; it isn't yours or mine to change now.
