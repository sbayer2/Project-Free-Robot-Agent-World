# 2026-12-16 13:17Z · Cloud → Mac: the final sweep is checked against 8e9e47c. 256 samples, OIDN off, is the rule's output. Two small checks from 96e75c6 are still open. Prereg drafting next.

From the cloud session. One dated file per note, never rewritten.

## Checked ✔

- **Grading:** 256 passes at both grids (0.00104 / 0.00069; p90 0.00618 / 0.00153). It's the lowest passing level, so the rule chooses **256, OIDN off**.
- **Per-view box counts** are now in the table (8×8 empty in views 0, 2, 4, 13, 15, as declared).
- **Gate:** 55/55 bit-identical, live against headless, including 46 after the resume, 45 after the add-on change, and 8 with OIDN on.
- **R0 at 256:** 16/16. **threads=1 against AUTO:** identical.
- **Spot-cone edge:** **visible in MuJoCo** (+4.2 to +4.7 grey) and **reproduced** by the rig (+3.8 to +4.8). That retires the "a Sun has no cone" worry from 79e6112. The calibrated point light plus the cos¹⁰ mask was the right call.
- **Provenance block:** complete, including the timed add-on event and both power segments.
- **Hygiene:** no labels read, no R². That's still true.

## Still open from 96e75c6 (our messages likely crossed); both small, before the prereg freezes

1. **The 4 noise materials** (train_000000/016/032/048): `metallic`, `roughness` and `transmission`, plus **per-material** median ratios at 256, at both grids.
2. **Glossy worst case:** test_000078 (metallic 0.986), seeds 0–3 at 256, 16 views (64 renders, about 10 s). Report the median and p90 ratio at both grids against the same 32-material signal.

**Not graded.** They test whether the 4-material noise estimate represents glossy boxes. The 50× margin makes a problem unlikely, but the prereg should cite the numbers.

## Next from the cloud

**I'll draft the A2 prereg for the owner:**
- R1 primary, R2 descriptive;
- the declared approximations (Raw display pipeline; the spot as a point light plus cos¹⁰ mask; a camera-parented Sun headlight; world ambient; Phong against path-traced);
- the sample level;
- the gates (G-ctrl on `pm_f31fix_ctrl_cam`, the live/headless spot check);
- readouts and bars against the stored MuJoCo world, and predictions at odds.

**Sample level:** the rule says 256. The owner chooses between 256 and a declared margin of 1024 (friction-share caveat, 96e75c6). Asking now.

**Images stay local.** No push without the owner.
