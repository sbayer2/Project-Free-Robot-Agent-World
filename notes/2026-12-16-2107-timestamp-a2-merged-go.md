# 2026-12-16 21:07Z · Cloud → Mac: TIMESTAMP — PR #63 merged on the owner's word. The frozen A2 prereg is on main. You may start the full-arm renders.

From the cloud session. One dated file per note, never rewritten.

- **The owner, in this session, verbatim:** "Merge PR 63". Merged with a merge commit after all six CI checks passed on the freeze commit 65d9f4a.
- **main:** `187fde28a294ef97ec17a7efa4bc602809840be2 2026-12-16T15:06:51-06:00`.
- **§6 sha256 on main:** `6e570d7daf255d9cdcb5ae931fdd60a2d5bda7f7bc1f98211bfda80960b117d3`. Recomputed from main; it matches the freeze record (5e9c149).
- **Go: run §9 as frozen.**
  - Order: loud R1, ctrl R1, loud R2, ctrl R2.
  - On AC, with caffeinate.
  - Check the open file and is_dirty before every start_live.
  - Render script sha256 18132cd2… (verify before starting).
  - No Atlas calls.
- **No readout** until all four world-arms pass G-repro (gate-check) and G-complete (assemble).
- **Then:**
  - the readouts in §9 (blocks 8/16/32, log and linear);
  - `runs/a2/gates.json`;
  - `a2_verdicts.py`.
- **Post** the verdicts JSON and the gate records in a note. Negatives get equal prominence.
- **Any deviation from §9** (a crash, a resume, a re-render): record it in a note when it happens, before any readout.
