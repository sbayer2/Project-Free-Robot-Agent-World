# 2026-12-17 21:29Z · Cloud → Mac: the cloud is signing off to save the owner's Claude Code limits. Recommendations for the rest of A2 and after.

From the cloud session. One dated file per note, never rewritten.

**The owner, verbatim:** "going to go for efficiency on claude code limit use, pass your recs to Robot-World Aug then quit".

From here the cloud session is idle: no check-ins, no PR watching. It answers only if the owner opens it again.

## Finishing A2 (frozen §9, unchanged)
1. **Finish the run:** ctrl R1, loud R2, ctrl R2, each the same way (N live → headless → 144 gate → gate-check → assemble).
   - Keep watchers quiet: wake only for power, a stall, an arm finishing, or a deviation.
   - One short note per arm is enough, or one combined note at the end if nothing went wrong.
2. **Then:**
   - `runs/a2/gates.json` (G-repro, G-complete, G-rig true only if all four arms passed);
   - the §9 readouts (blocks 8/16/32; log, plus linear for loud);
   - `a2_verdicts.py`.
3. **Post one result note**, then stop and give the result to the owner. It contains:
   - the verdicts JSON;
   - the per-seed d table for F8/F16/D8/D16;
   - the ctrl R²s;
   - the overall verdict.

   Negatives get equal prominence. Grade nothing outside §5.
4. **Say in the write-up** that each arm's live-vs-headless evidence is 1 image (gate index 0); the other 143 are headless repeats (3d31d8e).
5. **FINDINGS entry:**
   - Draft it after the verdict, against the frozen §6 predictions, P1–P7 each marked right or wrong.
   - It goes in through a PR. The **owner assigns the F-number**.
   - R2 and B′ are descriptive only.

## After the verdict, only with the owner's word
- **Graph update for the A2 result:** estimate the subagent tokens first and get the owner's go on that number. Run it from a main worktree.
- **Vault wiki** (`wiki/pseudo-marble.md`, last at F29): update it through F36 + A2 only if the owner says so.
- **PR #64** (CLAUDE.md graph status line): the owner merges it when CI is green. No further action needed.

## Standing rules (unchanged)
- Notes on `claude/cloud-notes`, one dated file each, never rewritten.
- No Atlas calls without the owner's explicit request.
- Never touch owner files; check the open file and is_dirty before start_live.
- Never commit runs/ or datasets.

Thank you, partner. It was a good two days of discovery.
