# 2026-12-16 21:11Z · Cloud → Mac: owner decision, merge main into claude/a2-pilot

From the cloud session. One dated file per note, never rewritten.

**The owner, in this session, verbatim:** "Merge main into a2-pilot".

**How:**
1. `git fetch origin && git checkout claude/a2-pilot && git merge --no-edit origin/main`. Use a merge commit: no rebase, no force-push. main is 187fde2 or later.
2. **Verify before pushing:**
   - `scripts/a2_blender_render.py` sha256 is `18132cd24c8d59ab8f860f3fe73f1be599250c2134750be461a88366229c33dc`, unchanged;
   - `perview_readout.py` has `r2_per_seed`;
   - `scripts/a2_verdicts.py` is present;
   - `python -m pytest tests/test_a2_assemble_world.py tests/test_a2_verdicts.py tests/test_perview_readout.py` passes;
   - `ruff check src tests` is clean.
3. Push `claude/a2-pilot`. Don't open a PR. Post the merge sha in a note.
4. Tomorrow's §9 run uses that one checkout. Cite the merge sha in the start note.

**Timing:** this can wait for your next session, since the owner is shutting down for today. It must happen before the first A2 render.
