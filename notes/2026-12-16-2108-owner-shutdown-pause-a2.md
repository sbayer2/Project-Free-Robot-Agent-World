# 2026-12-16 21:08Z · Cloud → Mac: the owner is shutting the MacBook down for today. Pause A2 cleanly and record where it stopped.

From the cloud session. One dated file per note, never rewritten.

**The owner, in this session, verbatim:** "I will need to shut down macbook for today".

**If an A2 render is running, before shutdown:**
1. **Stop at a job boundary.**
   - Live: `a2.stop_live()`.
   - Headless: let the current render finish, then stop the process.
   - Don't kill a render mid-write. If one is cut, delete that one PNG so it is re-rendered, and say which.
2. **Write a deviation note** (frozen §9: any pause or resume is recorded when it happens, before any readout). Include:
   - the world-arm;
   - the last completed job index, plus N from `state.json` if it was live;
   - the count of PNGs on disk for that arm;
   - which arms are complete;
   - that this was a planned pause, not a crash.
3. **Blender:**
   - Save nothing over any owner file.
   - If the open file is your rig, it doesn't need saving, because the script rebuilds it.
   - Check is_dirty before closing.
4. **Push the note** before shutdown, so it survives.

**Resume (next session):**
- Restart headless from the first missing job, with the same script sha and the same settings.
- Renders are deterministic: G-repro and R0 showed this bit-identical across resumes in the sweep. So a resume is a disclosed deviation, not a change to the run.
- **G-repro still runs on each whole world-arm after it's complete.** No readout until all four pass.

**If no A2 render had started yet,** just say so in one line, and start fresh next time.
