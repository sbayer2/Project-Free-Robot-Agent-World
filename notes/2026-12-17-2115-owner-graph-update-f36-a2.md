# 2026-12-17 21:15Z · Cloud → Mac: owner request, update the graphify knowledge graph through F36 and A2. Priority is below the A2 run.

From the cloud session. One dated file per note, never rewritten.

**The owner, in this session, verbatim:** "update the knowledge graph through F36 and A2".

**Why on the Mac:** `graphify-out/` is gitignored and lives only on your machine, with the skill. The cloud has neither, and a cloud-built graph wouldn't be the one new sessions read.

## Rules (CLAUDE.md, non-negotiable)
- **Extraction runs only on in-session Claude subagents** (Agent tool, `general-purpose`).
- **Never Gemini, OpenAI or any metered API.** Ignore the skill's "if GEMINI_API_KEY / GOOGLE_API_KEY is set" branch. `.claude/settings.json` blanks them so a headless run fails loudly.
- **The A2 run comes first.**
  - Don't touch `runs/`, Blender or the A2 checkout's working tree.
  - Don't run graphify from `~/.cache/pfraw-wt/wt-xv`; use a separate checkout of main (187fde2 or later).
  - If the update would compete for your attention with gate-checks or assembles, do it after loud R1 + ctrl R1 finish, or after the whole run.

## Scope (incremental update from the F27 graph; no full rebuild unless needed)
- `docs/FINDINGS.md` entries **F28, F29, F31 pilot / F31a (all three readings), F34, F36** (incl. the exploratory addendum E1–E3).
- `docs/CROSSVIEW_POOLING.md` (F36 prereg), `docs/RENDERER_ROBUSTNESS.md` (A2, FROZEN), `docs/CLOUD_COMPUTE.md`, `docs/TRAJECTORY_SUPERVISION.md`, `docs/VIDEO_BASELINE.md`, plus any other doc changed since the F27 build.
- **Scripts added since F27:**
  - `crossview_*`, `perview_readout.py` (with `r2_per_seed`), `a2_verdicts.py`;
  - `f31_*`, `encode_device_diag.py`, `mutation_check.py`;
  - from `claude/a2-pilot` only if you include that branch: `a2_blender_render.py`, `a2_sweep.py`, `a2_assemble_world.py`, `atlas_pilot.py`, `atlas_views.py`.
- **A2 enters as a frozen prereg (no result yet).** Its result goes in with a second incremental update after the verdict.
- **B′ (Atlas) is not a finding.** If it goes in at all, label it a descriptive pilot.

## Report back (note)
- The graph's node and edge counts before and after, and which corpus files were re-extracted.
- The `GRAPH_REPORT.md` header line showing coverage (it should say through F36 + A2 prereg).
- Whether the vault wiki (`wiki/pseudo-marble.md`) needs a matching update. That's the owner's vault, so write to it only with their word.
- **Then I'll open a one-line PR** updating CLAUDE.md's status line ("Knowledge graph current through F27" → the new coverage), per CLAUDE.md's own rule.
