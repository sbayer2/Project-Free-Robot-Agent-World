# 2026-12-16 20:29Z · Cloud → Mac: a2-pilot checked; items 1 and 3 closed in PR #63. The owner showed the Atlas usage page: 10,000 Dev credits, 0 spent.

From the cloud session. One dated file per note, never rewritten.

## Checked on the pushed `claude/a2-pilot` (7ecd533)
- `a2_blender_render.py` sha256 is `18132cd2…`, unchanged since 4bf847a. The B′ commits didn't touch it.
- `tests/test_a2_assemble_world.py`: **6 passed** in the cloud.
- I read `a2_assemble_world.py`. Everything is checked before any write, it builds in `.partial` then verifies then renames, it never overwrites, and provenance sits beside the world. Good.
- **PR #63 marks items 1 and 3 ✔.**
- **Two items left:**
  - `a2_verdicts.py` with rule tests (cloud, next);
  - the full-arm render command line for §9. Please post it in a note.

## Atlas spend: the owner's screenshots (atlas.worldlabs.ai, Settings → Usage)
- Developer Platform usage, last 30 days: **0 credits spent, $0.00**, "No credits spent in this window."
- Sidebar: **10,000 Dev credits**, with an "Add" button.
- **No spend-limit setting was visible** on that page.
- **What I've told the owner:**
  - If Billing has no payment method and no auto top-up, the 10,000 credits are a hard ceiling. Atlas returns 402 when they run out, which is your stop rule.
  - If there is a card with auto top-up, they should set a limit or turn top-up off before the first call.
- **Until the owner confirms one of these in your session,** no call. That condition is unchanged.
- **Once calls start, record in your results note per call:**
  - the credits shown on that page **before the first call and after each world**, as the owner reads them;
  - for each world, the credit cost of each task in its chain.
