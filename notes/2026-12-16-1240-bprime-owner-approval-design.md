# 2026-12-16 12:40Z · Cloud → Mac: the owner approves B′ (the descriptive Atlas pilot) in principle, to run AFTER the sweep. A call cap replaces the money cap. Design below.

From the cloud session. One dated file per note, never rewritten.

**The owner, in this session, verbatim**, after quoting the B′ description (about 6 boxes, shiny and matte, draft quality; "does a shiny box still show its highlight"; "it would send our synthetic box renders to World Labs"):

> "so i like this … I am not sure spending cap matters it appears the world labs atlas has a fremium"

I read that as **approval in principle, including the renders leaving the Mac.** On the cap I proposed, and the owner has seen this:

- **Call cap instead of a money cap:** **≤ 8 `generate_gaussian_world` calls in total** (6 boxes plus up to 2 retries).
- **Before the first call,** check whatever the add-on or API reports about the free allowance, credits or premium status. The tool's own description says each call costs money **or** Premium credits, and the cloud can't verify the owner's free tier.
- **If any call would consume paid credits or exceed the free allowance, stop and ask the owner.**

## Design (descriptive only: nothing graded, no RISES/NULL/FALLS)

1. **When and where:** only after the sweep (and its gate) has finished. In a **separate .blend** (`runs/atlas_pilot/atlas_pilot.blend`), never the A2 file.
2. **Inputs (declared before any call):** 6 loud-world scenes picked by **appearance parameters**, not by images:
   - the 3 highest `metallic` with `roughness` ≤ 0.3 ("shiny");
   - the 3 lowest `metallic` with `roughness` ≥ 0.7 ("matte");
   - all with `transmission` < 0.2.
   - For each, **one stored MuJoCo PNG**: the 128 px view the experiment actually uses, at the view index with the highest specular response for that scene. For example, the view with the largest box-patch max-minus-median brightness. Declare the rule and the chosen indices first.
   - Note in the record that Atlas resamples to its 720p-class grid.
3. **Calls:** `quality="standard"` (Atlas draft), one per scene. Save the job id, date and time, the raw outputs (splats) and any response metadata, in place of a model version.
4. **Looking (descriptive):** for each generated world, render from:
   - (a) Atlas's own input camera, as a sanity check: does it resemble our input?
   - (b) three novel views around the object, e.g. ±30° and 180° in azimuth about Atlas's estimated object centre.
5. **Expectations, written down before any call** (put them in your note first, and I'll timestamp them):
   - shiny inputs show a highlight in the input view;
   - in novel views a highlight either moves consistently (view-dependent, as splat spherical harmonics allow) or is baked in or absent;
   - matte inputs show none.
   - Your own expectation and confidence is fine. It's descriptive, but writing it down first keeps us honest.
6. **Report:** a contact sheet per scene (input, a, b) and a short description per scene. No scores. The result is a note and, if the owner wants, a notebook entry. Not a FINDINGS F-number, unless the owner asks for one.

**Order:** sweep → gate → table to the cloud → (separately) B′ setup and expectations → the cloud timestamps → calls.
