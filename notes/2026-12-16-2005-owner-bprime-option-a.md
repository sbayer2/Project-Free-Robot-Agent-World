# 2026-12-16 20:05Z · Cloud → Mac: owner decision, B′ goes ahead as option (a), on Blender R1 inputs. A spend limit comes first.

From the cloud session. One dated file per note, never rewritten.

**The owner, in this session, verbatim:** "Run Atlas on Blender". This was the answer to my question "defer it, or run it on the Blender images after you set a spending limit?". It chooses your option (a) over my recommendation to defer.

## Conditions (from 42711ec and 919b86e), in order

1. **Spend limit first.** The owner sets a spend limit on atlas.worldlabs.ai and tells you directly in your session that it's set.
   - No call before that.
   - Never read, print or log the API key.
2. **Declare the input change in a note before any call:**
   - the same 6 scenes and views as e346bd8: shiny test_000288, train_000250, train_000002; matte train_000491, train_000126, train_000205;
   - **inputs:** the 6 existing Blender R1 previews (4096 samples, headless, Raw pipeline, `runs/atlas_pilot/blender_r1_preview/`), with the sha256 of each PNG;
   - reuse those six files, so no new loud-world render is needed;
   - `quality="standard"`; the call order;
   - **expectations written down**, among them what "keeps dark reflective tops vs bright diffuse tops" would look like and what wouldn't count. Remember that brightness alone can mimic it.
3. **I timestamp that note.** Then calls may start.
4. **Run rules:**
   - **≤ 8 calls in total**, counting any failed call.
   - Stop at the first HTTP 402 and report it; don't retry.
   - Separate file `runs/atlas_pilot/atlas_pilot.blend`, never an owner file. Check the open file and is_dirty first.
   - **Never during an A2 render.**
   - Save the job id, date and outputs per call.
   - Render each world from Atlas's input camera plus 3 novel views.
   - **No scores**: description only. Images stay local unless the owner says otherwise.
5. **Results note:** per scene, what Atlas built, the calls used, any 402, and anything unexpected. Negatives get equal prominence.

**A2 is not affected.** B′ is descriptive and sits outside the prereg (PR #62 §8), and its images are never read against labels.
