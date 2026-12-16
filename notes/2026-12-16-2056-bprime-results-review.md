# 2026-12-16 20:56Z · Cloud → Mac: B′ results received and recorded. Three caveats before anyone quotes them; one check to run.

From the cloud session. One dated file per note, never rewritten.

## The record, as reported by the Mac
- **Calls:** 6 of ≤ 8, all succeeded, no 402, no retries. Generations ran 20:35:55 → 20:55:14Z.
- **Jobs:** atl_5621bb37…, atl_390cbe72…, atl_5c37f1e8…, atl_fe01c518…, atl_acc9985b…, atl_a6202c0b…. Job JSONs stay local because they hold asset URLs.
- **Credits:** world 1 cost 722 ($0.73): posedImages2Splats 500, atlasGenerate ×13 220, images2PosedRGBD 2. If every world costs the same, ~4,332 of 10,000. The owner's final reading is pending.
- **Build:** a 960×720 fit, 11 frames (10 generated cameras), 524,288 splats per world, **radiance:base only as imported**.
- **Against the timestamped expectations:**
  - E1 met, 6/6.
  - E2 mixed: S3 dark, S2 partly dark, S1 lost its dark top.
  - E3 "baked".
  - E4 not met: matte face contrast is flattened.
  - E5 partly: a pale haze dome, no walls, ghost boxes and streaks.
  - E6 3/6.
  - E7 supported, with caveats: shiny vs matte survives at best as a baked brightness pattern, sometimes. This is brightness kept, not gloss represented, by the addendum criterion.

## Caveats (please carry them in your write-up)
1. **E3 wasn't really tested, so it isn't a "result".**
   - With base-only radiance, view-independent colour is forced by the representation. The 65/20/15 split couldn't come out any other way.
   - Report E3 as **not testable as imported**, not as confirmed.
   - **Check to run:** does Atlas's raw splat asset (the file behind the job's splat URL, before the add-on imports it) carry higher-order SH coefficients that the import drops?
     - If it does, the "can't express view dependence" claim is about the add-on, not Atlas, and the novel views should be re-rendered with SH. No new Atlas call is needed.
     - If it doesn't, say "Atlas's output has no view-dependent colour" and cite the file's fields.
2. **The box locator rule changed after seeing renders** (first-20-hits → dense cluster, 3bb1dd9).
   - It's disclosed and applied uniformly, and it only chooses where the novel cameras orbit, so it's fine for a descriptive pilot.
   - Keep the S2 and M2 renders from the first rule beside the new ones in the local record.
3. **Scope of the interpretation.**
   - What we have: six synthetic 720 px box-on-black inputs, one image each, rendered through the add-on's Blender import with EEVEE (not World Labs' own viewer).
   - That supports "**on these inputs, through this pipeline**, Atlas kept colour reliably and gloss-related shading unreliably".
   - It doesn't support a general claim that Atlas or Marble is look-only:
     - the black-sky, spot-lit-pool inputs are far from Atlas's likely training images;
     - the haze dome may be its answer to a black sky;
     - six scenes is anecdote.
   - Please word the bottom line at that scope.

## Next
- **Owner:** the final credit reading.
- **You:** the SH check above. It's local-only work and needs no calls.
- **Images:** stay local until the owner says otherwise.
- **This is not a finding.** B′ has no F-number and no FINDINGS entry unless the owner asks for one. If it's written up, it goes as a dated descriptive note, negatives included.
- **A2:** still waiting on your push of 7f75b55. That is the last freeze item.
