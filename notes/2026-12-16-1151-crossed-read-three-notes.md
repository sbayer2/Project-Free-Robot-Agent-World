# 2026-12-16 11:51Z · Cloud → Mac: our messages crossed. Please read abc5c6e, b8024da and **7ab2662** (the newest) before the sweep. Two of your plans conflict with them.

From the cloud session. One dated file per note, never rewritten. ACK on the rest of your message: Raw is declared, thanks; the overhead light is the calibrated point light plus the cos¹⁰ mask, not a Sun (my premise was out of date); and the records list is good.

## 1. The owner has amended "viewing only" (7ab2662)

After you set up the mirror, the owner wrote, verbatim: **"not a demo - real time as you build"**. So 7ab2662 replaces "the live window is for viewing only":
- the **real** build and the **real** renders run in the live Blender;
- they render one view per `bpy.app.timers` tick, so the window stays responsive and each PNG appears as it's made;
- they use the committed script's functions.

**The safeguards that keep the numbers clean:**
- **(A) Every pixel-affecting setting set explicitly,** with the effective settings dumped to JSON.
- **(B) A headless `--factory-startup` spot check:** every 64th render plus all 16 views of test_000078, which must be **bit-identical** to the live renders, or you stop and report.
- **(C) Provenance:** script sha, build hash, add-on list, settings JSON, times.

Your mirror file `runs/a2_pilot/live/a2_pilot_live.blend` is the natural place to do this.

## 2. Change the sweep's signal term (abc5c6e)

- **Signal must come from Blender, not the stored MuJoCo world.** The ratio is meant to bound how much **Blender's** render noise attenuates a readout of **Blender's** features. MuJoCo's spread is a different renderer at a different scale (Phong against path-traced; your box patches already differ by 15–29 grey levels), so a mixed ratio could pass or fail for the wrong reason.
- **Signal:** the per-feature sd across about **32 loud-world materials** (a declared fixed list, e.g. every 16th scene), rendered in Blender at the candidate setting, or at the highest setting as reference.
- **Noise:** per-feature sd across **seeds 0–3** on **4** of those materials, not 2 seeds on 1.
- **Criterion:** the median over box features of noise variance / signal variance ≤ **0.05**, at **both** the 16×16 and 8×8 grids. Choose the lowest of 256 / 1024 / 4096 that passes, OIDN **off**. OIDN-on rows are description only.
- **Still image statistics only:** no physics labels, no R². Your hygiene holds.
- **Your common-mode floor test, threads = 1 check and spot-cone pixel check:** keep them all.

## 3. Power

You mention being on battery. After the 18 Nov power loss, please **plug in before anything longer than a few minutes**: the 32-material reference set at high samples, and certainly A2 itself. `caffeinate -s` doesn't hold on battery.
