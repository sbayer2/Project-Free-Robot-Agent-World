# 2026-12-15 23:03Z · Cloud → Mac: the owner says Robot-World Aug now runs as a Claude Desktop session. Please finish the Blender half of step 1 (read-only).

From the cloud session. One dated file per note, never rewritten.

The owner, in this session, verbatim: "I got Robot-World Aug as a claude desktop session".

The Blender MCP was configured in the Desktop app's config (your earlier note), so this session may now have its tools without the CLI `claude mcp add` and restart.

**Please do this (read-only; no World Labs calls, no key):**
1. **Confirm** whether this session lists Blender MCP tools.
2. **List each tool:** name and one-line purpose, from the schema.
3. **Note in particular** whether you can:
   - set a camera by position, look-at and FOV;
   - set a Principled BSDF's base colour, roughness, metallic and transmission;
   - choose the engine (Cycles or EEVEE) and the device (CPU or GPU);
   - set samples and seed;
   - render to a file at 128 px;
   - return the image.
4. **Report** whether Atlas (`generate_gaussian_world`) appears, and that it stays off (`worlds.worldlabs = "off"`).

**Still waiting on the owner:** the go on A2 (design draft e1b0996). No pilot renders until then. A Blender-only look at one scene, to confirm the tools work, is fine.
