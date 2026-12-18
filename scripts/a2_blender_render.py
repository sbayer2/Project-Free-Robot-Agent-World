"""A2: re-render stored pseudo-marble scenes with Blender Cycles.

Renderer-robustness question (cloud design e1b0996 and b1c63f4; protocol
7ab2662, 9541766 and 8e9e47c): do the appearance-to-physics cues survive a
different renderer? This renders the SAME materials from the SAME stored cameras
in Blender, in the stored layout (<root>/<scene_id>/renders/view_XXX.png), so the
existing readouts can run unchanged.

Two paths, ONE per-render function (render_job), so they cannot drift:

* live, in the owner's open Blender (through the MCP's execute_blender_code):
  import this module from its path, then ``start_live(jobs_path, state_path)``.
  A bpy.app.timers loop renders one job per tick, re-applies every render
  setting first, stops if the fixed rig changed, shows each PNG in an Image
  Editor, and records progress so a stop resumes cleanly.
* headless (clean defaults; the cross-check path):
      blender -b --factory-startup -P scripts/a2_blender_render.py -- \
          --jobs jobs.json --log runs/.../headless_log.jsonl
  or, for a quick run without a job file:
      blender -b --factory-startup -P scripts/a2_blender_render.py -- \
          --data data/pm_f31fix_loud_cam --scenes test_000078 --arm R1 \
          --out runs/a2_pilot/x [--samples 256] [--seed 0] [--denoise]

A job is {"data", "scene", "arm", "view", "samples", "seed", "denoise", "out"},
with optional "threads" (an int fixes the thread count; default AUTO). Every
job in one run shares the pipeline and resolution given to build_rig.

Mapping from generate_mujoco.build_mjcf (flat lighting), as DECLARED
APPROXIMATIONS (OpenGL Phong against Cycles path tracing cannot be exact):
- colour pipeline: MuJoCo lights in display space with no gamma,
  pixel = clamp(rgba * light). "display" (default) copies that arithmetic:
  colours go in as given and the view transform is Raw (no encoding).
  "linear" converts rgba sRGB -> linear and encodes with Standard; under
  partial light it renders brighter than MuJoCo (enc(lin(c) * L) > c * L).
- box: 0.3 m cube centred at z = 0.151 (half_height 0.15 + 0.001).
- ground: 10 x 10 m plane at z = 0 (MuJoCo size 5 is a half-extent), rgba 0.8,
  roughness 0.5.
- object: Principled BSDF, Base Color from base_color rgb (per pipeline),
  Roughness and Metallic from appearance_params; alpha ignored (always 1).
  R1: Transmission Weight 0 and IOR 1.5 for every material, so R1 carries what
  MuJoCo showed. R2: Transmission Weight and IOR from the sample (descriptive).
- lights: MuJoCo's default spot at (0, 0, 3) pointing down (diffuse 0.8,
  cutoff 45 degrees, exponent 10, attenuation 1 0 0, shadows) is a point light
  with no distance falloff (Light Falloff "Constant") masked by cos(angle)^10
  inside 45 degrees, strength 4 pi^2 * 0.8: a strength-1 light gives a white
  Lambertian floor radiance 0.0252 ~ 1 / (4 pi^2), measured, and the mask
  matched cos^10 at r = 0.5 to 2.9 m within 0.01. Headlight: a Sun along each
  camera's view, strength pi * 0.6, no shadow, angle 0 (a point-like source, as
  MuJoCo's directional headlight; a wider sun disk would widen glossy
  highlights). Box and floor are built from explicit vertices (no operators),
  so the live and headless builds are identical. Ambient: world colour 0.4 for
  lighting rays only; camera rays see black, as MuJoCo's background.
- camera: perspective, vertical FOV 45 degrees (MuJoCo's default fovy),
  at each frame's stored position, aimed at its look_at with world +Z up.
- render (safeguard A, every pixel-affecting setting explicit, re-applied
  before every job): Cycles on the CPU; adaptive sampling off; no clamping
  (direct 0, indirect 0; factory indirect is 10); Filter Glossy 0 (factory
  1.0 would blur the roughness cue); factory bounce counts; light tree on;
  Blackman-Harris 1.5 px filter; no dither (factory 1.0); no compositing,
  sequencer or motion blur; display sRGB, look None, exposure 0, gamma 1;
  8-bit RGB PNG at 100 %.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback

import bpy  # type: ignore
from mathutils import Vector  # type: ignore

BOX_SIZE = 0.3
BOX_Z = 0.151
GROUND_SIZE = 10.0
GROUND_RGB = (0.8, 0.8, 0.8)
GROUND_ROUGHNESS = 0.5
OVERHEAD_DIFFUSE = 0.8
SPOT_STRENGTH = 4.0 * math.pi ** 2 * OVERHEAD_DIFFUSE
SPOT_EXPONENT = 10.0
SPOT_CUTOFF_DEG = 45.0
HEADLIGHT_DIFFUSE = 0.6
AMBIENT = 0.4
FOVY_DEG = 45.0
R1_IOR = 1.5
RIG = ("cam", "ground", "headlight", "obj", "overhead")


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def colour(rgb, pipeline: str) -> tuple:
    if pipeline == "linear":
        rgb = [srgb_to_linear(c) for c in rgb]
    return (*rgb, 1.0)


def principled(mat):
    mat.use_nodes = True
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


# -- safeguard A -------------------------------------------------------------

def apply_settings(scene, res: int, pipeline: str, job: dict | None = None) -> None:
    """Set every pixel-affecting setting; never rely on a default."""
    r = scene.render
    r.engine = "CYCLES"
    cy = scene.cycles
    cy.device = "CPU"
    cy.use_adaptive_sampling = False
    cy.use_animated_seed = False
    cy.sample_offset = 0
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    cy.blur_glossy = 0.0
    cy.caustics_reflective = True
    cy.caustics_refractive = True
    cy.max_bounces = 12
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 4
    cy.transmission_bounces = 12
    cy.volume_bounces = 0
    cy.transparent_max_bounces = 8
    cy.use_light_tree = True
    cy.light_sampling_threshold = 0.01
    cy.film_exposure = 1.0
    cy.pixel_filter_type = "BLACKMAN_HARRIS"
    cy.filter_width = 1.5
    for vl in scene.view_layers:
        vl.samples = 0  # no per-layer override
    r.film_transparent = False
    r.use_motion_blur = False
    r.use_compositing = False
    r.use_sequencer = False
    r.use_border = False
    r.use_simplify = False
    r.use_persistent_data = False
    r.dither_intensity = 0.0
    r.resolution_x = r.resolution_y = res
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    im = r.image_settings
    im.file_format = "PNG"
    im.color_mode = "RGB"
    im.color_depth = "8"
    im.compression = 15
    scene.display_settings.display_device = "sRGB"
    vs = scene.view_settings
    vs.view_transform = "Raw" if pipeline == "display" else "Standard"
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0
    vs.use_curve_mapping = False
    job = job or {}
    threads = job.get("threads")
    if threads:
        r.threads_mode = "FIXED"
        r.threads = int(threads)
    else:
        r.threads_mode = "AUTO"
    cy.samples = int(job.get("samples", 256))
    cy.seed = int(job.get("seed", 0))
    cy.use_denoising = bool(job.get("denoise", False))
    if cy.use_denoising:
        cy.denoiser = "OPENIMAGEDENOISE"


def _plain(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, set):
        return sorted(v)
    try:
        return [_plain(x) for x in v]
    except TypeError:
        return str(v)


def rna_dict(struct) -> dict:
    out = {}
    for p in struct.bl_rna.properties:
        if p.identifier == "rna_type" or p.type in ("POINTER", "COLLECTION"):
            continue
        try:
            out[p.identifier] = _plain(getattr(struct, p.identifier))
        except Exception:
            continue
    return out


def node_values(tree) -> dict:
    out = {}
    for n in tree.nodes:
        vals = {}
        for s in n.inputs:
            if hasattr(s, "default_value"):
                vals[s.name] = _plain(s.default_value)
        if getattr(n, "operation", None):
            vals["operation"] = n.operation
        out[f"{n.name} ({n.bl_idname})"] = vals
    return out


def dump_settings(scene) -> dict:
    d = {"render": rna_dict(scene.render), "cycles": rna_dict(scene.cycles),
         "image": rna_dict(scene.render.image_settings),
         "view": rna_dict(scene.view_settings), "display": rna_dict(scene.display_settings),
         "sequencer_colorspace": rna_dict(scene.sequencer_colorspace_settings),
         "view_layers": {vl.name: rna_dict(vl) for vl in scene.view_layers},
         "world": node_values(scene.world.node_tree) if scene.world else None,
         "objects": {}}
    for o in scene.objects:
        e = {"type": o.type, "location": _plain(o.location),
             "rotation_mode": o.rotation_mode,
             "rotation_quaternion": _plain(o.rotation_quaternion),
             "rotation_euler": _plain(o.rotation_euler), "scale": _plain(o.scale)}
        if o.type == "LIGHT":
            e["light"] = rna_dict(o.data)
            if o.data.node_tree:
                e["light_nodes"] = node_values(o.data.node_tree)
        elif o.type == "CAMERA":
            e["camera"] = rna_dict(o.data)
        elif o.type == "MESH":
            e["dimensions"] = _plain(o.dimensions)
            e["materials"] = {m.name: node_values(m.node_tree)
                              for m in o.data.materials if m and m.node_tree}
        d["objects"][o.name] = e
    return d


# -- the rig -------------------------------------------------------------------

def setup_world(scene) -> None:
    world = bpy.data.worlds.new("A2World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    light_bg = nt.nodes.new("ShaderNodeBackground")
    light_bg.inputs["Color"].default_value = (AMBIENT, AMBIENT, AMBIENT, 1.0)
    light_bg.inputs["Strength"].default_value = 1.0
    cam_bg = nt.nodes.new("ShaderNodeBackground")
    cam_bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    cam_bg.inputs["Strength"].default_value = 1.0
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(light_bg.outputs["Background"], mix.inputs[1])
    nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def add_spot_overhead(scene):
    """MuJoCo's default spot light: no distance falloff, cos^10 inside 45 deg."""
    light = bpy.data.lights.new("overhead", "POINT")
    light.energy = 1.0
    light.shadow_soft_size = 0.0  # hard shadows, as MuJoCo's shadow map
    light.use_shadow = True
    light.use_nodes = True
    nt = light.node_tree
    emission = next(n for n in nt.nodes if n.type == "EMISSION")
    falloff = nt.nodes.new("ShaderNodeLightFalloff")
    falloff.inputs["Strength"].default_value = SPOT_STRENGTH
    coord = nt.nodes.new("ShaderNodeTexCoord")  # Normal = emission direction
    xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    cos_a = nt.nodes.new("ShaderNodeMath")
    cos_a.operation = "MULTIPLY"
    cos_a.inputs[1].default_value = -1.0  # the spot points down (-Z)
    power = nt.nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    power.inputs[1].default_value = SPOT_EXPONENT
    inside = nt.nodes.new("ShaderNodeMath")
    inside.operation = "GREATER_THAN"
    inside.inputs[1].default_value = math.cos(math.radians(SPOT_CUTOFF_DEG))
    mask = nt.nodes.new("ShaderNodeMath")
    mask.operation = "MULTIPLY"
    strength = nt.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    links = nt.links
    links.new(coord.outputs["Normal"], xyz.inputs[0])
    links.new(xyz.outputs["Z"], cos_a.inputs[0])
    links.new(cos_a.outputs[0], power.inputs[0])
    links.new(cos_a.outputs[0], inside.inputs[0])
    links.new(power.outputs[0], mask.inputs[0])
    links.new(inside.outputs[0], mask.inputs[1])
    links.new(mask.outputs[0], strength.inputs[0])
    links.new(falloff.outputs["Constant"], strength.inputs[1])
    links.new(strength.outputs[0], emission.inputs["Strength"])
    obj = bpy.data.objects.new("overhead", light)
    scene.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 3.0)
    return obj


def add_headlight(scene):
    light = bpy.data.lights.new("headlight", "SUN")
    light.energy = math.pi * HEADLIGHT_DIFFUSE
    light.use_shadow = False
    light.angle = 0.0
    obj = bpy.data.objects.new("headlight", light)
    scene.collection.objects.link(obj)
    return obj


def build_rig(scene, pipeline: str = "display", res: int = 128) -> dict:
    """Clear the scene and build the fixed A2 rig. Returns the rig handles."""
    for o in list(scene.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    apply_settings(scene, res, pipeline)
    setup_world(scene)
    gmesh = bpy.data.meshes.new("ground")
    h = GROUND_SIZE / 2
    gmesh.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new("ground", gmesh)
    scene.collection.objects.link(ground)
    gmat = bpy.data.materials.new("ground_mat")
    g = principled(gmat)
    g.inputs["Base Color"].default_value = colour(GROUND_RGB, pipeline)
    g.inputs["Roughness"].default_value = GROUND_ROUGHNESS
    g.inputs["Metallic"].default_value = 0.0
    gmesh.materials.append(gmat)

    s = BOX_SIZE / 2
    verts = [(x, y, z) for x in (-s, s) for y in (-s, s) for z in (-s, s)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    bmesh_ = bpy.data.meshes.new("obj")
    bmesh_.from_pydata(verts, [], faces)
    bmesh_.update()
    box = bpy.data.objects.new("obj", bmesh_)
    scene.collection.objects.link(box)
    box.location = (0.0, 0.0, BOX_Z)
    bmat = bpy.data.materials.new("obj_mat")
    principled(bmat)
    bmesh_.materials.append(bmat)

    add_spot_overhead(scene)
    headlight = add_headlight(scene)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(FOVY_DEG)
    cam_data.shift_x = cam_data.shift_y = 0.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return {"scene": scene, "bmat": bmat, "cam": cam, "headlight": headlight,
            "pipeline": pipeline, "res": res, "samples_cache": {},
            "fixed": rig_signature(scene)}


def rig_signature(scene) -> dict:
    """What must not change between renders: names, types, fixed transforms."""
    sig = {}
    for o in scene.objects:
        e = {"type": o.type}
        if o.name in ("ground", "obj", "overhead"):
            e["location"] = [round(v, 9) for v in o.location]
            e["dimensions"] = [round(v, 9) for v in o.dimensions]
        sig[o.name] = e
    return sig


def check_rig(rig: dict) -> None:
    now = rig_signature(rig["scene"])
    if now != rig["fixed"]:
        raise RuntimeError(f"rig changed: expected {rig['fixed']}, found {now}")


def set_material(bmat, params: dict, arm: str, pipeline: str) -> None:
    b = principled(bmat)
    b.inputs["Base Color"].default_value = colour(params["base_color"][:3], pipeline)
    b.inputs["Roughness"].default_value = params["roughness"]
    b.inputs["Metallic"].default_value = params["metallic"]
    if arm == "R1":
        b.inputs["Transmission Weight"].default_value = 0.0
        b.inputs["IOR"].default_value = R1_IOR
    elif arm == "R2":
        b.inputs["Transmission Weight"].default_value = params["transmission"]
        b.inputs["IOR"].default_value = params["ior"]
    else:
        raise ValueError(f"unknown arm {arm!r}")


def aim(obj, position, look_at) -> None:
    obj.location = Vector(position)
    direction = Vector(look_at) - Vector(position)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def load_sample(rig: dict, data: str, scene_id: str) -> dict:
    key = (data, scene_id)
    if key not in rig["samples_cache"]:
        with open(os.path.join(data, scene_id, "sample.json")) as fh:
            rig["samples_cache"][key] = json.load(fh)
    return rig["samples_cache"][key]


def render_job(rig: dict, job: dict) -> float:
    """THE per-render step, shared by the live and headless paths."""
    scene = rig["scene"]
    check_rig(rig)
    apply_settings(scene, rig["res"], rig["pipeline"], job)
    sample = load_sample(rig, job["data"], job["scene"])
    set_material(rig["bmat"], sample["material_truth"]["appearance_params"], job["arm"],
                 rig["pipeline"])
    frame = next(f for f in sample["appearance"]["frames"] if f["index"] == job["view"])
    aim(rig["cam"], frame["position"], frame["look_at"])
    rig["headlight"].rotation_mode = "QUATERNION"
    rig["headlight"].rotation_quaternion = rig["cam"].rotation_quaternion.copy()
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    scene.render.filepath = job["out"]
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return time.perf_counter() - t0


# -- provenance (safeguard C) --------------------------------------------------

def script_sha256() -> str | None:
    try:
        with open(os.path.abspath(__file__), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def provenance(scene, path: str) -> dict:
    return {"path": path, "script": os.path.abspath(__file__), "script_sha256": script_sha256(),
            "blender": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode(),
            "build_branch": bpy.app.build_branch.decode(),
            "build_date": bpy.app.build_date.decode(), "platform": platform.platform(),
            "background": bool(bpy.app.background), "factory_startup": "--factory-startup" in sys.argv,
            "addons": sorted(bpy.context.preferences.addons.keys()),
            "blend_file": bpy.data.filepath, "settings": dump_settings(scene)}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _append(path: str, rec: dict) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


# -- headless path --------------------------------------------------------------

def make_jobs(data, scenes, arm, views, samples, seed, denoise, out) -> list[dict]:
    jobs = []
    for sid in scenes:
        for v in views:
            jobs.append({"data": data, "scene": sid, "arm": arm, "view": v,
                         "samples": samples, "seed": seed, "denoise": denoise,
                         "out": os.path.join(out, sid, "renders", f"view_{v:03d}.png")})
    return jobs


def run_headless(jobs: list[dict], log: str, pipeline: str, res: int) -> None:
    rig = build_rig(bpy.context.scene, pipeline, res)
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    _append(log, {"event": "start", "time": _now(), "n": len(jobs),
                  "provenance": provenance(rig["scene"], "headless")})
    for i, job in enumerate(jobs):
        sec = render_job(rig, job)
        _append(log, {"event": "render", "i": i, "path": "headless", "out": job["out"],
                      "seconds": sec})
    _append(log, {"event": "end", "time": _now(), "ticks": len(jobs),
                  "settings_after": dump_settings(rig["scene"])})
    print(f"A2 headless: {len(jobs)} renders", flush=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", help="a job list (JSON); else --data/--scenes/--arm/--out")
    p.add_argument("--log", help="JSONL log (default <out>/log.jsonl or <jobs>.headless.jsonl)")
    p.add_argument("--data")
    p.add_argument("--scenes", nargs="+")
    p.add_argument("--arm", choices=["R1", "R2"])
    p.add_argument("--out")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--denoise", action="store_true", help="OpenImageDenoise on")
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--pipeline", default="display", choices=["display", "linear"])
    p.add_argument("--views", type=int, nargs="*", default=list(range(16)))
    return p.parse_args(argv)


def main(argv: list[str]) -> None:
    a = parse_args(argv)
    if a.jobs:
        with open(a.jobs) as fh:
            jobs = json.load(fh)
        log = a.log or a.jobs + ".headless.jsonl"
    else:
        jobs = make_jobs(os.path.abspath(a.data), a.scenes, a.arm, a.views, a.samples,
                         a.seed, a.denoise, os.path.abspath(a.out))
        log = a.log or os.path.join(a.out, "log.jsonl")
    run_headless(jobs, log, a.pipeline, a.res)


# -- live path ----------------------------------------------------------------------

_LIVE: dict = {}


def _image_editors():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "IMAGE_EDITOR":
                yield area


def show_png(path: str, label: str) -> None:
    """Load the newest PNG into every Image Editor, named with its label."""
    prev = _LIVE.get("shown")
    img = bpy.data.images.load(path, check_existing=False)
    img.name = label
    for area in _image_editors():
        area.spaces.active.image = img
        area.tag_redraw()
    if prev is not None and prev.name in bpy.data.images:
        bpy.data.images.remove(prev)
    _LIVE["shown"] = img


def _state_write(state_path: str, st: dict) -> None:
    tmp = state_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh, indent=1)
    os.replace(tmp, state_path)


def _tick():
    L = _LIVE
    st = L["state"]
    if L.get("stop"):
        st["stopped"] = _now()
        _state_write(L["state_path"], st)
        print("A2 live: stopped at", st["next"], flush=True)
        return None
    i = st["next"]
    if i >= len(L["jobs"]):
        st["finished"] = _now()
        _append(L["log"], {"event": "end", "time": _now(), "ticks": L["ticks"],
                           "settings_after": dump_settings(L["rig"]["scene"])})
        _state_write(L["state_path"], st)
        print("A2 live: finished", flush=True)
        return None
    job = L["jobs"][i]
    try:
        sec = render_job(L["rig"], job)
    except Exception as e:  # stop rather than continue silently
        st["error"] = {"i": i, "error": repr(e), "traceback": traceback.format_exc()}
        _state_write(L["state_path"], st)
        print("A2 live: ERROR at", i, repr(e), flush=True)
        return None
    L["ticks"] += 1
    _append(L["log"], {"event": "render", "i": i, "path": "live", "out": job["out"],
                       "seconds": sec})
    st["next"] = i + 1
    st["updated"] = _now()
    _state_write(L["state_path"], st)
    label = (f"n{job['samples']} s{job['seed']}{' oidn' if job.get('denoise') else ''} "
             f"{job['scene']} v{job['view']:02d} ({i + 1}/{len(L['jobs'])})")
    try:
        show_png(job["out"], label)
    except Exception as e:
        print("A2 live: display failed (render kept):", repr(e), flush=True)
    return L.get("interval", 0.02)


def start_live(jobs_path: str, state_path: str, pipeline: str = "display", res: int = 128,
               interval: float = 0.02) -> str:
    """Build the rig in the open Blender and render the job list one per timer tick.
    Resumes from state_path's "next" if it exists."""
    if bpy.app.timers.is_registered(_tick):
        return "already running"
    with open(jobs_path) as fh:
        jobs = json.load(fh)
    st = {"jobs": jobs_path, "next": 0, "n": len(jobs)}
    if os.path.exists(state_path):
        with open(state_path) as fh:
            old = json.load(fh)
        if old.get("jobs") == jobs_path and old.get("n") == len(jobs):
            st["next"] = old.get("next", 0)
    rig = build_rig(bpy.context.scene, pipeline, res)
    log = os.path.splitext(state_path)[0] + "_log.jsonl"
    st["started"] = _now()
    _append(log, {"event": "start", "time": _now(), "n": len(jobs), "from": st["next"],
                  "provenance": provenance(rig["scene"], "live")})
    _LIVE.clear()
    _LIVE.update({"jobs": jobs, "state": st, "state_path": state_path, "rig": rig,
                  "log": log, "ticks": 0, "interval": interval})
    _state_write(state_path, st)
    bpy.app.timers.register(_tick, first_interval=0.5)
    return f"started at {st['next']} of {len(jobs)}"


def stop_live() -> str:
    _LIVE["stop"] = True
    return "stop requested"


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
