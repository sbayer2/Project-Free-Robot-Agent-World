"""A2 pilot: re-render stored pseudo-marble scenes with Blender Cycles.

Renderer-robustness question (cloud design draft e1b0996, corrections b1c63f4):
do the appearance-to-physics cues survive a different renderer? This script
renders the SAME materials from the SAME stored cameras in Blender, writing the
stored layout (<out>/<scene_id>/renders/view_XXX.png) so the existing readouts
can run unchanged. Pilot only; nothing here is frozen.

Run headless, inside Blender (not plain CPython):

    blender -b --factory-startup -P scripts/a2_blender_render.py -- \
        --data data/pm_f31fix_loud_cam --scenes test_000078 train_000228 \
        --arm R1 --out runs/a2_pilot/R1_d0_a [--samples 256] [--seed 0] [--denoise]

Mapping from generate_mujoco.build_mjcf (flat lighting), as DECLARED
APPROXIMATIONS (OpenGL Phong against Cycles path tracing cannot be exact):
- box: 0.3 m cube centred at z = 0.151 (half_height 0.15 + 0.001).
- colour pipeline (--pipeline): MuJoCo lights in display space with no gamma,
  pixel = clamp(rgba * light). "display" (default) copies that arithmetic:
  colours go in as given and the view transform is Raw (no encoding), so each
  light term matches MuJoCo's in the same units. "linear" treats rgba as sRGB
  display values, converts them to linear and encodes with Standard; under
  partial light it renders brighter than MuJoCo (enc(lin(c) * L) > c * L).
- ground: 10 x 10 m plane at z = 0 (MuJoCo size 5 is a half-extent), rgba 0.8,
  roughness 0.5.
- object: Principled BSDF. Base Color from base_color rgb (per --pipeline);
  Roughness and Metallic from appearance_params. Alpha is ignored (always 1).
  R1: Transmission Weight 0 and IOR at the Principled default for every
  material, so R1 carries what MuJoCo showed. R2: Transmission Weight and IOR
  from the sample (descriptive arm).
- lights: overhead = MuJoCo's default spot light at (0, 0, 3) pointing down
  (diffuse 0.8, cutoff 45 degrees, exponent 10, attenuation 1 0 0, shadows):
  a point light with no distance falloff (Light Falloff "Constant") whose
  strength is masked by cos(angle)^10 inside 45 degrees and 0 outside. Its
  strength 4 pi^2 * 0.8 gives a white Lambertian floor under it radiance 0.8,
  measured: a strength-1 light gives 0.0252 ~ 1 / (4 pi^2), and the mask
  matched cos^10 at r = 0.5 to 2.9 m within 0.01. Headlight: a Sun along each
  camera's view, strength pi * 0.6, no shadow (MuJoCo's headlight casts none);
  the pi makes a Lambertian radiance rho * S / pi equal rho * 0.6 * cos.
  Ambient: world colour 0.4 for lighting rays only; camera rays see black,
  as MuJoCo's background renders black. Phong specular is not reproduced.
- camera: perspective, vertical FOV 45 degrees (MuJoCo's default fovy, which
  build_mjcf never overrides), placed at each frame's stored position and
  aimed at its stored look_at with world +Z up, as MuJoCo's free camera.
- Cycles on the CPU (not the Metal GPU, per F31a), fixed samples and seed,
  adaptive sampling off, 8-bit RGB PNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time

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


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="stored world directory")
    p.add_argument("--scenes", nargs="+", required=True, help="scene ids")
    p.add_argument("--arm", required=True, choices=["R1", "R2"])
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--denoise", action="store_true", help="OpenImageDenoise on")
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--pipeline", default="display", choices=["display", "linear"])
    p.add_argument("--views", type=int, nargs="*", default=None,
                   help="view indices to render (default: all)")
    return p.parse_args(argv)


def colour(rgb, pipeline: str) -> tuple:
    if pipeline == "linear":
        rgb = [srgb_to_linear(c) for c in rgb]
    return (*rgb, 1.0)


def principled(mat):
    mat.use_nodes = True
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def setup_render(scene, args) -> None:
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.device = "CPU"
    cy.samples = args.samples
    cy.seed = args.seed
    cy.use_animated_seed = False
    cy.use_adaptive_sampling = False
    cy.use_denoising = bool(args.denoise)
    if args.denoise:
        cy.denoiser = "OPENIMAGEDENOISE"
    r = scene.render
    r.resolution_x = r.resolution_y = args.res
    r.resolution_percentage = 100
    r.film_transparent = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    vs = scene.view_settings
    vs.view_transform = "Raw" if args.pipeline == "display" else "Standard"
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0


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
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(light_bg.outputs["Background"], mix.inputs[1])
    nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def add_sun(name: str, strength: float, shadow: bool):
    light = bpy.data.lights.new(name, "SUN")
    light.energy = strength
    light.use_shadow = shadow
    obj = bpy.data.objects.new(name, light)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_spot_overhead():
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
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 3.0)
    return obj


def build_scene(scene, pipeline: str):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=GROUND_SIZE, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "ground"
    gmat = bpy.data.materials.new("ground_mat")
    g = principled(gmat)
    g.inputs["Base Color"].default_value = colour(GROUND_RGB, pipeline)
    g.inputs["Roughness"].default_value = GROUND_ROUGHNESS
    g.inputs["Metallic"].default_value = 0.0
    ground.data.materials.append(gmat)

    bpy.ops.mesh.primitive_cube_add(size=BOX_SIZE, location=(0.0, 0.0, BOX_Z))
    box = bpy.context.active_object
    box.name = "obj"
    bmat = bpy.data.materials.new("obj_mat")
    box.data.materials.append(bmat)

    add_spot_overhead()
    headlight = add_sun("headlight", math.pi * HEADLIGHT_DIFFUSE, shadow=False)

    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(FOVY_DEG)
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return bmat, cam, headlight


def set_material(bmat, params: dict, arm: str, pipeline: str) -> None:
    b = principled(bmat)
    rgb = params["base_color"][:3]
    b.inputs["Base Color"].default_value = colour(rgb, pipeline)
    b.inputs["Roughness"].default_value = params["roughness"]
    b.inputs["Metallic"].default_value = params["metallic"]
    if arm == "R1":
        b.inputs["Transmission Weight"].default_value = 0.0
        b.inputs["IOR"].default_value = 1.5  # same for every material in R1
    else:
        b.inputs["Transmission Weight"].default_value = params["transmission"]
        b.inputs["IOR"].default_value = params["ior"]


def aim(obj, position, look_at) -> None:
    obj.location = Vector(position)
    direction = Vector(look_at) - Vector(position)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def script_sha256() -> str | None:
    try:
        with open(os.path.abspath(__file__), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    scene = bpy.context.scene
    setup_render(scene, args)
    setup_world(scene)
    bmat, cam, headlight = build_scene(scene, args.pipeline)
    os.makedirs(args.out, exist_ok=True)
    log = {"args": vars(args), "blender": bpy.app.version_string,
           "platform": platform.platform(), "script_sha256": script_sha256(),
           "fovy_deg_check": math.degrees(cam.data.angle_y),
           "view_transform": scene.view_settings.view_transform,
           "scenes": {}}
    t_all = time.perf_counter()
    for sid in args.scenes:
        sample = json.load(open(os.path.join(args.data, sid, "sample.json")))
        set_material(bmat, sample["material_truth"]["appearance_params"], args.arm,
                     args.pipeline)
        rdir = os.path.join(args.out, sid, "renders")
        os.makedirs(rdir, exist_ok=True)
        frames = sample["appearance"]["frames"]
        if args.views is not None:
            frames = [f for f in frames if f["index"] in set(args.views)]
        times = []
        for f in frames:
            aim(cam, f["position"], f["look_at"])
            headlight.rotation_mode = "QUATERNION"
            headlight.rotation_quaternion = cam.rotation_quaternion.copy()
            scene.render.filepath = os.path.join(rdir, f["file"])
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            times.append(time.perf_counter() - t0)
        log["scenes"][sid] = {"seconds_per_view": times, "n_views": len(times)}
        print(f"A2 {args.arm} {sid}: {len(times)} views, "
              f"mean {sum(times) / len(times):.2f} s/view", flush=True)
    log["seconds_total"] = time.perf_counter() - t_all
    with open(os.path.join(args.out, "timings.json"), "w") as fh:
        json.dump(log, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
