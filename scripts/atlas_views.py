"""B-prime, Blender side: render an imported Atlas world from its input camera and
three novel views about the box (+30, -30 and 180 degrees of azimuth).

Run inside Blender (through the MCP's execute_blender_code), after
generate_gaussian_world has imported a world. The add-on reports the world's
input viewpoint (position and view direction); this module:

- finds the box: the first dense cluster (>= 30 splats in 0.4 m) among the
  splats within 0.15 m of the input camera's view ray (0.2-8 m out); its front
  face times 2.6 / 2.4 (our rig's centre-to-front distance ratio) gives the
  centre, in Atlas's own scale;
- finds "up": Atlas's floor is not Blender's z = 0 plane in practice, so up is
  the smallest-variance axis of the splats 0.2-8 m along the view direction
  (the floor dominates them), signed so the camera is above it;
- places the input camera, and three more at the same distance from the box
  centre, rotated about "up" through the box by +30, -30 and 180 degrees, all
  looking at the box with "up" as the image's vertical, vertical FOV 45 degrees;
- renders each with the scene's engine (EEVEE) at 720 x 720, with every other
  imported world hidden, and writes views.json with the geometry.

Descriptive only; nothing here is graded. Splats light themselves, so scene
lights do not change them.
"""

from __future__ import annotations

import json
import math
import os

import bpy  # type: ignore
import numpy as np
from mathutils import Matrix, Vector  # type: ignore

AZIMUTHS = (("input", 0.0), ("az_p30", 30.0), ("az_m30", -30.0), ("az_180", 180.0))


def splats(world: str):
    root = bpy.data.objects[world]
    return next(c for c in root.children_recursive if c.type == "POINTCLOUD")


def positions(obj) -> np.ndarray:
    n = len(obj.data.points)
    p = np.empty(n * 3, dtype=np.float32)
    obj.data.attributes["position"].data.foreach_get("vector", p)
    m = np.array(obj.matrix_world)
    return p.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]


def locate(world: str, cam_pos, cam_dir) -> dict:
    P = positions(splats(world))
    C = np.asarray(cam_pos, float)
    d = np.asarray(cam_dir, float)
    d /= np.linalg.norm(d)
    rel = P - C
    t = rel @ d
    near = (t > 0.2) & (t < 8.0)
    perp = np.linalg.norm(rel - np.outer(t, d), axis=1)
    ray = np.sort(t[near & (perp < 0.15)])
    if len(ray) == 0:
        raise RuntimeError("no splats on the view ray")
    # The box is the first DENSE cluster on the ray: the first 0.4 m window holding
    # >= 30 splats. (Stray haze splats near the camera fooled a first-hits rule: 6
    # within 0.8 m in S2, 25 within 1 m in M2.) Its front face is the first 0.2 m bin
    # of that window with >= 5 splats; in our rig the camera is 2.6 m from the box
    # centre and about 2.4 m from the front face, so centre = front x 2.6 / 2.4,
    # which also follows Atlas's per-world scale.
    edges = np.arange(0.2, 8.01, 0.2)
    h, _ = np.histogram(ray, bins=edges)
    win = h[:-1] + h[1:]
    k = int(np.argmax(win >= 30)) if (win >= 30).any() else int(np.argmax(win))
    front_bin = k if h[k] >= 5 else k + 1
    t_front = float(edges[front_bin])
    hits = ray[(ray >= t_front) & (ray < t_front + 0.4)]
    B = C + t_front * (2.6 / 2.4) * d
    Q = P[near] - P[near].mean(0)
    _, vecs = np.linalg.eigh(np.cov(Q.T))
    up = vecs[:, 0]
    if (C - P[near].mean(0)) @ up < 0:
        up = -up
    return {"box_centre": B.tolist(), "up": up.tolist(), "hits_used": int(len(hits)),
            "box_front_m": t_front, "first_hit_m": float(ray[0]), "n_splats": int(len(P))}


def look_matrix(pos, target, up) -> Matrix:
    f = Vector(target) - Vector(pos)
    f.normalize()
    r = f.cross(Vector(up))
    r.normalize()
    u = r.cross(f)
    rot = Matrix((r, u, -f)).transposed()  # columns: camera x, y, z
    m = rot.to_4x4()
    m.translation = Vector(pos)
    return m


def render_views(world: str, cam_pos, cam_dir, out_dir: str, res: int = 720) -> dict:
    scene = bpy.context.scene
    geo = locate(world, cam_pos, cam_dir)
    B, up = Vector(geo["box_centre"]), Vector(geo["up"])
    for o in bpy.data.objects:  # show only this world
        if o.type == "POINTCLOUD":
            o.hide_render = o.hide_viewport = o not in bpy.data.objects[world].children_recursive
    r = Vector(cam_pos) - B
    os.makedirs(out_dir, exist_ok=True)
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    views = {}
    for name, az in AZIMUTHS:
        pos = B + Matrix.Rotation(math.radians(az), 3, up) @ r
        cd = bpy.data.cameras.get(f"{world}_{name}") or bpy.data.cameras.new(f"{world}_{name}")
        cd.sensor_fit = "VERTICAL"
        cd.angle_y = math.radians(45.0)
        cam = bpy.data.objects.get(f"{world}_{name}") or bpy.data.objects.new(f"{world}_{name}", cd)
        if cam.name not in scene.collection.objects:
            scene.collection.objects.link(cam)
        cam.matrix_world = look_matrix(pos, B, up)
        scene.camera = cam
        scene.render.filepath = os.path.join(out_dir, f"{name}.png")
        bpy.ops.render.render(write_still=True)
        views[name] = {"azimuth_deg": az, "position": list(pos)}
    out = {"world": world, "input_cam_pos": list(cam_pos), "input_cam_dir": list(cam_dir),
           "engine": scene.render.engine, "res": res, **geo, "views": views}
    with open(os.path.join(out_dir, "views.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out
