"""The cell around the robot and objects: table, lighting and colours. Values live in environment.json.

Five sections, each replaceable on its own:
  table     the real table from Lionel's Stray Scanner rebuild (tooling/outputs/3d stray scanner capture,
            2026-11-29), placed in the arm's frame, plus its colour
  lighting  lights, headlight, shadow resolution and background (they replace the RUA fixture's single light)
  colours   the arm's colours by part, and the real camera pixels they are tuned to
  wrist_camera  how the real wrist camera sits relative to the arm model's nominal mount
  solver    contact solver extras on top of the fitted arm model's options

tools/tune_colours.py renders the scene, measures table / arm parts with MuJoCo's segmentation and rescales the
table and arm colours until the rendered pixels match the real targets; re-run it after changing the lighting.
scene/tissue_sim.py reads environment.json at start (--env picks another file).

Arm parts are grouped by mesh name, as the RUA fixture names them (arm_<stl name>):
  printed  -> 3D-printed SO-101 parts (white on the real arm)
  motor    -> STS3215 servos (black)
  gripper  -> soft-gripper fingers, carrier and body (white TPU / print)
  camera   -> wrist-camera mount and board (black)
"""

import copy
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_FILE = Path(__file__).with_name("environment.json")

PRINTED = ("base_so101", "base_motor_holder", "motor_holder_so101", "rotation_pitch", "upper_arm", "under_arm",
           "wrist_roll_pitch", "waveshare_mounting_plate")
GRIPPER = ("fixed_finger", "moving_finger", "moving_carrier", "arm_body")
CAMERA = ("camera_mount",)

DEFAULTS = {
    # Arm frame: the arm sits at the table's far edge facing the camera; the table is 1.0 m along the arm's x and
    # 1.4 m along y, with a 10 cm black rail across it. The camera is 66 cm in front of the base and 17.8 cm on the
    # camera side of the table centre, so the centre is at x = 0.66 - 0.178 = 0.482. Top surface at z = 0.
    "table": {"centre_xy": [0.482, 0.0], "size_xy": [1.0, 1.4], "top_thickness": 0.03, "height": 0.727,
              "rail_width": 0.10, "rgba": [0.46, 0.39, 0.30, 1.0], "reflectance": 0.0,
              # Light wood grain, generated at start: brightness varies by +-strength around the tuned colour; streaks
              # run along `direction` (x or y); scale_m is the width of one texture tile on the table.
              "grain": {"strength": 0.10, "direction": "y", "scale_m": 0.5, "seed": 7},
              "rail_rgba": [0.06, 0.06, 0.06, 1], "leg_rgba": [0.12, 0.12, 0.12, 1], "ground_rgba": [0.35, 0.35, 0.36, 1]},
    # The real room: bright ceiling lamps above the table, daylight from windows on one side. pos/dir in the arm's
    # frame (m); directional = sun-like; castshadow draws (hard-edged) shadows, so keep one shadow-casting light.
    "lighting": {
        "headlight": {"ambient": [0.22, 0.22, 0.22], "diffuse": [0.30, 0.30, 0.30]},
        "shadowsize": 4096,
        "lights": [
            {"name": "ceiling_key", "pos": [0.35, 0.15, 2.4], "dir": [-0.15, -0.05, -1.0], "directional": True,
             "diffuse": [0.62, 0.60, 0.55], "castshadow": True},
            {"name": "ceiling_fill", "pos": [0.9, -0.8, 2.2], "dir": [-0.3, 0.3, -1.0], "directional": True,
             "diffuse": [0.22, 0.22, 0.22], "castshadow": False},
            {"name": "window", "pos": [0.2, 2.0, 1.0], "dir": [0.0, -1.0, -0.35], "directional": True,
             "diffuse": [0.20, 0.22, 0.25], "castshadow": False},
        ],
        "sky_rgb": [[0.80, 0.78, 0.74], [0.55, 0.52, 0.48]],  # background: bright room, warm walls
    },
    "colours": {
        "arm": {"printed": [0.95, 0.96, 0.95, 1], "motor": [0.08, 0.09, 0.11, 1],
                "gripper": [0.95, 0.96, 0.95, 1], "camera": [0.08, 0.09, 0.11, 1]},
        # Real camera pixels the table and arm colours are tuned to (median over the part, plastic_bowl capture).
        "targets_rgb": {"table": [118, 99, 78], "printed": [207, 220, 223], "motor": [21, 28, 40]},
    },
    # Tilt of the sim wrist camera from the model's nominal mount (+ = further up its image, away from the gripper).
    # 0 matches the real arm: with it, the point that ends up between the fingertips projects to (0.49, 0.60) at
    # pick_gap's fine-servo pose, vs its real-arm --grasp-pixel 0.51,0.60 (checked 11-29). gap/wrist.py's note that
    # the camera looks ~25 deg shallower than the model is about its look pose; 25 here would put that point at 0.93.
    "wrist_camera": {"pitch_up_deg": 0.0, "fovy": None},
    # MuJoCo's soft contacts let a held object creep: friction holds it only approximately, so the 1.5 g tissue
    # slid out of the closed jaw during a slow lift (11-29), worse the slower the lift. The noslip pass removes
    # slip at friction contacts after each step, i.e. static friction while the grip force suffices. 0 = off.
    "solver": {"noslip_iterations": 20, "arena_mb": 128},
}


def load(path: Path | None = None) -> dict:
    """DEFAULTS overlaid section by section with environment.json (or `path`)."""
    data = copy.deepcopy(DEFAULTS)
    path = path or DEFAULT_FILE
    if path.exists():
        for section, values in json.loads(path.read_text()).items():
            if isinstance(values, dict) and isinstance(data.get(section), dict):
                data[section].update(values)
            else:
                data[section] = values
    return data


def _rgb(values) -> str:
    return " ".join(map(str, values))


def wood_texture(grain: dict, size: int = 1024) -> Path:
    """A grey-scale wood-grain tile (mean ~1, so the material colour sets the hue): long streaks plus a gently
    wandering figure. Cached by its parameters in the temp dir; deterministic for a seed."""
    key = hashlib.sha1(json.dumps([grain, size], sort_keys=True).encode()).hexdigest()[:10]
    path = Path(tempfile.gettempdir()) / f"sim_robot_wood_{key}.png"
    if path.exists():
        return path
    from PIL import Image
    rng = np.random.default_rng(int(grain.get("seed", 0)))

    def noise(cells_u: int, cells_v: int) -> np.ndarray:  # smooth value noise, tiles cleanly
        grid = rng.standard_normal((cells_v, cells_u))
        tiled = np.tile(((grid - grid.min()) / np.ptp(grid) * 255).astype(np.uint8), (3, 3))  # 3x3 so edges wrap
        big = np.asarray(Image.fromarray(tiled).resize((size * 3, size * 3), Image.BICUBIC), dtype=float)
        return big[size:2 * size, size:2 * size] / 255.0 - 0.5

    v = np.linspace(0, 1, size, endpoint=False)[:, None] * np.ones((1, size))
    # Grain lines: an uneven spacing (phase warped strongly at low frequency), sharpened, and faded in and out
    # along their length, so they read as streaks of varying width rather than a regular corrugation.
    phase = 22 * v + 2.2 * noise(2, 4) + 0.5 * noise(6, 14)
    lines = np.tanh(3 * np.sin(2 * np.pi * phase)) * (0.5 + noise(3, 8))
    fine = noise(size // 32, size // 2)  # thin pores, long along the grain
    streaks = noise(size // 128, size // 8)  # mid-width streaks
    tone = noise(2, 3)  # broad light/dark bands
    g = 0.35 * lines + 0.8 * fine + 0.7 * streaks + 0.8 * tone
    g = (g - g.mean()) / (np.abs(g).max() + 1e-9)
    shade = 1.0 - float(grain.get("strength", 0.1)) + float(grain.get("strength", 0.1)) * g  # in [1-2s, 1]
    shade = shade / shade.mean()  # mean 1 so the tuned colour is kept on average
    rgb = np.clip(shade * 0.92, 0, 1)  # headroom for the bright streaks (MuJoCo clamps at 1)
    if grain.get("direction", "y") == "y":
        rgb = rgb.T  # streaks along the table's y
    Image.fromarray((np.stack([rgb] * 3, -1) * 255).astype(np.uint8)).save(path)
    return path


def table_xml(table: dict, floor_attrs: str) -> str:
    """Top surface at z = 0 (where the arm base stands), rail strip, legs, ground below. The top keeps the geom name
    `floor` so the floor's contact priority and friction apply to it, and the colour tuner measures it."""
    cx, cy = table["centre_xy"]
    sx, sy = table["size_xy"][0] / 2, table["size_xy"][1] / 2
    th, H = table["top_thickness"] / 2, table["height"]
    parts = [f'<geom name="floor" type="box" size="{sx} {sy} {th}" pos="{cx} {cy} {-th}" material="table" {floor_attrs}/>',
             f'<geom name="table_rail" type="box" size="{table["rail_width"] / 2} {sy} 0.0005" pos="{cx} {cy} 0.0005" '
             f'rgba="{_rgb(table["rail_rgba"])}" contype="0" conaffinity="0"/>',
             f'<geom name="ground" type="plane" size="0 0 0.05" pos="0 0 {-H}" rgba="{_rgb(table["ground_rgba"])}"/>']
    for i, (dx, dy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        parts.append(f'<geom name="table_leg{i}" type="box" size="0.025 0.025 {(H - 2 * th) / 2:.4f}" '
                     f'pos="{cx + dx * (sx - 0.06):.4f} {cy + dy * (sy - 0.06):.4f} {-2 * th - (H - 2 * th) / 2:.4f}" '
                     f'rgba="{_rgb(table["leg_rgba"])}"/>')
    return "".join(parts)


def lighting_xml(xml: str, lighting: dict) -> str:
    """Swap the fixture's light, headlight and skybox for the configured ones; set the shadow resolution."""
    lights = "".join(
        f'<light name="{l["name"]}" pos="{_rgb(l["pos"])}" dir="{_rgb(l["dir"])}" '
        f'directional="{"true" if l.get("directional") else "false"}" castshadow="{"true" if l.get("castshadow") else "false"}" '
        f'diffuse="{_rgb(l["diffuse"])}"/>' for l in lighting.get("lights", []))
    xml, n = re.subn(r"<light [^>]*/>", lights, xml, count=1)
    if n == 0:
        xml = xml.replace("</worldbody>", lights + "</worldbody>", 1)
    hl = lighting.get("headlight")
    if hl:
        xml = re.sub(r"<headlight [^>]*/>", f'<headlight diffuse="{_rgb(hl["diffuse"])}" ambient="{_rgb(hl["ambient"])}" '
                                            f'specular="0 0 0"/>', xml, count=1)
    if lighting.get("shadowsize"):
        xml = xml.replace("<visual>", f'<visual><quality shadowsize="{int(lighting["shadowsize"])}"/>', 1)
    if lighting.get("sky_rgb"):
        s1, s2 = lighting["sky_rgb"]
        xml = re.sub(r'<texture type="skybox"[^>]*/>', f'<texture type="skybox" builtin="gradient" rgb1="{_rgb(s1)}" '
                                                     f'rgb2="{_rgb(s2)}" width="512" height="3072"/>', xml, count=1)
    return xml


def patch_environment(xml: str, env: dict) -> str:
    """Apply the table and lighting sections to the RUA fixture's environment XML."""
    table = env["table"]
    grain = table.get("grain")
    texture = ""
    if grain and float(grain.get("strength", 0)) > 0:
        reps = [round(n / float(grain.get("scale_m", 0.5)), 3) for n in table["size_xy"]]
        texture = (f'<texture name="table_wood" type="2d" file="{wood_texture(grain)}"/>', f'texture="table_wood" '
                   f'texrepeat="{reps[0]} {reps[1]}" texuniform="false" ')
    # rgba is divided by the texture's 0.92 headroom so the average colour stays the tuned one
    rgba = list(table["rgba"])
    if texture:
        rgba = [min(1.0, c / 0.92) for c in rgba[:3]] + [rgba[3]]
    xml = xml.replace("</asset>", (texture[0] if texture else "") +
                      f'<material name="table" {texture[1] if texture else ""}rgba="{_rgb(rgba)}" '
                      f'reflectance="{table["reflectance"]}" specular="0.15" shininess="0.3"/></asset>', 1)
    m = re.search(r'<geom name="floor"([^>]*)/>', xml)
    if m:
        attrs = re.sub(r'\s(size|type|material)="[^"]*"', "", m.group(1)).strip()
        xml = xml.replace(m.group(0), table_xml(table, attrs))
    return lighting_xml(xml, env["lighting"])


def arm_group(model, geom: int) -> str | None:
    body = model.body(model.geom_bodyid[geom]).name
    if not body.startswith("arm"):
        return None
    if model.geom_type[geom] != 7:  # not a mesh: the wrist-camera board is the arm's only box
        return "camera"
    name = model.mesh(model.geom_dataid[geom]).name
    if "sts3215" in name:
        return "motor"
    if any(k in name for k in CAMERA):
        return "camera"
    if any(k in name for k in GRIPPER):
        return "gripper"
    if any(k in name for k in PRINTED):
        return "printed"
    return None


def apply_wrist_camera(model, env: dict, camera: str) -> dict:
    """Tilt the compiled wrist camera about its image-horizontal axis (local X; + looks further up the image)."""
    wc = env.get("wrist_camera") or {}
    cam = model.camera(camera).id
    angle = np.radians(float(wc.get("pitch_up_deg") or 0.0))
    if angle:
        q = model.cam_quat[cam].copy()
        rx = np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])
        w1, x1, y1, z1 = q
        w2, x2, y2, z2 = rx
        model.cam_quat[cam] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                               w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    if wc.get("fovy"):
        model.cam_fovy[cam] = float(wc["fovy"])
    return {"pitch_up_deg": float(wc.get("pitch_up_deg") or 0.0), "fovy": float(model.cam_fovy[cam])}


def apply_solver(model, env: dict) -> dict:
    solver = env.get("solver") or {}
    if "noslip_iterations" in solver:
        model.opt.noslip_iterations = int(solver["noslip_iterations"])
    return {"noslip_iterations": int(model.opt.noslip_iterations), "cone": int(model.opt.cone),
            "impratio": float(model.opt.impratio), "arena_mb": round(model.narena / 2**20)}


def apply_arm(model, env: dict) -> dict[str, int]:
    """Recolour the compiled arm in place and hide its site markers. Returns how many geoms each group got."""
    colours = env["colours"]["arm"]
    counts: dict[str, int] = {}
    for g in range(model.ngeom):
        group = arm_group(model, g)
        if group and group in colours:
            model.geom_rgba[g] = np.array(colours[group], dtype=float)
            counts[group] = counts.get(group, 0) + 1
    # The SO-101 model marks the gripper frame with a visible 5 mm grey sphere (site arm_gripper_frame) right
    # between the fingertips; the wrist camera saw it as a small ball the real gripper does not have (11-29).
    for i in range(model.nsite):
        if model.body(model.site_bodyid[i]).name.startswith("arm"):
            model.site_rgba[i][3] = 0.0
            counts["hidden_sites"] = counts.get("hidden_sites", 0) + 1
    return counts
