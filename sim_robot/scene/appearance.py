"""Make the sim look like the real cell: table colour, arm colours, background. Values live in appearance.json.

Targets are camera pixels measured on the team's captures (tooling/captures, 2026-11-29); tune_appearance.py
renders the scene, measures the same parts with MuJoCo's segmentation, and rescales the colours here until
the rendered pixels match. Edit appearance.json by hand or re-run the tuner; tissue_sim.py reads it at start.

Arm parts are grouped by mesh name, as the RUA fixture names them (arm_<stl name>):
  printed  -> 3D-printed SO-101 parts (white on the real arm)
  motor    -> STS3215 servos (black)
  gripper  -> soft-gripper fingers, carrier and body (white TPU / print)
  camera   -> wrist-camera mount and board (black)
"""

import json
from pathlib import Path

import numpy as np

DEFAULT_FILE = Path(__file__).with_name("appearance.json")

PRINTED = ("base_so101", "base_motor_holder", "motor_holder_so101", "rotation_pitch", "upper_arm", "under_arm",
           "wrist_roll_pitch", "waveshare_mounting_plate")
GRIPPER = ("fixed_finger", "moving_finger", "moving_carrier", "arm_body")
CAMERA = ("camera_mount",)

DEFAULTS = {
    "table_rgba": [0.46, 0.39, 0.30, 1.0],
    "table_reflectance": 0.05,
    "sky_rgb": [[0.80, 0.78, 0.74], [0.55, 0.52, 0.48]],  # bright room, warm walls
    "arm_rgba": {"printed": [0.95, 0.96, 0.95, 1], "motor": [0.08, 0.09, 0.11, 1],
                 "gripper": [0.95, 0.96, 0.95, 1], "camera": [0.08, 0.09, 0.11, 1]},
    # The real table, from Lionel's Stray Scanner rebuild (tooling/outputs/3d stray scanner capture, 2026-11-29),
    # in the arm's frame: the arm sits at the table's far edge facing the camera; the table is 1.0 m along the
    # arm's x and 1.4 m along y, with a 10 cm black rail across it. The camera is 66 cm in front of the base and
    # 17.8 cm on the camera side of the table centre, so the centre is at x = 0.66 - 0.178 = 0.482.
    "table_geometry": {"centre_xy": [0.482, 0.0], "size_xy": [1.0, 1.4], "top_thickness": 0.03,
                       "height": 0.727, "rail_width": 0.10, "rail_rgba": [0.06, 0.06, 0.06, 1],
                       "leg_rgba": [0.12, 0.12, 0.12, 1], "ground_rgba": [0.35, 0.35, 0.36, 1]},
    # Real camera pixels these colours are tuned to (median over the part, plastic_bowl capture).
    "targets_rgb": {"table": [118, 99, 78], "printed": [207, 220, 223], "motor": [21, 28, 40]},
}


def load(path: Path | None = None) -> dict:
    data = dict(DEFAULTS)
    path = path or DEFAULT_FILE
    if path.exists():
        data.update(json.loads(path.read_text()))
    return data


def table_xml(look: dict, floor_attrs: str) -> str:
    """The real table: top surface at z = 0 (where the arm base stands), rail strip, legs, ground below.
    The top keeps the geom name `floor` so contact priority, friction and the colour tuner apply to it."""
    t = look["table_geometry"]
    cx, cy = t["centre_xy"]
    sx, sy = t["size_xy"][0] / 2, t["size_xy"][1] / 2
    th, H = t["top_thickness"] / 2, t["height"]
    rr = " ".join(map(str, t["rail_rgba"]))
    lr = " ".join(map(str, t["leg_rgba"]))
    gr = " ".join(map(str, t["ground_rgba"]))
    parts = [f'<geom name="floor" type="box" size="{sx} {sy} {th}" pos="{cx} {cy} {-th}" material="table" {floor_attrs}/>',
             f'<geom name="table_rail" type="box" size="{t["rail_width"] / 2} {sy} 0.0005" pos="{cx} {cy} 0.0005" '
             f'rgba="{rr}" contype="0" conaffinity="0"/>',
             f'<geom name="ground" type="plane" size="0 0 0.05" pos="0 0 {-H}" rgba="{gr}"/>']
    for i, (dx, dy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        parts.append(f'<geom name="table_leg{i}" type="box" size="0.025 0.025 {(H - 2 * th) / 2:.4f}" '
                     f'pos="{cx + dx * (sx - 0.06):.4f} {cy + dy * (sy - 0.06):.4f} {-2 * th - (H - 2 * th) / 2:.4f}" rgba="{lr}"/>')
    return "".join(parts)


def patch_environment(xml: str, look: dict) -> str:
    """The real table (geometry and colour) in place of the fixture's endless blue checker plane, and a
    room-coloured background."""
    import re
    r, g, b, a = look["table_rgba"]
    xml = xml.replace("</asset>", f'<material name="table" rgba="{r} {g} {b} {a}" reflectance="{look["table_reflectance"]}" '
                                  f'specular="0.2" shininess="0.3"/></asset>', 1)
    m = re.search(r'<geom name="floor"([^>]*)/>', xml)
    if m and "table_geometry" in look:
        attrs = re.sub(r'\s(size|type|material)="[^"]*"', "", m.group(1)).strip()
        xml = xml.replace(m.group(0), table_xml(look, attrs))
    else:
        xml = xml.replace('material="floor"', 'material="table"')
    (s1, s2) = look["sky_rgb"]
    import re
    xml = re.sub(r'<texture type="skybox"[^>]*/>',
                 f'<texture type="skybox" builtin="gradient" rgb1="{s1[0]} {s1[1]} {s1[2]}" rgb2="{s2[0]} {s2[1]} {s2[2]}" '
                 f'width="512" height="3072"/>', xml, count=1)
    return xml


def arm_group(model, geom: int) -> str | None:
    body = model.body(model.geom_bodyid[geom]).name
    if not body.startswith("arm"):
        return None
    if model.geom_type[geom] == 7:  # mesh
        name = model.mesh(model.geom_dataid[geom]).name
    else:
        return "camera"  # the wrist-camera board is the arm's only box
    if "sts3215" in name:
        return "motor"
    if any(k in name for k in CAMERA):
        return "camera"
    if any(k in name for k in GRIPPER):
        return "gripper"
    if any(k in name for k in PRINTED):
        return "printed"
    return None


def apply_arm(model, look: dict) -> dict[str, int]:
    """Recolour the compiled arm in place. Returns how many geoms each group got."""
    counts: dict[str, int] = {}
    for g in range(model.ngeom):
        group = arm_group(model, g)
        if group and group in look["arm_rgba"]:
            model.geom_rgba[g] = np.array(look["arm_rgba"][group], dtype=float)
            counts[group] = counts.get(group, 0) + 1
    # Hide the arm's sites. The SO-101 model marks the gripper frame with a visible 5 mm grey sphere
    # (site arm_gripper_frame) right between the fingertips; the wrist camera saw it as a small ball, which the
    # real gripper does not have and a model could mistake for a held tissue (11-29).
    for i in range(model.nsite):
        if model.body(model.site_bodyid[i]).name.startswith("arm"):
            model.site_rgba[i][3] = 0.0
            counts["hidden_sites"] = counts.get("hidden_sites", 0) + 1
    return counts


# Calibration tape colours: saturated, unlike anything in the cell (white arm, brown table, amber bowl).
MARKER_COLOURS = {"green": [0.10, 0.85, 0.20, 1.0], "blue": [0.10, 0.35, 0.95, 1.0], "pink": [0.95, 0.15, 0.65, 1.0]}


def paint_fixed_finger(model, rgba) -> int:
    n = 0
    for g in range(model.ngeom):
        body = model.body(model.geom_bodyid[g]).name
        if model.geom_type[g] == 7 and body.startswith("arm") and "fixed_finger" in model.mesh(model.geom_dataid[g]).name:
            model.geom_rgba[g] = np.array(rgba, dtype=float)
            n += 1
    return n
