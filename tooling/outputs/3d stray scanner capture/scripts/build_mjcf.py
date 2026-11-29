"""Build the MuJoCo table + camera-fixture models from the Stray Scanner measurements.

All numbers below were measured from the iPhone LiDAR scan (scan table frame) and the Orbbec depth capture
captures/plastic_bowl/20261129_115958 (camera height and tilt). See ../README.md.

Output frame (MuJoCo world):
    origin  floor, directly below the table-top centre
    +X      across the table, from the camera-fixture side toward the robot side (perpendicular to the rail)
    +Y      along the black centre rail (the 1.4 m side)
    +Z      up; the table top is at z = TABLE_HEIGHT

Usage (from tooling/):  uv run "outputs/3d stray scanner capture/scripts/build_mjcf.py"
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent

# --- Table (user-provided size, scan-measured height and rail) -----------------------------------
TABLE_SIZE_X = 1.0  # across the rail: 0.45 wood + 0.10 rail + 0.45 wood
TABLE_SIZE_Y = 1.4  # along the rail
TABLE_HEIGHT = 0.727  # scan: floor is 0.727 m below the table top
TOP_THICKNESS = 0.03
RAIL_WIDTH = TABLE_SIZE_X - 2 * 0.45
LEG_SIZE = 0.05
LEG_INSET = 0.06

# Scan table frame -> model frame. The scan's rail centre (x = -0.075) becomes x = 0; y = 0.15 (the line through
# the fixture and the bowl) becomes y = 0, because the scan does not show the table's ends along the rail.
SCAN_ORIGIN = np.array([-0.075, 0.15, 0.0])

# --- Camera fixture (scan frame) --------------------------------------------------------------------
CAM_BAR_CENTRE_SCAN = np.array([-0.264, 0.173])  # PCA centre of the camera-bar points
# Facing direction, perpendicular to the bar's long axis in the scan (-6.4 deg), then +4.0 deg so that the
# rendered rail edge has the same slope as in the real Orbbec frame (sparse LiDAR on the black bar biases its axis).
CAM_YAW = math.atan2(-0.112, 0.994) + math.radians(4.0)
CAM_PITCH = math.radians(23.45)  # Orbbec depth: optical axis 23.45 deg below horizontal
CAM_HEIGHT = 0.166  # Orbbec depth: optical centre 0.166 m above the table top
CAM_FOVY = 2 * math.degrees(math.atan(360 / 612.142))  # colour intrinsics, 1280x720, fy = 612.14
BAR_HALF = (0.0135, 0.062, 0.0145)  # Gemini 336L body, ~27 x 124 x 29 mm (depth, length, height)
FACE_OFFSET = 0.012  # optical centre sits near the front face of the bar
HEAD_SCAN = np.array([-0.300, 0.178, 0.130])  # ball head / leg hub
FOOT1_SCAN = np.array([-0.410, 0.205, 0.008])  # end of the long leg, fitted from the pole points
LEG_RADIUS = 0.007
FOOT_RADIUS = 0.009


def to_model(p_scan) -> np.ndarray:
    p = np.asarray(p_scan, float)
    if p.size == 2:
        p = np.r_[p, 0.0]
    return p - SCAN_ORIGIN + np.array([0, 0, TABLE_HEIGHT])


def quat_zy(yaw: float, pitch: float) -> np.ndarray:
    """Rotate by yaw about Z, then by pitch about the new Y (positive pitch tips +X down)."""
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = qy
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def f(v) -> str:
    return " ".join(f"{x:.4f}" for x in np.atleast_1d(v))


def table_xml() -> str:
    hx, hy, ht = TABLE_SIZE_X / 2, TABLE_SIZE_Y / 2, TOP_THICKNESS / 2
    leg_len = TABLE_HEIGHT - TOP_THICKNESS
    legs = []
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        x = sx * (hx - LEG_INSET)
        y = sy * (hy - LEG_INSET)
        legs.append(
            f'      <geom name="table_leg{i}" type="box" size="{f([LEG_SIZE / 2, LEG_SIZE / 2, leg_len / 2])}" '
            f'pos="{f([x, y, -TOP_THICKNESS - leg_len / 2])}" rgba="0.12 0.12 0.12 1"/>'
        )
    legs_xml = "\n".join(legs)
    return f"""<mujocoinclude>
  <!-- Table: {TABLE_SIZE_X} m across x {TABLE_SIZE_Y} m along the rail, top at z={TABLE_HEIGHT}.
       Body origin = centre of the table-top surface. Wood strips are 0.45 m wide on each side of a
       {RAIL_WIDTH:.2f} m black rail that runs along +Y. -->
  <body name="table" pos="0 0 {TABLE_HEIGHT:.4f}">
    <site name="table_top_centre" pos="0 0 0" size="0.005" group="4"/>
    <geom name="table_top" type="box" size="{f([hx, hy, ht])}" pos="0 0 {-ht:.4f}" rgba="0.50 0.34 0.22 1"
      friction="0.8 0.005 0.0001"/>
    <!-- Rail drawn as a flush, visual-only strip; the scan shows it level with the wood. -->
    <geom name="table_rail" type="box" size="{f([RAIL_WIDTH / 2, hy, 0.0005])}" pos="0 0 0.0005"
      rgba="0.06 0.06 0.06 1" contype="0" conaffinity="0"/>
{legs_xml}
  </body>
</mujocoinclude>
"""


def fixture_xml() -> tuple[str, dict]:
    face = np.array([math.cos(CAM_YAW), math.sin(CAM_YAW), 0.0])
    bar_centre = to_model(CAM_BAR_CENTRE_SCAN) + np.array([0, 0, CAM_HEIGHT + FACE_OFFSET * math.sin(CAM_PITCH)])
    optical = bar_centre + FACE_OFFSET * np.array([face[0] * math.cos(CAM_PITCH), face[1] * math.cos(CAM_PITCH),
                                                   -math.sin(CAM_PITCH)])
    q = quat_zy(CAM_YAW, CAM_PITCH)
    head = to_model(HEAD_SCAN)
    foot1 = to_model(FOOT1_SCAN)
    # Mini tripod: the long leg is measured; the other two are assumed at +-120 deg about the head's vertical.
    v = foot1 - head
    feet = []
    for ang in (0.0, 2 * math.pi / 3, -2 * math.pi / 3):
        c, s = math.cos(ang), math.sin(ang)
        feet.append(head + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]))
    # Everything relative to the fixture body origin: the hub, on the table top.
    base = np.array([head[0], head[1], TABLE_HEIGHT])
    rel = lambda p: np.asarray(p) - base  # noqa: E731
    legs = "\n".join(
        f'      <geom name="fixture_leg{i}" type="capsule" size="{LEG_RADIUS}" fromto="{f(rel(head))} {f(rel(ft))}" rgba="0.08 0.08 0.08 1"/>\n'
        f'      <geom name="fixture_foot{i}" type="sphere" size="{FOOT_RADIUS}" pos="{f(rel(ft) + [0, 0, FOOT_RADIUS - ft[2] + TABLE_HEIGHT])}" rgba="0.08 0.08 0.08 1"/>'
        for i, ft in enumerate(feet)
    )
    mount_top = rel(bar_centre) - np.array([0, 0, BAR_HALF[2] * math.cos(CAM_PITCH)])
    xml = f"""<mujocoinclude>
  <!-- Camera fixture: mini tripod + Orbbec Gemini 336L, static. Body origin = tripod hub projected onto
       the table top. Camera "fixture_cam" is the colour optical centre (1280x720, fovy {CAM_FOVY:.1f} deg),
       looking along the bar's facing direction, {math.degrees(CAM_PITCH):.1f} deg below horizontal. -->
  <body name="camera_fixture" pos="{f(base)}">
    <geom name="fixture_head" type="sphere" size="0.016" pos="{f(rel(head))}" rgba="0.08 0.08 0.08 1"/>
    <geom name="fixture_mount" type="capsule" size="0.008" fromto="{f(rel(head))} {f(mount_top)}" rgba="0.08 0.08 0.08 1"/>
{legs}
    <body name="orbbec" pos="{f(rel(bar_centre))}" quat="{f(q)}">
      <!-- Bar frame: +X = facing direction, +Y = along the bar, +Z = top of the camera. -->
      <geom name="orbbec_body" type="box" size="{f(BAR_HALF)}" rgba="0.1 0.1 0.1 1"/>
      <geom name="orbbec_lens" type="cylinder" size="0.006 0.001" pos="{BAR_HALF[0]:.4f} 0 0" quat="0.7071 0 0.7071 0"
        rgba="0.25 0.35 0.5 1" contype="0" conaffinity="0"/>
      <camera name="fixture_cam" pos="{FACE_OFFSET:.4f} 0 0" xyaxes="0 -1 0 0 0 1" fovy="{CAM_FOVY:.2f}"
        resolution="1280 720"/>
    </body>
  </body>
</mujocoinclude>
"""
    info = {"optical_centre": optical, "quat_wxyz": q, "base": base, "feet": feet, "head": head}
    return xml, info


def scene_xml() -> str:
    return """<mujoco model="hackathon_table_scene">
  <!-- Table + camera fixture reconstructed from the Stray Scanner capture. Add the robot and bowl models
       inside <worldbody>; the table top is at z = %.3f. -->
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.1 0.35 0.85 1"/>
    <global azimuth="200" elevation="-30" offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <!-- Solid blue backdrop on every side. -->
    <texture type="skybox" builtin="flat" rgb1="0.1 0.35 0.85" rgb2="0.1 0.35 0.85" width="512" height="3072"/>
    <texture type="2d" name="floor" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="floor"/>
    <include file="table.xml"/>
    <include file="camera_fixture.xml"/>
  </worldbody>
</mujoco>
""" % TABLE_HEIGHT


def main() -> None:
    (OUT / "table.xml").write_text(table_xml())
    fx, info = fixture_xml()
    (OUT / "camera_fixture.xml").write_text(fx)
    (OUT / "scene.xml").write_text(scene_xml())
    print("optical centre (world):", np.round(info["optical_centre"], 4))
    print("camera quat wxyz:", np.round(info["quat_wxyz"], 4))
    print("fixture base:", np.round(info["base"], 4), "head:", np.round(info["head"], 4))
    for i, ft in enumerate(info["feet"]):
        print(f"foot{i}:", np.round(ft, 4))


if __name__ == "__main__":
    main()
