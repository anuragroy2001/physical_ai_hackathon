"""Task objects for tissue_sim.py, one class per object model, so a more accurate model can replace one
without touching the scene, the socket protocol, the skills or the scoring.

Contract (SceneObject), everything a scene needs from an object:
  asset_xml()             -> MJCF for <asset> (meshes, textures); "" if none
  body_xml()              -> MJCF for <worldbody>, the object parked off the table
  place(model, data, x, y, yaw)   put it on the table at (x, y), at rest
  position(model, data)   -> [x, y, z] of its reference point (ball: centre; bowl: base centre)
  info()                  -> geometry the client needs ({"radius": ..}, {"radius": .., "height": ..})

Current models (first versions, 2026-11-29):
  SoftSphereTissueBall  rigid sphere with soft, overdamped contact: light, no bounce, a closing jaw
                        sinks into it. Its shape does not change, and it renders as a perfect sphere.
  SegmentedBowl         flat disc + a ring of vertical wall boxes (MuJoCo collides convex shapes only).

Added 2026-11-29 from the team's SAM 3D tooling: MeshTissueBall and MeshBowl (real-scale textured meshes in
tooling/outputs/mujoco/). Still to come: a flexcomp (deformable) tissue ball. A replacement subclasses SceneObject (or FreeBodyObject if it is one rigid body) and
is registered in BALLS / BOWLS; tissue_sim picks it with --ball-model / --bowl-model.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

# Real-scale SAM 3D meshes from the team's tooling (tooling/README.md: capture -> SAM 3D -> mujoco_export.py).
# Each folder holds mesh.obj (Z-up, centred on X/Y, bottom at z=0) + texture.png, sized from the depth camera.
TOOLING_MUJOCO = Path(__file__).resolve().parents[2] / "tooling" / "outputs" / "mujoco"


def _mesh_bounds(obj: Path) -> tuple[list[float], list[float]]:
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for line in obj.open():
        if line.startswith("v "):
            v = [float(a) for a in line.split()[1:4]]
            lo = [min(a, b) for a, b in zip(lo, v)]
            hi = [max(a, b) for a, b in zip(hi, v)]
    return lo, hi

# Contact priority: the higher-priority geom's solref/solimp/friction govern a contact. Floor and bowl
# (2) beat the ball (1), so a ball rests on them without sinking; the ball beats the arm (0), so the
# jaw meets the ball's soft parameters.
PRIORITY_SUPPORT = 2
PRIORITY_SOFT_OBJECT = 1
# The higher-priority geom's condim and friction win too, so supports must carry rolling friction
# (condim 6) or a ball rolls away forever once nudged (11-29: balls "vanished" from the table).
# Torsional/rolling coefficients are LENGTHS (m): 0.05/0.02 glued the bowl to the table and let the
# jaw pass through its wall (11-29 push test); keep them millimetre-scale.
SUPPORT_CONTACT = 'condim="6" friction="0.8 0.005 0.002"'


class SceneObject(ABC):
    def __init__(self, name: str, park_xy: tuple[float, float]) -> None:
        self.name, self.park_xy = name, park_xy

    def asset_xml(self) -> str:
        return ""

    @abstractmethod
    def body_xml(self) -> str: ...

    @abstractmethod
    def place(self, model, data, x: float, y: float, yaw: float = 0.0) -> None: ...

    @abstractmethod
    def position(self, model, data) -> list[float]: ...

    @abstractmethod
    def info(self) -> dict: ...


class FreeBodyObject(SceneObject):
    """One rigid body on a freejoint named after the object; `rest_z` is its reference height at rest."""

    rest_z: float = 0.0

    def place(self, model, data, x: float, y: float, yaw: float = 0.0) -> None:
        joint = model.joint(self.name)
        q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
        data.qpos[q : q + 7] = [x, y, self.rest_z + 0.0005, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        data.qvel[v : v + 6] = 0

    def position(self, model, data) -> list[float]:
        q = int(model.joint(self.name).qposadr[0])
        return [float(a) for a in data.qpos[q : q + 3]]


@dataclass
class SoftSphereParams:
    radius: float = 0.015
    mass: float = 0.001  # ~1 g
    # solref (timeconst s, dampratio): soft and overdamped -> no rebound (drop from 7.6 cm: lands,
    # compresses 2.4 mm, settles at rest height, no overshoot; sim 11-29).
    solref: str = "0.05 2.0"
    # solimp (dmin, dmax, width m, midpoint, power): soft first millimetres, stiffer by 12 mm. The jaw
    # closes to ~0.006 rad on it, like a squashed tissue ball; the jaw angle therefore cannot detect a grasp.
    solimp: str = "0.6 0.95 0.012 0.5 2"
    # sliding, torsional (m), rolling (m). Only the jaw-tissue contact uses it (table and bowl outrank the tissue).
    # Paper on TPU is grippy: 1.2 and 2.5 both let the tissue creep out of the one-sided pinch while lifting
    # (11-29); 4.0 plus static friction at the jaw (environment.json solver.noslip_iterations), and torsional
    # 0.015 so it does not spin out around the single contact point.
    friction: str = "4.0 0.015 0.003"
    rgba: str = "0.97 0.97 0.97 1"


class SoftSphereTissueBall(FreeBodyObject):
    def __init__(self, name: str, park_xy: tuple[float, float], params: SoftSphereParams | None = None) -> None:
        super().__init__(name, park_xy)
        self.p = params or SoftSphereParams()
        self.rest_z = self.p.radius

    def body_xml(self) -> str:
        p = self.p
        return (
            f'<body name="{self.name}" pos="{self.park_xy[0]} {self.park_xy[1]} {p.radius}"><freejoint name="{self.name}"/>'
            f'<geom type="sphere" size="{p.radius}" mass="{p.mass}" rgba="{p.rgba}" condim="6" '
            f'priority="{PRIORITY_SOFT_OBJECT}" friction="{p.friction}" solref="{p.solref}" solimp="{p.solimp}"/></body>'
        )

    def info(self) -> dict:
        return {"radius": self.p.radius, "model": type(self).__name__}


@dataclass
class SegmentedBowlParams:
    radius: float = 0.06  # inner radius at the rim
    height: float = 0.035
    wall: float = 0.004
    segments: int = 16
    rgba: str = "0.85 0.1 0.1 1"  # red: the sim arm is yellow, an orange bowl matched the arm
    mass: float = 0.2  # light plastic bowl; a ceramic one is 0.3-0.5 kg
    friction: str = "0.5 0.005 0.002"  # plastic on a table


class SegmentedBowl(FreeBodyObject):
    rest_z = 0.0

    def __init__(self, name: str, park_xy: tuple[float, float], params: SegmentedBowlParams | None = None) -> None:
        super().__init__(name, park_xy)
        self.p = params or SegmentedBowlParams()

    def body_xml(self) -> str:
        p = self.p
        R, H, t, k = p.radius, p.height, p.wall, p.segments
        bottom_mass, wall_mass = p.mass * 0.25, p.mass * 0.75 / k
        common = f'rgba="{p.rgba}" priority="{PRIORITY_SUPPORT}" condim="6" friction="{p.friction}"'
        geoms = [f'<geom type="cylinder" size="{R + t} 0.002" pos="0 0 0.002" mass="{bottom_mass}" {common}/>']
        half_len = (R + t) * math.tan(math.pi / k) * 1.08  # overlap neighbours so balls cannot slip between
        # MJCF euler is in DEGREES by default (compiler angle="degree"); radians here left every segment
        # unrotated, a toothed ring with gaps the gripper passed through (11-29 push test).
        for i in range(k):
            a = 2 * math.pi * i / k
            geoms.append(
                f'<geom type="box" size="{t / 2} {half_len:.4f} {H / 2}" pos="{(R + t / 2) * math.cos(a):.4f} '
                f'{(R + t / 2) * math.sin(a):.4f} {H / 2}" euler="0 0 {math.degrees(a):.3f}" mass="{wall_mass:.4f}" {common}/>'
            )
        return f'<body name="{self.name}" pos="{self.park_xy[0]} {self.park_xy[1]} 0"><freejoint name="{self.name}"/>{"".join(geoms)}</body>'

    def info(self) -> dict:
        return {"radius": self.p.radius, "height": self.p.height, "model": type(self).__name__}


@dataclass
class MeshTissueBallParams:
    asset: str = "ball_v1/20261129_115332_det0"  # scan: 8.2 x 6.4 x 5.5 cm; the other capture came out 10.9 cm long
    scale: float = 0.55  # -> 4.5 x 3.5 x 3.0 cm: real tissues are about 4-5 cm (user, 11-29; was 0.75 = 6.2 cm)
    mass: float = 0.0015  # a crumpled tissue is 1-2 g
    solref: str = "0.05 2.0"  # same soft, overdamped contact as the sphere (no bounce, jaw sinks in)
    solimp: str = "0.6 0.95 0.012 0.5 2"
    friction: str = "4.0 0.015 0.003"  # see SoftSphereParams
    rgba: str = "1 1 1 1"  # material colour, multiplied into the scan's texture


class MeshTissueBall(FreeBodyObject):
    """SAM 3D mesh of a real crumpled tissue: textured visual; collision = MuJoCo's convex hull of the same mesh
    (fine for a lumpy, roughly convex ball). Contact parameters as SoftSphereTissueBall."""

    rest_z = 0.0

    def __init__(self, name: str, park_xy: tuple[float, float], params: MeshTissueBallParams | None = None) -> None:
        super().__init__(name, park_xy)
        self.p = params or MeshTissueBallParams()
        self.dir = TOOLING_MUJOCO / self.p.asset
        lo, hi = _mesh_bounds(self.dir / "mesh.obj")
        self.size = [(b - a) * self.p.scale for a, b in zip(lo, hi)]

    def asset_xml(self) -> str:
        s, n = self.p.scale, self.name
        return (f'<mesh name="{n}_mesh" file="{self.dir / "mesh.obj"}" scale="{s} {s} {s}" maxhullvert="64"/>'
                f'<texture name="{n}_tex" type="2d" file="{self.dir / "texture.png"}"/>'
                f'<material name="{n}_mat" texture="{n}_tex" rgba="{self.p.rgba}" specular="0.1"/>')

    def body_xml(self) -> str:
        p, n = self.p, self.name
        return (f'<body name="{n}" pos="{self.park_xy[0]} {self.park_xy[1]} 0"><freejoint name="{n}"/>'
                f'<geom type="mesh" mesh="{n}_mesh" material="{n}_mat" mass="{p.mass}" condim="6" '
                f'priority="{PRIORITY_SOFT_OBJECT}" friction="{p.friction}" solref="{p.solref}" solimp="{p.solimp}"/></body>')

    def info(self) -> dict:
        return {"radius": max(self.size[0], self.size[1]) / 2, "height": self.size[2], "size_m": self.size,
                "model": type(self).__name__, "asset": self.p.asset}


@dataclass
class MeshBowlParams:
    asset: str = "plastic_bowl/20261129_115958_det0"  # the ribbed amber bowl, 14.0 x 13.8 x 6.4 cm
    scale: float = 1.0
    mass: float = 0.25
    wall: float = 0.004
    segments: int = 24
    friction: str = "0.5 0.005 0.002"
    # Material colour, multiplied into the texture. The scan bakes the real bowl's see-through amber as an opaque
    # light yellow, which renders as a glowing disc from above (SAM 3 scored "bowl" 0.12-0.22 on wrist frames,
    # 11-29). Darker, less saturated and partly transparent lets the table show through, as on the real bowl.
    rgba: str = "0.80 0.70 0.55 0.55"
    specular: float = 0.15


class MeshBowl(FreeBodyObject):
    """SAM 3D mesh of the real bowl as the VISUAL only (contype 0). MuJoCo collides convex shapes, so the
    mesh's own hull would be a solid lid; collision is SegmentedBowl's wall ring, invisible, sized to the
    mesh: rim radius from the mesh footprint, height from the mesh."""

    rest_z = 0.0

    def __init__(self, name: str, park_xy: tuple[float, float], params: MeshBowlParams | None = None) -> None:
        super().__init__(name, park_xy)
        self.p = params or MeshBowlParams()
        self.dir = TOOLING_MUJOCO / self.p.asset
        lo, hi = _mesh_bounds(self.dir / "mesh.obj")
        self.size = [(b - a) * self.p.scale for a, b in zip(lo, hi)]
        self.radius = min(self.size[0], self.size[1]) / 2 - self.p.wall  # inner radius at the rim
        self.height = self.size[2]

    def asset_xml(self) -> str:
        s, n = self.p.scale, self.name
        return (f'<mesh name="{n}_mesh" file="{self.dir / "mesh.obj"}" scale="{s} {s} {s}"/>'
                f'<texture name="{n}_tex" type="2d" file="{self.dir / "texture.png"}"/>'
                f'<material name="{n}_mat" texture="{n}_tex" rgba="{self.p.rgba}" specular="{self.p.specular}"/>')

    def body_xml(self) -> str:
        p, n = self.p, self.name
        R, H, t, k = self.radius, self.height, p.wall, p.segments
        hidden = f'rgba="0 0 0 0" group="3" priority="{PRIORITY_SUPPORT}" condim="6" friction="{p.friction}"'
        geoms = [f'<geom type="mesh" mesh="{n}_mesh" material="{n}_mat" contype="0" conaffinity="0" mass="0.0001"/>',
                 f'<geom type="cylinder" size="{R + t} 0.002" pos="0 0 0.002" mass="{p.mass * 0.25}" {hidden}/>']
        half_len = (R + t) * math.tan(math.pi / k) * 1.08
        for i in range(k):
            a = 2 * math.pi * i / k
            geoms.append(f'<geom type="box" size="{t / 2} {half_len:.4f} {H / 2}" pos="{(R + t / 2) * math.cos(a):.4f} '
                         f'{(R + t / 2) * math.sin(a):.4f} {H / 2}" euler="0 0 {math.degrees(a):.3f}" '
                         f'mass="{p.mass * 0.75 / k:.4f}" {hidden}/>')
        return f'<body name="{n}" pos="{self.park_xy[0]} {self.park_xy[1]} 0"><freejoint name="{n}"/>{"".join(geoms)}</body>'

    def info(self) -> dict:
        return {"radius": self.radius, "height": self.height, "size_m": self.size, "model": type(self).__name__,
                "asset": self.p.asset}


BALLS = {"soft_sphere": (SoftSphereTissueBall, SoftSphereParams), "sam3d": (MeshTissueBall, MeshTissueBallParams)}


@dataclass
class WoodenBlockParams(MeshTissueBallParams):
    asset: str = "wooden_cube/20261129_142331_det1"  # SAM 3D scan of the wooden cube: 6.1 cm cube
    scale: float = 0.49  # -> 3.0 cm: the real cube is 3 cm (user, 11-29; the scan came out at 6.1 cm)
    mass: float = 0.016  # a 3 cm pine cube is ~16 g; not weighed
    solref: str = "0.02 1.0"  # rigid: MuJoCo's default stiffness, critically damped
    solimp: str = "0.9 0.95 0.001 0.5 2"
    friction: str = "0.9 0.005 0.002"  # wood on TPU / print
    # Light pine: the scan's texture came out near-white (206, 204, 201) and SAM 3 found no "wooden block" in it.
    rgba: str = "1.0 0.80 0.55 1"


class MeshBlock(MeshTissueBall):
    """SAM 3D mesh of a rigid object (the wooden cube): textured visual, convex-hull collision, rigid contact."""


BLOCKS = {"sam3d": (MeshBlock, WoodenBlockParams)}
@dataclass
class MetalBowlParams(MeshBowlParams):
    asset: str = "metal_bowl/20261129_115908_det0"  # scan 14.1 x 16.1 x 6.8 cm (slightly oval)
    scale: float = 0.8  # -> 11.3 x 12.9 x 5.4 cm (11-29: smaller, so tissues fit beside it in the reach band)
    rgba: str = "1 1 1 1"  # opaque steel, texture as scanned
    specular: float = 0.3


BOWLS = {"segmented": (SegmentedBowl, SegmentedBowlParams), "sam3d": (MeshBowl, MeshBowlParams),
         "plastic": (MeshBowl, MeshBowlParams), "metal": (MeshBowl, MetalBowlParams)}
