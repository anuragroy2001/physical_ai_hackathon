"""Convert SAM 3D assets into MuJoCo models, and view them.

Reads outputs/assets/<session>/<asset>/ (from sam3d_batch.py): mesh.glb + pose.json.
Writes outputs/mujoco/<session>/:
    <asset>/mesh.obj, <asset>/texture.png, <asset>/<asset>.xml   one free-floating body per asset (drop into any scene)
    scene.xml                                                    floor + light + every asset in a grid
    preview.png                                                  offscreen render of scene.xml (with --preview)

Scale: SAM 3D meshes come out normalized (~unit box, Z-up); pose.json's scale_m makes them metric (from the
Orbbec depth). Each mesh is centered on X/Y and its bottom placed at z=0 of its body frame.
Collision uses MuJoCo's convex hull of the mesh; mass from --density (or a fixed --mass).

Usage (from tooling/):
    uv run mujoco_export.py <session>                        # export + preview.png
    uv run mujoco_export.py <session> --view                 # export, then open the interactive MuJoCo viewer
    uv run python -m mujoco.viewer --mjcf outputs/mujoco/<session>/scene.xml
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ASSETS = HERE / "outputs" / "assets"
MUJOCO_OUT = HERE / "outputs" / "mujoco"

SCENE_HEAD = """<mujoco model="{model}">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-25" offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="floor" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
{assets}
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="floor"/>
{bodies}
  </worldbody>
</mujoco>
"""


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def load_metric_mesh(asset_dir: Path):
    """GLB -> (vertices m, faces, uv, texture PIL image or None), centered on XY with its bottom at z=0."""
    import trimesh

    pose = json.loads((asset_dir / "pose.json").read_text())
    scale = float(pose["scale_m"][0])
    loaded = trimesh.load(asset_dir / "mesh.glb")
    mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded
    v = np.asarray(mesh.vertices, dtype=np.float64) * scale
    lo, hi = v.min(0), v.max(0)
    v -= np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    uv, tex = None, None
    visual = mesh.visual
    if getattr(visual, "uv", None) is not None and len(visual.uv) == len(v):
        uv = np.asarray(visual.uv, dtype=np.float64)
        mat = getattr(visual, "material", None)
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    return v, np.asarray(mesh.faces), uv, tex, pose


def write_obj(path: Path, v: np.ndarray, f: np.ndarray, uv: np.ndarray | None) -> None:
    """Minimal OBJ (v, vt, f). UVs use the OBJ convention (origin bottom-left), as trimesh loads them."""
    with open(path, "w") as fh:
        fh.write("# exported by tooling/mujoco_export.py\n")
        np.savetxt(fh, v, fmt="v %.6f %.6f %.6f")
        if uv is not None:
            np.savetxt(fh, uv, fmt="vt %.6f %.6f")
            ff = f + 1
            np.savetxt(fh, np.repeat(ff, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
        else:
            np.savetxt(fh, f + 1, fmt="f %d %d %d")


def asset_xml_parts(name: str, rel: str, has_tex: bool, density: float, mass: float | None, pos, maxhullvert: int):
    """MJCF <asset> entries and a free-floating <body> for one exported mesh. rel = path prefix to its files."""
    assets = [f'    <mesh name="{name}_mesh" file="{rel}mesh.obj" inertia="convex" maxhullvert="{maxhullvert}"/>']
    mat = ""
    if has_tex:
        assets.append(f'    <texture name="{name}_tex" type="2d" file="{rel}texture.png"/>')
        assets.append(f'    <material name="{name}_mat" texture="{name}_tex" specular="0.1"/>')
        mat = f' material="{name}_mat"'
    weight = f'mass="{mass}"' if mass else f'density="{density}"'
    body = (
        f'    <body name="{name}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}">\n'
        f'      <freejoint name="{name}_free"/>\n'
        f'      <geom name="{name}_geom" type="mesh" mesh="{name}_mesh"{mat} {weight} friction="1 0.01 0.001"/>\n'
        f"    </body>"
    )
    return assets, body


def export_session(session: str, density: float, mass: float | None, spacing: float, maxhullvert: int) -> Path:
    from PIL import Image

    src = Path(session) if Path(session).is_dir() else ASSETS / session
    out = MUJOCO_OUT / src.name
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in src.iterdir() if (d / "mesh.glb").exists() and (d / "pose.json").exists())
    if not dirs:
        raise SystemExit(f"No assets with mesh.glb + pose.json in {src}. Run sam3d_batch.py first.")

    cols = max(1, math.ceil(math.sqrt(len(dirs))))
    scene_assets, scene_bodies, index = [], [], []
    for i, d in enumerate(dirs):
        name = safe_name(d.name)
        v, f, uv, tex, pose = load_metric_mesh(d)
        adir = out / name
        adir.mkdir(exist_ok=True)
        write_obj(adir / "mesh.obj", v, f, uv)
        has_tex = uv is not None and tex is not None
        if has_tex:
            (tex if isinstance(tex, Image.Image) else Image.fromarray(np.asarray(tex))).convert("RGB").save(adir / "texture.png")
        size = v.max(0) - v.min(0)

        # Standalone per-asset model (own floor-less file you can <include>/copy into the sim).
        a_assets, a_body = asset_xml_parts(name, "", has_tex, density, mass, (0, 0, 0.02), maxhullvert)
        (adir / f"{name}.xml").write_text(
            f'<mujoco model="{name}">\n  <asset>\n' + "\n".join(a_assets) + "\n  </asset>\n  <worldbody>\n"
            + a_body + "\n  </worldbody>\n</mujoco>\n"
        )

        row, col = divmod(i, cols)
        pos = ((col - (cols - 1) / 2) * spacing, (row - (cols - 1) / 2) * spacing, 0.02)
        s_assets, s_body = asset_xml_parts(name, f"{name}/", has_tex, density, mass, pos, maxhullvert)
        scene_assets += s_assets
        scene_bodies.append(s_body)
        index.append({"name": name, "faces": int(len(f)), "size_m": [round(float(c), 4) for c in size],
                      "textured": has_tex, "scale_m": pose["scale_m"][0], "source": str(d)})
        print(f"  {name}: {len(f)} faces, size {size[0] * 1000:.0f} x {size[1] * 1000:.0f} x {size[2] * 1000:.0f} mm, "
              f"{'textured' if has_tex else 'no texture'}")

    (out / "scene.xml").write_text(SCENE_HEAD.format(model=f"assets_{safe_name(src.name)}",
                                                     assets="\n".join(scene_assets), bodies="\n".join(scene_bodies)))
    (out / "index.json").write_text(json.dumps(index, indent=2))
    return out


def preview(scene: Path, out_png: Path, settle_s: float = 1.0) -> dict:
    """Load the scene in MuJoCo, let objects settle, render a PNG; returns basic physics stats."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    for _ in range(int(settle_s / model.opt.timestep)):
        mujoco.mj_step(model, data)
    stats = {"bodies": int(model.nbody - 1), "masses_g": [round(float(m) * 1000, 2) for m in model.body_mass[1:]],
             "settled_heights_m": [round(float(z), 4) for z in data.xpos[1:, 2]]}
    renderer = mujoco.Renderer(model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    # Frame the objects (not the infinite floor): center of all bodies, distance from their size and spread.
    objs = data.xpos[1:]
    radius = float(model.geom_rbound[model.geom_bodyid > 0].max())
    spread = float(np.ptp(objs[:, :2], axis=0).max()) if len(objs) > 1 else 0.0
    cam.lookat[:] = [objs[:, 0].mean(), objs[:, 1].mean(), radius * 0.6]
    cam.distance, cam.azimuth, cam.elevation = 3.0 * radius + 1.2 * spread, 135, -25
    renderer.update_scene(data, camera=cam)
    from PIL import Image

    Image.fromarray(renderer.render()).save(out_png)
    renderer.close()
    return stats


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="session name under outputs/assets/ (or a path)")
    p.add_argument("--density", type=float, default=100.0, help="kg/m^3 for mass from the convex hull (tissue ball ~50-150)")
    p.add_argument("--mass", type=float, default=None, help="fixed mass per object in kg (overrides --density)")
    p.add_argument("--spacing", type=float, default=0.3, help="grid spacing in the scene (m)")
    p.add_argument("--maxhullvert", type=int, default=64, help="collision hull vertex limit")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--view", action="store_true", help="open the interactive MuJoCo viewer afterwards")
    args = p.parse_args()

    out = export_session(args.session, args.density, args.mass, args.spacing, args.maxhullvert)
    scene = out / "scene.xml"
    print(f"wrote {scene}")
    if not args.no_preview:
        stats = preview(scene, out / "preview.png")
        print(f"preview {out / 'preview.png'}  {stats}")
    if args.view:
        import mujoco.viewer

        mujoco.viewer.launch_from_path(str(scene))
    else:
        print(f"view: uv run python -m mujoco.viewer --mjcf {scene}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
