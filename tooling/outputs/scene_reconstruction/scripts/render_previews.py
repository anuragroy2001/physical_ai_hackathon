"""Preview images for the reconstruction.

    preview_color.jpg   coloured table crops (latest row 1, all row 2): top-down, oblique, fixture side
    preview_sim.jpg     MuJoCo renders: scan only | sim only | sim (solid) + scan, same camera

Usage (from tooling/):
    uv run --python 3.12 --with open3d==0.19.0 outputs/scene_reconstruction/scripts/render_previews.py
"""

from pathlib import Path

import cv2
import mujoco
import numpy as np
import open3d as o3d

OUT = Path(__file__).resolve().parents[1]


def look_at(eye, target):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, -u, f])  # world -> camera (x right, y down, z forward)


def splat(P, C, eye, target, W=900, H=650, f=700, ortho=None):
    R = look_at(np.asarray(eye, float), target)
    Q = (P - eye) @ R.T
    if ortho:
        u, v, z = Q[:, 0] / ortho * W / 2 + W / 2, Q[:, 1] / ortho * W / 2 + H / 2, Q[:, 2]
    else:
        z = Q[:, 2]
        k = z > 0.05
        Q, C, z = Q[k], C[k], z[k]
        u, v = f * Q[:, 0] / z + W / 2, f * Q[:, 1] / z + H / 2
    img = np.full((H, W, 3), 30, np.uint8)
    zb = np.full((H, W), np.inf)
    o = np.argsort(-z)  # far first, near overwrites
    for du in (0, 1):
        for dv in (0, 1):
            ui, vi = (u[o] + du).astype(int), (v[o] + dv).astype(int)
            ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            img[vi[ok], ui[ok]] = C[o][ok]
    return img


def label(img, text):
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    t = np.array([0.0, 0.0, 0.75])
    rows = []
    for name in ("latest", "all"):
        m = o3d.io.read_triangle_mesh(str(OUT / f"table_{name}.ply"))
        pc = m.sample_points_uniformly(2_500_000)
        P, C = np.asarray(pc.points), (np.asarray(pc.colors) * 255).astype(np.uint8)[:, ::-1]
        tag = {"latest": "latest 4 captures (13:26-13:29)", "all": "all 6 captures"}[name]
        rows.append(np.hstack([
            label(splat(P, C, t + [0, 0, 3.0], t + [0, 0.0001, 0], ortho=0.9), f"{tag}: top-down (x right, y up)"),
            label(splat(P, C, t + [1.1, 1.2, 0.8], t), "oblique, robot side"),
            label(splat(P, C, t + [-1.2, -0.25, 0.45], t), "fixture side"),
        ]))
    cv2.imwrite(str(OUT / "preview_color.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

    model = mujoco.MjModel.from_xml_path(str(OUT / "scene_with_scan.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, 650, 900)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = t
    cam.distance, cam.azimuth, cam.elevation = 1.9, 215, -40
    scan = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "scan_latest")
    opt = mujoco.MjvOption()
    tiles = []
    for name, show_scan, show_sim in (("scan only", 1, 0), ("sim only", 0, 1), ("sim + scan", 1, 1)):
        opt.geomgroup[:] = 1
        opt.geomgroup[2] = show_scan
        opt.geomgroup[3] = 0  # fused scan
        rgba = model.geom_rgba.copy()
        if not show_sim:
            model.geom_rgba[:, 3] = 0
            model.geom_rgba[scan, 3] = 1
        elif show_scan:
            model.geom_rgba[scan] = [0.9, 0.9, 0.85, 0.55]
        r.update_scene(data, cam, opt)
        tiles.append(label(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR), name))
        model.geom_rgba[:] = rgba
    cv2.imwrite(str(OUT / "preview_sim.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote preview_color.jpg, preview_sim.jpg")


if __name__ == "__main__":
    main()
