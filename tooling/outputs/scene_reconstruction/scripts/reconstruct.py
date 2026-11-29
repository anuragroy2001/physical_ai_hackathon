"""TSDF reconstruction of the table scene from all Stray Scanner captures, in the MuJoCo world frame.

Captures: every folder in tooling/3d capture/ with odometry.csv. They are grouped by start time (a gap of more than
GROUP_GAP_S starts a new group): captures in one group were taken minutes apart, so the scene is treated as static
within a group, but not across groups (laptops, plates, cups move).

648610130f is the anchor: "outputs/3d stray scanner capture" (table.xml, camera_fixture.xml) was built from it, and
its prior frame + SCAN_ORIGIN defines y = 0 along the rail.

Steps:
    1. Fuse each capture on its own in its ARKit world (8 mm TSDF), cache coloured points.
    2. Level each capture on its table (the highest large horizontal plane below the camera path; the floor can
       have more points) and crop it to the table footprint, 0-40 cm above the top: no floor, chairs, most people.
       Register the crops (FPFH + RANSAC + ICP, gravity checked, seeded): group members onto the group's largest
       capture, then the whole group onto the captures already placed. The anchor starts in the prior frame.
    3. Per capture: re-level. Per group: yaw / x / y ICP of each member against the rest (static scene), then the
       whole group against everything placed before it (Cauchy weights, so moved objects get little say).
    4. One rail fit on all captures together sets the common yaw and cross-rail position (rail on x = 0, along
       +Y). Per-capture rail and table-plane readings are printed and saved as diagnostics.
    5. Fine TSDF (6 mm) straight into the MuJoCo world: the newest group ("latest") and every capture ("all").
       Full meshes, table crops, per-capture table crops (work/captures/), decimated OBJs for MuJoCo.

Usage (from tooling/):
    uv run --python 3.12 --with open3d==0.19.0 outputs/scene_reconstruction/scripts/reconstruct.py
(open3d 0.20 on macOS needs Homebrew libusb; 0.19 does not.)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

TOOLING = Path(__file__).resolve().parents[3]
CAPTURES = TOOLING / "3d capture"
PRIOR = TOOLING / "outputs" / "3d stray scanner capture"
OUT = Path(__file__).resolve().parents[1]

ANCHOR = "648610130f"
GROUP_GAP_S = 600

# Scan table frame -> MuJoCo world, as in PRIOR/scripts/build_mjcf.py
SCAN_ORIGIN = np.array([-0.075, 0.15, 0.0])
TABLE_HEIGHT = 0.727

# Table crop in the MuJoCo world: table top (sim 1.0 x 1.4 m; the real top is ~1.12 m across) plus 0.45 m above it
TABLE_BOX = (np.array([-0.62, -0.85, TABLE_HEIGHT - 0.03]), np.array([0.62, 0.85, TABLE_HEIGHT + 0.45]))
SCENE_BOX = (np.array([-1.6, -1.8, -0.05]), np.array([1.6, 1.8, 2.0]))

COLOR_W, COLOR_H = 960, 720  # depth (256x192) is upsampled to this so the texture keeps more detail
MIN_CONF = 2  # Stray confidence: 0 low, 1 medium, 2 high
MAX_DEPTH = 2.2
Y_UP, Z_UP = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


# ----------------------------------------------------------------------------------------------- capture I/O

def load_capture(name: str):
    d = CAPTURES / name
    K = np.loadtxt(d / "camera_matrix.csv", delimiter=",")
    odo = np.loadtxt(d / "odometry.csv", delimiter=",", skiprows=1, usecols=range(9))
    return d, K, odo


def frames(name: str, step: int):
    """Yield (index, rgbd, intrinsic, T_world_cam) for every `step`-th frame, in the capture's ARKit world."""
    d, K, odo = load_capture(name)
    cap = cv2.VideoCapture(str(d / "rgb.mp4"))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok or i >= len(odo):
            break
        if i % step == 0:
            depth = cv2.imread(str(d / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
            conf = cv2.imread(str(d / "confidence" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
            depth = np.where(conf >= MIN_CONF, depth, 0).astype(np.uint16)
            depth = cv2.resize(depth, (COLOR_W, COLOR_H), interpolation=cv2.INTER_NEAREST)
            s = COLOR_W / bgr.shape[1]
            rgb = cv2.cvtColor(cv2.resize(bgr, (COLOR_W, COLOR_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(rgb)), o3d.geometry.Image(depth),
                depth_scale=1000.0, depth_trunc=MAX_DEPTH, convert_rgb_to_intensity=False)
            intr = o3d.camera.PinholeCameraIntrinsic(COLOR_W, COLOR_H, K[0, 0] * s, K[1, 1] * s, K[0, 2] * s, K[1, 2] * s)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(odo[i, 5:9]).as_matrix()  # OpenCV camera -> ARKit world (as fuse_stray.py)
            T[:3, 3] = odo[i, 2:5]
            yield i, rgbd, intr, T
        i += 1


def fuse(volume, name: str, step: int, T_pre=np.eye(4)) -> int:
    n = 0
    for _, rgbd, intr, T in frames(name, step):
        volume.integrate(rgbd, intr, np.linalg.inv(T_pre @ T))
        n += 1
    return n


def tsdf(voxel: float):
    return o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=4 * voxel, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)


def discover():
    """Capture names grouped by start time (device uptime in odometry.csv)."""
    caps = []
    for d in sorted(CAPTURES.iterdir()):
        if (d / "odometry.csv").exists() and (d / "rgb.mp4").exists():
            t0 = float(np.loadtxt(d / "odometry.csv", delimiter=",", skiprows=1, usecols=[0], max_rows=1))
            caps.append((t0, d.name))
    caps.sort()
    groups = []
    for t0, name in caps:
        if groups and t0 - groups[-1][-1][0] < GROUP_GAP_S:
            groups[-1].append((t0, name))
        else:
            groups.append([(t0, name)])
    return [[n for _, n in g] for g in groups], dict((n, t) for t, n in caps)


# ----------------------------------------------------------------------------------------------- geometry

def apply(A, p):
    return p @ A[:3, :3].T + A[:3, 3]


def fit_plane(q, n0, tol=0.005):
    """Iterative plane fit, seeded at the most populated height along n0 (the table, not laptops lying on it)."""
    n = np.asarray(n0, float)
    h = q @ n
    hist, edges = np.histogram(h, bins=np.arange(h.min(), h.max() + 0.002, 0.002))
    mu = np.median(q, 0)
    mu += (edges[np.argmax(hist)] + 0.001 - mu @ n) * n
    for _ in range(8):
        k = np.abs((q - mu) @ n) < tol
        mu = q[k].mean(0)
        n = np.linalg.svd(q[k] - mu, full_matrices=False)[2][2]
        n *= np.sign(n @ n0)
    return mu, n


def rot_between(a, b):
    v, c = np.cross(a, b), a @ b
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def rz(theta, pivot=(0.0, 0.0)):
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = np.asarray(pivot) - T[:2, :2] @ np.asarray(pivot)
    return T


def world_to_sim() -> np.ndarray:
    """4x4 from the anchor's ARKit world to the MuJoCo world used by table.xml / camera_fixture.xml."""
    f = np.load(PRIOR / "work" / "frame.npz")
    Rt = np.stack([f["ex"], f["ey"], f["n"]])
    if np.linalg.det(Rt) < 0:
        sys.exit("table frame is left-handed; check PRIOR/work/frame.npz")
    T = np.eye(4)
    T[:3, :3] = Rt
    T[:3, 3] = -Rt @ f["mu"] - SCAN_ORIGIN + [0, 0, TABLE_HEIGHT]
    return T


# ----------------------------------------------------------------------------------------------- registration

def pcd(p):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))


def fpfh(cloud, voxel):
    p = cloud.voxel_down_sample(voxel)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(p, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))
    return p, f


def register(src, tgt, up_src=Y_UP, up_tgt=Z_UP, tries: int = 10):
    """Rigid src -> tgt, global (FPFH + RANSAC) then multi-scale point-to-plane ICP; best fitness of `tries` runs.

    Both clouds are gravity aligned (ARKit worlds are +Y up, the MuJoCo world +Z up): solutions that tilt gravity
    by more than 3 deg are rejected.
    """
    reg = o3d.pipelines.registration
    v = 0.03
    s, sf = fpfh(src, v)
    t, tf = fpfh(tgt, v)
    best = None
    for _ in range(tries):
        r = reg.registration_ransac_based_on_feature_matching(
            s, t, sf, tf, True, 1.5 * v, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(1.5 * v)],
            reg.RANSACConvergenceCriteria(400000, 0.999))
        T = r.transformation
        for vv in (0.04, 0.02, 0.01):
            a, b = src.voxel_down_sample(vv), tgt.voxel_down_sample(vv)
            for p in (a, b):
                p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * vv, max_nn=30))
            T = reg.registration_icp(a, b, 2.5 * vv, T, reg.TransformationEstimationPointToPlane(),
                                     reg.ICPConvergenceCriteria(max_iteration=60)).transformation
        ev = reg.evaluate_registration(src.voxel_down_sample(0.01), tgt.voxel_down_sample(0.01), 0.02, T)
        tilt = float(np.degrees(np.arccos(np.clip(T[:3, :3] @ up_src @ up_tgt, -1, 1))))
        if tilt < 3 and (best is None or ev.fitness > best[1]):
            best = (T, float(ev.fitness), float(ev.inlier_rmse), tilt)
    return best


def icp_planar(S, tgt, free, iters=40, dist=(0.04, 0.012)):
    """Point-to-plane ICP with only rotation about Z and the chosen translations free (free: subset of 'txyz').

    S, tgt: (N, 3) points in the MuJoCo world. Uses what sits on the table (1-35 cm above it): the table plane
    itself only constrains z and tilt, which are already fixed. Returns (4x4 delta, inlier fraction, pairs).
    """
    roi = lambda p: (np.abs(p[:, 0]) < 0.65) & (np.abs(p[:, 1]) < 0.85) & \
        (p[:, 2] > TABLE_HEIGHT + 0.01) & (p[:, 2] < TABLE_HEIGHT + 0.35)
    t = pcd(tgt[roi(tgt)]).voxel_down_sample(0.008)
    t.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.025, max_nn=30))
    Tp, Tn = np.asarray(t.points), np.asarray(t.normals)
    tree = o3d.geometry.KDTreeFlann(t)
    S = np.asarray(pcd(S[roi(S)]).voxel_down_sample(0.008).points)
    cols = ["txyz".index(c) for c in free]
    D = np.eye(4)
    for it in range(iters):
        P = apply(D, S)
        nn = [tree.search_knn_vector_3d(x, 1) for x in P]
        idx = np.array([r[1][0] for r in nn])
        d2 = np.array([r[2][0] for r in nn])
        ok = d2 < (dist[0] if it < iters // 3 else dist[1]) ** 2
        p, q, n = P[ok], Tp[idx[ok]], Tn[idx[ok]]
        J = np.c_[n[:, 1] * p[:, 0] - n[:, 0] * p[:, 1], n][:, cols]
        r = np.einsum("ij,ij->i", n, p - q)
        w = 1 / (1 + (r / 0.005) ** 2)  # Cauchy: moved objects and people get little say
        x = np.zeros(4)
        x[cols] = np.linalg.solve(J.T @ (J * w[:, None]) + 1e-9 * np.eye(len(cols)), -J.T @ (w * r))
        step = rz(x[0])
        step[:3, 3] = x[1:]
        D = step @ D
        if np.abs(x).max() < 1e-5:
            break
    return D, float(np.mean(np.abs(r) < 0.01)), int(ok.sum())


def find_rail(p, lum):
    """Black centre rail: the 9 cm band on the table plane that is darkest against the wood beside it.

    Returns (yaw, x0, contrast): the centreline is x = x0 + y * tan(yaw), yaw measured from +Y toward +X.
    """
    on = (np.abs(p[:, 2] - TABLE_HEIGHT) < 0.01) & (np.abs(p[:, 1]) < 0.75) & (np.abs(p[:, 0]) < 0.45)
    q, l = p[on, :2], lum[on]

    def score(yaw, x0):
        t = np.radians(yaw)
        e = (q[:, 0] - x0) * np.cos(t) - q[:, 1] * np.sin(t)
        ins, out = np.abs(e) < 0.045, (np.abs(e) > 0.06) & (np.abs(e) < 0.16)
        if ins.sum() < 200 or out.sum() < 200:
            return -1
        return np.median(l[out]) - np.median(l[ins])

    _, y0, x0 = max((score(y, x), y, x) for y in np.arange(-20, 20.01, 0.5) for x in np.arange(-0.25, 0.2501, 0.01))
    s, y0, x0 = max((score(y, x), y, x) for y in np.arange(y0 - 0.6, y0 + 0.61, 0.1)
                    for x in np.arange(x0 - 0.012, x0 + 0.0121, 0.002))
    return float(y0), float(x0), float(s)


def level(p):
    """Correction that puts the table plane in p flat at TABLE_HEIGHT."""
    mu, n = fit_plane(p[(np.abs(p[:, 2] - TABLE_HEIGHT) < 0.04) & (np.abs(p[:, 0]) < 0.6) & (np.abs(p[:, 1]) < 0.75)], Z_UP)
    L = np.eye(4)
    L[:3, :3] = rot_between(n, Z_UP)
    L[:3, 3] = [mu[0], mu[1], TABLE_HEIGHT] - L[:3, :3] @ mu
    return L, float(np.degrees(np.arccos(n[2]))), float(TABLE_HEIGHT - mu[2])


def rail_correction(p, lum):
    yaw, x0, contrast = find_rail(p, lum)
    C = rz(np.radians(yaw), pivot=(x0, 0.0))
    C[0, 3] -= x0
    return C, yaw, x0, contrast


# ----------------------------------------------------------------------------------------------- output

def clean(mesh, box, min_tris=500):
    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(*box))
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[labels] < min_tris)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


R_ZUP = np.eye(4)
R_ZUP[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # ARKit (+Y up) -> +Z up


def table_frame(name, p):
    """ARKit world -> levelled frame: table plane flat at TABLE_HEIGHT, its median point at x = y = 0.

    The table is the highest large horizontal plane below the camera path (the floor can have more points).
    """
    cam_z = np.median(load_capture(name)[2][:, 3])  # ARKit y of the camera
    q = apply(R_ZUP, p)
    z = q[q[:, 2] < cam_z - 0.15, 2]
    h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.01, 0.01))
    cand = np.nonzero(h > 0.3 * h.max())[0]
    z0 = e[cand.max()] + 0.005
    mu, n = fit_plane(q[np.abs(q[:, 2] - z0) < 0.03], Z_UP)
    Lv = np.eye(4)
    Lv[:3, :3] = rot_between(n, Z_UP)
    on = q[np.abs((q - mu) @ n) < 0.005]
    c = np.r_[np.median(on[:, :2], 0), mu[2]]
    Lv[:3, 3] = -Lv[:3, :3] @ c + [0, 0, TABLE_HEIGHT]
    return Lv @ R_ZUP


def table_crop(q):
    """Points on and up to 40 cm above the table, within the table footprint (drops floor, chairs, most people)."""
    on = np.abs(q[:, 2] - TABLE_HEIGHT) < 0.006
    lo, hi = np.percentile(q[on, :2], 1, 0) - 0.05, np.percentile(q[on, :2], 99, 0) + 0.05
    k = (q[:, 2] > TABLE_HEIGHT - 0.02) & (q[:, 2] < TABLE_HEIGHT + 0.4) & np.all((q[:, :2] > lo) & (q[:, :2] < hi), 1)
    return q[k]


def table_check(mesh):
    V = np.asarray(mesh.vertices)
    mu, n = fit_plane(V[(np.abs(V[:, 2] - TABLE_HEIGHT) < 0.03) & (np.abs(V[:, 0]) < 0.6) & (np.abs(V[:, 1]) < 0.6)], Z_UP)
    return {"table_tilt_deg": float(np.degrees(np.arccos(n[2]))), "table_z_m": float(mu[2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voxel", type=float, default=0.006, help="final TSDF voxel size (m)")
    ap.add_argument("--step", type=int, default=2, help="use every n-th frame in the final fusion")
    ap.add_argument("--decimate", type=int, default=300_000, help="triangle budget for the MuJoCo meshes")
    args = ap.parse_args()
    (OUT / "work" / "captures").mkdir(parents=True, exist_ok=True)

    groups, t0 = discover()
    names = [n for g in groups for n in g]
    if ANCHOR not in names:
        sys.exit(f"anchor capture {ANCHOR} not found in {CAPTURES}")
    print("groups:", " | ".join(", ".join(g) for g in groups))

    print("1. per-capture fusion (ARKit worlds)")
    P, L = {}, {}
    for n in names:
        vol = tsdf(0.008)
        k = fuse(vol, n, step=3)
        pc = vol.extract_triangle_mesh().sample_points_uniformly(1_000_000)
        P[n], L[n] = np.asarray(pc.points), np.asarray(pc.colors).mean(1)
        print(f"  {n}: {k} frames")

    o3d.utility.random.seed(0)  # RANSAC: same result every run
    A, info = {}, {n: {} for n in names}
    F = {n: (world_to_sim() if n == ANCHOR else table_frame(n, P[n])) for n in names}  # ARKit -> levelled
    crop = {n: pcd(table_crop(apply(F[n], P[n]))).voxel_down_sample(0.01) for n in names}
    # groups in order of time distance from the anchor's group, which is placed first
    groups.sort(key=lambda g: (ANCHOR not in g, min(abs(t0[n] - t0[ANCHOR]) for n in g)))

    print("2. registration on table crops: members onto their group reference, then the group onto placed captures")
    for g in groups:
        ref = ANCHOR if ANCHOR in g else max(g, key=lambda n: len(crop[n].points))
        G = {ref: np.eye(4)}  # member levelled frame -> reference levelled frame
        for n in g:
            if n == ref:
                continue
            best = register(crop[n], crop[ref], Z_UP, Z_UP, tries=15)
            if best is None:
                print(f"  {n}: no gravity-consistent registration onto {ref}, skipped")
                continue
            G[n] = best[0]
            info[n]["onto_group_ref"] = {"ref": ref, "fitness": best[1], "rmse_m": best[2], "tilt_deg": best[3]}
            print(f"  {n} -> {ref}: fitness {best[1]:.3f}, rmse {best[2] * 1000:.1f} mm, tilt {best[3]:.2f} deg")
        if ANCHOR in g:
            B = np.eye(4)
        else:
            union = pcd(np.concatenate([apply(G[n], np.asarray(crop[n].points)) for n in G])).voxel_down_sample(0.01)
            placed = pcd(np.concatenate([apply(A[m], P[m]) for m in A]))
            placed = pcd(table_crop(np.asarray(placed.points))).voxel_down_sample(0.01)
            best = register(union, placed, Z_UP, Z_UP, tries=15)
            if best is None:
                print(f"  group {ref}: no gravity-consistent registration onto the placed captures, skipped")
                g.clear()
                continue
            B = best[0]
            print(f"  group {ref} -> placed: fitness {best[1]:.3f}, rmse {best[2] * 1000:.1f} mm, tilt {best[3]:.2f} deg")
            for n in G:
                info[n]["group_onto_placed"] = {"fitness": best[1], "rmse_m": best[2], "tilt_deg": best[3]}
        for n in G:
            A[n] = B @ G[n] @ F[n]
        g[:] = [n for n in g if n in G]
    groups = [g for g in groups if g]

    print("3. table alignment: level each capture; ICP polish within and across groups")
    for g in groups:
        for n in g:
            Lv, tilt, dz = level(apply(A[n], P[n]))
            A[n] = Lv @ A[n]
            info[n]["level"] = {"tilt_deg": tilt, "dz_m": dz}
        if ANCHOR in g:
            placed = list(g)
            continue
        if len(g) > 1:
            for rnd in range(6):
                worst = 0.0
                for n in g:
                    rest = np.concatenate([apply(A[m], P[m]) for m in g if m != n])
                    D, inl, _ = icp_planar(apply(A[n], P[n]), rest, "txy")
                    A[n] = D @ A[n]
                    yaw = float(np.degrees(np.arctan2(D[1, 0], D[0, 0])))
                    worst = max(worst, abs(yaw) / 0.1, np.abs(D[:2, 3]).max() / 0.002)
                    info[n]["group_icp"] = {"inlier_fraction": inl, "rounds": rnd + 1}
                if worst < 1:
                    break
            print(f"  group {', '.join(g)}: polished in {rnd + 1} rounds")
        # whole group onto everything placed before it (objects may have moved; Cauchy weights keep the static part)
        src = np.concatenate([apply(A[m], P[m]) for m in g])
        tgt = np.concatenate([apply(A[m], P[m]) for m in placed])
        D, inl, pairs = icp_planar(src, tgt, "txy", dist=(0.05, 0.015))
        for n in g:
            A[n] = D @ A[n]
            info[n]["group_onto_placed_icp"] = {"yaw_deg": float(np.degrees(np.arctan2(D[1, 0], D[0, 0]))),
                                                "dxy_m": D[:2, 3].tolist(), "inlier_fraction": inl}
        print(f"  group {', '.join(g)} -> placed: yaw {np.degrees(np.arctan2(D[1, 0], D[0, 0])):+.2f} deg, "
              f"dxy {D[0, 3] * 1000:+.0f} {D[1, 3] * 1000:+.0f} mm, inliers {inl:.2f}")
        placed += g

    # One rail fit on all captures together: a single capture sees a short or cluttered stretch of the rail (the
    # anchor alone reads -4.6 deg, the others ~0 deg in the prior frame), all of them together see it all.
    allp = np.concatenate([apply(A[n], P[n]) for n in A])
    C, yaw, x0, contrast = rail_correction(allp, np.concatenate([L[n] for n in A]))
    for n in A:
        A[n] = C @ A[n]
    rail = {"yaw_deg": yaw, "x_m": x0, "contrast": contrast}
    print(f"  joint rail fit (all captures): yaw {yaw:+.2f} deg, x {x0 * 1000:+.0f} mm (contrast {contrast:.2f})")

    print("4. diagnostics: rail and table plane per capture (should be ~0 deg, ~0 mm, z = TABLE_HEIGHT)")
    for n in A:
        q = apply(A[n], P[n])
        yaw, x0, contrast = find_rail(q, L[n])
        mu, nrm = fit_plane(q[(np.abs(q[:, 2] - TABLE_HEIGHT) < 0.03) & (np.abs(q[:, 0]) < 0.6) & (np.abs(q[:, 1]) < 0.6)], Z_UP)
        info[n]["check"] = {"rail_yaw_deg": yaw, "rail_x_m": x0, "rail_contrast": contrast,
                            "table_z_m": float(mu[2]), "table_tilt_deg": float(np.degrees(np.arccos(nrm[2])))}
        print(f"  {n}: rail yaw {yaw:+.1f} deg, x {x0 * 1000:+.0f} mm (contrast {contrast:.2f}); "
              f"table z {mu[2]:.4f}, tilt {np.degrees(np.arccos(nrm[2])):.2f} deg")

    print("5. fine fusion in the MuJoCo world")
    latest = max(groups, key=lambda g: max(t0[n] for n in g))
    results, checks = {}, {}
    for n in A:  # per capture table crop, for diffing captures against each other / the sim
        vol = tsdf(0.008)
        fuse(vol, n, 3, T_pre=A[n])
        o3d.io.write_triangle_mesh(str(OUT / "work" / "captures" / f"{n}.ply"),
                                   clean(vol.extract_triangle_mesh(), TABLE_BOX, 200))
    for label, members in (("latest", latest), ("all", list(A))):
        vol = tsdf(args.voxel)
        k = sum(fuse(vol, n, args.step, T_pre=A[n]) for n in members)
        mesh = clean(vol.extract_triangle_mesh(), SCENE_BOX)
        checks[label] = table_check(mesh)
        o3d.io.write_triangle_mesh(str(OUT / f"scene_{label}.ply"), mesh)
        tab = clean(o3d.geometry.TriangleMesh(mesh), TABLE_BOX, min_tris=200)
        o3d.io.write_triangle_mesh(str(OUT / f"table_{label}.ply"), tab)
        results[label] = tab
        print(f"  {label}: {len(members)} captures, {k} frames, table plane tilt "
              f"{checks[label]['table_tilt_deg']:.2f} deg z {checks[label]['table_z_m']:.4f}; "
              f"scene {len(mesh.triangles)} tris, table crop {len(tab.triangles)} tris")

    print("6. MuJoCo meshes (table crops, visual only)")
    for label, tab in results.items():
        m = tab.simplify_quadric_decimation(args.decimate) if len(tab.triangles) > args.decimate else tab
        m.remove_unreferenced_vertices()
        m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(OUT / f"scan_{label}.obj"), m, write_vertex_colors=False, write_triangle_uvs=False)
        print(f"  scan_{label}.obj: {len(m.triangles)} tris")

    json.dump({
        "anchor": ANCHOR,
        "groups": groups,
        "latest": latest,
        "capture_world_to_sim": {n: A[n].tolist() for n in A},
        "prior_anchor_world_to_sim": world_to_sim().tolist(),
        "joint_rail_correction": rail,
        "per_capture": info,
        "checks": checks,
        "voxel_m": args.voxel, "frame_step": args.step, "min_confidence": MIN_CONF, "max_depth_m": MAX_DEPTH,
    }, open(OUT / "work" / "transforms.json", "w"), indent=2)


if __name__ == "__main__":
    main()
