"""Turn a single-view depth detection into a full 3D object by revolving it around its own axis.

The camera only sees the front of an object. For rotationally symmetric objects (ball, bottle, cup, can) the
back can be filled in by sweeping the visible profile 360 degrees around the object's axis.

Key point: the depth of the front surface alone can't tell where the axis is (it sits *behind* the surface).
So the radius comes from the SAM3 silhouette (its edges are where the sides turn away from the camera)
and the depth gives the front distance; axis depth = front depth + radius.

Modes:
    sphere  round objects (aspect < 1.25): radius from silhouette area, center from front depth + radius
    axis    elongated objects: slice along the silhouette's long axis; each slice gives a radius and a 3D center;
            a 3D line is fitted through the centers and the radius profile r(h) is swept around it

Every result reports a symmetry residual: RMS distance (mm) between the visible depth points and the fitted
surface. Small (a few mm) means the object really is symmetric and the back is trustworthy; large means it isn't.

Assumes the symmetry axis is roughly perpendicular to the viewing direction. Looking straight down the axis
(e.g. a cup from above) the profile can't be measured.

Points are camera-frame mm, OpenCV axes (x right, y down, z forward).

    uv run revolve.py --selftest          accuracy on synthetic objects with known ground truth
    uv run revolve.py captures/<ts> 0     revolve detection 0 of a capture, writes det0_revolved.ply
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class RevolvedShape:
    mode: str
    points: np.ndarray  # (N,3) mm
    colors: np.ndarray  # (N,3) RGB uint8
    center_mm: np.ndarray  # sphere center / axis midpoint
    axis_dir: np.ndarray | None  # unit vector (axis mode)
    radius_mm: float  # sphere radius / median profile radius
    length_mm: float  # extent along the axis (sphere: diameter)
    symmetry_residual_mm: float
    visible_points: int
    profile: list[tuple[float, float]] = field(default_factory=list)  # (h, r) mm along the axis
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        rel = self.symmetry_residual_mm / max(self.radius_mm, 1e-6)
        return {
            "mode": self.mode,
            "center_mm": [round(float(c), 1) for c in self.center_mm],
            "axis_dir": None if self.axis_dir is None else [round(float(c), 3) for c in self.axis_dir],
            "radius_mm": round(self.radius_mm, 1),
            "length_mm": round(self.length_mm, 1),
            "symmetry_residual_mm": round(self.symmetry_residual_mm, 2),
            "symmetry_residual_rel": round(rel, 3),
            # thresholds from --selftest: symmetric objects ~0.04, tilted 30 deg ~0.09, a box ~0.14
            "quality": "good" if rel < 0.06 else "fair" if rel < 0.12 else "poor (object probably not symmetric)",
            "visible_points": self.visible_points,
            **self.extra,
        }


def _backproject(uv: np.ndarray, z: np.ndarray | float, intr: dict) -> np.ndarray:
    uv = np.atleast_2d(uv).astype(np.float64)
    z = np.broadcast_to(np.asarray(z, dtype=np.float64), (len(uv),))
    return np.stack([(uv[:, 0] - intr["cx"]) * z / intr["fx"], (uv[:, 1] - intr["cy"]) * z / intr["fy"], z], axis=1)


def _visible(mask: np.ndarray, depth_mm: np.ndarray, intr: dict, erode_px: int = 2):
    m = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode_px + 1,) * 2, np.uint8)) > 0
    sel = m & (depth_mm > 0)
    v, u = np.nonzero(sel)
    z = depth_mm[v, u].astype(np.float64)
    return _backproject(np.stack([u, v], 1), z, intr), np.stack([u, v], 1), sel


def _sample_colors(points: np.ndarray, bgr: np.ndarray | None, mask: np.ndarray, intr: dict) -> np.ndarray:
    """Color each 3D point with the image pixel it projects to (the back mirrors the front)."""
    if bgr is None:
        return np.full((len(points), 3), 200, np.uint8)
    h, w = mask.shape
    u = np.clip(np.round(points[:, 0] / points[:, 2] * intr["fx"] + intr["cx"]).astype(int), 0, w - 1)
    v = np.clip(np.round(points[:, 1] / points[:, 2] * intr["fy"] + intr["cy"]).astype(int), 0, h - 1)
    return bgr[v, u][:, ::-1].copy()


def _sphere_fit(p: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic least-squares sphere fit (cross-check; unstable when only a small cap is visible)."""
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p**2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    return c, float(np.sqrt(max(sol[3] + c @ c, 0)))


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def reconstruct(mask, depth_mm, bgr, intr, mode: str = "auto", slice_px: int = 3, n_angles: int = 90) -> RevolvedShape:
    mask = mask.astype(bool)
    f = (intr["fx"] + intr["fy"]) / 2
    vis, vis_uv, _ = _visible(mask, depth_mm, intr)
    if len(vis) < 30:
        raise ValueError(f"only {len(vis)} valid depth pixels on the object")
    v, u = np.nonzero(mask)
    coords = np.stack([u, v], 1).astype(np.float64)
    mean2 = coords.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((coords - mean2).T))
    d2, n2 = evecs[:, 1], evecs[:, 0]  # major, minor image directions
    elongation = float(np.sqrt(evals[1] / max(evals[0], 1e-9)))
    if mode == "auto":
        mode = "sphere" if elongation < 1.25 else "axis"

    if mode == "sphere":
        r_px = np.sqrt(mask.sum() / np.pi)
        near_center = np.linalg.norm(vis_uv - mean2, axis=1) < 0.35 * r_px
        z_front = float(np.median(vis[near_center, 2] if near_center.sum() >= 5 else vis[:, 2]))
        r = r_px * z_front / f
        for _ in range(5):  # silhouette edges are tangent rays: size scales with the center depth
            r = r_px * (z_front + r) / f
        center = _backproject(mean2, z_front + r, intr)[0]
        fit_c, fit_r = _sphere_fit(vis)
        pts = center + r * _fibonacci_sphere(int(np.clip(4 * np.pi * r * r / 2.0, 2000, 40000)))
        residual = float(np.sqrt(np.mean((np.linalg.norm(vis - center, axis=1) - r) ** 2)))
        return RevolvedShape(
            "sphere", pts, _sample_colors(pts, bgr, mask, intr), center, None, float(r), float(2 * r), residual,
            len(vis), extra={"elongation": round(elongation, 2), "lstsq_fit_radius_mm": round(fit_r, 1),
                             "lstsq_fit_center_mm": [round(float(c), 1) for c in fit_c]},
        )

    # axis mode: slice the silhouette perpendicular to its long image axis
    t = (coords - mean2) @ d2
    s = (coords - mean2) @ n2
    vt = (vis_uv - mean2) @ d2
    vs = (vis_uv - mean2) @ n2
    bins = np.floor((t - t.min()) / slice_px).astype(int)
    vbins = np.floor((vt - t.min()) / slice_px).astype(int)
    centers, radii = [], []
    for b in np.unique(bins):
        sel = bins == b
        if sel.sum() < 3:
            continue
        smin, smax = s[sel].min(), s[sel].max()
        half_px = (smax - smin + 1) / 2
        smid = (smin + smax) / 2
        vsel = (vbins == b) & (np.abs(vs - smid) < max(0.3 * half_px, 1.5))
        if vsel.sum() < 2:
            continue
        z_front = float(np.median(vis[vsel, 2]))
        r = half_px * z_front / f
        for _ in range(5):
            r = half_px * (z_front + r) / f
        mid_px = mean2 + d2 * (t.min() + (b + 0.5) * slice_px) + n2 * smid
        centers.append(_backproject(mid_px, z_front + r, intr)[0])
        radii.append(r)
    if len(centers) < 5:
        raise ValueError("too few usable slices for an axis fit")
    C, R = np.array(centers), np.array(radii)

    # Robust 3D line through the slice centers (PCA, one round of outlier rejection).
    a0 = C.mean(0)
    a = np.linalg.svd(C - a0)[2][0]
    off = np.linalg.norm((C - a0) - np.outer((C - a0) @ a, a), axis=1)
    keep = off < max(3 * np.median(off), 1.0)
    a0 = C[keep].mean(0)
    a = np.linalg.svd(C[keep] - a0)[2][0]
    H = (C[keep] - a0) @ a
    R = R[keep]
    order = np.argsort(H)
    H, R = H[order], R[order]
    R = np.array([np.median(R[max(0, i - 2): i + 3]) for i in range(len(R))])  # running median

    ref = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    th = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    ring = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
    pts = [a0 + h * a + r * ring for h, r in zip(H, R)]
    for h, r in ((H[0], R[0]), (H[-1], R[-1])):  # end caps
        for frac in np.linspace(0.15, 0.85, 5):
            pts.append(a0 + h * a + frac * r * ring)
    pts = np.concatenate(pts)

    hv = (vis - a0) @ a
    radial = np.linalg.norm((vis - a0) - np.outer(hv, a), axis=1)
    inside = (hv >= H[0]) & (hv <= H[-1])
    residual = float(np.sqrt(np.mean((radial[inside] - np.interp(hv[inside], H, R)) ** 2))) if inside.any() else float("nan")
    return RevolvedShape(
        "axis", pts, _sample_colors(pts, bgr, mask, intr), a0 + a * (H[0] + H[-1]) / 2, a, float(np.median(R)),
        float(H[-1] - H[0]), residual, len(vis), profile=[(float(h), float(r)) for h, r in zip(H, R)],
        extra={"elongation": round(elongation, 2), "slices": int(len(H))},
    )


# --------------------------------------------------------------------------- self-test on synthetic objects
INTR = {"fx": 690.0, "fy": 690.0, "cx": 640.0, "cy": 360.0}
W, H_IMG = 1280, 720


def _rot(axis: str, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def _render(surface: np.ndarray, rng, noise_mm=1.5, hole_frac=0.03):
    """Z-buffer splat a dense GT surface into a depth image + mask (sensor-like noise and holes)."""
    u = np.round(surface[:, 0] / surface[:, 2] * INTR["fx"] + INTR["cx"]).astype(int)
    v = np.round(surface[:, 1] / surface[:, 2] * INTR["fy"] + INTR["cy"]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H_IMG)
    u, v, z = u[ok], v[ok], surface[ok, 2]
    depth = np.full((H_IMG, W), np.inf)
    np.minimum.at(depth, (v, u), z)
    mask = np.isfinite(depth)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    depth[~np.isfinite(depth)] = 0
    depth = np.where(depth > 0, depth + rng.normal(0, noise_mm, depth.shape), 0)
    depth[rng.random(depth.shape) < hole_frac] = 0
    return np.clip(depth, 0, 65535).astype(np.uint16), mask


def _revolution_surface(profile_fn, h_range, spacing=0.4):
    hs = np.arange(h_range[0], h_range[1], spacing)
    pts = []
    for h in hs:
        r = profile_fn(h)
        n = max(int(2 * np.pi * r / spacing), 8)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts.append(np.stack([r * np.cos(th), np.full(n, h), r * np.sin(th)], 1))  # axis = y
    for h in h_range:  # caps
        r0 = profile_fn(h)
        for rr in np.arange(spacing, r0, spacing):
            n = max(int(2 * np.pi * rr / spacing), 8)
            th = np.linspace(0, 2 * np.pi, n, endpoint=False)
            pts.append(np.stack([rr * np.cos(th), np.full(n, h), rr * np.sin(th)], 1))
    return np.concatenate(pts)


def _box_surface(dims, spacing=0.5):
    pts = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        g1, g2 = np.meshgrid(np.arange(-dims[o[0]] / 2, dims[o[0]] / 2, spacing), np.arange(-dims[o[1]] / 2, dims[o[1]] / 2, spacing))
        for sgn in (-1, 1):
            p = np.zeros((g1.size, 3))
            p[:, o[0]], p[:, o[1]], p[:, ax] = g1.ravel(), g2.ravel(), sgn * dims[ax] / 2
            pts.append(p)
    return np.concatenate(pts)


def _chamfer(a: np.ndarray, b: np.ndarray, rng, n: int = 3000) -> tuple[float, float]:
    a = a[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = b[rng.choice(len(b), min(n, len(b)), replace=False)]
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(d.min(1).mean()), float(d.min(0).mean())


def selftest() -> None:
    rng = np.random.default_rng(0)
    bottle = lambda h: 33.0 if h < 30 else 33 - (h - 30) * 0.45 if h < 75 else 12.75  # noqa: E731
    cases = [
        ("tissue ball r=40mm @600mm", _revolution_surface(lambda h: np.sqrt(max(40.0**2 - h * h, 0.0)), (-39.99, 39.99)),
         _rot("x", 20), np.array([50.0, 20, 600]), dict(radius=40.0)),
        ("bottle tilted 10deg in-plane", _revolution_surface(bottle, (-100.0, 100.0)),
         _rot("z", 10), np.array([-60.0, 0, 700]), dict(radius=None)),
        ("bottle tilted 30deg toward camera", _revolution_surface(bottle, (-100.0, 100.0)),
         _rot("x", 30) @ _rot("z", 10), np.array([-60.0, 0, 700]), dict(radius=None)),
        ("box 60x90x40 (NOT symmetric)", _box_surface((60.0, 90.0, 40.0)),
         _rot("y", 35) @ _rot("x", 15), np.array([30.0, -10, 650]), dict(radius=None)),
    ]
    print(f"{'object':36s} {'mode':6s} {'back-fill err':>13s} {'GT coverage':>11s} {'center err':>10s} {'radius':>13s} {'sym resid':>9s}  quality")
    for name, local, Rm, t, gt in cases:
        surface = local @ Rm.T + t
        depth, mask = _render(surface, rng)
        shape = reconstruct(mask, depth, None, INTR)
        to_gt, from_gt = _chamfer(shape.points, surface, rng)
        c_err = float(np.linalg.norm(shape.center_mm - t))
        rad = f"{shape.radius_mm:.1f}/{gt['radius']:.0f}" if gt["radius"] else f"{shape.radius_mm:.1f}"
        sm = shape.summary()
        print(f"{name:36s} {shape.mode:6s} {to_gt:10.1f} mm {from_gt:8.1f} mm {c_err:7.1f} mm {rad:>13s} {shape.symmetry_residual_mm:6.1f} mm  {sm['quality']}")
    print("\nback-fill err = mean distance from reconstructed points to the true surface")
    print("GT coverage   = mean distance from the true surface (incl. hidden back) to the reconstruction")


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        selftest()
        return 0
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    from depth_capture import write_ply

    cap, k = Path(sys.argv[1]), int(sys.argv[2])
    mask = cv2.imread(str(cap / f"det{k}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    depth = np.load(cap / "frame_depth_mm.npy")
    bgr = cv2.imread(str(cap / "frame_color.png"))
    intr = json.loads((cap / "intrinsics.json").read_text())
    shape = reconstruct(mask, depth, bgr, intr)
    write_ply(cap / f"det{k}_revolved.ply", shape.points, shape.colors)
    print(json.dumps(shape.summary(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
