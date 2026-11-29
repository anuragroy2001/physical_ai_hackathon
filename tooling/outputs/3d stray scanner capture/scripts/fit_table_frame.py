"""Fit table plane + in-plane orientation; write table-frame raster for inspection."""
import sys
from pathlib import Path

import cv2
import numpy as np

W = Path(sys.argv[1])
S = Path(sys.argv[2])
d = np.load(W / "cloud.npz")
p, c = d["p"], d["c"].astype(float)

m = np.abs(p[:, 1] + 0.68) < 0.03
q = p[m]
n = np.array([0, 1, 0.0])
mu = np.median(q, 0)
for _ in range(6):
    k = np.abs((q - mu) @ n) < 0.006
    mu = q[k].mean(0)
    n = np.linalg.svd(q[k] - mu, full_matrices=False)[2][2]
    n *= np.sign(n[1])
print("normal", n, "tilt deg", np.degrees(np.arccos(n[1])), "inliers", k.sum())
Q, CQ = q[k], c[m][k]
a = np.cross(n, [0, 0, 1.0]); a /= np.linalg.norm(a)
b = np.cross(n, a)
uv = np.c_[(Q - mu) @ a, (Q - mu) @ b]

scores = []
for deg in np.arange(0, 90, 0.25):
    th = np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    w = uv @ R
    s = 0
    for j in range(2):
        h, _ = np.histogram(w[:, j], bins=np.arange(-2, 2, 0.005))
        s += np.sort(np.abs(np.diff(h.astype(float))))[-3:].sum()
    scores.append((s, deg))
scores.sort()
print("best angles", scores[-5:])
deg = float(sys.argv[3]) if len(sys.argv) > 3 else scores[-1][1]
th = np.radians(deg)
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
w = uv @ R
ex = a * R[0, 0] + b * R[1, 0]  # world dir of table-frame axis 0
ey = a * R[0, 1] + b * R[1, 1]
np.savez(W / "frame.npz", n=n, mu=mu, ex=ex, ey=ey)

for j in range(2):
    h, e = np.histogram(w[:, j], bins=np.arange(-2, 2, 0.01))
    nz = np.nonzero(h > 20)[0]
    print("axis", j, "extent", e[nz[0]], e[nz[-1] + 1])
    # darkness profile
    lum = CQ.mean(1)
    prof = [np.median(lum[(w[:, j] >= e[i]) & (w[:, j] < e[i + 1])]) if h[i] > 20 else -1 for i in range(len(h))]
    print("  lum profile (10cm steps):", [(round(e[i], 2), int(prof[i])) for i in range(nz[0], nz[-1] + 1, 10)])

# raster of everything (cloud) in table frame, coloured, highest point wins
P2 = p - mu
X, Y, Z = P2 @ ex, P2 @ ey, P2 @ n
res = 0.004
img = np.zeros((1000, 1000, 3), np.uint8)
ix = ((X + 2) / res).astype(int); iy = ((Y + 2) / res).astype(int)
ok = (ix >= 0) & (ix < 1000) & (iy >= 0) & (iy < 1000) & (Z > -0.02)
o = np.argsort(Z); o = o[ok[o]]
img[999 - iy[o], ix[o]] = d["c"][o][:, ::-1]
for t in range(0, 1000, 25):
    img[:, t] = np.maximum(img[:, t], 40); img[t, :] = np.maximum(img[t, :], 40)
img[:, 500] = (0, 0, 255); img[500, :] = (0, 255, 0)
cv2.imwrite(str(S / f"table_frame_{deg}.jpg"), img[150:850, 250:950])
