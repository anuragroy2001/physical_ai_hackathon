"""Fuse Stray Scanner depth + RGB into a world-frame coloured point cloud (ARKit world, Y up)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 2
VOX = 0.005
MAX_D = 2.5

K = np.loadtxt(D / "camera_matrix.csv", delimiter=",")
odo = np.loadtxt(D / "odometry.csv", delimiter=",", skiprows=1, usecols=range(9))
cap = cv2.VideoCapture(str(D / "rgb.mp4"))

pts, cols = [], []
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % STEP == 0 and i < len(odo):
        depth = cv2.imread(str(D / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        conf = cv2.imread(str(D / "confidence" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        h, w = depth.shape
        s = w / frame.shape[1]
        fx, fy, cx, cy = K[0, 0] * s, K[1, 1] * s, K[0, 2] * s, K[1, 2] * s
        rgb = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        v, u = np.mgrid[0:h, 0:w]
        m = (conf >= 2) & (depth > 0.1) & (depth < MAX_D)
        z = depth[m]
        x = (u[m] - cx) * z / fx
        y = (v[m] - cy) * z / fy
        p_cam = np.stack([x, y, z], 1)  # OpenCV camera (as StrayVisualizer)
        t = odo[i, 2:5]
        R = Rotation.from_quat(odo[i, 5:9]).as_matrix()
        pts.append(p_cam @ R.T + t)
        cols.append(rgb[m])
    i += 1

P = np.concatenate(pts)
C = np.concatenate(cols).astype(np.float32)
# voxel downsample (average colour)
key = np.floor(P / VOX).astype(np.int64)
_, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
inv = inv.ravel()
Pv = np.zeros((cnt.size, 3)); np.add.at(Pv, inv, P); Pv /= cnt[:, None]
Cv = np.zeros((cnt.size, 3)); np.add.at(Cv, inv, C); Cv /= cnt[:, None]
keep = cnt >= 2  # drop single-observation noise
np.savez(OUT / "cloud.npz", p=Pv[keep], c=Cv[keep].astype(np.uint8), n=cnt[keep])
trimesh.PointCloud(Pv[keep], colors=Cv[keep].astype(np.uint8)).export(OUT / "cloud_world.ply")
print("frames", i, "raw", len(P), "voxels", keep.sum())
