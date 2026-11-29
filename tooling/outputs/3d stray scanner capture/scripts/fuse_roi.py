"""Fuse selected frames (low confidence allowed) into table frame, keep box ROI; keep per-point colour."""
import sys, cv2, numpy as np
from scipy.spatial.transform import Rotation
D, W, out = sys.argv[1], sys.argv[2], sys.argv[3]
a, b = map(int, sys.argv[4].split(",")); conf_min = int(sys.argv[5])
box = np.array(list(map(float, sys.argv[6].split(",")))).reshape(3, 2)
K = np.loadtxt(D + "/camera_matrix.csv", delimiter=",")
odo = np.loadtxt(D + "/odometry.csv", delimiter=",", skiprows=1, usecols=range(9))
f = np.load(W + "/frame.npz"); Rt = np.stack([f["ex"], f["ey"], f["n"]])
cap = cv2.VideoCapture(D + "/rgb.mp4"); i = 0; P = []; Cs = []; F = []
while True:
    ok, fr = cap.read()
    if not ok or i > b: break
    if i >= a:
        dep = cv2.imread(f"{D}/depth/{i:06d}.png", -1).astype(np.float32) / 1000
        conf = cv2.imread(f"{D}/confidence/{i:06d}.png", -1)
        h, w = dep.shape; s = w / 1920
        v, u = np.mgrid[0:h, 0:w]; m = (conf >= conf_min) & (dep > 0.05)
        z = dep[m]
        pc = np.stack([(u[m] - K[0,2]*s) * z / (K[0,0]*s), (v[m] - K[1,2]*s) * z / (K[1,1]*s), z], -1)
        R = Rotation.from_quat(odo[i, 5:9]).as_matrix()
        q = (pc @ R.T + odo[i, 2:5] - f["mu"]) @ Rt.T
        k = np.all((q >= box[:, 0]) & (q <= box[:, 1]), 1)
        rgb = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)[m][k]
        P.append(q[k]); Cs.append(rgb[:, ::-1]); F.append(np.full(k.sum(), i))
    i += 1
P = np.concatenate(P); C = np.concatenate(Cs); F = np.concatenate(F)
np.savez(out, p=P, c=C, f=F); print(len(P))
