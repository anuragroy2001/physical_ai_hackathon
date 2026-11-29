# tooling

Utilities for the hackathon. Managed with **uv** (Python 3.12).

```sh
cd tooling
uv sync
```

## Orbbec Gemini 336L viewer (`orbbec_viewer.py`)

Live color + depth view of the scene. Hover the depth image to read the distance in mm.

```sh
sudo .venv/bin/python orbbec_viewer.py            # color + depth (Orbbec SDK)
sudo .venv/bin/python orbbec_viewer.py --align    # depth aligned to color
uv run orbbec_viewer.py --uvc                     # color only, no sudo
```

- **macOS needs sudo for the SDK path.** The SDK opens the camera via libusb; without root you get
  `uvc_open failed ... Return Code: -3`.
- `--uvc` reads the color stream as a normal webcam through OpenCV. If it opens the wrong camera, try
  `--camera-index 1` (or 2). Your terminal needs camera access (System Settings > Privacy & Security > Camera).
- Keys: `q`/`Esc` quit, `s` save snapshot to `snapshots/` (PNG + raw depth `.npy` in mm), `d` toggle depth.
- Other options: `--width/--height`, `--depth-width/--depth-height`, `--fps`, `--max-depth-mm`, `--no-depth`.
  See `uv run orbbec_viewer.py --help`.

### Logs

Every run writes to `logs/`:
- `logs/viewer_<timestamp>.log`: startup info (args, SDK version, device, USB link, chosen profiles), stats every 10 s,
  warnings, errors with tracebacks, and native crash dumps (segfaults inside the SDK or OpenCV).
- `logs/sdk/OrbbecSDK.log.txt`: the Orbbec SDK's own log (USB and driver errors).

Camera disconnects are logged, and the viewer exits with code 2 if no frames arrive for `--stall-timeout` seconds
(default 5). `--verbose` turns on debug-level logs for both the script and the SDK. Under sudo, the log files are
handed back to your user so they aren't root-owned.

## SAM3 object depth (`ball_depth_viewer.py`)

Finds an object with SAM3 (local MLX model) and reads its depth. One window, three panels side by side:
- left: live camera
- middle: SAM3 prediction (mask, box, score) on the frame it segmented
- right: scene depth (gray) with the object's depth in color, its distance (median, mm), depth range and XYZ
- Each panel shows its data rate top-right: camera fps; SAM3 results/s, inference ms and frame age; depth stream
  fps and depth-panel update rate (follows SAM3).
- SAM 3D doesn't run from the viewer: capture with `c`, then run the batch (see the pipeline section).

```sh
sudo .venv/bin/python ball_depth_viewer.py                          # default prompt: "tissue paper ball"
sudo .venv/bin/python ball_depth_viewer.py --prompt "red cup" --threshold 0.4
```

- Needs the [mlx_sam3](https://github.com/Deekshith-Dade/mlx_sam3) project synced (`uv sync` there) with weights in
  your Hugging Face cache. Point to it with `MLX_SAM3_DIR=/path/to/mlx_sam3` or `--sam3-dir`.
- SAM3 runs in its own process (`sam3_worker.py`, in the mlx_sam3 venv) and gets frames over a stdin/stdout pipe.
  Under sudo it runs as your normal user. It segments the newest frame each time it's free (~300 ms per frame).
- Depth is aligned to the color image, so mask pixels index directly into the depth map. Magenta pixels on the
  object mean no depth reading there.
- Keys: `q`/`Esc` quit, `p` edit the SAM3 prompt live (type in the bar under the panels, Enter/Esc),
  `s` save snapshot (composite, color, mask, depth `.npy`, intrinsics) to `snapshots/`,
  `c` capture depth data of all detections (see below).
- `--session NAME` groups captures into `captures/NAME/` (default: today's date).
- Logs: `logs/ball_depth_<ts>.log`, `logs/sam3_worker_<ts>.log`, `logs/sdk/`.

## SAM 3D reconstruction (`sam3d_reconstruct.py`)

Reconstructs the detected object as a 3D Gaussian splat + textured mesh with SAM 3D Objects, using the
[mlx-spatial](https://github.com/appautomaton/mlx-spatial) MLX port (community port, not from Meta).
It takes 1-2 minutes per object, so it runs offline: on a capture session with `sam3d_batch.py` (pipeline
section below), or on a single snapshot (`s` in the viewer) with `sam3d_reconstruct.py`.

One-time setup (separate Python 3.13 project, ~13.7 GB of weights):
```sh
cd sam3d && uv sync
uv run hf download appautomaton/sam-3d-objects-mlx --local-dir ../weights/sam-3d-objects-mlx
uv run mlx-spatial-sam3d validate ../weights/sam-3d-objects-mlx
```

Run on any saved snapshot (from `tooling/`):
```sh
sam3d/.venv/bin/python sam3d_reconstruct.py snapshots/ball_<timestamp>
sam3d/.venv/bin/python sam3d_reconstruct.py snapshots/ball_<timestamp> --estimate-depth   # ignore camera depth
```

- The Orbbec depth is passed to SAM 3D as its point map, so the object's pose is in real camera coordinates (mm).
  `--estimate-depth` lets SAM 3D estimate depth from the image instead (MoGe).
- Outputs in `outputs/sam3d/<snapshot>/`: `gaussians.ply` (open in a 3DGS viewer), `mesh.glb` (opens in macOS
  Preview / Quick Look), `pose.json` (SAM 3D position/rotation/scale next to the depth-measured position), `trace.json`.
- The PLY/GLB are in the object's own frame; `pose.json` places it in the camera frame.

## Depth capture + revolve (`depth_capture.py`, `revolve.py`)

Press `c` in `ball_depth_viewer.py` to capture the depth data of **every** current SAM3 detection into
`captures/<session>/<timestamp>/`:
- `det<k>_points.ply`: the visible surface as a colored point cloud (camera frame, mm)
- `det<k>.npz`: points, colors, pixel coordinates, depth, mask, box and score
- `det<k>_revolved.ply`: the full object, rebuilt by revolving the visible depth around the object's own axis
- `summary.json`: per detection: valid-depth fraction, median XYZ, and the revolve fit (mode, radius, length,
  symmetry residual, quality)

Revolve works for rotationally symmetric objects (ball, bottle, cup, can) and takes milliseconds:
- **sphere** mode (round silhouettes): radius from the silhouette, center = front depth + radius
- **axis** mode (elongated): slices the silhouette along its long axis, fits a 3D axis through the slice centers
  and sweeps the radius profile 360 degrees
- The silhouette is needed because front depth alone can't place the axis (it's behind the visible surface).
- `symmetry_residual_mm` / `quality` say whether the object really is symmetric; `poor` means don't trust the back.
- Works best with the axis roughly perpendicular to the view; looking down the axis (a cup from above) fails.

Accuracy on synthetic objects with known ground truth (`uv run revolve.py --selftest`, 1.5 mm depth noise, 3% holes):

| object | mode | back-fill error | center error | quality |
|---|---|---|---|---|
| ball r=40 mm at 600 mm | sphere | 1.9 mm | 1.9 mm (radius 40.8) | good |
| bottle, tilted 10 deg in-plane | axis | 2.4 mm | 0.8 mm | good |
| bottle, tilted 30 deg toward camera | axis | 3.8 mm | 8.5 mm | fair |
| box 60x90x40 mm (not symmetric) | axis | 10.0 mm | 12.8 mm | poor |

Re-run on a capture: `uv run revolve.py captures/<timestamp> 0`.

## Capture → 3D assets → MuJoCo pipeline

1. **Collect** (live, needs sudo): move the object to different places and angles and press `c` each time.
   ```sh
   sudo .venv/bin/python ball_depth_viewer.py --session ball_v1
   ```
   → `captures/ball_v1/<timestamp>/` (color, depth, intrinsics, a mask per detection)
2. **Reconstruct** with SAM 3D, ~1-2 min per object, resumable (stop with Ctrl+C, rerun to continue):
   ```sh
   sam3d/.venv/bin/python sam3d_batch.py ball_v1 --best-only
   ```
   → `outputs/assets/ball_v1/<capture>_det<k>/`: `mesh.glb` (20k faces), `gaussians.ply`, `pose.json`,
   input image + mask, `source.json`; plus `manifest.json`. Options: `--steps 12` (faster, rougher),
   `--min-score 0.6`, `--limit N`, `--target-faces`, `--redo`.
3. **Export to MuJoCo** at real scale (from the depth), with a preview render:
   ```sh
   uv run mujoco_export.py ball_v1 --density 100        # or --mass 0.005
   ```
   → `outputs/mujoco/ball_v1/`: per asset `mesh.obj` + `texture.png` + `<asset>.xml` (free body), a combined
   `scene.xml` (floor + all assets in a grid), `preview.png`, `index.json`.
4. **View**:
   ```sh
   uv run python -m mujoco.viewer --mjcf outputs/mujoco/ball_v1/scene.xml
   ```
   Or open any `mesh.glb` in Preview. To use an object in the robot sim, copy its folder next to your MJCF and
   paste the `<asset>` and `<body>` blocks from `<asset>.xml`.

Notes: collision uses MuJoCo's convex hull of the mesh (fine for a ball; concave objects need a decomposition).
Meshes are centered on X/Y with their bottom at z=0 and keep SAM 3D's object frame (Z-up).
