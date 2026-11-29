# Scene reconstruction from the Stray Scanner captures

Coloured 3D meshes of the table scene, reconstructed from every iPhone LiDAR capture in `tooling/3d capture/`, in
the **same world frame as the MuJoCo table** in `../3d stray scanner capture/` (floor origin, +Z up, table top at
z = 0.727, black rail on x = 0 along +Y). Load a mesh next to the sim and compare directly.

| Capture | Time | Group | Content |
|---|---|---|---|
| `648610130f` | 12:20 | 1 (anchor) | Close-up of the camera fixture and bowl. `table.xml` / `camera_fixture.xml` were built from it |
| `4581bc63f9` | 12:55 | 2 | Wide sweep of the table and surroundings |
| `9e7a4ab8bb` | 13:26 | 3 (latest) | Overhead, both table halves |
| `9037343c62` | 13:27 | 3 (latest) | Overhead plus a low pass along the rail |
| `b9f8f2a1cc` | 13:28 | 3 (latest) | Robot arm close up, side view |
| `b07bb1ad47` | 13:29 | 3 (latest) | Robot, bowl and wooden cube close up |

Captures are grouped by start time (gap > 10 min = new group). Within a group the scene is treated as static.
Across groups it isn't: laptops, plates and cups moved.

## Files

| File | Contents |
|---|---|
| `table_latest.ply` | **Use this for sim comparison.** The 4 captures from 13:26–13:29, cropped to the table top + 0.45 m above it. Vertex colours |
| `table_all.ply` | All 6 captures, same crop. Most coverage, but objects that moved between sessions show up more than once |
| `scene_latest.ply`, `scene_all.ply` | The same without the crop (3.2 × 3.6 m): includes people, chairs, floor |
| `scan_latest.obj`, `scan_all.obj` | The table crops as plain meshes for MuJoCo (no colour) |
| `scene_with_scan.xml` | The sim table + camera fixture with the scan overlaid. Group 2 = latest (on), group 3 = all (off) |
| `preview_color.jpg` | Coloured renders of both table crops: top-down, robot side, fixture side |
| `preview_sim.jpg` | MuJoCo: scan only / sim only / both |
| `work/captures/<id>.ply` | Each capture's table crop on its own, in the same frame, for diffing captures against each other or the sim |
| `work/transforms.json` | Every capture → MuJoCo transform, registration scores and per-capture diagnostics |
| `scripts/reconstruct.py` | The pipeline. `scripts/render_previews.py` makes the previews |

```sh
cd tooling
uv run python -m mujoco.viewer --mjcf outputs/scene_reconstruction/scene_with_scan.xml
# coloured mesh
uv run --python 3.12 --with open3d==0.19.0 python -c "import open3d as o3d; m=o3d.io.read_triangle_mesh('outputs/scene_reconstruction/table_latest.ply'); m.compute_vertex_normals(); o3d.visualization.draw_geometries([m])"
# rebuild after adding captures (~3 min), then the previews
uv run --python 3.12 --with open3d==0.19.0 outputs/scene_reconstruction/scripts/reconstruct.py
uv run --python 3.12 --with open3d==0.19.0 outputs/scene_reconstruction/scripts/render_previews.py
```

New capture folders are picked up automatically. Open3D is pinned to 0.19 because the 0.20 macOS wheel links
Homebrew's libusb.

## Method

1. **Per capture:** TSDF fusion (Open3D) of the LiDAR depth (256 × 192, upsampled to the 960 × 720 colour),
   high-confidence pixels only, depth ≤ 2.2 m, ARKit poses.
2. **Level and crop:** find the table plane (the highest large horizontal plane below the camera path, not the
   floor) and keep only the table footprint, 0–40 cm above the top.
3. **Register the table crops** (FPFH + RANSAC + point-to-plane ICP, gravity checked): each group member onto its
   group's largest capture, then each group onto the captures already placed, starting from the anchor in the
   existing sim frame. Cropping to the table matters: on whole scenes, people, chairs and floor dominate, and
   two of the new captures came out ~20° wrong.
4. **Polish:** yaw / x / y ICP within each group (static), then each group against the earlier ones, with robust
   weights so moved objects get little say.
5. **Rail:** one fit of the black rail on all captures together sets the common yaw and cross-rail position. A
   single capture sees too short or cluttered a stretch of rail to be trusted alone.
6. **Fine fusion** (6 mm) straight into the MuJoCo world.

## Accuracy (from `work/transforms.json`)

| Check | Result |
|---|---|
| Registration fitness (table crops) | 0.56–0.66 within the latest group. 0.52 latest → earlier. 0.46 for 12:55 → 12:20 |
| Table plane per capture | z = 0.7267–0.7274 m, tilt ≤ 0.22° |
| Rail per capture after alignment | within ±1.4° yaw for every capture that sees enough rail. Cross-rail offset 0 to ±30 mm, +54 mm for 4581bc63f9 |
| Fused `table_latest` | table plane flat to 0.09° at z = 0.7271 |

`b07bb1ad47` is a close-up of the robot and sees too little rail for a per-capture rail reading. Its placement comes
from registration to the rest of its group.

## Things to know

- **The existing sim table frame is ~5° off the real rail.** With all six captures registered together, the rail
  sits at −4.8° yaw and +10 mm in the frame `../3d stray scanner capture` built from `648610130f`. That frame's
  README added a +4° fudge to the camera yaw so the rail edge matched in the Orbbec image, which fits this. The scan
  here is rotated so the rail runs along +Y, as `table.xml` assumes. The camera fixture's yaw was tuned against the
  rail, so it should still be right. Its position may be off by ~1–2 cm because the fix rotates about the table
  centre.
- **The real table is ~1.11 m wide** (edges at x = −0.56 and +0.55, centred on the rail), not 1.0 m as in
  `table.xml`.
- **Position along the rail (y)** is the weakest axis. The table gives no anchor along its length, so y follows
  the anchor capture's convention through registration. Expect a few cm of error.
- **Dynamic content:** people at the table edges are partly reconstructed. Black objects (rail, keyboards, tripod
  legs) return little LiDAR and have holes. Laptop screens are blurred where they moved during a capture.
- **Colour is vertex colour only.** MuJoCo can't show it, so use the `.ply` files in Open3D, MeshLab or Blender
  for a coloured comparison against sim renders.
