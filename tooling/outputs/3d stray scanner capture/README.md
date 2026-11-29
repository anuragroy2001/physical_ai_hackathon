# Table and camera fixture from the Stray Scanner capture

MuJoCo models of the hackathon table and the Orbbec camera fixture, rebuilt from the iPhone LiDAR scan in
`tooling/3d capture/648610130f`. The laptops, bottles, cables and other items on the table are left out. The
robot and bowl aren't modelled here because you already have models for them; add them to `scene.xml`.

## Files

| File | Contents |
|---|---|
| `scene.xml` | Floor, light and a solid blue backdrop on every side, plus both includes below. Open it with `uv run python -m mujoco.viewer --mjcf "outputs/3d stray scanner capture/scene.xml"` |
| `table.xml` | `<mujocoinclude>` with the `table` body: a 1.0 × 1.4 m top at z = 0.727, the black rail along +Y, and 4 legs |
| `camera_fixture.xml` | `<mujocoinclude>` with the `camera_fixture` body: a mini tripod, the Orbbec bar, and camera `fixture_cam` |
| `preview_scene.jpg` | Render of the whole scene, plus a close-up of the fixture |
| `preview_fixture_cam_overlay.jpg` | Simulated table and rail edges drawn over the real Orbbec frame, with the `fixture_cam` render beside it |
| `table_measurement.jpg` | Top-down scan in the scan's table frame, with the measured edges |
| `scripts/` | The pipeline: `fuse_stray.py` (depth to point cloud), `fit_table_frame.py`, `fuse_roi.py`, `build_mjcf.py` (writes the XML) |
| `work/` | Intermediate data: the fused cloud (`cloud_world.ply`, `cloud.npz`), the fitted table frame, and the fixture voxels |

To change a dimension, edit the constants at the top of `scripts/build_mjcf.py` and run it again from `tooling/`:
`uv run "outputs/3d stray scanner capture/scripts/build_mjcf.py"`.

## Frame

- Origin: on the floor, directly below the centre of the table top. The table top is at z = 0.727 m.
- +X: across the table, from the camera-fixture side toward the robot side (perpendicular to the rail).
- +Y: along the black rail (the 1.4 m side).
- +Z: up.

## Measured values

| Quantity | Value | Source |
|---|---|---|
| Table height | 0.727 m | Scan: distance from the floor to the table plane |
| Table size | 1.0 m across × 1.4 m along the rail, with 0.45 m of wood on each side of a 0.10 m rail | Your dimensions. The rail position and width come from the scan |
| `fixture_cam` optical centre | (-0.178, 0.022, 0.893), i.e. 0.166 m above the table top | Height: plane fit in the Orbbec depth image. X/Y: scan |
| `fixture_cam` pitch | 23.5° below horizontal (roll 0.7°, not modelled) | Plane fit in the Orbbec depth image |
| `fixture_cam` yaw | -2.4° from +X | Scan bar axis (-6.4°), corrected by +4° to match the rail edge in the real frame |
| `fixture_cam` fovy | 60.9° at 1280 × 720 | Orbbec colour intrinsics (fy = 612.14) |
| Tripod hub | (-0.225, 0.028), 0.13 m above the table | Scan |

The Orbbec depth image is from `captures/plastic_bowl/20261129_115958`, taken about 20 minutes before the scan.
With the fitted pose, the rendered rail edge lands within a few pixels of the real one
(`preview_fixture_cam_overlay.jpg`).

## Caveats

- **Table width.** The scan measures 1.12 m between the table edges across the rail. The model uses your 1.0 m and
  centres the table on the rail, so the real edges are about 5 cm further out on each side.
- **Position along the rail.** The table's ends aren't in the scan, so the table is centred on the line through the
  fixture and bowl (scan y = 0.15).
- **Tripod legs.** Only the long leg is measured. The black legs return very little LiDAR, so the other two legs are
  placed at ±120° around the hub. They are approximate and only matter for collisions.
- **Camera pose.** The pose is good enough for rendering and for a first sim-to-real check. For accurate grasping,
  calibrate the extrinsics with a checkerboard or AprilTag on the table.
