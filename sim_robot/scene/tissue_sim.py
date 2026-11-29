"""RUA MuJoCo fixture plus a tissue-ball scene: N white balls, one bowl, one external camera.

Hackathon task (2026-11-29): pick tissue balls and drop them in a bowl; ball and bowl positions
change every trial. Ball and bowl models are classes in
scene_objects.py (--ball-model / --bowl-model), so a more accurate model can replace either.

Cameras the station sees: `sim_ext` (the one external camera; pose from --camera JSON, default the measured
tripod camera in scene/cameras/real_tripod.json),
`sim_wrist` (the fixture's wrist camera) and `sim_overview` (fixture, for humans).

Scene control socket <socket_dir>/scene.ctl.sock (JSON lines):
  {"op": "state"}                                      -> ball + bowl poses, jaw, ext camera model
  {"op": "reset", "balls": [[x, y], ...], "bowl": [x, y]} -> place them, zero velocity
                                                          (balls not listed are parked on the table behind the camera)
  ./sim_tissue.sh                           (from sim_robot/, after ./sim_station.sh; it runs this file)
"""

import io
import json
import re
import math
import socket
import sys
import threading
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parents[2] / "real_robot" / "sim"  # the team's copy of the RUA 0.1.11 MuJoCo fixture
sys.path.insert(0, str(FIXTURE))

import cyclopts  # noqa: E402
from arm_config import load_station_arms  # noqa: E402
from camera_server import CAMERA_SOCKET_NAME, CameraServer  # noqa: E402
from mujoco_runtime import mujoco  # noqa: E402
from PIL import Image  # noqa: E402
from scene import (  # noqa: E402
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from settings import MujocoSettings  # noqa: E402
from sim_plant import PlantArm, serve_plants  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_objects import BALLS, BLOCKS, BOWLS, PRIORITY_SUPPORT, SUPPORT_CONTACT, SceneObject  # noqa: E402
import environment  # noqa: E402

CONTROL_SOCKET_NAME = "scene.ctl.sock"
EXT_CAMERA = "ext"
OVERHEAD_CAMERA = "overhead"  # optional (--overhead); station name sim_overhead
OVERHEAD_CAMERA_FILE = Path(__file__).resolve().parent / "cameras" / "overhead.json"
DEFAULT_CAMERA_FILE = Path(__file__).resolve().parent / "cameras" / "real_tripod.json"
# The real external camera: D405 on a tripod 66 cm in front of the base, 16 cm up (measured 2026-11-29).
DEFAULT_CAMERA = (json.loads(DEFAULT_CAMERA_FILE.read_text()) if DEFAULT_CAMERA_FILE.exists()
                  else {"pos": [0.66, 0.0, 0.16], "target": [0.20, 0.0, 0.03], "fovy": 58.0})


def look_at_xyaxes(pos, target) -> list[float]:
    """MuJoCo camera axes: looks along local -Z, local +Y is image up."""
    z = np.subtract(pos, target)
    z = z / np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return [*x, *y]


def environment_xml(objects: list[SceneObject], camera: dict, env: dict | None = None,
                    extra_cameras: dict[str, dict] | None = None) -> str:
    # Floor gets support priority (see scene_objects.PRIORITY_SUPPORT): balls rest on it without sinking.
    base = (FIXTURE / "environment.xml").read_text().replace('<geom name="floor"', f'<geom name="floor" priority="{PRIORITY_SUPPORT}" {SUPPORT_CONTACT}')
    xy = camera.get("xyaxes") or look_at_xyaxes(camera["pos"], camera["target"])
    parts = [
        f'<camera name="{EXT_CAMERA}" pos="{" ".join(map(str, camera["pos"]))}" '
        f'xyaxes="{" ".join(f"{a:.6f}" for a in xy)}" fovy="{camera["fovy"]}"/>'
    ] + [f'<camera name="{name}" pos="{" ".join(map(str, c["pos"]))}" '
         f'xyaxes="{" ".join(f"{a:.6f}" for a in (c.get("xyaxes") or look_at_xyaxes(c["pos"], c["target"])))}" '
         f'fovy="{c["fovy"]}"/>' for name, c in (extra_cameras or {}).items()
    ] + [o.body_xml() for o in objects]
    assets = "".join(o.asset_xml() for o in objects)
    if assets:
        base = base.replace("</asset>", assets + "</asset>")
    if env is not None:
        base = environment.patch_environment(base, env)
        # Arena for contacts/constraints: the fixture's default (15 MB) overflowed with two bowls' wall rings, a
        # block and noslip (11-29: mj_stackAlloc out of memory at ncon 220).
        mb = int((env.get("solver") or {}).get("arena_mb", 0))
        if mb and "<size" not in base:
            base = re.sub(r"(<mujoco\b[^>]*>)", rf'\1<size memory="{mb}M"/>', base, count=1)
    return base.replace("</worldbody>", "".join(parts) + "</worldbody>")


def camera_model(model, data, name: str) -> dict:
    """OpenCV-convention pinhole for a MuJoCo camera: K, R_wc (camera->world), camera centre."""
    cam = model.camera(name)
    fovy = float(model.cam_fovy[cam.id])
    f = (FRAME_HEIGHT / 2) / math.tan(math.radians(fovy) / 2)
    k = [[f, 0, FRAME_WIDTH / 2], [0, f, FRAME_HEIGHT / 2], [0, 0, 1]]
    r_mj = data.cam_xmat[cam.id].reshape(3, 3)
    r_wc = r_mj @ np.diag([1, -1, -1])
    return {"K": k, "R_wc": r_wc.tolist(), "centre": data.cam_xpos[cam.id].tolist(), "width": FRAME_WIDTH, "height": FRAME_HEIGHT, "fovy": fovy}


class SceneControl:
    """Queues control requests from a socket thread; serve_pending applies them in the sim thread."""

    def __init__(self, path: Path, model, data, balls: list[SceneObject], bowl: SceneObject,
                 blocks: list[SceneObject] | None = None, bowl_2: SceneObject | None = None) -> None:
        self.model, self.data, self.balls, self.bowl = model, data, balls, bowl
        self.blocks, self.bowl_2 = blocks or [], bowl_2
        self._pending: list[tuple[dict, threading.Event, dict]] = []
        self._lock = threading.Lock()
        path.unlink(missing_ok=True)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(path))
        self._listener.listen()
        threading.Thread(target=self._accept, daemon=True).start()

    def serve_pending(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
        for request, done, reply in pending:
            try:
                reply.update(self._handle(request))
            except Exception as error:  # reported to the requester
                reply["error"] = repr(error)
            done.set()

    def _handle(self, request: dict) -> dict:
        m, d = self.model, self.data
        if request["op"] == "reset":
            self.bowl.place(m, d, *request["bowl"])
            for i, ball in enumerate(self.balls):
                xy = request["balls"][i] if i < len(request["balls"]) else ball.park_xy  # unlisted: parked behind the camera
                ball.place(m, d, *xy)
            if self.bowl_2 is not None:
                self.bowl_2.place(m, d, *(request.get("bowl_2") or self.bowl_2.park_xy))
            blocks = request.get("blocks") or []
            for i, block in enumerate(self.blocks):
                block.place(m, d, *(blocks[i] if i < len(blocks) else block.park_xy))
            mujoco.mj_forward(m, d)
        gripper = m.actuator("arm_gripper").id
        return {
            "balls": [b.position(m, d) for b in self.balls],
            "bowl": {"centre": self.bowl.position(m, d), **self.bowl.info()},
            "ball_radius": self.balls[0].info()["radius"],
            "ball_size_m": self.balls[0].info().get("size_m"),  # x, y, z extent (mesh tissues; None for spheres)
            "ball_model": self.balls[0].info()["model"],
            "jaw": {
                "angle": float(d.qpos[int(m.joint("arm_gripper").qposadr[0])]),
                "force": float(d.actuator_force[gripper]),
            },
            # Second task (two-bowl sorting), when the scene has it: blocks go into bowl_2.
            "blocks": [b.position(m, d) for b in self.blocks],
            "block_size_m": self.blocks[0].info().get("size_m") if self.blocks else None,
            "bowl_2": {"centre": self.bowl_2.position(m, d), **self.bowl_2.info()} if self.bowl_2 is not None else None,
            "contacts": self._contacts(),
            "ext_camera": camera_model(m, d, EXT_CAMERA),
            "time": float(d.time),
        }

    def _contacts(self) -> list[dict]:
        """Contacts that involve a task object: body pair, penetration (mm), normal force (N)."""
        m, d = self.model, self.data
        names = {o.name for o in [self.bowl, *self.balls, *self.blocks, *([self.bowl_2] if self.bowl_2 else [])]}
        out, force = [], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            if b1 in names or b2 in names:
                mujoco.mj_contactForce(m, d, i, force)
                out.append({"pair": f"{b1}|{b2}", "depth_mm": round(-c.dist * 1000, 2), "force_n": round(float(force[0]), 3)})
        return out

    def _accept(self) -> None:
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection: socket.socket) -> None:
        with connection, connection.makefile("rwb") as stream:
            for line in stream:
                done, reply = threading.Event(), {}
                with self._lock:
                    self._pending.append((json.loads(line), done, reply))
                if not done.wait(5.0):
                    reply = {"error": "the simulation did not step"}
                stream.write(json.dumps(reply).encode() + b"\n")
                stream.flush()


command_line = cyclopts.App()


@command_line.default
def main(
    socket_directory: Path,
    *,
    camera: Path | None = None,
    balls: int = 4,
    ball_model: str = "sam3d",
    bowl_model: str = "sam3d",
    env: Path | None = None,
    ball_params: str = "{}",
    bowl_params: str = "{}",
    blocks: int = 0,
    block_model: str = "sam3d",
    block_params: str = "{}",
    bowl_2_model: str | None = None,
    bowl_2_params: str = "{}",
    overhead: bool = False,
    viewer: bool = False,
) -> None:
    """--ball-model: sam3d (default, SAM 3D tissue mesh) or soft_sphere. --bowl-model: sam3d / plastic (default, the
    ribbed amber bowl), metal (the steel bowl) or segmented (primitive). All SAM 3D meshes are the team's real-scale scans.
    --camera: external camera JSON (default scene/cameras/real_tripod.json, the measured tripod camera).
    --ball-params / --bowl-params: JSON overrides of the model's params dataclass, e.g. '{"scale": 0.9}'.
    --blocks N / --block-model sam3d (the wooden cube) / --block-params, --bowl-2-model metal / --bowl-2-params: the
    two-bowl sorting task (tissues into `bowl`, blocks into `bowl_2`); both default off.
    --overhead: add the sim_overhead camera (scene/cameras/overhead.json), straight down, for the table sorter.
    --env: environment JSON (default scene/environment.json): table, lighting and colours.
    --viewer: open MuJoCo's interactive viewer on the live sim (orbit/free camera, double-click + Ctrl-drag to
    move a ball or the bowl, Rendering/Visualization panels for headlight, shadows, reflections, contacts;
    Physics panel for timestep/gravity). The station keeps driving the arm. macOS needs mjpython
    (sim_tissue.sh --viewer does that). UI tweaks are not saved: copy values you like into the scene code."""
    configs = load_station_arms(socket_directory)
    if len(configs) != 1:
        raise SystemExit("tissue_sim supports the single-arm profile only")
    ball_cls, ball_p = BALLS[ball_model]
    bowl_cls, bowl_p = BOWLS[bowl_model]
    # Objects not in the current layout wait at scene/task.json 'parking' (on the table behind the camera).
    parking = json.loads((Path(__file__).resolve().parent / "task.json").read_text())["parking"]
    spots = parking["tissues"]
    if balls > len(spots):
        raise SystemExit(f"--balls {balls}: scene/task.json has only {len(spots)} parking spots")
    ball_objects = [ball_cls(f"ball_{i}", tuple(spots[i]), ball_p(**json.loads(ball_params))) for i in range(balls)]
    bowl_object = bowl_cls("bowl", tuple(parking["bowl"]), bowl_p(**json.loads(bowl_params)))
    block_spots = parking.get("blocks", [])
    if blocks > len(block_spots):
        raise SystemExit(f"--blocks {blocks}: scene/task.json has only {len(block_spots)} block parking spots")
    block_cls, block_p = BLOCKS[block_model]
    block_objects = [block_cls(f"block_{i}", tuple(block_spots[i]), block_p(**json.loads(block_params))) for i in range(blocks)]
    bowl_2_object = None
    if bowl_2_model:
        b2_cls, b2_p = BOWLS[bowl_2_model]
        bowl_2_object = b2_cls("bowl_2", tuple(parking["bowl_2"]), b2_p(**json.loads(bowl_2_params)))
    cam = json.loads(camera.read_text()) if camera and camera.exists() else DEFAULT_CAMERA
    env_values = environment.load(env)
    env_file = socket_directory / "tissue_environment.xml"
    extra = {OVERHEAD_CAMERA: json.loads(OVERHEAD_CAMERA_FILE.read_text())} if overhead else {}
    env_file.write_text(environment_xml([bowl_object, *ball_objects, *block_objects, *([bowl_2_object] if bowl_2_object else [])],
                                     cam, env_values, extra))
    settings = MujocoSettings(environment=env_file)
    model, data = build_scene(configs, settings)
    print("arm recoloured:", environment.apply_arm(model, env_values), flush=True)
    (arm, config), = configs.items()
    print("solver:", environment.apply_solver(model, env_values), flush=True)
    print("wrist camera:", environment.apply_wrist_camera(model, env_values, scene_name(arm, WRIST_CAMERA_NAME)), flush=True)
    renderer = None
    views = {"overview": overview_camera(configs), WRIST_CAMERA_NAME: scene_name(arm, WRIST_CAMERA_NAME), EXT_CAMERA: EXT_CAMERA}
    if overhead:
        views[OVERHEAD_CAMERA] = OVERHEAD_CAMERA

    def render(view: str) -> bytes:
        nonlocal renderer
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
        renderer.update_scene(data, camera=views[view])
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=85)
        return encoded.getvalue()

    cameras = CameraServer(socket_directory / CAMERA_SOCKET_NAME, sorted(views), render)
    control = SceneControl(socket_directory / CONTROL_SOCKET_NAME, model, data, ball_objects, bowl_object,
                           block_objects, bowl_2_object)
    gripper = scene_name(arm, settings.gripper_joint)
    plant = PlantArm(
        joint_names=[scene_name(arm, n) for n in config.station.joint_names],
        controller_joint_names=config.driven_joints,
        actuator_names=[scene_name(arm, n) for n in config.station.joint_names],
        gripper_joint=gripper,
        gripper_actuator=gripper,
        effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(settings.rated_actuator_force),
        command_delay_seconds=command_delay_seconds(model, arm),
        step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
    )

    handle, last_sync = None, 0.0
    if viewer:
        import time

        # Import under another name: `import mujoco.viewer` here would make `mujoco` a local of main() and
        # break render() (a closure over it) whenever --viewer is off: every camera frame failed (11-29).
        from mujoco import viewer as mujoco_viewer

        handle = mujoco_viewer.launch_passive(model, data)

    def after_step() -> None:
        nonlocal last_sync
        control.serve_pending()
        cameras.serve_pending()
        if handle is not None and handle.is_running():
            now = time.monotonic()
            if now - last_sync > 1 / 30:  # ~30 Hz; sync also applies the UI's perturbations and option edits
                handle.sync()
                last_sync = now

    try:
        serve_plants(model, data, {arm: plant}, socket_directory, after_step=after_step)
    finally:
        cameras.close()
        if handle is not None:
            handle.close()


if __name__ == "__main__":
    command_line()
