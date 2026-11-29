"""Tune the table and arm colours in scene/environment.json so the rendered pixels match the real camera's.

Offline: compiles the tissue scene from a station work directory's arm.json (any station that has run once
writes it; default /tmp/hebbian-station), renders it, measures each part's median colour with MuJoCo's
segmentation rendering, and rescales the part's rgba toward environment.json colours.targets_rgb. Re-run after
changing the lighting. A part already at full brightness that still renders too dark is reported (raise the
light instead).

The render camera here is NOT the tripod camera on purpose: the colour targets were measured on a frame from
the team's Orbbec capture camera (tooling/captures/plastic_bowl), so the sim is rendered from roughly where that
camera stood (in front of the bowl, low, looking back at the arm; fovy 61 deg = Orbbec 336L at 1280x720).

Writes scene/environment.json and runs/colours/{before,after,real_vs_sim}.png.

  uv run --project ../real_robot python tools/tune_colours.py
"""

import json
import sys
from pathlib import Path

import cyclopts
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]  # sim_robot/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scene"))
import environment  # noqa: E402
import tissue_sim  # noqa: E402  (puts the RUA fixture on sys.path)
from arm_config import load_station_arms  # noqa: E402
from mujoco_runtime import mujoco  # noqa: E402
from scene import build_scene  # noqa: E402
from scene_objects import BALLS, BOWLS  # noqa: E402
from settings import MujocoSettings  # noqa: E402

REAL = HERE.parent / "tooling" / "captures" / "plastic_bowl" / "20261129_115958" / "frame_color.png"
CAMERA = {"pos": [0.56, 0.0, 0.13], "target": [0.12, 0.0, 0.06], "fovy": 61.0}  # the capture camera, see above
W, H = 640, 360


def build(work_directory: Path, env: dict):
    configs = load_station_arms(work_directory)
    ball = BALLS["sam3d"][0]("ball_0", (0.30, 0.10), BALLS["sam3d"][1]())
    bowl = BOWLS["plastic"][0]("bowl", (0.30, 0.0), BOWLS["plastic"][1]())
    xml = work_directory / "tune_environment.xml"
    xml.write_text(tissue_sim.environment_xml([bowl, ball], CAMERA, env))
    model, data = build_scene(configs, MujocoSettings(environment=xml))
    environment.apply_arm(model, env)
    for obj, xy in ((bowl, (0.30, 0.0)), (ball, (0.30, 0.13))):
        obj.place(model, data, *xy)
    mujoco.mj_forward(model, data)
    return model, data


def measure(model, data) -> tuple[np.ndarray, dict[str, list[float]]]:
    r = mujoco.Renderer(model, H, W)
    r.update_scene(data, camera=tissue_sim.EXT_CAMERA)
    rgb = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(data, camera=tissue_sim.EXT_CAMERA)
    seg = r.render()
    r.close()
    floor = model.geom("floor").id
    groups: dict[str, list] = {"table": [], "printed": [], "motor": []}
    geom_ids = seg[..., 0]
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    for g in np.unique(geom_ids[is_geom]):
        name = "table" if g == floor else environment.arm_group(model, int(g))
        if name in groups:
            groups[name].append((geom_ids == g) & is_geom)
    return rgb, {name: np.median(rgb[np.logical_or.reduce(m)], 0).tolist() for name, m in groups.items() if m}


def _get(env: dict, part: str) -> list[float]:
    return env["table"]["rgba"] if part == "table" else env["colours"]["arm"][part]


def _set(env: dict, part: str, rgba: list[float]) -> None:
    if part == "table":
        env["table"]["rgba"] = rgba
    else:
        env["colours"]["arm"][part] = rgba
        if part == "printed":  # the gripper is printed / TPU white too
            env["colours"]["arm"]["gripper"] = rgba


command_line = cyclopts.App()


@command_line.default
def main(*, work_directory: Path = Path("/tmp/hebbian-station"), iterations: int = 6) -> None:
    env = environment.load()
    targets = env["colours"]["targets_rgb"]
    out = HERE / "runs" / "colours"
    out.mkdir(parents=True, exist_ok=True)
    for it in range(iterations + 1):
        model, data = build(work_directory, env)
        rgb, got = measure(model, data)
        if it == 0:
            Image.fromarray(rgb).save(out / "before.png")
        print(f"iter {it}: rendered { {k: [round(v) for v in got.get(k, [])] for k in targets} }  target {targets}", flush=True)
        if it == iterations:
            break
        for part, target in targets.items():
            if part in got:
                ratio = np.clip(np.array(target, float) / np.maximum(got[part], 1.0), 0.5, 2.0)
                cur = np.array(_get(env, part), float)
                _set(env, part, np.r_[np.clip(cur[:3] * ratio, 0.0, 1.0), cur[3]].round(3).tolist())
    Image.fromarray(rgb).save(out / "after.png")
    capped = [p for p in targets if p in got and np.any(np.array(got[p]) < np.array(targets[p]) - 15)
              and np.all(np.array(_get(env, p))[:3] >= 0.999)]
    if capped:
        print("at full brightness and still too dark (raise the light):", capped)
    (HERE / "scene" / "environment.json").write_text(json.dumps(env, indent=1))
    real = Image.open(REAL).convert("RGB").resize((W, H))
    side = Image.new("RGB", (W * 2, H))
    side.paste(real, (0, 0))
    side.paste(Image.fromarray(rgb), (W, 0))
    side.save(out / "real_vs_sim.png")
    print("wrote scene/environment.json and", out)


if __name__ == "__main__":
    command_line()
