"""See what the wrist camera sees from the look pose, and what SAM 3 finds in it.

Moves the arm to the look pose, opens the gripper, saves the frame as look.jpg and an
annotated copy as look-annotated.jpg, then returns to rest and switches torque off.
Use it to check the bin sits fully in view, clear of the gripper, before a wrist-only
run. Start with the arm resting, torque off.

    uv run python look.py --bin-prompt "glass bowl"
    uv run python look.py --look-joints "-0.9,0.3,1.45"      # try a shallower pose
    uv run python look.py --heading-degrees 20               # look 20 degrees left

A larger sum of the three look joints tips the camera further down.
"""

import asyncio
import math
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from cyclopts import App, Parameter

from gap.power import powered
from gap.vision import Sam3Detector, decode
from gap.wrist import LOOK_PITCH_RADIANS, WristPerception, cut_off, look_joints
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())


@command_line.default
async def main(
    *,
    camera: Annotated[str, Parameter(help="Wrist camera name.")] = "wrist",
    bin_prompt: Annotated[str, Parameter(help="SAM 3 text prompt for the bin.")] = "glass bowl",
    ball_prompt: Annotated[
        str, Parameter(help="SAM 3 text prompt for a ball.")
    ] = "crumpled tissue",
    look_pitch: Annotated[
        str | None,
        Parameter(name="--look-joints", help='"shoulder_lift,elbow_flex,wrist_flex" in rad.'),
    ] = None,
    heading_degrees: Annotated[float, Parameter(help="Positive looks left.")] = 0.0,
    hold_seconds: Annotated[float, Parameter(help="Stay in the pose this long.")] = 0.0,
    out: Annotated[Path, Parameter(help="Where to save the frame.")] = Path("look.jpg"),
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
) -> int | None:
    load_environment()
    pitch = (
        tuple(float(v) for v in look_pitch.split(",")) if look_pitch else LOOK_PITCH_RADIANS
    )
    print("Loading SAM 3...", flush=True)
    vision = WristPerception(Sam3Detector(), bin_prompt=bin_prompt, ball_prompt=ball_prompt)
    async with StationClient(server) as station:
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)
        async with station.holding_lease("look") as lease:
            moving_arm = lease.arm(arm_name)
            async with powered(arm, moving_arm):
                joints = look_joints(math.radians(heading_degrees), pitch)  # type: ignore[arg-type]
                moved = await moving_arm.move_to_joints(joints, max_joint_speed=1.0)
                print("look pose:", moved.outcome, moved.detail)
                if not moved.completed:
                    raise SystemExit("Could not reach the look pose")
                print("open gripper:", (await moving_arm.set_gripper(1.0)).detail)
                await asyncio.sleep(1.0)
                jpeg = (await station.camera_jpeg(camera)).jpeg
                await asyncio.sleep(hold_seconds)

    out.write_bytes(jpeg)
    frame = decode(jpeg)
    canvas = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
    found = vision.find_bin(frame)
    balls = vision._balls(frame)
    if found is None:
        print(f"bin: SAM 3 found no '{bin_prompt}' in view")
    else:
        cv2.polylines(canvas, [found.hull], True, (255, 160, 0), 2)
        edge = cut_off(found, frame.size)
        where = f"runs off the {edge} of the view" if edge else "fully in view"
        centre = found.hull_centre
        print(
            f"bin: '{bin_prompt}' score {found.score:.2f}, {where}, centre at "
            f"{centre[0] / frame.width:.0%} across and {centre[1] / frame.height:.0%} down the image"
        )
    for ball in balls:
        cv2.circle(canvas, tuple(round(v) for v in ball.centroid), 14, (0, 220, 0), 2)
    print(f"balls: {len(balls)} '{ball_prompt}' found {[round(b.score, 2) for b in balls]}")
    annotated = out.with_name(out.stem + "-annotated.jpg")
    cv2.imwrite(str(annotated), canvas)
    print(f"Saved {out} and {annotated} ({frame.width}x{frame.height})")
    return None


if __name__ == "__main__":
    command_line()
