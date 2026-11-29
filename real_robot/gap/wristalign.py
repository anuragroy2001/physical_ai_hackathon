"""Fine alignment with the wrist camera, after the overhead camera's coarse estimate.

The overhead camera puts the gripper within a few cm of an item. The wrist camera then
closes the gap: the gripper hovers straight down over the estimate, two small probe moves
measure how the item shifts in the wrist image per metre of gripper motion, and a few
corrections bring the item to the grasp pixel, where an item sits when it is exactly
between the fingertips. The grasp pixel depends only on how the camera rides on the
gripper and on the hover height, so it is taught once (teach_grasp_pixel).
"""

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from gap import motion
from gap.vision import Detection, Detector, decode
from hebbian_rua import StationClient
from hebbian_rua.client.station_client import Arm, LeasedArm

# Tool height for looking: straight-down is reachable up to ~22 cm out at 6 cm (mapped in
# MuJoCo), and the open fingertips stay above a 4.5 cm block if the estimate is off.
LOOK_HEIGHT = 0.06
PROBE_METRES = 0.015
MAX_STEP_METRES = 0.03
SETTLE_SECONDS = 0.4


@dataclass
class WristAligner:
    station: StationClient
    arm: Arm
    moving_arm: LeasedArm
    detector: Detector
    camera: str
    grasp_pixel: tuple[float, float]  # fractions of the frame's width and height
    speed: float = 0.3
    tolerance: float = 0.025  # fraction of the frame width
    rounds: int = 3
    run_directory: Path | None = None
    # Pixels per metre of gripper motion: columns are world +X and +Y. Measured on the
    # first alignment and reused while the look pose stays straight down.
    jacobian: np.ndarray | None = None
    frames: int = field(default=0)

    async def frame(self, label: str) -> Image.Image:
        await asyncio.sleep(SETTLE_SECONDS)
        jpeg = (await self.station.camera_jpeg(self.camera)).jpeg
        if self.run_directory is not None:
            self.frames += 1
            (self.run_directory / f"wrist-{self.frames:03d}-{label}.jpg").write_bytes(jpeg)
        return decode(jpeg)

    def find(self, image: Image.Image, prompt: str, near: np.ndarray | None) -> Detection | None:
        found = self.detector.detect(image, prompt, 0.5)
        # The white fingers can match some prompts; they fill the bottom of the view.
        found = [d for d in found if d.centroid[1] < 0.95 * image.height and d.area < 0.4 * image.width * image.height]
        if not found:
            return None
        if near is None:
            return max(found, key=lambda d: d.score)
        return min(found, key=lambda d: float(np.linalg.norm(np.array(d.centroid) - near)))

    async def hover(self, table: tuple[float, float], long_axis: float | None) -> motion.Orientation | None:
        position = await motion.world(self.arm, table, LOOK_HEIGHT)
        # Looking does not need the jaw turned to the item: on a 5-joint arm straight
        # down is reachable only with the jaw across the reach direction (jaw_yaws'
        # first choice with no long axis), and a fixed yaw keeps the image-to-table
        # relation the same for every look, probe and correction.
        orientation = await motion.reachable(self.arm, position, motion.jaw_yaws(position)[:1])
        if orientation is None or getattr(orientation, "kind", "") != "grasp":
            return None  # only a straight-down look keeps the image-to-table relation simple
        await motion.move(self.moving_arm, position, orientation, self.speed, "Wrist look", self.arm)
        return orientation

    async def align(
        self, table: tuple[float, float], prompt: str, long_axis: float | None
    ) -> tuple[tuple[float, float], str]:
        """A corrected table position for the item, and what happened."""
        if await self.hover(table, long_axis) is None:
            return table, "wrist look pose out of reach; kept the overhead estimate"
        image = await self.frame("look")
        goal = np.array([self.grasp_pixel[0] * image.width, self.grasp_pixel[1] * image.height])
        seen = self.find(image, prompt, None)
        if seen is None:
            return table, "item not in the wrist view; kept the overhead estimate"
        if self.jacobian is None:
            columns = []
            for axis in (0, 1):
                step = [0.0, 0.0]
                step[axis] = PROBE_METRES
                probe = (table[0] + step[0], table[1] + step[1])
                if await self.hover(probe, long_axis) is None:
                    return table, "probe move out of reach; kept the overhead estimate"
                moved = self.find(await self.frame(f"probe{axis}"), prompt, np.array(seen.centroid))
                if moved is None:
                    return table, "lost the item during the probe; kept the overhead estimate"
                columns.append((np.array(moved.centroid) - np.array(seen.centroid)) / PROBE_METRES)
            jacobian = np.column_stack(columns)
            if abs(np.linalg.det(jacobian)) < 1e3:
                return table, "probe moves did not shift the item clearly; kept the overhead estimate"
            self.jacobian = jacobian
            await self.hover(table, long_axis)
            seen = self.find(await self.frame("look"), prompt, np.array(seen.centroid)) or seen
        start = table
        for round_number in range(self.rounds):
            error = goal - np.array(seen.centroid)
            if np.linalg.norm(error) <= self.tolerance * image.width:
                shift = math.dist(start, table) * 100
                return table, f"centred in the wrist view after {round_number} correction(s), {shift:.1f} cm from the overhead estimate"
            step = np.linalg.solve(self.jacobian, error)
            length = float(np.linalg.norm(step))
            if length > MAX_STEP_METRES:
                step *= MAX_STEP_METRES / length
            table = (table[0] + float(step[0]), table[1] + float(step[1]))
            if await self.hover(table, long_axis) is None:
                return start, "correction left the straight-down zone; kept the overhead estimate"
            again = self.find(await self.frame(f"fix{round_number}"), prompt, np.array(seen.centroid))
            if again is None:
                return table, "item left the wrist view while correcting; using the last position"
            seen = again
        shift = math.dist(start, table) * 100
        return table, f"{self.rounds} corrections, {shift:.1f} cm from the overhead estimate (not fully centred)"


def load_grasp_pixel(path: Path) -> tuple[float, float] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return tuple(data["grasp_pixel"])  # type: ignore[return-value]


async def teach_grasp_pixel(
    aligner: WristAligner, table: tuple[float, float], prompt: str, long_axis: float | None, path: Path
) -> str:
    """Hover over an item at the (accurate) overhead estimate and record where it appears."""
    if await aligner.hover(table, long_axis) is None:
        return "look pose out of reach for that item; move it closer (10-22 cm)"
    image = await aligner.frame("teach")
    seen = aligner.find(image, prompt, None)
    if seen is None:
        return "the item is not in the wrist view"
    pixel = (seen.centroid[0] / image.width, seen.centroid[1] / image.height)
    path.write_text(json.dumps({"grasp_pixel": pixel, "look_height": LOOK_HEIGHT, "prompt": prompt}, indent=2))
    return f"grasp pixel {pixel[0]:.3f}, {pixel[1]:.3f} of the frame (saved {path})"
