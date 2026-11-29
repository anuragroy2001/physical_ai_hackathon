"""Wrist-camera-only perception: the arm itself is the camera mount.

There is no fixed camera and no calibration file, and nothing here assumes where the
camera sits on the gripper or what lens it has. The arm holds a "look" pose that points
the wrist camera at the landing area and turns until the bin is centred in view; it
then throws along that heading. Everything is measured in the image, relative to the
bin: the turn that centres the bin gives pixels per degree, and the bin's known width
gives pixels per centimetre.
"""

import asyncio
import math
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from gap.graph import SkillFault, SkillResult
from gap.perception import BinEstimate, GraspCheck, Landing, Verification
from gap.vision import Detection, Detector, LocalPerception, decode

if TYPE_CHECKING:
    from gap.skills import ThrowContext

# Pitch joints (shoulder_lift, elbow_flex, wrist_flex) of the look pose, and its
# wrist_roll, which puts the camera above the gripper. Open the jaw so it leaves the view.
# On arm 5B90101464 the camera looks about 25 degrees shallower than the arm model
# says, so this pose tips the gripper well down to bring the near table into view.
LOOK_PITCH_RADIANS = (-1.0, 0.52, 1.45)
LOOK_ROLL_RADIANS = -math.pi / 2

SCAN_HEADINGS_DEGREES = (0.0, 30.0, -30.0, 55.0, -55.0)
CALIBRATION_STEP_DEGREES = 8.0
SETTLE_SECONDS = 0.5
# A table distance looks shorter up the image than across it, because the camera
# looks at the table at a slant. Rough, and only scales how big a correction is.
FORESHORTENING = 0.7


def look_joints(heading_radians: float, pitch: tuple[float, float, float]) -> list[float]:
    return [-heading_radians, *pitch, LOOK_ROLL_RADIANS]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def cut_off(found: Detection, size: tuple[int, int]) -> str | None:
    """Which edge of the view the bin runs off, if any."""
    left, top, right, bottom = found.box
    if bottom >= size[1] - 3:
        return "bottom"
    if top <= 2:
        return "top"
    if left <= 2 or right >= size[0] - 3:
        return "side"
    return None


class WristPerception(LocalPerception):
    """Judges look-pose frames with SAM 3, in the image, relative to the bin."""

    # The view shifts a little each time the arm returns to the look pose, so a
    # frame difference lights up everywhere. Only a newly detected ball counts.
    use_frame_difference = False

    def __init__(
        self,
        detector: Detector,
        *,
        bin_prompt: str = "bowl",
        ball_prompt: str = "crumpled tissue",
        bin_width_m: float = 0.15,
        debug_directory: Path | None = None,
    ) -> None:
        super().__init__(
            detector,
            None,  # type: ignore[arg-type]  # no table calibration in this mode
            bin_prompt=bin_prompt,
            ball_prompt=ball_prompt,
            debug_directory=debug_directory,
        )
        self._bin_width = bin_width_m
        # How far the scene moves across the image per degree the arm turns left.
        # Positive for an unmirrored camera. Measured while centring on the bin.
        self.pixels_per_degree: float | None = None

    def find_bin(self, frame: Image.Image) -> Detection | None:
        return self._bin(frame)

    async def locate_bin(self, image: bytes) -> BinEstimate:
        frame = decode(image)
        found = self._bin(frame)
        if found is None:
            return BinEstimate(visible=False, note=f"SAM 3 found no '{self._bin_prompt}'")
        heading = 0.0
        if self.pixels_per_degree:
            # Right of centre is a negative (rightward) heading in an unmirrored view.
            heading = -(found.hull_centre[0] - frame.width / 2) / self.pixels_per_degree
        return BinEstimate(
            visible=True,
            heading_degrees=heading,
            note=f"SAM 3 '{self._bin_prompt}' score {found.score:.2f}",
        )

    async def check_grasp(self, image: bytes) -> GraspCheck:
        return GraspCheck(holding=True, note="not checked in wrist-only mode")

    async def judge_landing(self, before: bytes, after: bytes) -> Landing:
        frame_before, frame_after = decode(before), decode(after)
        bin_found = self._bin_in_either(frame_before, frame_after)
        balls = self._balls(frame_after)
        if bin_found is None:
            note = f"SAM 3 found no '{self._bin_prompt}'"
            self._overlay("judge", frame_after, None, balls, None, [note])
            return Landing(verdict="unclear", note=note)
        new_ball, how = self._new_ball(frame_before, frame_after, balls)
        if new_ball is None and self._landed_in_bin(bin_found, frame_before, balls):
            self._overlay("judge", frame_after, bin_found, balls, None, ["in the bin"])
            return Landing(
                verdict="in",
                range_error_cm=0.0,
                lateral_error_cm=0.0,
                note="one more ball inside the bin outline than before the throw",
            )
        if new_ball is None:
            self._overlay("judge", frame_after, bin_found, balls, None, [how])
            return Landing(verdict="unclear", note=how)
        if bin_found.contains(new_ball):
            self._overlay("judge", frame_after, bin_found, balls, new_ball, ["in the bin", how])
            return Landing(
                verdict="in",
                range_error_cm=0.0,
                lateral_error_cm=0.0,
                note=f"{how}; inside the bin outline",
            )
        # Where the ball sits relative to the bin, in pixels: up the image is further
        # from the arm, and the bin's known width sets the scale.
        centre = bin_found.hull_centre
        mirrored = self.pixels_per_degree is not None and self.pixels_per_degree < 0
        across = (centre[0] - new_ball[0]) * (-1.0 if mirrored else 1.0)
        beyond = centre[1] - new_ball[1]
        pixels_per_metre = (bin_found.box[2] - bin_found.box[0]) / self._bin_width
        lateral_error = across / pixels_per_metre
        range_error = beyond / pixels_per_metre / FORESHORTENING
        bearing_error = (
            across / abs(self.pixels_per_degree) if self.pixels_per_degree else None
        )
        if abs(range_error) >= abs(lateral_error):
            verdict = "short" if range_error < 0 else "long"
        else:
            verdict = "left" if lateral_error > 0 else "right"
        summary = (
            f"{verdict}: range {range_error * 100:+.0f} cm, lateral {lateral_error * 100:+.0f} cm"
        )
        self._overlay("judge", frame_after, bin_found, balls, new_ball, [summary, how])
        return Landing(
            verdict=verdict,
            range_error_cm=range_error * 100,
            lateral_error_cm=lateral_error * 100,
            bearing_error_degrees=bearing_error,
            note=f"{how}; measured in the image against the bin",
        )

    async def verify_in_bin(self, image: bytes) -> Verification:
        frame = decode(image)
        bin_found = self._last_bin or self._bin(frame)
        balls = self._balls(frame)
        if bin_found is None:
            note = f"SAM 3 found no '{self._bin_prompt}'"
            self._overlay("verify", frame, None, balls, None, [note])
            return Verification(ball_in_bin=False, note=note)
        inside = [ball for ball in balls if bin_found.contains(ball.centroid)]
        note = f"{len(inside)} of {len(balls)} detected balls are inside the bin outline"
        marker = inside[0].centroid if inside else None
        self._overlay("verify", frame, bin_found, balls, marker, [note])
        return Verification(ball_in_bin=bool(inside), note=note)


async def look(context: "ThrowContext", heading_degrees: float) -> None:
    """Hold the look pose at a heading and let the view settle."""
    moved = await context.moving_arm.move_to_joints(
        look_joints(math.radians(heading_degrees), context.look_pitch), max_joint_speed=1.0
    )
    if not moved.completed:
        raise SkillFault(f"Look pose did not complete: {moved.outcome} {moved.detail}")
    await asyncio.sleep(SETTLE_SECONDS)


async def locate_with_wrist(context: "ThrowContext") -> SkillResult:
    """Turn until the bin is centred in the wrist camera, measuring the view's scale."""
    vision = context.perception
    assert isinstance(vision, WristPerception)
    limit = context.settings.max_heading_degrees

    async def view(heading: float) -> tuple[Image.Image, Detection | None]:
        await look(context, heading)
        frame = decode(await context.frame(context.scene_camera, "look", look=False))
        return frame, vision.find_bin(frame)

    headings = dict.fromkeys((context.heading_degrees, *SCAN_HEADINGS_DEGREES))
    heading = 0.0
    frame = found = None
    for index, heading in enumerate(headings):
        frame, found = await view(heading)
        if index == 0:
            # The jaw swings out of the camera's view when open. Open it in the air.
            opened = await context.moving_arm.set_gripper(1.0)
            if not opened.completed:
                raise SkillFault(f"Could not open the gripper: {opened.detail}")
            frame, found = await view(heading)
        if found is not None:
            break
    if found is None or frame is None:
        return SkillResult("not_found", f"no '{vision._bin_prompt}' in any look direction")

    if vision.pixels_per_degree is None:
        for step in (CALIBRATION_STEP_DEGREES, -CALIBRATION_STEP_DEGREES):
            if abs(heading + step) > limit:
                continue
            stepped_frame, stepped = await view(heading + step)
            if stepped is None:
                continue
            shift = stepped.hull_centre[0] - found.hull_centre[0]
            if abs(shift) < 0.01 * frame.width:
                continue
            vision.pixels_per_degree = shift / step
            heading, frame, found = heading + step, stepped_frame, stepped
            break
        else:
            return SkillResult("not_found", "the bin did not move in view when the arm turned")

    centred = 0.02 * frame.width
    for _ in range(4):
        offset = found.hull_centre[0] - frame.width / 2
        if abs(offset) <= centred:
            break
        # A left turn of one degree moves the scene right by pixels_per_degree, so
        # a bin sitting right of centre needs a right (negative) turn.
        turn = clamp(-offset / vision.pixels_per_degree, -25.0, 25.0)
        heading = clamp(heading + turn, -limit, limit)
        frame, found = await view(heading)
        if found is None:
            return SkillResult("not_found", "lost the bin while centring on it")

    edge = cut_off(found, frame.size)
    if edge is not None:
        advice = {
            "bottom": "move the bin further from the arm, or tilt the look pose down",
            "top": "move the bin closer to the arm, or tilt the look pose up",
            "side": "the bin is too far to one side",
        }[edge]
        return SkillResult("not_found", f"the bin runs off the {edge} of the view: {advice}")
    context.heading_degrees = heading
    return SkillResult(
        "found",
        f"bin centred at {heading:+.0f} deg "
        f"({abs(vision.pixels_per_degree):.1f} px per degree, "
        f"{'unmirrored' if vision.pixels_per_degree > 0 else 'mirrored'} view); "
        f"first throw at {context.speed:.2f} rad/s",
        {"aim": context.aim(), "bin_box": [round(v) for v in found.box]},
    )
