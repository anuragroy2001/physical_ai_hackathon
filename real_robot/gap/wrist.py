"""Wrist-camera-only perception: the arm itself is the camera mount.

There is no fixed camera and no table calibration. The arm holds a "look" pose that
points the wrist camera down at the landing area, turns until the bin is centred in
view, and throws along that heading. The turn that centres the bin also measures the
camera's scale: a known change in heading moves the bin a measured number of pixels,
which fixes the focal length. With the camera's height and tilt from the arm model,
every pixel then maps to a point on the table.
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

# Pitch joints (shoulder_lift, elbow_flex, wrist_flex) and wrist_roll of the look pose.
# The roll puts the camera above the gripper; open the jaw so it leaves the view.
LOOK_PITCH_RADIANS = (-1.1, 0.2, 1.4)
LOOK_ROLL_RADIANS = -math.pi / 2
# The camera in that pose, from the arm model: height above the table, how far below
# horizontal it looks, and how far in front of the pan axis it sits.
CAMERA_HEIGHT = 0.34
CAMERA_DEPRESSION_DEGREES = 53.6
CAMERA_FORWARD = 0.11

SCAN_HEADINGS_DEGREES = (0.0, 30.0, -30.0, 55.0, -55.0)
CALIBRATION_STEP_DEGREES = 8.0
CENTRED_PIXELS = 12.0
SETTLE_SECONDS = 0.5


def look_joints(heading_radians: float) -> list[float]:
    return [-heading_radians, *LOOK_PITCH_RADIANS, LOOK_ROLL_RADIANS]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class WristPerception(LocalPerception):
    """Judges look-pose frames with SAM 3 and a self-calibrated camera model."""

    def __init__(
        self,
        detector: Detector,
        *,
        bin_prompt: str = "bowl",
        ball_prompt: str = "tissue ball",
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
        # Focal length in pixels, and +1 if a left turn moves the scene right in the
        # image (an unmirrored camera) or -1 if it moves it left.
        self.focal_pixels: float | None = None
        self.handedness = 1.0

    def find_bin(self, frame: Image.Image) -> Detection | None:
        return self._bin(frame)

    def calibrate(self, pixels_per_degree: float, row: float, size: tuple[int, int]) -> None:
        """Fix the focal length from how far a table point moved for a known turn.

        `row` is the image row of that point (the middle of the bin). A camera turning
        about its own vertical moves a point at depression d by
        focal * cos(d) / cos(d - tilt) pixels per radian. The arm turns about the pan
        axis behind the camera, so a near point sweeps further across the view: by the
        ratio of its distance from the pan axis to its distance from the camera.
        """
        self.handedness = 1.0 if pixels_per_degree > 0 else -1.0
        tilt = math.radians(CAMERA_DEPRESSION_DEGREES)
        per_radian = abs(pixels_per_degree) * 180 / math.pi
        focal = per_radian / math.cos(tilt)
        for _ in range(8):  # the depression depends on the focal length; iterate
            depression = tilt + math.atan((row - size[1] / 2) / focal)
            depression = clamp(depression, math.radians(10), math.radians(85))
            reach = CAMERA_HEIGHT / math.tan(depression)
            sweep = (reach + CAMERA_FORWARD) / reach
            focal = per_radian * math.cos(depression - tilt) / (math.cos(depression) * sweep)
        self.focal_pixels = focal

    def ground(self, pixel: tuple[float, float], size: tuple[int, int]) -> tuple[float, float] | None:
        """Where the ray through a pixel meets the table: (forward, left) in metres
        from the pan axis, with forward along the heading the arm is looking at."""
        if self.focal_pixels is None:
            return None
        tilt = math.radians(CAMERA_DEPRESSION_DEGREES)
        right = (pixel[0] - size[0] / 2) / self.focal_pixels * self.handedness
        down = (pixel[1] - size[1] / 2) / self.focal_pixels
        # Ray in (forward, left, up): the optical axis, plus image-right and image-down.
        forward = math.cos(tilt) - down * math.sin(tilt)
        left = -right
        up = -math.sin(tilt) - down * math.cos(tilt)
        if up >= -1e-3:
            return None  # at or above the horizon
        scale = CAMERA_HEIGHT / -up
        return CAMERA_FORWARD + forward * scale, left * scale

    def bin_on_table(self, found: Detection, size: tuple[int, int]) -> tuple[float, float] | None:
        """The bin's centre on the table. The lowest point of its outline is its near
        edge, which sits on the table; the centre is half a bin width beyond it."""
        hull = found.hull.reshape(-1, 2)
        near = hull[hull[:, 1].argmax()]
        edge = self.ground((float(near[0]), float(near[1])), size)
        if edge is None:
            return None
        distance = math.hypot(*edge)
        grow = (distance + self._bin_width / 2) / distance
        return edge[0] * grow, edge[1] * grow

    async def locate_bin(self, image: bytes) -> BinEstimate:
        frame = decode(image)
        found = self._bin(frame)
        if found is None:
            return BinEstimate(visible=False, note=f"SAM 3 found no '{self._bin_prompt}'")
        centre = self.bin_on_table(found, frame.size)
        if centre is None:
            return BinEstimate(visible=True, note="bin seen; camera not calibrated yet")
        return BinEstimate(
            visible=True,
            heading_degrees=math.degrees(math.atan2(centre[1], centre[0])),
            distance_m=math.hypot(*centre),
            note=f"SAM 3 '{self._bin_prompt}' score {found.score:.2f}",
        )

    async def check_grasp(self, image: bytes) -> GraspCheck:
        return GraspCheck(holding=True, note="not checked in wrist-only mode")

    async def judge_landing(self, before: bytes, after: bytes) -> Landing:
        frame_before, frame_after = decode(before), decode(after)
        bin_found = self._bin_in_either(frame_before, frame_after)
        balls = self._detector.detect(frame_after, self._ball_prompt)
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
        bin_point = self.bin_on_table(bin_found, frame_after.size)
        bin_distance = math.hypot(*bin_point) if bin_point else None
        if bin_found.contains(new_ball):
            self._overlay("judge", frame_after, bin_found, balls, new_ball, ["in the bin", how])
            return Landing(
                verdict="in",
                range_error_cm=0.0,
                lateral_error_cm=0.0,
                bin_distance_m=bin_distance,
                note=f"{how}; inside the bin outline",
            )
        ball_point = self.ground(new_ball, frame_after.size)
        if bin_point is None or ball_point is None:
            # Uncalibrated: judge by where the ball sits in the image relative to the bin.
            centre = bin_found.hull_centre
            across = (centre[0] - new_ball[0]) * self.handedness
            beyond = centre[1] - new_ball[1]
            if abs(beyond) >= abs(across):
                verdict = "long" if beyond > 0 else "short"
            else:
                verdict = "left" if across > 0 else "right"
            self._overlay("judge", frame_after, bin_found, balls, new_ball, [verdict, how])
            return Landing(verdict=verdict, note=f"{how}; judged in the image only")
        ball_distance = math.hypot(*ball_point)
        bearing_error = math.degrees(
            math.atan2(ball_point[1], ball_point[0]) - math.atan2(bin_point[1], bin_point[0])
        )
        range_error = ball_distance - bin_distance
        lateral_error = bin_distance * math.sin(math.radians(bearing_error))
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
            landing_distance_m=ball_distance,
            bin_distance_m=bin_distance,
            note=f"{how}; landed {ball_distance:.2f} m out, bin at {bin_distance:.2f} m",
        )

    async def verify_in_bin(self, image: bytes) -> Verification:
        frame = decode(image)
        bin_found = self._bin(frame)
        balls = self._detector.detect(frame, self._ball_prompt)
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
        look_joints(math.radians(heading_degrees)), max_joint_speed=1.0
    )
    if not moved.completed:
        raise SkillFault(f"Look pose did not complete: {moved.outcome} {moved.detail}")
    await asyncio.sleep(SETTLE_SECONDS)


async def locate_with_wrist(context: "ThrowContext") -> SkillResult:
    """Turn until the bin is centred in the wrist camera, calibrating on the way."""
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

    if vision.focal_pixels is None:
        for step in (CALIBRATION_STEP_DEGREES, -CALIBRATION_STEP_DEGREES):
            if abs(heading + step) > limit:
                continue
            stepped_frame, stepped = await view(heading + step)
            if stepped is None:
                continue
            shift = stepped.hull_centre[0] - found.hull_centre[0]
            if abs(shift) < 4.0:
                continue
            row = (stepped.hull_centre[1] + found.hull_centre[1]) / 2
            vision.calibrate(shift / step, row, stepped_frame.size)
            heading, frame, found = heading + step, stepped_frame, stepped
            break
        else:
            return SkillResult("not_found", "the bin did not move in view when the arm turned")

    for _ in range(4):
        centre = vision.bin_on_table(found, frame.size)
        if centre is None:
            return SkillResult("not_found", "the bin is above the camera's horizon")
        bearing = math.degrees(math.atan2(centre[1], centre[0]))
        offset = frame.width / 2 - found.hull_centre[0]
        if abs(offset) <= CENTRED_PIXELS or abs(bearing) < 1.0:
            break
        heading = clamp(heading + clamp(bearing, -25.0, 25.0), -limit, limit)
        frame, found = await view(heading)
        if found is None:
            return SkillResult("not_found", "lost the bin while centring on it")

    centre = vision.bin_on_table(found, frame.size)
    assert centre is not None
    distance = math.hypot(*centre)
    settings = context.settings
    context.heading_degrees = clamp(
        heading + math.degrees(math.atan2(centre[1], centre[0])), -limit, limit
    )
    context.speed = clamp(
        distance / settings.metres_per_speed, settings.min_speed, settings.max_speed
    )
    return SkillResult(
        "found",
        f"bin about {distance:.2f} m away at {context.heading_degrees:+.0f} deg "
        f"(focal length {vision.focal_pixels:.0f} px, "
        f"{'unmirrored' if vision.handedness > 0 else 'mirrored'} view)",
        {"distance_m": distance, "aim": context.aim()},
    )
