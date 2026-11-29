"""The local skills a throwing graph is built from, and the state they share."""

import asyncio
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from gap.graph import NoParams, PolicyGraph, Skill, SkillFault, SkillResult
from gap.perception import Landing, Perception, PerceptionError
from gap.throwing import ThrowSettings, load_joints, throw, wind_up
from gap.wrist import LOOK_PITCH_RADIANS, locate_with_wrist
from gap.wrist import look as hold_look_pose
from hebbian_rua import HttpError, StationClient
from hebbian_rua.client.station_client import Arm, LeasedArm
from hebbian_rua.client.station_types import CameraUnavailable, CommandResult

# With no size estimate from the judge, assume the ball missed by about this much.
DEFAULT_MISS_METRES = 0.08


@dataclass
class ThrowContext:
    station: StationClient
    arm: Arm
    moving_arm: LeasedArm
    perception: Perception
    scene_camera: str
    wrist_camera: str | None
    settings: ThrowSettings
    run_directory: Path | None = None
    # Wrist-only mode: the scene camera is on the gripper, so the arm moves to a
    # look pose along the current heading before every scene frame.
    look_pose: bool = False
    look_pitch: tuple[float, float, float] = LOOK_PITCH_RADIANS
    # The aim the next throw will use.
    heading_degrees: float = 0.0
    speed: float = 1.6
    throws: int = 0
    # How much of each estimated miss the next throw corrects for.
    gain: float = 0.8
    last_landing: Landing | None = None
    previous_range_sign: int = 0
    before_image: bytes | None = None
    frames: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    async def frame(self, camera: str, label: str, *, look: bool = True) -> bytes:
        if self.look_pose and look and camera == self.scene_camera:
            await hold_look_pose(self, self.heading_degrees)
        # A camera's first frame can time out while its source warms up.
        for attempts_left in (2, 1, 0):
            try:
                jpeg = (await self.station.camera_jpeg(camera)).jpeg
                break
            except (HttpError, CameraUnavailable):
                if not attempts_left:
                    raise
                await asyncio.sleep(0.5)
        if self.run_directory is not None:
            self.frames += 1
            name = f"{self.frames:03d}-{label}.jpg"
            (self.run_directory / name).write_bytes(jpeg)
        return jpeg

    def aim(self) -> dict[str, float]:
        return {
            "heading_degrees": round(self.heading_degrees, 1),
            "speed": round(self.speed, 2),
        }


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def require(result: CommandResult, action: str) -> CommandResult:
    if not result.completed:
        raise SkillFault(f"{action} did not complete: {result.outcome} {result.detail}")
    return result


async def locate_bin(context: ThrowContext, params: NoParams) -> SkillResult:
    if context.look_pose:
        return await locate_with_wrist(context)
    image = await context.frame(context.scene_camera, "locate")
    try:
        estimate = await context.perception.locate_bin(image)
    except PerceptionError as error:
        return SkillResult("not_found", str(error))
    if not estimate.visible:
        return SkillResult("not_found", estimate.note)
    settings = context.settings
    context.heading_degrees = clamp(
        estimate.heading_degrees,
        -settings.max_heading_degrees,
        settings.max_heading_degrees,
    )
    context.speed = clamp(
        estimate.distance_m / settings.metres_per_speed,
        settings.min_speed,
        settings.max_speed,
    )
    return SkillResult(
        "found",
        f"bin about {estimate.distance_m:.2f} m away at "
        f"{estimate.heading_degrees:+.0f} deg. {estimate.note}",
        {"estimate": estimate.model_dump(), "aim": context.aim()},
    )


class LoadParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    wait_seconds: float = Field(
        4.0, ge=0.0, le=30.0, description="How long the open gripper waits for a ball."
    )


async def load_ball(context: ThrowContext, params: LoadParams) -> SkillResult:
    settings = context.settings
    if context.look_pose:
        # The frame to compare the landing against, taken with the jaw open and
        # empty so both frames show the same gripper.
        require(await context.moving_arm.set_gripper(1.0), "Open the gripper")
        context.before_image = await context.frame(context.scene_camera, "before")
    joints = load_joints(math.radians(context.heading_degrees), settings.roll)
    require(
        await context.moving_arm.move_to_joints(joints, max_joint_speed=1.0),
        "Move to the load pose",
    )
    require(await context.moving_arm.set_gripper(1.0), "Open the gripper")
    await asyncio.sleep(params.wait_seconds)
    closed = require(await context.moving_arm.set_gripper(settings.grip), "Grip")
    if context.wrist_camera is None:
        return SkillResult("loaded", f"gripper closed ({closed.detail}); not checked")
    image = await context.frame(context.wrist_camera, "grasp")
    try:
        check = await context.perception.check_grasp(image)
    except PerceptionError as error:
        return SkillResult("loaded", f"grasp not checked: {error}")
    return SkillResult("loaded" if check.holding else "empty", check.note)


async def throw_ball(context: ThrowContext, params: NoParams) -> SkillResult:
    settings = context.settings
    require(
        await wind_up(context.moving_arm, context.heading_degrees, settings), "Wind-up"
    )
    await asyncio.sleep(0.3)
    if not context.look_pose:
        # The wind-up pose keeps the arm behind its base, clear of the landing area,
        # so the frames before and after the throw differ only by the ball.
        context.before_image = await context.frame(context.scene_camera, "before")
    record = await throw(
        context.moving_arm, context.heading_degrees, context.speed, settings
    )
    require(record.swing, "Swing")
    context.throws += 1
    if not context.look_pose:
        require(
            await wind_up(context.moving_arm, context.heading_degrees, settings),
            "Return to the wind-up pose",
        )
    return SkillResult(
        "thrown",
        f"throw {context.throws} at {context.heading_degrees:+.1f} deg, "
        f"{context.speed:.2f} rad/s; release sent {record.release_offset_measured:.3f}s "
        f"into the swing ({record.release.detail})",
        {"aim": context.aim(), "throw": context.throws},
    )


class JudgeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    settle_seconds: float = Field(
        1.0, ge=0.0, le=10.0, description="Wait for the ball to stop before looking."
    )


async def judge_landing(context: ThrowContext, params: JudgeParams) -> SkillResult:
    if context.before_image is None:
        return SkillResult("unclear", "nothing has been thrown yet")
    await asyncio.sleep(params.settle_seconds)
    after = await context.frame(context.scene_camera, "after")
    try:
        landing = await context.perception.judge_landing(context.before_image, after)
    except PerceptionError as error:
        landing = Landing(verdict="unclear", note=str(error))
    context.last_landing = landing
    context.history.append({"throw": context.throws, **context.aim(), **landing.model_dump()})
    outcome = landing.verdict if landing.verdict in ("in", "unclear") else "miss"
    return SkillResult(
        outcome, f"{landing.verdict}. {landing.note}", {"landing": landing.model_dump()}
    )


class AdjustParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_throws: int = Field(
        6, ge=1, le=20, description="Stop adjusting once this many balls were thrown."
    )


def miss_metres(landing: Landing) -> tuple[float, float]:
    """The miss along the throw (+ beyond the bin) and across it (+ robot's left)."""
    fallback_range = {"short": -DEFAULT_MISS_METRES, "long": DEFAULT_MISS_METRES}
    fallback_lateral = {"left": DEFAULT_MISS_METRES, "right": -DEFAULT_MISS_METRES}
    range_error = (
        landing.range_error_cm / 100
        if landing.range_error_cm is not None
        else fallback_range.get(landing.verdict, 0.0)
    )
    lateral_error = (
        landing.lateral_error_cm / 100
        if landing.lateral_error_cm is not None
        else fallback_lateral.get(landing.verdict, 0.0)
    )
    return range_error, lateral_error


async def adjust_aim(context: ThrowContext, params: AdjustParams) -> SkillResult:
    if context.throws >= params.max_throws:
        return SkillResult("exhausted", f"{context.throws} throws used")
    landing = context.last_landing
    if landing is None or landing.verdict in ("in", "unclear"):
        return SkillResult("adjusted", "no usable miss; keeping the aim", context.aim())
    settings = context.settings
    range_error, lateral_error = miss_metres(landing)
    # Overshooting the correction flips the miss from short to long or back; damp it.
    sign = (range_error > 0) - (range_error < 0)
    if sign and context.previous_range_sign and sign != context.previous_range_sign:
        context.gain *= 0.6
    context.previous_range_sign = sign or context.previous_range_sign

    if landing.landing_distance_m and landing.bin_distance_m:
        # Landing distance is close to proportional to swing speed, so a measured
        # landing rescales the speed directly and absorbs drag and release timing.
        bin_distance = landing.bin_distance_m
        ratio = clamp(bin_distance / max(landing.landing_distance_m, 0.05), 0.5, 2.0)
        wanted_speed = context.speed * (1 + context.gain * (ratio - 1))
    else:
        landed_at = settings.metres_per_speed * context.speed
        bin_distance = max(landed_at - range_error, 0.15)
        wanted_speed = (
            context.speed - context.gain * range_error / settings.metres_per_speed
        )
    wanted_heading = context.heading_degrees - context.gain * math.degrees(
        math.atan2(lateral_error, bin_distance)
    )
    if landing.bearing_error_degrees is not None:
        # Measured directly as an angle from the arm: no distance needed.
        wanted_heading = context.heading_degrees - context.gain * landing.bearing_error_degrees
    speed = clamp(wanted_speed, settings.min_speed, settings.max_speed)
    heading = clamp(
        wanted_heading, -settings.max_heading_degrees, settings.max_heading_degrees
    )
    unchanged = (
        abs(speed - context.speed) < 1e-6 and abs(heading - context.heading_degrees) < 1e-6
    )
    if unchanged and (wanted_speed != speed or wanted_heading != heading):
        return SkillResult("exhausted", "the bin is outside what the arm can reach")
    before = context.aim()
    context.speed, context.heading_degrees = speed, heading
    return SkillResult(
        "adjusted",
        f"miss {range_error * 100:+.0f} cm range, {lateral_error * 100:+.0f} cm lateral: "
        f"speed {before['speed']:.2f} -> {speed:.2f} rad/s, "
        f"heading {before['heading_degrees']:+.1f} -> {heading:+.1f} deg",
        {"aim": context.aim(), "gain": round(context.gain, 2)},
    )


async def verify_in_bin(context: ThrowContext, params: NoParams) -> SkillResult:
    image = await context.frame(context.scene_camera, "verify")
    try:
        check = await context.perception.verify_in_bin(image)
    except PerceptionError as error:
        return SkillResult("rejected", str(error))
    return SkillResult("confirmed" if check.ball_in_bin else "rejected", check.note)


CATALOG: dict[str, Skill[ThrowContext]] = {
    skill.name: skill
    for skill in (
        Skill(
            "locate_bin",
            "Look at the scene camera, find the bin and set the first aim from where it is.",
            ("found", "not_found"),
            NoParams,
            locate_bin,
        ),
        Skill(
            "load_ball",
            "Hold the open gripper out for a person to place one ball, then close on it. "
            "Returns empty if the wrist camera shows no ball; without a wrist camera it "
            "always returns loaded.",
            ("loaded", "empty"),
            LoadParams,
            load_ball,
        ),
        Skill(
            "throw",
            "Throw the held ball with the current aim (heading and speed).",
            ("thrown",),
            NoParams,
            throw_ball,
        ),
        Skill(
            "judge_landing",
            "Compare scene frames from before and after the last throw to see where the "
            "ball landed relative to the bin. Returns unclear if no new ball is visible.",
            ("in", "miss", "unclear"),
            JudgeParams,
            judge_landing,
        ),
        Skill(
            "adjust_aim",
            "Correct the aim from the last judged miss. Returns exhausted once "
            "max_throws balls were thrown or the bin is out of reach.",
            ("adjusted", "exhausted"),
            AdjustParams,
            adjust_aim,
        ),
        Skill(
            "verify_in_bin",
            "Take a fresh scene frame and check independently that a ball is in the bin.",
            ("confirmed", "rejected"),
            NoParams,
            verify_in_bin,
        ),
    )
}

# Used when no planner is available or its graph is rejected twice.
DEFAULT_GRAPH = PolicyGraph.model_validate(
    {
        "start": "locate",
        "nodes": {
            "locate": {
                "skill": "locate_bin",
                "on": {"found": "load", "not_found": "no_bin"},
            },
            "load": {"skill": "load_ball", "on": {"loaded": "throw", "empty": "load"}},
            "throw": {"skill": "throw", "on": {"thrown": "judge"}},
            "judge": {
                "skill": "judge_landing",
                "on": {"in": "verify", "miss": "adjust", "unclear": "adjust"},
            },
            "adjust": {
                "skill": "adjust_aim",
                "params": {"max_throws": 6},
                "on": {"adjusted": "load", "exhausted": "gave_up"},
            },
            "verify": {
                "skill": "verify_in_bin",
                "on": {"confirmed": "scored", "rejected": "adjust"},
            },
            "scored": {"end": "success", "reason": "ball confirmed in the bin"},
            "gave_up": {"end": "failure", "reason": "out of throws"},
            "no_bin": {"end": "failure", "reason": "no bin in view"},
        },
    }
)
