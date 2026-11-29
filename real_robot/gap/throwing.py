"""The throw motion: a full-speed joint swing with a timed gripper release.

The swing is one plain joint move. The release is a separate gripper command sent a
fixed delay after the move starts; the station accepts it while the arm is moving.
A waypoint inside an action sequence can also trigger the gripper, but a move through
a waypoint ran at about 1 rad/s in simulation whatever speed was requested.
"""

import asyncio
import math
from dataclasses import dataclass

from hebbian_rua.client.station_client import LeasedArm
from hebbian_rua.client.station_types import CommandResult

# Pitch joints (shoulder_lift, elbow_flex, wrist_flex) at the intended release point.
# Positive rotation swings the tool forward and down, so the swing runs from
# release - delta to release + delta with all three joints turning together.
#
# CONSTRAINT: These fit the calibrated travel of arm 5B90101464, whose elbow stops at
# -0.52 rad (the URDF allows -1.69). A swing designed against URDF limits is refused
# by the real station. Check `rua config --profile auto --arm arm` for another arm.
RELEASE_PITCH_RADIANS = (-1.0, 0.1, -0.7)
# Each joint's share of the swing. The elbow has less room, so it turns less.
SWING_RATIOS = (1.0, 0.75, 1.0)
# Gripper forward at about x=0.30 m, z=0.21 m: where a person hands over a ball.
LOAD_PITCH_RADIANS = (-0.9, 0.9, 0.0)
# The so101-common profile's limits.
JOINT_ACCELERATION = 5.0
MAX_JOINT_SPEED = 2.5


@dataclass(frozen=True)
class ThrowSettings:
    # Swing half-width of the fastest pitch joints, rad. 0.72 lets a 2.5 rad/s swing
    # reach full speed before the release point and stop inside the joint limits.
    delta: float = 0.72
    roll: float = 0.0
    # Gripper opening while holding the ball, 0 closed to 1 open.
    grip: float = 0.1
    # Release command time relative to when the commanded trajectory passes the
    # release point. Negative is earlier. The station ramps the jaw open at the arm's
    # acceleration limit, so the first few degrees take about 0.2 s; sent on time, the
    # ball leaves late and is driven into the table. Calibrate on hardware with
    # throw_probe.py.
    release_offset_seconds: float = -0.2
    min_speed: float = 0.8
    max_speed: float = MAX_JOINT_SPEED
    # Landing distance per unit of joint speed. 0.25 m per rad/s is the drag-free
    # figure from simulation; a tissue ball on hardware will fall short of it.
    metres_per_speed: float = 0.25
    max_heading_degrees: float = 60.0


def swing_joints(heading_radians: float, offset: float, roll: float) -> list[float]:
    """Joint angles on the swing. Heading is a world yaw: 0 is +X, positive is left.

    A positive shoulder_pan angle turns the arm to its right, so the joint takes the
    negated heading.
    """
    pitch = (
        angle + offset * ratio
        for angle, ratio in zip(RELEASE_PITCH_RADIANS, SWING_RATIOS, strict=True)
    )
    return [-heading_radians, *pitch, roll]


def load_joints(heading_radians: float, roll: float) -> list[float]:
    return [-heading_radians, *LOAD_PITCH_RADIANS, roll]


def reference_midpoint_seconds(distance: float, speed: float) -> float:
    """When the commanded trajectory passes the middle of a symmetric move."""
    if distance >= speed**2 / JOINT_ACCELERATION:
        return (distance / speed + speed / JOINT_ACCELERATION) / 2
    return math.sqrt(distance / JOINT_ACCELERATION)


def release_seconds(speed: float, settings: ThrowSettings) -> float:
    midpoint = reference_midpoint_seconds(2 * settings.delta, speed)
    return max(0.0, midpoint + settings.release_offset_seconds)


@dataclass(frozen=True)
class ThrowRecord:
    swing: CommandResult
    release: CommandResult
    release_seconds: float

    @property
    def release_offset_measured(self) -> float:
        """Seconds between the station accepting the swing and the gripper command."""
        return (
            int(self.release.record.accepted_unix_nano)
            - int(self.swing.record.accepted_unix_nano)
        ) / 1e9


async def wind_up(
    arm: LeasedArm, heading_degrees: float, settings: ThrowSettings
) -> CommandResult:
    joints = swing_joints(math.radians(heading_degrees), -settings.delta, settings.roll)
    return await arm.move_to_joints(joints, max_joint_speed=1.0)


async def throw(
    arm: LeasedArm, heading_degrees: float, speed: float, settings: ThrowSettings
) -> ThrowRecord:
    """Swing from the wind-up pose and open the gripper part-way through."""
    follow_through = swing_joints(
        math.radians(heading_degrees), settings.delta, settings.roll
    )
    delay = release_seconds(speed, settings)
    swing = asyncio.create_task(arm.move_to_joints(follow_through, max_joint_speed=speed))
    try:
        await asyncio.sleep(delay)
        release = await arm.set_gripper(1.0)
    finally:
        swung = await swing
    return ThrowRecord(swung, release, delay)
