"""Previewed, top-down moves on a table, shared by sorting and camera self-calibration.

Table points are (forward, left) in metres from the shoulder pan axis. The station world
frame has +X forward, +Y left and Z=0 on the tabletop; the pan axis position comes from
the arm state.
"""

import math

from gap.graph import SkillFault
from hebbian_rua.client.contract.station_api import (
    GraspOrientation,
    NamedApproach,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Arm, LeasedArm
from hebbian_rua.client.station_types import CommandResult

Orientation = GraspOrientation | QuaternionOrientation

# How far short of a "limited" move's target the tool may stop and still count.
LIMITED_TOLERANCE_METRES = 0.015


def require(result: CommandResult, action: str) -> CommandResult:
    if not result.completed:
        raise SkillFault(f"{action} did not complete: {result.outcome} {result.detail}")
    return result


async def world(arm: Arm, table: tuple[float, float], height: float) -> list[float]:
    axis = (await arm.state()).shoulder_pan_axis_position_meters
    return [axis[0] + table[0], axis[1] + table[1], height]


def jaw_yaws(position: list[float], long_axis: float | None = None) -> list[float]:
    """Jaw yaws to try, best first; across an elongated item's short side first.

    Which jaw direction the station's yaw names is checked on hardware (pick a long
    block and watch); both perpendiculars are tried so either convention closes across
    the short side.
    """
    heading = math.atan2(position[1], position[0])
    if long_axis is None:
        return [heading + math.pi / 2, heading, 0.0]
    across = long_axis + math.pi / 2
    return [across, across + math.pi, long_axis, heading]


async def reachable(arm: Arm, position: list[float], yaws: list[float]) -> Orientation | None:
    """First orientation the station reaches exactly here: top-down yaws, then any."""
    candidates: list[GraspOrientation | None] = [
        GraspOrientation(
            approach=NamedApproach.down, jaw_yaw_radians=math.remainder(yaw, 2 * math.pi)
        )
        for yaw in yaws
    ]
    candidates.append(None)
    for orientation in candidates:
        preview = await arm.preview_pose(position, orientation)
        if isinstance(preview, PreviewRefused):
            continue
        match preview.outcome:
            case ProjectedPoseOutcome(pose=pose, within_tolerance=True):
                return orientation or QuaternionOrientation(quaternion=pose.quaternion)
            case _:
                continue
    return None


async def move(
    moving_arm: LeasedArm,
    position: list[float],
    orientation: Orientation,
    speed: float,
    action: str,
    arm: Arm | None = None,
) -> None:
    result = require(
        await moving_arm.move_to_pose(position, orientation, max_joint_speed=speed), action
    )
    if result.was_limited:
        # Near the edge of the straight-down zone the station can stop a little short.
        # Accept that when the tool really is close; anything more is a fault.
        tool = (await arm.state()).tool if arm is not None else None
        miss = math.dist(tool.position, position) if tool is not None else None
        if miss is None or miss > LIMITED_TOLERANCE_METRES:
            where = f" ({miss * 100:.1f} cm off)" if miss is not None else ""
            raise SkillFault(f"{action} was limited before the target{where}: {result.detail}")


async def park(arm: Arm, moving_arm: LeasedArm, speed: float) -> None:
    """Out of the overhead camera's way: the pose the arm rested in when enabled.

    A slow joint move when the station accepts it; a folded rest pose often sits just
    past the model's joint limits, which only rehome may return to.
    """
    rest = (await arm.state()).rest_pose
    if rest is not None:
        result = await moving_arm.move_to_joints(list(rest), max_joint_speed=speed)
        if result.completed:
            return
        if result.outcome != "rejected":
            require(result, "Park")
    home = await moving_arm.rehome()
    if home.completed:
        return
    # WHY: at rest the jaw can rest on the table short of its saved opening; the arm
    # joints decide whether the arm is parked.
    state = await arm.state()
    if state.rest_pose is not None and all(
        abs(measured - target) <= 0.05
        for measured, target in zip(state.measured_joints, state.rest_pose, strict=True)
    ):
        return
    require(home, "Return to rest")


async def holding(arm: Arm, threshold: float) -> tuple[bool, float]:
    """Whether the closed jaw stopped on something (an empty jaw closes to about 0)."""
    opening = (await arm.state()).gripper_opening or 0.0
    return opening >= threshold, opening


async def pick_at(
    arm: Arm,
    moving_arm: LeasedArm,
    position_hover: list[float],
    position_grasp: list[float],
    orientation: Orientation,
    *,
    grip: float,
    speed: float,
    slow_speed: float,
    transit: tuple[list[float], Orientation] | None = None,
) -> None:
    """Open, come down from above, close, lift. The caller checks what is held.

    A straight-down jaw is only reachable a few cm above the table on an SO-101, so
    an optional transit pose (higher, any orientation) is visited before and after.
    """
    require(await moving_arm.set_gripper(1.0), "Open the gripper")
    if transit is not None:
        await move(moving_arm, transit[0], transit[1], speed, "Move high above the item", arm)
    await move(moving_arm, position_hover, orientation, speed, "Move above the item", arm)
    await move(moving_arm, position_grasp, orientation, slow_speed, "Descend", arm)
    require(await moving_arm.set_gripper(grip), "Close the gripper")
    await move(moving_arm, position_hover, orientation, slow_speed, "Lift", arm)
    if transit is not None:
        await move(moving_arm, transit[0], transit[1], slow_speed, "Lift clear", arm)


async def put_down_at(
    moving_arm: LeasedArm,
    position_hover: list[float],
    position_place: list[float],
    orientation: Orientation,
    *,
    speed: float,
    slow_speed: float,
) -> None:
    """Come down from above, open, lift clear."""
    await move(moving_arm, position_hover, orientation, speed, "Move above the spot")
    await move(moving_arm, position_place, orientation, slow_speed, "Lower")
    require(await moving_arm.set_gripper(1.0), "Release")
    await move(moving_arm, position_hover, orientation, slow_speed, "Lift clear")
