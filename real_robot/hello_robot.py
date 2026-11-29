from typing import Annotated

from cyclopts import App, Parameter

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
    UnavailableProjection,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    WorldPositionMeters,
)

command_line = App(
    help=(
        "Preview and move an SO-101 arm, return to the starting rest pose and "
        "switch torque off. Start with the arm resting securely, torque off."
    ),
    version_flags=(),
)

TARGET = WorldPositionMeters([0.18, 0.0, 0.16])  # 180 mm forward, centred, 160 mm up
SPEED = JointSpeedRadiansPerSecond(0.25)  # slow: ~14 deg/s
AT_REST_TOLERANCE_RADIANS = 0.05


@command_line.default
async def main(
    *,
    requested_arm: Annotated[
        str | None,
        Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
    ] = None,
) -> int | None:
    load_environment()
    async with StationClient() as station:
        try:
            arm_name = await station.resolve_arm_name(requested_arm)
        except ValueError as error:
            command_line.error_console.print(str(error), markup=False)
            return 2
        arm = station.arm(arm_name)
        # Holding the lease keeps the viewer and other programs off the arm while we run.
        # Only the lease can move the arm; enable, stop and reads are on `arm`.
        async with station.holding_lease("hello robot") as lease:
            moving_arm = lease.arm(arm_name)
            # Remember the resting pose (torque off, arm supported) to return to it.
            rest = await arm.state()
            rest_joints = list(rest.measured_joints)
            rest_gripper = min(1.0, max(0.0, rest.gripper_opening or 0.0))
            if rest.mode != ArmMode.holding:
                enabled = await arm.enable()  # the arm holds its current pose
                if not enabled.completed:
                    raise SystemExit(f"Could not enable the arm: {enabled}")
            try:
                await move_and_return(arm, moving_arm, rest_joints, rest_gripper)
            finally:
                # WHY: only switch off at rest; away from rest the arm would drop.
                if await at_rest(arm, rest_joints):
                    print("disable:", (await arm.disable()).outcome)
                else:
                    print("Arm is away from rest: left holding (torque on). Support it before disabling.")
    return None


async def move_and_return(arm, moving_arm, rest_joints, rest_gripper) -> None:
    preview = await arm.preview_pose(TARGET)  # let the solver choose an orientation
    if isinstance(preview, PreviewRefused):
        raise SystemExit(f"Preview refused: {preview.reason}: {preview.detail}")
    match preview.outcome:
        case ProjectedPoseOutcome(pose=pose, within_tolerance=True):
            orientation = QuaternionOrientation(quaternion=pose.quaternion)
        case ProjectedPoseOutcome(reason=reason):
            raise SystemExit(f"Preview only found an approximate pose: {reason}")
        case UnavailableProjection(reason=reason):
            raise SystemExit(f"Preview is unavailable: {reason}")
    result = await moving_arm.move_to_pose(TARGET, orientation, max_joint_speed=SPEED)
    print("move:", result.outcome, result.detail)  # "completed", or why not
    if result.completed and not result.was_limited:
        print("open:", (await moving_arm.set_gripper(1.0)).outcome)  # 0 closed, 1 open
        print((await arm.state()).tool)  # where the tool actually is
        print("close:", (await moving_arm.set_gripper(rest_gripper)).outcome)
    # Return to rest at the same slow speed, even after a limited move.
    back = await moving_arm.move_to_joints(rest_joints, max_joint_speed=SPEED)
    print("return to rest:", back.outcome, back.detail)
    if not result.completed or result.was_limited:
        raise SystemExit("The move to the target did not fully complete")


async def at_rest(arm, rest_joints: list[float]) -> bool:
    joints = (await arm.state()).measured_joints
    return all(
        abs(a - b) <= AT_REST_TOLERANCE_RADIANS
        for a, b in zip(joints, rest_joints, strict=True)
    )


if __name__ == "__main__":
    command_line()
