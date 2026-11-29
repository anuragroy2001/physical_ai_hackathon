"""Power the arm for a run, and always hand it back at rest with torque off.

A script that ends with the arm holding a pose leaves torque on. Stopping the station
then strands the arm powered, and the next station start refuses to run.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress

from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.station_client import Arm, LeasedArm

AT_REST_TOLERANCE_RADIANS = 0.05


async def return_to_rest_and_disable(arm: Arm, moving_arm: LeasedArm) -> None:
    """Go back to the pose the arm rested in when it was enabled, then cut torque."""
    try:
        home = await moving_arm.rehome()
        state = await arm.state()
    except Exception as error:  # the lease or the station may already be gone
        print(f"Could not return to rest: {error}. Torque may still be on.")
        return
    rest = state.rest_pose
    at_rest = rest is not None and all(
        abs(measured - target) <= AT_REST_TOLERANCE_RADIANS
        for measured, target in zip(state.measured_joints, rest)
    )
    # WHY: only switch off at rest; away from rest the arm would drop. The joints
    # decide: at rest the jaw lies on the table and may not reach its saved opening.
    if at_rest:
        print("return to rest: arm at rest")
        print("disable:", (await arm.disable()).outcome)
    else:
        print(f"return to rest: {home.outcome} ({home.detail})")
        print("Arm is away from rest: left holding (torque on). Support it before disabling.")


@asynccontextmanager
async def powered(arm: Arm, moving_arm: LeasedArm) -> AsyncGenerator[None]:
    """Enable the arm for the body, then return it to rest and disable it.

    The return runs after success, an error, or Ctrl-C alike.
    """
    if (await arm.state()).mode != ArmMode.holding:
        enabled = await arm.enable()
        if not enabled.completed:
            raise SystemExit(f"Could not enable the arm: {enabled}")
    try:
        yield
    except BaseException:
        # End any motion still running so the return to rest is accepted.
        with suppress(Exception):
            await arm.stop()
        raise
    finally:
        await return_to_rest_and_disable(arm, moving_arm)
