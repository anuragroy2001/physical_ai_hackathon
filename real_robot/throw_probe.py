"""Throw feasibility probe: a full-speed swing with a timed gripper release.

The swing is one plain joint move. The release is a separate gripper command sent
a fixed delay after the move starts; the station accepts it while the arm is moving.
No model call sits between the swing and the release. (A waypoint inside an action
sequence can also trigger the gripper, but a move through a waypoint ran at about
1 rad/s in simulation whatever speed was requested, so it is too slow to throw.)

    uv run python throw_probe.py --speed 1.0              # gentle first try
    uv run python throw_probe.py --speed 2.5 --repeat 5   # full speed, repeatability
    uv run python throw_probe.py --speed 2.5 --release-seconds 0.5 --load-seconds 4

Tune --release-seconds until the ball leaves forward and slightly up, then measure
where it lands over repeated throws. The probe prints the matching --release-offset
for throw_gap.py. Station state updates at about 10 Hz, so the
velocity this prints is approximate.

Clear the space in front of and above the arm before running on hardware.
"""

import asyncio
import math
import statistics
import time
from typing import Annotated

from cyclopts import App, Parameter

from gap.power import powered
from gap.throwing import (
    load_joints,
    reference_midpoint_seconds,
    swing_joints,
)
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())

GRAVITY = 9.81


def landing_distance(position: list[float], velocity: list[float]) -> float | None:
    """Drag-free horizontal distance from the base axis to where the ball meets z=0."""
    discriminant = velocity[2] ** 2 + 2 * GRAVITY * position[2]
    if discriminant < 0:
        return None
    flight_seconds = (velocity[2] + math.sqrt(discriminant)) / GRAVITY
    horizontal_speed = math.hypot(velocity[0], velocity[1])
    return math.hypot(position[0], position[1]) + horizontal_speed * flight_seconds


@command_line.default
async def main(
    *,
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
    requested_arm: Annotated[str | None, Parameter(name="--arm")] = None,
    speed: Annotated[float, Parameter(help="Peak joint speed, rad/s (max 2.5).")] = 1.0,
    release_seconds: Annotated[
        float | None,
        Parameter(help="Delay from swing start to the gripper command."),
    ] = None,
    heading_degrees: Annotated[
        float, Parameter(help="Throw heading; 0 is +X, positive is the robot's left.")
    ] = 0.0,
    delta: Annotated[float, Parameter(help="Swing half-width per joint, rad.")] = 0.72,
    roll: Annotated[float, Parameter(help="wrist_roll angle, rad.")] = 0.0,
    grip: Annotated[float, Parameter(help="Gripper opening while holding.")] = 0.1,
    load_seconds: Annotated[
        float, Parameter(help="Pause with the jaw open to hand over a ball.")
    ] = 0.0,
    repeat: Annotated[int, Parameter(help="Number of throws.")] = 1,
) -> int | None:
    load_environment()
    heading = math.radians(heading_degrees)
    wind_up = swing_joints(heading, -delta, roll)
    release = swing_joints(heading, 0.0, roll)
    follow_through = swing_joints(heading, delta, roll)
    midpoint = reference_midpoint_seconds(2 * delta, speed)
    if release_seconds is None:
        # The jaw ramps open slowly at first, so command it early.
        release_seconds = max(0.0, midpoint - 0.2)
    print(
        f"release command {release_seconds:.3f}s after the swing starts "
        f"(throw_gap.py --release-offset {release_seconds - midpoint:+.3f})"
    )

    async with StationClient(server) as station:
        arm_name = await station.resolve_arm_name(requested_arm)
        arm = station.arm(arm_name)
        async with station.holding_lease("throw probe") as lease:
            moving_arm = lease.arm(arm_name)
            async with powered(arm, moving_arm):
                results: list[dict[str, float]] = []
                for attempt in range(1, repeat + 1):
                    # Work the gripper in the air: at rest the jaw lies against the table.
                    loading = await moving_arm.move_to_joints(
                        load_joints(heading, roll), max_joint_speed=1.0
                    )
                    if not loading.completed:
                        raise SystemExit(f"Could not reach the load pose: {loading.detail}")
                    if load_seconds > 0:
                        print((await moving_arm.set_gripper(1.0)).outcome, "- load the ball")
                        await asyncio.sleep(load_seconds)
                    print("grip:", (await moving_arm.set_gripper(grip)).detail)
                    wound = await moving_arm.move_to_joints(wind_up, max_joint_speed=1.0)
                    print("wind-up:", wound.outcome, wound.detail)
                    if not wound.completed:
                        raise SystemExit("Wind-up did not complete")
                    await asyncio.sleep(0.5)

                    # (state time, tool position, joints, gripper opening) per state update.
                    samples: list[tuple[float, list[float], list[float], float]] = []
                    done = asyncio.Event()

                    async def sample() -> None:
                        seen = None
                        while not done.is_set():
                            state = await arm.state()
                            stamp = state.sampled_unix_nano
                            if stamp is not None and stamp != seen and state.tool is not None:
                                seen = stamp
                                samples.append(
                                    (
                                        int(stamp.root) / 1e9,
                                        list(state.tool.position),
                                        list(state.measured_joints),
                                        state.gripper_opening or 0.0,
                                    )
                                )
                            await asyncio.sleep(0.004)

                    sampler = asyncio.create_task(sample())
                    started = time.monotonic()
                    swing = asyncio.create_task(
                        moving_arm.move_to_joints(follow_through, max_joint_speed=speed)
                    )
                    await asyncio.sleep(release_seconds)
                    opened = await moving_arm.set_gripper(1.0)
                    swung = await swing
                    elapsed = time.monotonic() - started
                    done.set()
                    await sampler
                    release_offset = (
                        int(opened.record.accepted_unix_nano)
                        - int(swung.record.accepted_unix_nano)
                    ) / 1e9
                    print(
                        f"throw {attempt}: swing {swung.outcome} in {elapsed:.2f}s "
                        f"({swung.detail}); gripper command accepted {release_offset:.3f}s "
                        f"into the swing ({opened.detail})"
                    )
                    if not swung.completed:
                        raise SystemExit("Swing did not complete")
                    if len(samples) < 3:
                        print("  too few state samples to analyse this throw")
                        continue

                    def distance_from_release(sample_index: int) -> float:
                        return max(
                            abs(measured - target)
                            for measured, target in zip(
                                samples[sample_index][2][1:4], release[1:4]
                            )
                        )

                    # The average tool velocity over the two updates around the release point.
                    index = min(range(1, len(samples) - 1), key=distance_from_release)
                    before, at, after = samples[index - 1], samples[index], samples[index + 1]
                    span = after[0] - before[0]
                    velocity = [(b - a) / span for a, b in zip(before[1], after[1])]
                    tip_speed = math.hypot(*velocity)
                    elevation = math.degrees(
                        math.atan2(velocity[2], math.hypot(velocity[0], velocity[1]))
                    )
                    distance = landing_distance(at[1], velocity)
                    print(
                        f"  near the release point: tool={[round(v, 3) for v in at[1]]} m, "
                        f"tip speed ~{tip_speed:.2f} m/s, elevation ~{elevation:.0f} deg, "
                        f"drag-free landing ~{distance or float('nan'):.2f} m from the base"
                    )
                    results.append(
                        {
                            "tip_speed": tip_speed,
                            "elevation": elevation,
                            "landing": distance or float("nan"),
                            "release_offset": release_offset,
                        }
                    )

                if len(results) > 1:
                    for key in ("tip_speed", "elevation", "landing", "release_offset"):
                        values = [result[key] for result in results]
                        print(
                            f"{key}: mean {statistics.mean(values):.3f}, "
                            f"spread {max(values) - min(values):.3f} over {len(values)} throws"
                        )
    return None


if __name__ == "__main__":
    command_line()
