"""Scripted pick and place from ground truth: every tissue into the bowl, for demos and for checking the scene.

NOT a policy: it reads tissue and bowl positions from the scene socket (episode.state()), which no harness may do.
It uses physics_check's motions: hover, descend to 0.6 of the tissue's height, close, lift, carry to the highest
reachable tilted release pose over the bowl, open. Run it with tools/recorder.py running to get an episode.

  uv run --project ../real_robot python checks/scripted_demo.py            # layout: bowl ahead, tissues either side
  uv run --project ../real_robot python checks/scripted_demo.py --keep     # use the scene's current layout
"""

import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import episode  # noqa: E402
from physics_check import JAW_OFFSET, YAW, release_pose  # noqa: E402
from hebbian_rua.client.contract.station_api import GraspOrientation  # noqa: E402

from hebbian_rua import StationClient  # noqa: E402
from hebbian_rua.client.contract.station_api import ArmMode  # noqa: E402

LAYOUT = {"bowl": [0.20, 0.0], "balls": [[0.20, -0.11], [0.20, 0.11]]}  # the places physics_check proved reachable
DOWN = GraspOrientation(approach="down", jaw_yaw_radians=YAW)
REST = ([0.18, 0.0, 0.10], DOWN)


def grasp_frame(by: float, bowl_y: float) -> tuple[GraspOrientation, float]:
    """Jaw yaw and tool offset that open the moving finger AWAY from the bowl. At yaw +90 deg the moving finger
    swings toward -y; on the bowl's +y side that put the open finger inside the rim, and closing it launched the
    bowl (11-29). The tool point sits on the fixed finger, so the offset flips with the yaw."""
    if by > bowl_y:
        return GraspOrientation(approach="down", jaw_yaw_radians=-YAW), -JAW_OFFSET
    return DOWN, JAW_OFFSET


async def main() -> None:
    if "--keep" not in sys.argv:
        episode.reset(LAYOUT["bowl"], LAYOUT["balls"])
        await asyncio.sleep(1.0)
    state = episode.state()
    count = len([b for b in state["balls"] if b[0] < 0.5])  # parked ones wait behind the camera
    size = state.get("ball_size_m")
    grasp_z = max(0.012, 0.6 * size[2]) if size else 0.025
    async with StationClient() as s:
        name = await s.resolve_arm_name(None)
        arm = s.arm(name)
        async with s.holding_lease("scripted demo") as lease:
            m = lease.arm(name)
            if (await arm.state()).mode != ArmMode.holding:
                assert (await arm.enable()).completed
            await m.move_to_pose(*REST, max_joint_speed=1.0)
            for i in range(count):
                bx, by, _ = episode.state()["balls"][i]
                grip, offset = grasp_frame(by, episode.state()["bowl"]["centre"][1])
                hover_z = None
                for z in (0.10, 0.09, 0.08, 0.07):
                    r = await arm.preview_pose([bx, by + offset, z], grip)
                    pose = getattr(r, "outcome", None) and r.outcome.pose
                    if pose is not None and pose.position_error_meters < 0.002:
                        hover_z = z
                        break
                if hover_z is None:
                    print(f"tissue {i} at ({bx:.3f}, {by:.3f}): out of reach, skipped")
                    continue
                await m.set_gripper(1.0)
                await m.move_to_pose([bx, by + offset, hover_z], grip, max_joint_speed=1.0)
                await m.move_to_pose([bx, by + offset, grasp_z], grip, max_joint_speed=0.6)
                await m.set_gripper(0.0)
                # straight up, slowly: a 1.5 g tissue held by one moving finger slips out under fast carries
                await m.move_to_pose([bx, by + offset, hover_z], grip, max_joint_speed=0.5)
                bowl = episode.state()["bowl"]
                cx, cy, _ = bowl["centre"]
                # A bumped bowl can sit where no release pose clears the rim; any point well inside the rim will
                # do, so also try points shifted toward the base's centreline (the reachable band).
                found = None
                for shift in (0.0, 0.015, 0.03):
                    ty = cy - math.copysign(min(shift, abs(cy)), cy)
                    if shift <= 0.5 * bowl["radius"] and (found := await release_pose(arm, cx, ty)):
                        break
                if found is None:
                    print(f"tissue {i}: no release pose over the bowl at ({cx:.3f}, {cy:.3f})")
                    continue
                xyz, orientation, deg, _ = found
                await m.move_to_pose(xyz, orientation, max_joint_speed=0.5)
                await m.set_gripper(1.0)
                await asyncio.sleep(1.2)
                print(f"tissue {i}: released {xyz[2] * 100:.0f} cm over the bowl (tilt {deg} deg); score {episode.score()}", flush=True)
                await m.move_to_pose(*REST, max_joint_speed=1.0)
            await asyncio.sleep(1.0)
    print("final", episode.score())


if __name__ == "__main__":
    asyncio.run(main())
