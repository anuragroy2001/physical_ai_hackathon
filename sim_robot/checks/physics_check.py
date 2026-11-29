"""Physics check for the SAM 3D tissue + bowl (sizes read from the sim, not assumed). Prints one line per check.

  rest     tissue settles on the table: no sinking, no jitter
  drop     tissue dropped from 12 cm: no bounce above rest height
  pick     straight-down pick with the real gripper: does the tissue lift?
  place    carry over the bowl centre and release: does it land inside?
  push     jaw pushes the bowl wall 5 cm: bowl slides, stays flat

Point it at a sim station with HEBBIAN_STATION_URL / HEBBIAN_MEDIA_SERVER / HEBBIAN_SIM_DIR.
  uv run --project ../real_robot python checks/physics_check.py
"""

import asyncio
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import episode  # noqa: E402

from hebbian_rua import StationClient  # noqa: E402
from hebbian_rua.client.contract.station_api import ArmMode, GraspOrientation  # noqa: E402

YAW = math.pi / 2
DOWN = GraspOrientation(approach="down", jaw_yaw_radians=YAW)
JAW_OFFSET = 0.014  # tool point sits on the fixed finger; centre the open jaws on the object (sim probe)


def ball():
    return episode.state()["balls"][0]


def bowl():
    return episode.state()["bowl"]["centre"]


async def settle(seconds=1.0, every=0.05):
    zs = []
    for _ in range(int(seconds / every)):
        await asyncio.sleep(every)
        zs.append(ball()[2])
    return zs


async def release_pose(arm, x, y):
    """Highest exact pose over (x, y): straight down tops out ~8 cm, too low to clear a 6.4 cm rim with a tissue
    hanging 2.6 cm below the tool point; tilting the gripper 30-60 deg outward reaches ~15 cm, but only within
    the reach band (sim scan 11-29). Searches tilt x jaw yaw (relative to the heading) x height."""
    rad = math.atan2(y, x)
    for z in (0.15, 0.13, 0.11, 0.10):
        for deg in (30, 45, 60, 15):
            t = math.radians(deg)
            a = [math.sin(t) * math.cos(rad), math.sin(t) * math.sin(rad), -math.cos(t)]
            # A tilted gripper on the 5-joint arm has one feasible jaw yaw per heading, which turns with the base:
            # search a 5-degree grid relative to the heading, or every heading off the grid fails (11-29: only
            # bowls straight ahead were "reachable").
            for yd in range(0, 360, 5):
                o = GraspOrientation(approach=a, jaw_yaw_radians=math.radians(yd) + rad)
                r = await arm.preview_pose([x, y, z], o)
                pose = getattr(r, "outcome", None) and r.outcome.pose
                # Off the line straight ahead, the 5-joint arm misses an exactly radial tilt by a few degrees
                # (0.07-0.09 rad at 30-40 deg headings, position still within 1 mm); a drop only needs the position.
                if pose is not None and pose.position_error_meters < 0.003 and pose.orientation_error_radians < 0.15:
                    return [x, y, z], o, deg, (yd + round(math.degrees(rad))) % 360
    return None


async def exact(arm, xyz) -> float:
    r = await arm.preview_pose(xyz, DOWN)
    pose = getattr(r, "outcome", None) and r.outcome.pose
    return math.inf if pose is None else pose.position_error_meters


async def main() -> None:
    st = episode.state()
    size_ball, size_bowl = st.get("ball_radius"), st["bowl"]
    info = {"ball_model": st.get("ball_model"), "ball_radius_m": size_ball, "bowl": {k: size_bowl[k] for k in ("radius", "height", "model")}}
    print(json.dumps(info))
    async with StationClient() as s:
        name = await s.resolve_arm_name(None)
        arm = s.arm(name)
        async with s.holding_lease("mesh check") as lease:
            m = lease.arm(name)
            if (await arm.state()).mode != ArmMode.holding:
                assert (await arm.enable()).completed
            await m.move_to_pose([0.18, 0.0, 0.07], DOWN, max_joint_speed=1.0)
            await m.set_gripper(1.0)

            # rest
            bx, by = 0.20, -0.11  # tissue to the side, bowl straight ahead (the only place a drop clears the rim)
            episode.reset([0.20, 0.0], [[bx, by]])
            zs = await settle(1.5)
            print(f"rest   z start {zs[0] * 1000:.1f} mm, end {zs[-1] * 1000:.1f} mm, last-0.5s spread {(max(zs[-10:]) - min(zs[-10:])) * 1000:.2f} mm")
            rest_z = zs[-1]

            # pick: grasp at half the tissue's height (top of its box ~ 2 * rest of centre for a mesh at z=0 bottom)
            h = (episode.state()["balls"][0][2])  # body origin at the mesh bottom: ~0 at rest
            height = info["ball_radius_m"]  # fallback
            sb = episode.state()
            # Close at 0.6 of the tissue's height: high enough to clear the table, low enough to get both fingers
            # on it (a fixed 2.5 cm only grazed the top of the 3 cm tissue, 11-29).
            size = sb.get("ball_size_m")
            grasp_z = max(0.012, 0.6 * size[2]) if size else 0.025
            hover_z = None
            for z in (0.10, 0.09, 0.08, 0.07):
                if await exact(arm, [bx, by + JAW_OFFSET, z]) < 0.002:
                    hover_z = z
                    break
            g_err = await exact(arm, [bx, by + JAW_OFFSET, grasp_z])
            if hover_z is None or g_err > 0.002:
                print(f"pick   unreachable: hover {hover_z}, grasp error {g_err * 1000:.1f} mm")
                return
            await m.move_to_pose([bx, by + JAW_OFFSET, hover_z], DOWN, max_joint_speed=1.0)
            await m.set_gripper(1.0)
            await m.move_to_pose([bx, by + JAW_OFFSET, grasp_z], DOWN, max_joint_speed=1.0)
            r = await m.set_gripper(0.0)
            jaw = r.record.model_dump(mode="json")["phase"]["completion"]["gripper"]
            await m.move_to_pose([bx, by + JAW_OFFSET, hover_z], DOWN, max_joint_speed=1.0)
            await asyncio.sleep(0.3)
            lifted = ball()[2]
            print(f"pick   grasp at {grasp_z * 100:.1f} cm, hover {hover_z * 100:.0f} cm, jaw closed to {jaw.get('measured_angle_radians', float('nan')):.3f} rad, "
                  f"tissue z {rest_z * 1000:.0f} -> {lifted * 1000:.0f} mm -> {'LIFTED' if lifted > rest_z + 0.03 else 'NOT lifted'}")

            # place: carry over the bowl, release at the highest reachable height
            cx, cy, _ = bowl()
            found = await release_pose(arm, cx, cy)
            if lifted > rest_z + 0.03 and found:
                xyz, o, deg, yd = found
                # rise straight up first so the hanging tissue clears the rim on the way over
                await m.move_to_pose([bx, by + JAW_OFFSET, hover_z], DOWN, max_joint_speed=1.0)
                r = await m.move_to_pose(xyz, o, max_joint_speed=0.8)
                mid = ball()
                await m.set_gripper(1.0)
                await asyncio.sleep(1.2)
                p = ball()
                d = math.dist(p[:2], (cx, cy))
                inside = d < size_bowl["radius"] and p[2] < size_bowl["height"]
                print(f"place  release {xyz[2] * 100:.0f} cm, tilt {deg} deg, yaw {yd} (move {r.outcome}); tissue before release z "
                      f"{mid[2] * 1000:.0f} mm; after: {d * 100:.1f} cm from bowl centre, z {p[2] * 1000:.0f} mm -> {'IN BOWL' if inside else 'MISSED'}")
            else:
                print(f"place  skipped (lifted={lifted > rest_z + 0.03}, release pose {found})")
            await m.move_to_pose([0.18, 0.0, 0.07], DOWN, max_joint_speed=1.0)

            # drop: tissue from ~12 cm (reset puts it on the table; lift it by resetting into the air is not supported,
            # so drop it with the gripper from the release height used above)
            episode.reset([0.80, -0.80], [[bx, by]])  # bowl out of the way: a drop next to it lands on its rim
            await asyncio.sleep(0.5)
            await m.move_to_pose([bx, by + JAW_OFFSET, hover_z], DOWN, max_joint_speed=1.0)
            await m.move_to_pose([bx, by + JAW_OFFSET, grasp_z], DOWN, max_joint_speed=1.0)
            await m.set_gripper(0.0)
            await m.move_to_pose([bx, by + JAW_OFFSET, hover_z], DOWN, max_joint_speed=1.0)
            start = ball()[2]
            task = asyncio.create_task(m.set_gripper(1.0))
            zs = await settle(1.2, 0.03)
            await task
            low = min(zs)
            after = zs[zs.index(low):]
            print(f"drop   from {start * 1000:.0f} mm: lowest {low * 1000:.1f}, highest after landing {max(after) * 1000:.1f}, "
                  f"settled {zs[-1] * 1000:.1f} mm (rest {rest_z * 1000:.1f}) -> {'no bounce' if max(after) - zs[-1] < 0.003 else 'BOUNCE'}")
            await m.move_to_pose([0.18, 0.0, 0.07], DOWN, max_joint_speed=1.0)

            # push the bowl wall along +y from outside
            episode.reset([0.20, 0.10], [[0.20, -0.15]])
            await asyncio.sleep(0.5)
            b0 = bowl()
            y_wall = b0[1] - size_bowl["radius"] - 0.01
            await m.set_gripper(0.0)
            await m.move_to_pose([0.20, y_wall - 0.03, 0.06], DOWN, max_joint_speed=1.0)
            await m.move_to_pose([0.20, y_wall - 0.03, 0.03], DOWN, max_joint_speed=1.0)
            await m.move_to_pose([0.20, y_wall + 0.05, 0.03], DOWN, max_joint_speed=0.5)
            await asyncio.sleep(0.8)
            b1 = bowl()
            print(f"push   jaw moved 8 cm toward the bowl (wall reached after ~3 cm); bowl moved {(b1[1] - b0[1]) * 1000:.0f} mm in y, "
                  f"{(b1[0] - b0[0]) * 1000:.0f} mm in x, base z {b1[2] * 1000:.1f} mm")
            await m.move_to_pose([0.20, y_wall + 0.05, 0.08], DOWN, max_joint_speed=1.0)
            await m.move_to_pose([0.18, 0.0, 0.07], DOWN, max_joint_speed=1.0)


if __name__ == "__main__":
    asyncio.run(main())
