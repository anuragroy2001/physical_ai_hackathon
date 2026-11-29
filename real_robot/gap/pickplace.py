"""Pick-and-place skills for the wrist camera: find a tissue, grasp it, drop it in the bowl.

Nothing here knows where the camera sits or what lens it has. The arm holds a look
pose, and every position is found by visual servoing: nudge the gripper a known
amount, see how far the object moves in the image, and step until the object sits at a
chosen pixel. The grasp pixel is where an object lies between the fingertips, which is
fixed in the image because the camera rides on the gripper.

The SO-101 has five joints, so it cannot slide its gripper sideways while keeping the
gripper's orientation. The servo therefore works in the arm's own terms: turn the base
to move across the view, reach out or in to move up and down it.
"""

import asyncio
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from gap.graph import NoParams, PolicyGraph, Skill, SkillFault, SkillResult
from gap.vision import Detection, decode
from gap.wrist import (
    LOOK_PITCH_RADIANS,
    SCAN_HEADINGS_DEGREES,
    SETTLE_SECONDS,
    WristPerception,
    clamp,
    cut_off,
    look_joints,
)
from hebbian_rua import HttpError, StationClient
from hebbian_rua.client.contract.station_api import QuaternionOrientation
from hebbian_rua.client.station_client import Arm, LeasedArm
from hebbian_rua.client.station_types import CameraUnavailable

MAX_HEADING_DEGREES = 60.0
PROBE_REACH_METRES = 0.02
PROBE_TURN_DEGREES = 4.0
MAX_REACH_STEP_METRES = 0.06
MAX_TURN_STEP_DEGREES = 20.0

PICK_RULES = """\
- Find the bowl before picking, so the arm knows where to drop.
- Loops are how you retry. Every loop must be able to exit: pick_tissue counts its
  attempts and returns "gave_up" at its limit.
- A grasp can fail and a drop can miss. Reach a success end only after
  verify_in_bowl confirms the tissue is in the bowl.
- To clear several tissues, loop back to find_tissue after each confirmed drop and
  finish successfully when it returns "not_found".
"""

type Finder = Callable[[Image.Image], Detection | None]


def trace(message: str) -> None:
    """Servo steps, shown when GAP_TRACE is set."""
    if os.environ.get("GAP_TRACE"):
        print(message, file=sys.stderr, flush=True)


@dataclass
class PickContext:
    station: StationClient
    arm: Arm
    moving_arm: LeasedArm
    vision: WristPerception
    camera: str
    look_pitch: tuple[float, float, float] = LOOK_PITCH_RADIANS
    # Where an object sits in the image when it is between the open fingertips, and
    # where the bowl's centre sits when the fingertips are over it. Fractions of the
    # frame's width and height. Check them with look.py.
    grasp_pixel: tuple[float, float] = (0.51, 0.60)
    drop_pixel: tuple[float, float] = (0.48, 0.62)
    # Tool heights above the table, from the arm model, in metres.
    approach_height: float = 0.07
    grasp_height: float = 0.03
    # Extra reach after lining the camera up on the bowl, to centre the fingertips.
    drop_extra_reach: float = 0.04
    # Skip the check that a tissue is in the gripper after a grasp, and let
    # verify_in_bowl decide. For when the check itself is unreliable.
    trust_grasp: bool = False
    run_directory: Path | None = None
    # What the skills have learnt so far.
    bowl_heading: float | None = None
    drop_joints: list[float] | None = None
    tissue_heading: float | None = None
    attempts: int = 0
    placed: int = 0
    frames: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    async def frame(self, label: str) -> Image.Image:
        # A camera's first frame can time out while its source warms up.
        for attempts_left in (2, 1, 0):
            try:
                jpeg = (await self.station.camera_jpeg(self.camera)).jpeg
                break
            except (HttpError, CameraUnavailable):
                if not attempts_left:
                    raise
                await asyncio.sleep(0.5)
        if self.run_directory is not None:
            self.frames += 1
            (self.run_directory / f"{self.frames:03d}-{label}.jpg").write_bytes(jpeg)
        return decode(jpeg)

    async def joints(self) -> list[float]:
        return list((await self.arm.state()).measured_joints)

    async def heading(self) -> float:
        """Which way the arm points, in degrees: positive is left."""
        return -math.degrees((await self.joints())[0])

    async def tool(self) -> tuple[np.ndarray, list[float]]:
        tool = (await self.arm.state()).tool
        if tool is None:
            raise SkillFault("The arm reports no tool pose")
        return np.array(tool.position, dtype=float), list(tool.quaternion)

    async def go(self, joints: list[float]) -> None:
        moved = await self.moving_arm.move_to_joints(joints, max_joint_speed=1.0)
        if not moved.completed:
            raise SkillFault(f"Joint move did not complete: {moved.outcome} {moved.detail}")
        await asyncio.sleep(0.3)

    async def look(self, heading_degrees: float) -> None:
        await self.go(look_joints(math.radians(heading_degrees), self.look_pitch))
        await asyncio.sleep(SETTLE_SECONDS)

    async def turn(self, degrees: float) -> None:
        """Turn the whole arm about its base; positive is left."""
        joints = await self.joints()
        joints[0] -= math.radians(degrees)
        await self.go(joints)

    async def slide(self, position: np.ndarray) -> np.ndarray:
        """Move the tool toward a position in the arm's own plane, keeping the
        gripper's orientation. Returns where the tool ended up, which can fall short."""
        _, quaternion = await self.tool()
        await self.moving_arm.move_to_pose(
            [float(v) for v in position],
            QuaternionOrientation(quaternion=quaternion),
            max_joint_speed=0.8,
        )
        await asyncio.sleep(0.3)
        reached, _ = await self.tool()
        return reached

    async def reach(self, metres: float) -> float:
        """Reach out (positive) or in along the arm's heading. Returns how far it went."""
        position, _ = await self.tool()
        heading = math.radians(await self.heading())
        forward = np.array([math.cos(heading), math.sin(heading), 0.0])
        reached = await self.slide(position + metres * forward)
        return float((reached - position) @ forward)

    async def lower_to(self, height: float) -> float:
        """Bring the tool down (or up) to a height above the table. Returns the height reached."""
        position, _ = await self.tool()
        reached = await self.slide(np.array([position[0], position[1], height]))
        return float(reached[2])

    async def open_gripper(self) -> None:
        opened = await self.moving_arm.set_gripper(1.0)
        if not opened.completed:
            raise SkillFault(f"Could not open the gripper: {opened.detail}")


def tissue_finder(context: PickContext) -> Finder:
    """The best tissue that is not already in the bowl."""

    def find(frame: Image.Image) -> Detection | None:
        bowl = context.vision.find_bin(frame)
        tissues = [
            tissue
            for tissue in context.vision._balls(frame)
            if bowl is None or not bowl.contains(tissue.centroid)
        ]
        return max(tissues, key=lambda tissue: tissue.score, default=None)

    return find


async def scan(
    context: PickContext, find: Finder, label: str, start: float | None
) -> tuple[float, Image.Image, Detection] | None:
    """Hold the look pose in several directions until the object is in view."""
    headings = dict.fromkeys(h for h in (start, *SCAN_HEADINGS_DEGREES) if h is not None)
    for heading in headings:
        await context.look(heading)
        frame = await context.frame(label)
        found = find(frame)
        if found is not None:
            return heading, frame, found
    return None


async def servo_to_pixel(
    context: PickContext,
    find: Finder,
    target: tuple[float, float],
    label: str,
    *,
    tolerance: float,
    lowest: float = 0.75,
) -> tuple[Detection | None, str]:
    """Bring the object to a target pixel, watching it as far as it stays well in view.

    A target near the bottom edge would push the object out of the frame (the gripper
    fills that part of the view). The object is servoed to the nearest pixel that keeps
    it visible, no lower than `lowest` down the frame, and the last stretch is made
    without looking, using the scale just measured.
    """
    visible = (clamp(target[0], 0.2, 0.8), clamp(target[1], 0.2, lowest))
    found, why, scale = await _servo(context, find, visible, label, tolerance=tolerance)
    if found is None or scale is None or visible == target:
        return found, why
    width, height = (await context.frame(label)).size
    degrees = (target[0] - visible[0]) * width / scale[0]
    metres = (target[1] - visible[1]) * height / scale[1]
    await context.turn(clamp(degrees, -MAX_TURN_STEP_DEGREES, MAX_TURN_STEP_DEGREES))
    await context.reach(clamp(metres, -MAX_REACH_STEP_METRES, MAX_REACH_STEP_METRES))
    return found, f"{why}, then {metres * 100:+.1f} cm and {degrees:+.1f} deg unseen"


async def _servo(
    context: PickContext,
    find: Finder,
    target: tuple[float, float],
    label: str,
    *,
    tolerance: float,
    rounds: int = 6,
) -> tuple[Detection | None, str, tuple[float, float] | None]:
    """Turn to place the object left-to-right, then reach to place it top-to-bottom.

    Turning the base sweeps the object along an arc in the image, so the two are
    corrected one after the other and repeated, rather than solved together. Each move
    updates the scale it uses: pixels across per degree of turn, and pixels down per
    metre of reach. Returns the object, how it went, and that scale.
    """

    async def see() -> tuple[Image.Image, Detection | None]:
        frame = await context.frame(label)
        return frame, find(frame)

    frame, found = await see()
    if found is None:
        return None, "the object was not in view", None
    goal = np.array([target[0] * frame.width, target[1] * frame.height])
    limit = tolerance * frame.width
    per_degree: float | None = context.vision.pixels_per_degree
    per_metre: float | None = None
    # Measure the reach scale up front; the unseen last stretch needs it even when
    # the object already sits at the right height in the view.
    before = found.centroid[1]
    went = await context.reach(PROBE_REACH_METRES if goal[1] >= before else -PROBE_REACH_METRES)
    frame, found = await see()
    if found is None:
        return None, "the object left the view during the first reach", None
    if abs(went) >= 0.005 and abs(found.centroid[1] - before) >= 4.0:
        per_metre = (found.centroid[1] - before) / went

    for _ in range(rounds):
        error = goal - np.array(found.centroid)
        trace(f"  '{label}' at {np.array(found.centroid).round()}, error {error.round()} px")
        if np.linalg.norm(error) <= limit:
            break
        # Across the view: turn the base.
        if abs(error[0]) > 0.5 * limit:
            if per_degree is None:
                degrees = PROBE_TURN_DEGREES if error[0] > 0 else -PROBE_TURN_DEGREES
                if abs(await context.heading() + degrees) > MAX_HEADING_DEGREES:
                    degrees = -degrees
            else:
                degrees = clamp(0.8 * error[0] / per_degree, -MAX_TURN_STEP_DEGREES, MAX_TURN_STEP_DEGREES)
            if abs(await context.heading() + degrees) > MAX_HEADING_DEGREES + 10:
                return None, "the object is too far to one side", None
            before = found.centroid[0]
            await context.turn(degrees)
            frame, found = await see()
            if found is None:
                return None, "the object left the view while turning toward it", None
            moved = found.centroid[0] - before
            if abs(degrees) >= 1.0 and abs(moved) >= 4.0:
                per_degree = moved / degrees
            trace(f"    turned {degrees:+.1f} deg -> {moved:+.0f} px across ({per_degree} px/deg)")
        # Up and down the view: reach out or in.
        error = goal - np.array(found.centroid)
        if abs(error[1]) > 0.5 * limit:
            if per_metre is None:
                metres = PROBE_REACH_METRES if error[1] > 0 else -PROBE_REACH_METRES
            else:
                metres = clamp(0.8 * error[1] / per_metre, -MAX_REACH_STEP_METRES, MAX_REACH_STEP_METRES)
            before = found.centroid[1]
            went = await context.reach(metres)
            frame, found = await see()
            if found is None:
                return None, "the object left the view while reaching for it", None
            moved = found.centroid[1] - before
            if abs(went) >= 0.005 and abs(moved) >= 4.0:
                per_metre = moved / went
            elif abs(metres) > 0.01 and abs(went) < 0.3 * abs(metres):
                reason = f"the arm ran out of reach ({went * 100:+.1f} of {metres * 100:+.1f} cm)"
                return None, reason, None
            trace(f"    reached {went * 100:+.1f} cm -> {moved:+.0f} px down ({per_metre} px/m)")

    if per_degree is not None:
        context.vision.pixels_per_degree = per_degree
    miss = float(np.linalg.norm(goal - np.array(found.centroid)))
    if miss > 2 * limit:
        return None, f"still {miss / frame.width:.0%} of the view from the target", None
    if per_degree is None or per_metre is None:
        return found, "on target", None
    return found, "on target", (per_degree, per_metre)


async def find_bowl(context: PickContext, params: NoParams) -> SkillResult:
    vision = context.vision
    seen = await scan(context, vision.find_bin, "bowl", context.bowl_heading)
    if seen is None:
        return SkillResult("not_found", f"no '{vision._bin_prompt}' in any look direction")
    await context.open_gripper()
    # Turn and reach until the fingertips are over the bowl's centre: the drop pose.
    placed, why = await servo_to_pixel(
        context, vision.find_bin, context.drop_pixel, "bowl", tolerance=0.06, lowest=0.5
    )
    if placed is None:
        return SkillResult("not_found", f"found the bowl but could not get over it: {why}")
    # The fingertips sit behind the point the camera lines up on; go a little further.
    await context.reach(context.drop_extra_reach)
    context.drop_joints = await context.joints()
    context.bowl_heading = await context.heading()
    position, _ = await context.tool()
    return SkillResult(
        "found",
        f"bowl at {context.bowl_heading:+.0f} deg; drop pose with the tool at "
        f"({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f}) m",
        {"heading": context.bowl_heading, "drop_joints": context.drop_joints},
    )


async def find_tissue(context: PickContext, params: NoParams) -> SkillResult:
    start = context.tissue_heading if context.tissue_heading is not None else context.bowl_heading
    await context.look(start or 0.0)
    await context.open_gripper()
    seen = await scan(context, tissue_finder(context), "tissue", start)
    if seen is None:
        return SkillResult(
            "not_found",
            f"no '{context.vision._ball_prompt}' outside the bowl in any look direction",
        )
    heading, _, found = seen
    context.tissue_heading = heading
    return SkillResult(
        "found", f"tissue in view at {heading:+.0f} deg (SAM 3 score {found.score:.2f})",
        {"heading": heading},
    )


class PickParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_attempts: int = Field(
        4, ge=1, le=10, description="Give up after this many grasp attempts in the run."
    )


async def pick_tissue(context: PickContext, params: PickParams) -> SkillResult:
    if context.tissue_heading is None:
        return SkillResult("missed", "no tissue has been found yet")
    if context.attempts >= params.max_attempts:
        return SkillResult("gave_up", f"{context.attempts} grasp attempts used")
    context.attempts += 1
    find = tissue_finder(context)
    await context.look(context.tissue_heading)
    await context.open_gripper()

    async def retreat(reason: str) -> SkillResult:
        await context.look(context.tissue_heading or 0.0)
        return SkillResult("missed", reason)

    # Coarse: bring the tissue under the camera so it stays in view on the way down.
    _, why = seen = await servo_to_pixel(context, find, (0.5, 0.5), "pick", tolerance=0.08)
    if seen[0] is None:
        return await retreat(f"could not move over the tissue: {why}")
    above = await context.joints()
    await context.lower_to(context.approach_height)
    # Fine: put the tissue between the fingertips.
    # The finger hides the tissue as it comes between the fingertips, so watch it only
    # down to mid-frame and make the last stretch unseen.
    _, why = seen = await servo_to_pixel(
        context, find, context.grasp_pixel, "pick", tolerance=0.035, lowest=0.5
    )
    if seen[0] is None:
        return await retreat(f"could not line the fingertips up with the tissue: {why}")
    height = await context.lower_to(context.grasp_height)
    closed = await context.moving_arm.set_gripper(0.0)
    # Lift straight back to where the descent began, with the same turn as now.
    above[0] = (await context.joints())[0]
    await context.go(above)
    # A held tissue shows at the fingertips; the station also reports a jaw that
    # stopped on something before closing fully.
    frame = await context.frame("grasp")
    goal = np.array([context.grasp_pixel[0] * frame.width, context.grasp_pixel[1] * frame.height])
    held = [
        tissue
        for tissue in context.vision._balls(frame)
        if np.linalg.norm(np.array(tissue.centroid) - goal) <= 0.15 * frame.width
    ]
    gripped = "holding an object" in (closed.detail or "")
    if context.trust_grasp:
        return SkillResult("picked", f"closed at {height * 100:.0f} cm; grasp not checked")
    if not held and not gripped:
        await context.open_gripper()
        return SkillResult(
            "missed", f"closed on nothing at {height * 100:.0f} cm ({closed.detail})"
        )
    evidence = f"seen at the fingertips (SAM 3 score {held[0].score:.2f})" if held else closed.detail
    return SkillResult("picked", f"tissue in the gripper: {evidence}")


async def drop_in_bowl(context: PickContext, params: NoParams) -> SkillResult:
    if context.drop_joints is None:
        raise SkillFault("drop_in_bowl ran before find_bowl located the bowl")
    # Travel in the look pose, which is high enough to clear the bowl's rim.
    await context.look(context.bowl_heading or 0.0)
    await context.go(context.drop_joints)
    await context.open_gripper()
    await asyncio.sleep(0.5)
    return SkillResult("dropped", "released over the bowl")


async def verify_in_bowl(context: PickContext, params: NoParams) -> SkillResult:
    await context.look(context.bowl_heading or 0.0)
    frame = await context.frame("verify")
    bowl = context.vision.find_bin(frame)
    if bowl is None:
        return SkillResult("rejected", f"SAM 3 found no '{context.vision._bin_prompt}'")
    if cut_off(bowl, frame.size) is not None:
        return SkillResult("rejected", "the bowl is not fully in view")
    inside = [t for t in context.vision._balls(frame) if bowl.contains(t.centroid)]
    if len(inside) > context.placed:
        context.placed = len(inside)
        context.history.append({"placed": context.placed})
        return SkillResult("confirmed", f"{len(inside)} tissue(s) inside the bowl outline")
    return SkillResult(
        "rejected", f"{len(inside)} tissue(s) in the bowl, expected {context.placed + 1}"
    )


PICK_CATALOG: dict[str, Skill[PickContext]] = {
    skill.name: skill
    for skill in (
        Skill(
            "find_bowl",
            "Look around for the bowl with the wrist camera and work out where to drop into it.",
            ("found", "not_found"),
            NoParams,
            find_bowl,
        ),
        Skill(
            "find_tissue",
            "Look around for a tissue on the table that is not already in the bowl.",
            ("found", "not_found"),
            NoParams,
            find_tissue,
        ),
        Skill(
            "pick_tissue",
            "Move over the tissue found last, grasp it and lift it. Returns missed if the "
            "gripper closed on nothing, and gave_up once max_attempts grasps were tried.",
            ("picked", "missed", "gave_up"),
            PickParams,
            pick_tissue,
        ),
        Skill(
            "drop_in_bowl",
            "Carry the held tissue over the bowl and release it.",
            ("dropped",),
            NoParams,
            drop_in_bowl,
        ),
        Skill(
            "verify_in_bowl",
            "Look into the bowl and check that one more tissue is in it than before.",
            ("confirmed", "rejected"),
            NoParams,
            verify_in_bowl,
        ),
    )
}

# Used when no planner is available or its graph is rejected twice.
DEFAULT_PICK_GRAPH = PolicyGraph.model_validate(
    {
        "start": "bowl",
        "nodes": {
            "bowl": {"skill": "find_bowl", "on": {"found": "tissue", "not_found": "no_bowl"}},
            "tissue": {
                "skill": "find_tissue",
                "on": {"found": "pick", "not_found": "no_tissue"},
            },
            "pick": {
                "skill": "pick_tissue",
                "params": {"max_attempts": 4},
                "on": {"picked": "drop", "missed": "tissue", "gave_up": "gave_up"},
            },
            "drop": {"skill": "drop_in_bowl", "on": {"dropped": "verify"}},
            "verify": {
                "skill": "verify_in_bowl",
                "on": {"confirmed": "placed", "rejected": "tissue"},
            },
            "placed": {"end": "success", "reason": "tissue confirmed in the bowl"},
            "gave_up": {"end": "failure", "reason": "out of grasp attempts"},
            "no_bowl": {"end": "failure", "reason": "no bowl in view"},
            "no_tissue": {"end": "failure", "reason": "no tissue in view"},
        },
    }
)
