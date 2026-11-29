"""Sort the table: Gemini decides what is useful and what is rubbish, the arm puts each
item in its bin.

Same split as the thrower. Gemini writes a graph of these skills and labels each item
from a crop; a local executor walks the graph; SAM 3 plus the overhead table calibration
turn pixels into table positions; every motion is a previewed RUA move.

Table points are (forward, left) in metres from the shoulder pan axis, as the
calibration measures them. The station world frame has +X forward, +Y left and Z=0 on
the tabletop; the pan axis position comes from the arm state.
"""

import asyncio
import io
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gap import motion
from gap.graph import NoParams, PolicyGraph, Skill, SkillResult
from gap.motion import require
from gap.vision import Detection, Detector, TableCalibration, decode
from hebbian_rua import HttpError, StationClient
from hebbian_rua.client.station_client import Arm, LeasedArm
from hebbian_rua.client.station_types import CameraUnavailable

Category = Literal["useful", "rubbish"]
CATEGORIES: tuple[Category, ...] = ("useful", "rubbish")

# Two detections whose centres are closer than this are the same item (an item can
# match more than one prompt). Also how far an item may drift and keep its label.
SAME_ITEM_METRES = 0.035
BIN_SCORE_THRESHOLD = 0.3


@dataclass(frozen=True)
class SortSettings:
    # Tool point heights above the tabletop, metres. The tool point is the midpoint
    # between the fingertips, so a grasp height is about half the item's height.
    # On an SO-101 a straight-down jaw is reachable only within about 5 cm of the
    # table and 10-25 cm from the pan axis (mapped in simulation), so the arm comes in
    # high with any orientation, turns straight down at hover height, then descends.
    transit_height: float = 0.12
    hover_height: float = 0.04
    default_grasp_height: float = 0.02
    # Above the bin rim, so the item drops in without the jaw touching the bin.
    place_height: float = 0.18
    # Gripper opening when closed on an item, and the measured opening above which the
    # jaw is holding something (a closed, empty jaw reads near zero).
    grip: float = 0.0
    holding_opening: float = 0.04
    # Reach window from the pan axis, metres, for straight-down grasps.
    min_reach: float = 0.10
    max_reach: float = 0.25
    # rad/s. Fast enough to beat a turn-by-turn agent; drop it if the station trips on
    # tracking error (0.6 did in MuJoCo, the real arm rehomes at 2.5).
    speed: float = 0.8
    slow_speed: float = 0.4


@dataclass(frozen=True)
class ItemType:
    """One SAM 3 prompt and what the fixed fallback map says about it."""

    prompt: str
    category: Category
    grasp_height: float | None = None  # metres; None uses the default
    # A soft or thin item (tissue, pen) leaves the closed jaw reading empty, so it
    # cannot tell held from missed; carry it to the bin anyway and let the next look judge.
    soft: bool = False
    # Shift added to the camera's position when grasping, (forward, left) metres: a
    # tall item's visible top and side pull its centre off its footprint.
    grasp_offset: tuple[float, float] = (0.0, 0.0)


DEFAULT_ITEMS = (
    ItemType("crumpled tissue", "rubbish", 0.015, soft=True),
    # Add a grasp_offset (or --item "wooden block=useful@2.5~F,L") only if blocks are
    # still missed after a good calibration; 0.8 cm out, 1.5 cm left helped a poor one.
    ItemType("wooden block", "useful", 0.025),
)


@dataclass
class Item:
    prompt: str
    table: tuple[float, float]  # (forward, left), metres from the pan axis
    pixel: tuple[float, float]
    score: float
    # Long-axis direction on the table, radians from +forward toward +left; None when
    # the item is roughly round.
    long_axis: float | None
    crop: bytes  # JPEG of the item, for the classifier
    category: Category | None = None
    label: str = ""
    reason: str = ""

    @property
    def reach(self) -> float:
        return math.hypot(*self.table)


@dataclass(frozen=True)
class BinSpot:
    category: Category
    table: tuple[float, float]
    pixel: tuple[float, float]
    radius: float  # metres, half the bin's width
    detection: Detection


# --- perception ------------------------------------------------------------------------


class SortPerception:
    """SAM 3 on the fixed overhead camera, mapped to the table by a homography."""

    def __init__(
        self,
        detector: Detector,
        calibration: TableCalibration,
        *,
        items: tuple[ItemType, ...] = DEFAULT_ITEMS,
        bin_prompts: Mapping[Category, str] | None = None,
        item_threshold: float = 0.8,
        debug_directory: Path | None = None,
        reach_scale: float = 1.0,
        offset: tuple[float, float] = (0.0, 0.0),
        taught_bins: Mapping[Category, Mapping[str, Any]] | None = None,
    ) -> None:
        # Bin corrections taught by hand (teach_bin + learn_bin_offsets): a bin's raised
        # rim misleads a low, angled camera. An "offset" (true centre minus the camera's
        # estimate) follows the bin when it moves; a bare "position" is used as is.
        self.taught_bins = dict(taught_bins or {})
        self._detector = detector
        self._calibration = calibration
        # Correction measured on the table: camera distances from the pan axis are
        # multiplied by reach_scale, then shifted by offset (forward, left), metres.
        self._reach_scale = reach_scale
        self._offset = offset
        self.items = items
        self.bin_prompts = dict(bin_prompts or {"rubbish": "colander", "useful": "glass bowl"})
        self._item_threshold = item_threshold
        self.debug_directory = debug_directory
        self._overlays = 0

    def table(self, pixel: tuple[float, float], image: Image.Image) -> tuple[float, float]:
        forward, left = self._calibration.to_table(pixel, image.size)
        return (
            forward * self._reach_scale + self._offset[0],
            left * self._reach_scale + self._offset[1],
        )

    def find_bins(self, image: Image.Image) -> dict[Category, BinSpot]:
        bins: dict[Category, BinSpot] = {}
        for category, prompt in self.bin_prompts.items():
            found = self._detector.detect(image, prompt, BIN_SCORE_THRESHOLD)
            best = max(found, key=lambda detection: detection.score, default=None)
            if best is None:
                continue
            centre = best.hull_centre
            left_edge = self.table((best.box[0], centre[1]), image)
            right_edge = self.table((best.box[2], centre[1]), image)
            seen = self.table(centre, image)
            taught = self.taught_bins.get(category) or {}
            if "offset" not in taught and "position" not in taught:
                # Untaught bin: borrow another bin's rim correction. The rim error comes
                # mostly from the camera's angle, so it is similar for a similar bin.
                borrowed = next((t for t in self.taught_bins.values() if "offset" in t), None)
                if borrowed is not None:
                    taught = {"offset": borrowed["offset"]}
            if "offset" in taught:
                seen = (seen[0] + taught["offset"][0], seen[1] + taught["offset"][1])
            elif "position" in taught:
                seen = tuple(taught["position"])  # type: ignore[assignment]
            bins[category] = BinSpot(
                category, seen, centre, math.dist(left_edge, right_edge) / 2, best,
            )
        return bins

    def find_items(
        self, image: Image.Image, bins: Mapping[Category, BinSpot]
    ) -> tuple[list[Item], dict[Category, int]]:
        """Loose items on the table, and how many items sit inside each bin."""
        loose: list[Item] = []
        in_bin: dict[Category, int] = {category: 0 for category in bins}
        for item_type in self.items:
            for found in self._detector.detect(image, item_type.prompt, self._item_threshold):
                table = self.table(found.centroid, image)
                # In the bin only if it overlaps the bin in the image AND sits within the
                # bin's radius on the table: from a low camera, an item behind a bin
                # overlaps it in the picture without being in it.
                holder = next(
                    (
                        c for c, spot in bins.items()
                        if spot.detection.contains(found.centroid)
                        and math.dist(table, spot.table) <= spot.radius * 1.2
                    ),
                    None,
                )
                if holder is not None:
                    in_bin[holder] += 1
                    continue
                item = Item(
                    item_type.prompt,
                    self.table(found.centroid, image),
                    found.centroid,
                    found.score,
                    self._long_axis(found, image),
                    crop_jpeg(image, found.box),
                )
                duplicate = next(
                    (o for o in loose if math.dist(o.table, item.table) < SAME_ITEM_METRES), None
                )
                if duplicate is None:
                    loose.append(item)
                elif item.score > duplicate.score:
                    loose[loose.index(duplicate)] = item
        loose.sort(key=lambda item: item.reach)
        return loose, in_bin

    def _long_axis(self, found: Detection, image: Image.Image) -> float | None:
        """Direction of the item's long side on the table, if it is clearly elongated."""
        rows, columns = np.nonzero(found.mask)
        if len(rows) < 20:
            return None
        points = np.column_stack([columns, rows]).astype(np.float32)
        (cu, cv), (w, h), angle = cv2.minAreaRect(points)
        if max(w, h) < 1.3 * min(w, h):
            return None  # square or round: any jaw yaw works
        theta = math.radians(angle if w >= h else angle + 90)
        half = max(w, h) / 2
        a = self.table((cu - half * math.cos(theta), cv - half * math.sin(theta)), image)
        b = self.table((cu + half * math.cos(theta), cv + half * math.sin(theta)), image)
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def overlay(
        self,
        label: str,
        image: Image.Image,
        items: list[Item],
        bins: Mapping[Category, BinSpot],
        target: Item | None = None,
    ) -> Path | None:
        if self.debug_directory is None:
            return None
        frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        colours = {"useful": (80, 200, 80), "rubbish": (60, 60, 230), None: (200, 200, 200)}
        for spot in bins.values():
            u, v = (int(round(value)) for value in spot.pixel)
            cv2.drawContours(frame, [spot.detection.hull.astype(np.int32)], -1, colours[spot.category], 3)
            cv2.putText(frame, f"{spot.category} bin", (u - 60, v), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        colours[spot.category], 3)
        for item in items:
            u, v = (int(round(value)) for value in item.pixel)
            colour = colours[item.category]
            size = 40 if item is target else 24
            cv2.drawMarker(frame, (u, v), colour, cv2.MARKER_CROSS, size, 3)
            text = f"{item.label or item.prompt}: {item.category or '?'}"
            text += f" {item.table[0] * 100:.0f},{item.table[1] * 100:+.0f}cm"
            cv2.putText(frame, text, (u + 14, v - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        self._overlays += 1
        path = self.debug_directory / f"overlay-{self._overlays:03d}-{label}.jpg"
        cv2.imwrite(str(path), frame)
        return path


def crop_jpeg(image: Image.Image, box: tuple[float, float, float, float], margin: float = 0.25) -> bytes:
    x0, y0, x1, y1 = box
    pad_x, pad_y = (x1 - x0) * margin, (y1 - y0) * margin
    crop = image.crop(
        (max(0, x0 - pad_x), max(0, y0 - pad_y), min(image.width, x1 + pad_x), min(image.height, y1 + pad_y))
    )
    buffer = io.BytesIO()
    crop.convert("RGB").save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


# --- classification ----------------------------------------------------------------------


class Verdict(BaseModel):
    index: int
    label: str = Field(description="What the object is, in a few words.")
    category: Category
    reason: str = Field(description="One short sentence.")


class Verdicts(BaseModel):
    items: list[Verdict]


class Classifier(Protocol):
    async def classify(self, items: list[Item]) -> None: ...


CLASSIFY_PROMPT = """\
You are sorting a tabletop. Each numbered image is one object a robot arm can pick up.
Decide for each whether it is useful (worth keeping: a tool, toy, building block,
something clean or reusable) or rubbish (to throw away: used tissue, wrapper,
scrap, something dirty or spent).
{hint}
Reply with JSON only: {{"items": [{{"index": <n>, "label": "<what it is>",
"category": "useful" | "rubbish", "reason": "<one short sentence>"}}, ...]}}
with one entry per image, in order.
"""


class GeminiClassifier:
    """One Gemini call labels every new item; labels stick to an item by position."""

    def __init__(self, model: str, hint: str = "", fallback: "FixedClassifier | None" = None) -> None:
        from google import genai

        self._client = genai.Client()
        self._model = model
        self._hint = f"Operator's note: {hint}" if hint else ""
        self._fallback = fallback
        # (table position, SAM 3 prompt, category, label, reason) of items already
        # labelled. A label is reused only for the same kind of item at the same spot,
        # and forget() drops it when the item is picked up: a new item put there later
        # (a tissue where a block was) must be judged afresh.
        self._known: list[tuple[tuple[float, float], str, Category, str, str]] = []

    def forget(self, table: tuple[float, float]) -> None:
        self._known = [k for k in self._known if math.dist(k[0], table) >= SAME_ITEM_METRES]

    async def classify(self, items: list[Item]) -> None:
        unknown = []
        for item in items:
            match = next(
                (
                    k for k in self._known
                    if k[1] == item.prompt and math.dist(k[0], item.table) < SAME_ITEM_METRES
                ),
                None,
            )
            if match is None:
                unknown.append(item)
            else:
                _, _, item.category, item.label, item.reason = match
        if not unknown:
            return
        try:
            verdicts = await self._ask(unknown)
        except Exception as error:  # network, quota, bad JSON: keep sorting with the map
            if self._fallback is None:
                raise
            await self._fallback.classify(unknown)
            for item in unknown:
                item.reason = f"fixed map (Gemini failed: {str(error)[:80]})"
            return
        by_index = {verdict.index: verdict for verdict in verdicts.items}
        for index, item in enumerate(unknown):
            verdict = by_index.get(index)
            if verdict is None:
                if self._fallback is not None:
                    await self._fallback.classify([item])
                continue
            item.category, item.label, item.reason = verdict.category, verdict.label, verdict.reason
            self._known.append((item.table, item.prompt, item.category, item.label, item.reason))

    async def _ask(self, items: list[Item]) -> Verdicts:
        from google.genai import types

        parts: list[Any] = []
        for index, item in enumerate(items):
            parts += [f"Image {index}:", types.Part.from_bytes(data=item.crop, mime_type="image/jpeg")]
        parts.append(CLASSIFY_PROMPT.format(hint=self._hint))
        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=parts,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = (response.text or "").strip().removeprefix("```json").removesuffix("```")
        try:
            return Verdicts.model_validate_json(text)
        except ValidationError:
            return Verdicts(items=[Verdict.model_validate(v) for v in json.loads(text)])


class FixedClassifier:
    """The prompt that found an item decides its category."""

    def __init__(self, items: tuple[ItemType, ...]) -> None:
        self._by_prompt = {item.prompt: item.category for item in items}

    async def classify(self, items: list[Item]) -> None:
        for item in items:
            item.category = self._by_prompt.get(item.prompt)
            item.label = item.label or item.prompt
            item.reason = item.reason or "fixed map"


# --- motion --------------------------------------------------------------------------


@dataclass
class SortContext:
    station: StationClient
    arm: Arm
    moving_arm: LeasedArm
    perception: SortPerception
    classifier: Classifier
    scene_camera: str
    settings: SortSettings
    run_directory: Path | None = None
    bins: dict[Category, BinSpot] = field(default_factory=dict)
    target: Item | None = None
    in_bin: dict[Category, int] = field(default_factory=dict)
    attempts: int = 0
    sorted_items: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[tuple[float, float]] = field(default_factory=list)
    # Optional wrist-camera fine alignment (gap.wristalign.WristAligner).
    wrist: Any = None
    # Pickable items left from the last overhead look, nearest first. Each look costs
    # ~10-20 s of SAM 3, so after a successful place the next item comes from here;
    # a miss clears it, because the grasp may have nudged things.
    queue: list[Item] = field(default_factory=list)
    frames: int = 0

    async def frame(self, label: str) -> Image.Image:
        for attempts_left in (2, 1, 0):  # a camera's first frame can time out
            try:
                jpeg = (await self.station.camera_jpeg(self.scene_camera)).jpeg
                break
            except (HttpError, CameraUnavailable):
                if not attempts_left:
                    raise
                await asyncio.sleep(0.5)
        if self.run_directory is not None:
            self.frames += 1
            (self.run_directory / f"{self.frames:03d}-{label}.jpg").write_bytes(jpeg)
        return decode(jpeg)

    async def world(self, table: tuple[float, float], height: float) -> list[float]:
        return await motion.world(self.arm, table, height)

    def grasp_height(self, item: Item) -> float:
        for item_type in self.perception.items:
            if item_type.prompt == item.prompt and item_type.grasp_height is not None:
                return item_type.grasp_height
        return self.settings.default_grasp_height


async def park(context: SortContext) -> None:
    await motion.park(context.arm, context.moving_arm, context.settings.speed)


async def look(context: SortContext, label: str) -> tuple[Image.Image, list[Item]]:
    """Park, take an overhead frame, find and classify the loose items."""
    await park(context)
    image = await context.frame(label)
    items, context.in_bin = context.perception.find_items(image, context.bins)
    await context.classifier.classify(items)
    return image, items


# --- skills ----------------------------------------------------------------------------


async def locate_bins(context: SortContext, params: NoParams) -> SkillResult:
    await park(context)
    image = await context.frame("locate")
    context.bins = context.perception.find_bins(image)
    items, context.in_bin = context.perception.find_items(image, context.bins)
    # The same frame shows the items: classify them now so the first find_item needs
    # no second look.
    await context.classifier.classify(items)
    context.queue = pickable_items(context, items)
    context.perception.overlay("locate", image, [], context.bins)
    missing = [c for c in context.perception.bin_prompts if c not in context.bins]
    if missing:
        return SkillResult(
            "not_found",
            "no " + " or ".join(f"{c} bin ('{context.perception.bin_prompts[c]}')" for c in missing),
        )
    detail = "; ".join(
        f"{c} bin at {s.table[0] * 100:.0f} cm fwd, {s.table[1] * 100:+.0f} cm left"
        for c, s in context.bins.items()
    )
    return SkillResult("found", detail, {c: s.table for c, s in context.bins.items()})


def pickable_items(context: SortContext, items: list[Item]) -> list[Item]:
    settings = context.settings
    return [
        item
        for item in items
        if item.category is not None
        and item.category in context.perception.bin_prompts
        and settings.min_reach <= item.reach <= settings.max_reach
        and not any(math.dist(item.table, skip) < SAME_ITEM_METRES for skip in context.skipped)
    ]


async def find_item(context: SortContext, params: NoParams) -> SkillResult:
    settings = context.settings
    if context.queue:
        item = context.target = context.queue.pop(0)
        return SkillResult(
            "found",
            f"{item.label or item.prompt} -> {item.category} ({item.reason}) at "
            f"{item.table[0] * 100:.0f} cm fwd, {item.table[1] * 100:+.0f} cm left (from the last look)",
            {"label": item.label, "category": item.category, "reason": item.reason, "table": item.table},
        )
    image, items = await look(context, "find")
    pickable = pickable_items(context, items)
    context.target = pickable[0] if pickable else None
    context.queue = pickable[1:]
    context.perception.overlay("find", image, items, context.bins, context.target)
    if context.target is None:
        if items:
            reasons = []
            for item in items:
                if item.category is None or item.category not in context.perception.bin_prompts:
                    reasons.append(f"{item.label or item.prompt}: no bin for it")
                elif not settings.min_reach <= item.reach <= settings.max_reach:
                    reasons.append(
                        f"{item.label or item.prompt}: {item.reach * 100:.0f} cm away, outside "
                        f"{settings.min_reach * 100:.0f}-{settings.max_reach * 100:.0f} cm"
                    )
                else:
                    reasons.append(f"{item.label or item.prompt}: skipped after a failed grasp")
            print("  WARNING: items left on the table: " + "; ".join(reasons), flush=True)
            return SkillResult("none_left", "nothing pickable left: " + "; ".join(reasons))
        counts = ", ".join(f"{c} bin {n}" for c, n in context.in_bin.items())
        return SkillResult("none_left", f"the table is clear (camera sees: {counts})")
    item = context.target
    return SkillResult(
        "found",
        f"{item.label or item.prompt} -> {item.category} ({item.reason}) at "
        f"{item.table[0] * 100:.0f} cm fwd, {item.table[1] * 100:+.0f} cm left",
        {"label": item.label, "category": item.category, "reason": item.reason, "table": item.table},
    )


class PickParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_attempts: int = Field(8, ge=1, le=30, description="Pick attempts allowed in the whole run.")


async def pick_item(context: SortContext, params: PickParams) -> SkillResult:
    if context.attempts >= params.max_attempts:
        return SkillResult("exhausted", f"{context.attempts} pick attempts used")
    item = context.target
    if item is None:
        return SkillResult("missed", "no item chosen; find one first")
    context.attempts += 1
    settings = context.settings
    shift = next((t.grasp_offset for t in context.perception.items if t.prompt == item.prompt), (0.0, 0.0))
    aim = (item.table[0] + shift[0], item.table[1] + shift[1])
    hover = await context.world(aim, settings.hover_height)
    grasp = await context.world(aim, context.grasp_height(item))
    yaws = motion.jaw_yaws(grasp, item.long_axis)
    orientation = await motion.reachable(context.arm, grasp, yaws)
    if orientation is None or await motion.reachable(context.arm, hover, yaws) is None:
        context.skipped.append(item.table)
        context.queue.clear()
        return SkillResult("unreachable", f"no exact grasp pose for the {item.label}; skipping it")
    high = await context.world(aim, settings.transit_height)
    high_orientation = await motion.reachable(context.arm, high, [])
    note = ""
    if context.wrist is not None:
        # Come in high, then let the wrist camera correct the overhead estimate.
        require(await context.moving_arm.set_gripper(1.0), "Open the gripper")
        if high_orientation is not None:
            await motion.move(context.moving_arm, high, high_orientation, settings.speed, "Move high above the item", context.arm)
        corrected, note = await context.wrist.align(item.table, item.prompt, item.long_axis)
        if corrected != item.table:
            item.table = corrected
            hover = await context.world(item.table, settings.hover_height)
            grasp = await context.world(item.table, context.grasp_height(item))
            yaws = motion.jaw_yaws(grasp, item.long_axis)
            orientation = await motion.reachable(context.arm, grasp, yaws)
            if orientation is None or await motion.reachable(context.arm, hover, yaws) is None:
                context.skipped.append(item.table)
                return SkillResult("unreachable", f"wrist correction moved the grasp out of reach ({note})")
        note = f"; wrist: {note}"
    await motion.pick_at(
        context.arm, context.moving_arm, hover, grasp, orientation,
        grip=settings.grip, speed=settings.speed, slow_speed=settings.slow_speed,
        transit=(high, high_orientation)
        if high_orientation is not None and context.wrist is None else None,
    )
    held, opening = await motion.holding(context.arm, settings.holding_opening)
    soft = any(t.soft for t in context.perception.items if t.prompt == item.prompt)
    forget = getattr(context.classifier, "forget", None)
    if forget is not None and (held or soft):
        forget(item.table)  # the spot is empty now; whatever lands there next is new
    if soft and not held:
        return SkillResult(
            "holding", f"closed on the soft {item.label} (jaw at {opening:.2f}; verify will check){note}"
        )
    if not held:
        context.queue.clear()
        # Let go here, above the item's spot: a thin item can be held with the jaw
        # reading closed, and must not be carried back to the rest pose.
        require(await context.moving_arm.set_gripper(1.0), "Open after a miss")
        return SkillResult("missed", f"jaw closed to {opening:.2f}: nothing held (attempt {context.attempts}){note}")
    return SkillResult("holding", f"holding the {item.label} (jaw at {opening:.2f}){note}")


async def place_item(context: SortContext, params: NoParams) -> SkillResult:
    item = context.target
    if item is None or item.category not in context.bins:
        return SkillResult("unreachable", "no bin for the held item")
    spot = context.bins[item.category]
    above = await context.world(spot.table, context.settings.place_height)
    orientation = await motion.reachable(context.arm, above, motion.jaw_yaws(above))
    if orientation is None:
        return SkillResult("unreachable", f"the {item.category} bin is out of reach from above")
    await motion.move(
        context.moving_arm, above, orientation, context.settings.speed,
        f"Move above the {item.category} bin", context.arm,
    )
    require(await context.moving_arm.set_gripper(1.0), "Release")
    await asyncio.sleep(0.5)
    context.sorted_items.append({"label": item.label, "category": item.category, "reason": item.reason})
    return SkillResult("placed", f"dropped the {item.label} in the {item.category} bin")


async def verify_sorted(context: SortContext, params: NoParams) -> SkillResult:
    item = context.target
    category = item.category if item else None
    before = context.in_bin.get(category, 0) if category else 0
    image, items = await look(context, "verify")
    context.perception.overlay("verify", image, items, context.bins)
    after = context.in_bin.get(category, 0) if category else 0
    if category is not None and after > before:
        return SkillResult("confirmed", f"{category} bin now holds {after} (was {before})")
    return SkillResult("rejected", f"{category} bin still holds {after}")


CATALOG: dict[str, Skill[SortContext]] = {
    skill.name: skill
    for skill in (
        Skill(
            "locate_bins",
            "Park the arm out of view and find the useful bin and the rubbish bin in the "
            "overhead camera.",
            ("found", "not_found"),
            NoParams,
            locate_bins,
        ),
        Skill(
            "find_item",
            "Choose the next item to sort: from the last camera look if items remain there, "
            "otherwise park the arm, look again and have Gemini label each item useful or "
            "rubbish. none_left when a fresh look finds nothing left to sort.",
            ("found", "none_left"),
            NoParams,
            find_item,
        ),
        Skill(
            "pick_item",
            "Grasp the chosen item from above and lift it. missed: the jaw closed on nothing. "
            "unreachable: the item is skipped from now on. exhausted: the run's pick attempts "
            "are used up.",
            ("holding", "missed", "unreachable", "exhausted"),
            PickParams,
            pick_item,
        ),
        Skill(
            "place_item",
            "Carry the held item above the bin for its category and release it.",
            ("placed", "unreachable"),
            NoParams,
            place_item,
        ),
        Skill(
            "verify_sorted",
            "Park the arm and check in a fresh overhead frame that the right bin holds one "
            "more item than before.",
            ("confirmed", "rejected"),
            NoParams,
            verify_sorted,
        ),
    )
}

DEFAULT_GRAPH = PolicyGraph.model_validate(
    {
        "start": "bins",
        "nodes": {
            "bins": {"skill": "locate_bins", "on": {"found": "find", "not_found": "no_bins"}},
            "find": {"skill": "find_item", "on": {"found": "pick", "none_left": "done"}},
            "pick": {
                "skill": "pick_item",
                "params": {"max_attempts": 8},
                "on": {"holding": "place", "missed": "find", "unreachable": "find", "exhausted": "gave_up"},
            },
            "place": {"skill": "place_item", "on": {"placed": "find", "unreachable": "bin_far"}},
            "done": {"end": "success", "reason": "the table is sorted"},
            "gave_up": {"end": "failure", "reason": "out of pick attempts"},
            "no_bins": {"end": "failure", "reason": "both bins must be in view"},
            "bin_far": {"end": "failure", "reason": "a bin is out of reach"},
        },
    }
)

PLANNER_PROMPT = """\
You write the control policy for a robot arm as a graph of skills.

A local executor walks the graph. It runs the start node's skill, follows the edge
named by the outcome that skill returns, and repeats until it reaches an end node.
You are not consulted between nodes, so the graph itself must handle every outcome.

Task from the operator:
{instruction}

Skills you may use:
{catalog}

Rules:
- Reply with one JSON object and nothing else:
  {{"start": "<node id>", "nodes": {{"<node id>": <node>, ...}}}}
- A skill node is {{"skill": "<name>", "params": {{...}}, "on": {{"<outcome>": "<node id>", ...}}}}.
- An end node is {{"end": "success" | "failure", "reason": "<short reason>"}}.
- Every skill node needs exactly one edge for each outcome listed for its skill.
- Node ids are short snake_case words.
- Robot faults stop the run automatically. Do not add nodes for them.
- Locate the bins before anything else.
- The gripper holds one item: find and pick an item before every place.
- Loops are how you retry. Every loop must be able to exit: pick_item counts attempts
  and returns "exhausted" at its limit, so every retry loop must pass through it.
- After pick_item returns "missed" or "unreachable", go back to find_item, never
  straight back to pick_item: a missed grasp may have moved the item, so it must be
  looked at again before the next attempt.
- Do not add verify_sorted after each place: it costs a full camera look, and
  find_item already looks again whenever its list from the last look runs out, which
  catches anything left on the table. Go from place_item straight back to find_item.
"""


def route_misses_to_find(graph: PolicyGraph) -> list[str]:
    """Send pick_item's missed/unreachable edges to a find_item node; return the fixes.

    Retrying a grasp at the same stale position after a miss wastes the attempt budget.
    """
    finds = [node_id for node_id, node in graph.nodes.items() if getattr(node, "skill", None) == "find_item"]
    fixes = []
    if not finds:
        return fixes
    for node_id, node in graph.nodes.items():
        if getattr(node, "skill", None) != "pick_item":
            continue
        for outcome in ("missed", "unreachable"):
            target = node.on.get(outcome)
            if target is not None and getattr(graph.nodes.get(target), "skill", None) != "find_item":
                node.on[outcome] = finds[0]
                fixes.append(f"{node_id}.{outcome}: {target} -> {finds[0]}")
    return fixes


async def plan_with_gemini(model: str, instruction: str, catalog: str, feedback: str | None) -> str:
    from google import genai
    from google.genai import types

    prompt = PLANNER_PROMPT.format(instruction=instruction, catalog=catalog)
    if feedback:
        prompt += f"\nYour previous graph was rejected:\n{feedback}\nFix it.\n"
    response = await genai.Client().aio.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return response.text or ""
