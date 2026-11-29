"""Sort the table into a useful bin and a rubbish bin, with Gemini deciding which is which.

Gemini turns the instruction into a graph of local skills and labels each item from a
crop of the overhead frame. SAM 3 finds the items and bins; the A4 calibration
(calibrate_a4.py) maps them to the table; every motion is a previewed RUA move.

    # No arm: detect, classify and draw on a saved frame or the live camera.
    uv run python sort_table.py --look-only --image frame.jpg
    uv run python sort_table.py --look-only

    # Print the graph Gemini writes, without a robot.
    uv run python sort_table.py --plan-only

    # Sort for real (station running with the overhead camera, calibration.json present).
    uv run python sort_table.py "Tidy the table: keep what is useful, bin the rubbish."

Items: --item "PROMPT=useful|rubbish[@GRASP_CM]" (repeatable) sets the SAM 3 prompts,
the fallback category and the grasp height. Bins: --useful-bin and --rubbish-bin are SAM 3
prompts. Each run saves frames, overlays, the graph and events under runs/.
"""

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from cyclopts import App, Parameter
from pydantic import ValidationError

from gap.graph import PolicyGraph, describe_catalog, graph_problems, parse_graph, run_graph, to_mermaid
from gap.power import powered
from gap.sort import (
    CATALOG,
    DEFAULT_GRAPH,
    DEFAULT_ITEMS,
    FixedClassifier,
    GeminiClassifier,
    ItemType,
    SortContext,
    SortPerception,
    SortSettings,
    plan_with_gemini,
    route_misses_to_find,
)
from gap.vision import TableCalibration, decode
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())

DEFAULT_TASK = "Tidy the table: put the useful things in the useful bin and the rubbish in the rubbish bin."


def parse_item(text: str) -> ItemType:
    """PROMPT=CATEGORY[@GRASP_CM][~FORWARD_CM,LEFT_CM][!soft]"""
    soft = text.endswith("!soft")
    text = text.removesuffix("!soft")
    offset = (0.0, 0.0)
    if "~" in text:
        text, _, shift = text.partition("~")
        offset = tuple(float(v) / 100 for v in shift.split(","))  # type: ignore[assignment]
    prompt, _, rest = text.partition("=")
    category, _, grasp = rest.partition("@")
    if category not in ("useful", "rubbish") or not prompt.strip():
        raise ValueError(f'--item must look like "wooden block=useful@2.5", got {text!r}')
    return ItemType(prompt.strip(), category, float(grasp) / 100 if grasp else None, soft, offset)  # type: ignore[arg-type]


async def plan(model: str, task: str) -> tuple[PolicyGraph, str]:
    """Ask Gemini for a graph; one repair round; otherwise the built-in default."""
    catalog = describe_catalog(CATALOG)
    feedback: str | None = None
    problems: list[str] = []
    for _ in range(2):
        try:
            text = await plan_with_gemini(model, task, catalog, feedback)
        except Exception as error:  # network or quota: still sort, with the default
            return DEFAULT_GRAPH, f"built-in default graph; Gemini failed: {error}"
        try:
            graph = parse_graph(text)
            problems = graph_problems(graph, CATALOG)
        except ValidationError as error:
            problems = [str(error)]
        if not problems:
            fixes = route_misses_to_find(graph)
            note = f" (misses rerouted to a fresh look: {'; '.join(fixes)})" if fixes else ""
            return graph, "graph written by Gemini" + note
        feedback = "\n".join(problems) + f"\n\nYour previous reply:\n{text}"
    return DEFAULT_GRAPH, "built-in default graph; Gemini's graph was rejected twice: " + "; ".join(problems)


async def planner_ready(station: StationClient, arm_name: str) -> str | None:
    """None if the planner can plan from the arm's current pose, else why not.

    A folded rest pose (wrist bent hard back) reads as the gripper inside the shoulder,
    and the planner then refuses every move, which would look like "item unreachable".
    """
    from hebbian_rua.client.contract.station_api import PreviewRefused, UnavailableProjection

    arm = station.arm(arm_name)
    axis = (await arm.state()).shoulder_pan_axis_position_meters
    preview = await arm.preview_pose([axis[0] + 0.18, axis[1], 0.12])
    if isinstance(preview, PreviewRefused):
        return f"{preview.reason}: {preview.detail}"
    if isinstance(preview.outcome, UnavailableProjection):
        return str(preview.outcome.reason)
    return None


def load_taught(path: Path) -> dict[str, dict[str, Any]]:
    """Taught bins; older files stored a bare [forward, left] position."""
    if not path.is_file():
        return {}
    return {
        k: v if isinstance(v, dict) else {"position": v}
        for k, v in json.loads(path.read_text()).items()
    }


def print_event(event: dict[str, Any]) -> None:
    step = f"[{event['step']:2d}] {event['node']:<10}"
    if "end" in event:
        print(f"{step} END {event['end']}: {event['reason']}", flush=True)
    elif "fault" in event:
        print(f"{step} {event['skill']} FAULT: {event['fault']}", flush=True)
    else:
        print(f"{step} {event['skill']} -> {event['outcome']} ({event['seconds']}s) {event['detail']}", flush=True)


@command_line.default
async def main(
    task: str = DEFAULT_TASK,
    /,
    *,
    camera: Annotated[str, Parameter(help="Overhead camera name on the station.")] = "overhead",
    calibration: Annotated[Path, Parameter(help="From calibrate_a4.py.")] = Path("calibration.json"),
    graph: Annotated[str, Parameter(help="'gemini', 'default', or a graph JSON file.")] = "gemini",
    classify: Annotated[
        Literal["gemini", "fixed"], Parameter(help="Who labels items useful or rubbish.")
    ] = "gemini",
    item: Annotated[
        tuple[str, ...] | None, Parameter(help='"PROMPT=useful|rubbish[@GRASP_CM]", repeatable.')
    ] = None,
    useful_bin: Annotated[str, Parameter(help="SAM 3 prompt for the useful bin, or 'none'.")] = "glass bowl",
    rubbish_bin: Annotated[str, Parameter(help="SAM 3 prompt for the rubbish bin, or 'none'.")] = "colander",
    criteria: Annotated[
        str, Parameter(help="Extra guidance for Gemini's useful/rubbish decision.")
    ] = "",
    look_only: Annotated[
        bool, Parameter(help="Detect and classify one frame; never move the arm.", negative=False)
    ] = False,
    image: Annotated[Path | None, Parameter(help="With --look-only: a saved frame.")] = None,
    plan_only: Annotated[bool, Parameter(help="Print Gemini's graph and exit.", negative=False)] = False,
    aim_check: Annotated[
        bool,
        Parameter(help="Hover the open jaw 4 cm above the nearest item for 5 s, then park.", negative=False),
    ] = False,
    reach_scale: Annotated[
        float, Parameter(help="Multiply camera distances by this (ruler / camera).")
    ] = 1.0,
    wrist_align: Annotated[
        bool, Parameter(help="Fine-align each grasp with the wrist camera.", negative=False)
    ] = False,
    teach_grasp_pixel: Annotated[
        bool,
        Parameter(help="Hover over the nearest item and record where it sits in the wrist view.", negative=False),
    ] = False,
    wrist_camera: Annotated[str, Parameter(help="Wrist camera name on the station.")] = "wrist",
    wrist_file: Annotated[Path, Parameter(help="Taught grasp pixel.")] = Path("wrist_align.json"),
    teach_bin: Annotated[
        Literal["useful", "rubbish"] | None,
        Parameter(help="Record the gripper's position (held over a bin's centre, torque off) as that bin."),
    ] = None,
    bins_file: Annotated[Path, Parameter(help="Taught bin centres.")] = Path("taught_bins.json"),
    learn_bin_offsets: Annotated[
        bool,
        Parameter(
            help="After --teach-bin, with the arm out of view: store the camera's error "
            "for each taught bin so the bin can be moved.",
            negative=False,
        ),
    ] = False,
    offset_cm: Annotated[
        str, Parameter(help='Then shift camera positions by "forward,left" cm.')
    ] = "0,0",
    model: Annotated[str | None, Parameter(help="Gemini model ID.")] = None,
    item_threshold: Annotated[float, Parameter(help="SAM 3 score for an item.")] = 0.8,
    grip: Annotated[float, Parameter(help="Gripper opening when closed on an item.")] = 0.0,
    holding_opening: Annotated[float, Parameter(help="Measured opening that means 'holding'.")] = 0.04,
    place_height_cm: Annotated[float, Parameter(help="Release height above the table.")] = 18.0,
    max_reach_cm: Annotated[float, Parameter(help="Ignore items farther than this.")] = 25.0,
    speed: Annotated[float, Parameter(help="Joint speed for moves, rad/s (descents use half).")] = 0.8,
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
    requested_arm: Annotated[str | None, Parameter(name="--arm")] = None,
    max_steps: Annotated[int, Parameter(help="Executor step limit.")] = 80,
) -> int | None:
    load_environment()
    model = model or os.environ.get("GEMINI_MODEL") or "gemini-4-carbon"
    item_types = tuple(parse_item(text) for text in item) if item else DEFAULT_ITEMS
    needs_gemini = classify == "gemini" or (graph == "gemini" and not look_only)
    if needs_gemini and not any(os.environ.get(k, "").strip() for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")):
        command_line.error_console.print("Set GEMINI_API_KEY in .env, or pass --classify fixed --graph default.")
        return 2

    if teach_bin is not None:
        async with StationClient(server) as station:
            arm_name = await station.resolve_arm_name(requested_arm)
            state = await station.arm(arm_name).state()
        tool, axis = state.tool.position, state.shoulder_pan_axis_position_meters
        taught = load_taught(bins_file)
        taught[teach_bin] = {"position": [tool[0] - axis[0], tool[1] - axis[1]]}
        bins_file.write_text(json.dumps(taught, indent=2))
        print(
            f"{teach_bin} bin taught at {taught[teach_bin]['position'][0] * 100:.1f} cm out, "
            f"{taught[teach_bin]['position'][1] * 100:+.1f} cm left. Saved {bins_file}.\n"
            "Now move the arm back to rest, out of the camera's view of the bin, and run "
            "--learn-bin-offsets so the bin can be moved later."
        )
        return None

    run_directory = Path("runs") / f"sort-{time.strftime('%Y%m%d-%H%M%S')}"
    run_directory.mkdir(parents=True)

    if plan_only:
        policy, source = await plan(model, task)
        (run_directory / "graph.json").write_text(policy.model_dump_json(indent=2))
        print(f"Task: {task}\nPolicy: {source}\n\n{to_mermaid(policy)}\nSaved to {run_directory}")
        return None

    if not calibration.is_file():
        if not look_only:
            command_line.error_console.print(f"No {calibration}. Run calibrate_a4.py first.")
            return 2
        print(f"No {calibration}: table positions below are uncalibrated placeholders.")

    from gap.vision import Sam3Detector

    # WHY: Gemini's graph (~10 s) and loading SAM 3 (~10 s) do not depend on each other,
    # and both happen before the arm moves; overlapping them halves that dead time.
    sorting = not (look_only or teach_grasp_pixel or aim_check or learn_bin_offsets)
    planning = asyncio.create_task(plan(model, task)) if sorting and graph == "gemini" else None
    print("Loading SAM 3...", flush=True)
    detector = await asyncio.to_thread(Sam3Detector)
    perception = SortPerception(
        detector,
        TableCalibration.load(calibration) if calibration.is_file()
        # Placeholder for --look-only without a calibration: image fractions, not metres.
        else TableCalibration(np.diag([0.001, 0.001, 1.0]), (1000, 1000)),
        items=item_types,
        # "none" leaves a bin out: items of that category are then left on the table.
        bin_prompts={c: b for c, b in (("useful", useful_bin), ("rubbish", rubbish_bin)) if b != "none"},
        item_threshold=item_threshold,
        debug_directory=run_directory,
        reach_scale=reach_scale,
        taught_bins=None if learn_bin_offsets else load_taught(bins_file),
        offset=tuple(float(v) / 100 for v in offset_cm.split(",")),  # type: ignore[arg-type]
    )
    fixed = FixedClassifier(item_types)
    classifier = GeminiClassifier(model, criteria, fallback=fixed) if classify == "gemini" else fixed

    if learn_bin_offsets:
        taught = load_taught(bins_file)
        async with StationClient(server) as station:
            frame = decode((await station.camera_jpeg(camera)).jpeg)
        bins = perception.find_bins(frame)
        for category, entry in taught.items():
            if "position" not in entry:
                continue
            if category not in bins:
                print(f"{category} bin not seen by the camera; offset not learnt.")
                continue
            seen = bins[category].table
            entry["offset"] = [entry["position"][0] - seen[0], entry["position"][1] - seen[1]]
            print(
                f"{category} bin: camera says {seen[0] * 100:.1f}, {seen[1] * 100:+.1f} cm; taught "
                f"{entry['position'][0] * 100:.1f}, {entry['position'][1] * 100:+.1f} cm; offset "
                f"{entry['offset'][0] * 100:+.1f}, {entry['offset'][1] * 100:+.1f} cm. The bin can move now."
            )
        bins_file.write_text(json.dumps(taught, indent=2))
        return None

    if look_only:
        if image is not None:
            frame = decode(image.read_bytes())
        else:
            async with StationClient(server) as station:
                frame = decode((await station.camera_jpeg(camera)).jpeg)
        frame.save(run_directory / "frame.jpg")
        started = time.monotonic()
        bins = perception.find_bins(frame)
        items, in_bin = perception.find_items(frame, bins)
        detected = time.monotonic()
        await classifier.classify(items)
        classified = time.monotonic()
        overlay = perception.overlay("look", frame, items, bins)
        for category in ("useful", "rubbish"):
            spot = bins.get(category)  # type: ignore[arg-type]
            where = (
                f"{spot.table[0] * 100:.0f} cm fwd, {spot.table[1] * 100:+.0f} cm left, "
                f"{in_bin.get(category, 0)} inside" if spot else "NOT FOUND"
            )
            print(f"{category:>7} bin: {where}")
        for found in items:
            print(
                f"  {found.label or found.prompt:<22} -> {found.category or '?':<7} "
                f"at {found.table[0] * 100:5.1f} cm fwd, {found.table[1] * 100:+5.1f} cm left  "
                f"[{found.prompt} {found.score:.2f}] {found.reason}"
            )
        print(
            f"SAM 3 {detected - started:.1f} s, classification {classified - detected:.1f} s. "
            f"Overlay: {overlay}"
        )
        (run_directory / "look.json").write_text(
            json.dumps(
                [{"label": i.label, "category": i.category, "reason": i.reason, "table": i.table,
                  "prompt": i.prompt} for i in items],
                indent=2,
            )
        )
        return None

    if teach_grasp_pixel:
        from gap import motion
        from gap.wristalign import WristAligner, teach_grasp_pixel as teach

        async with StationClient(server) as station:
            arm_name = await station.resolve_arm_name(requested_arm)
            arm = station.arm(arm_name)
            async with station.holding_lease("teach grasp pixel") as lease:
                moving_arm = lease.arm(arm_name)
                async with powered(arm, moving_arm):
                    await motion.park(arm, moving_arm, speed)
                    frame = decode((await station.camera_jpeg(camera)).jpeg)
                    items, _ = perception.find_items(frame, perception.find_bins(frame))
                    if not items:
                        print("No item found by the overhead camera.")
                        return 1
                    item = items[0]
                    print(f"Hovering over {item.prompt} at {item.table[0] * 100:.1f} cm out, {item.table[1] * 100:+.1f} cm left.")
                    aligner = WristAligner(
                        station, arm, moving_arm, detector, wrist_camera, (0.5, 0.5),
                        speed=speed, run_directory=run_directory,
                    )
                    motion.require(await moving_arm.set_gripper(1.0), "Open")
                    high = await motion.world(arm, item.table, 0.12)
                    high_orientation = await motion.reachable(arm, high, [])
                    if high_orientation is not None:
                        await motion.move(moving_arm, high, high_orientation, speed, "High above", arm)
                    print(await teach(aligner, item.table, item.prompt, item.long_axis, wrist_file))
                    if high_orientation is not None:
                        await motion.move(moving_arm, high, high_orientation, speed, "Up", arm)
        return None

    if aim_check:
        from gap import motion

        async with StationClient(server) as station:
            arm_name = await station.resolve_arm_name(requested_arm)
            arm = station.arm(arm_name)
            async with station.holding_lease("aim check") as lease:
                moving_arm = lease.arm(arm_name)
                async with powered(arm, moving_arm):
                    await motion.park(arm, moving_arm, speed)
                    frame = decode((await station.camera_jpeg(camera)).jpeg)
                    bins = perception.find_bins(frame)
                    items, _ = perception.find_items(frame, bins)
                    perception.overlay("aim", frame, items, bins)
                    if not items:
                        print("No item found.")
                        return 1
                    item = items[0]
                    print(
                        f"Aiming at {item.prompt} at {item.table[0] * 100:.1f} cm out, "
                        f"{item.table[1] * 100:+.1f} cm left (reach {item.reach * 100:.1f} cm)."
                    )
                    hover = await motion.world(arm, item.table, 0.04)
                    high = await motion.world(arm, item.table, 0.12)
                    yaws = motion.jaw_yaws(hover, item.long_axis)
                    orientation = await motion.reachable(arm, hover, yaws)
                    high_orientation = await motion.reachable(arm, high, [])
                    if orientation is None:
                        print("Out of straight-down reach.")
                        return 1
                    motion.require(await moving_arm.set_gripper(1.0), "Open")
                    if high_orientation is not None:
                        await motion.move(moving_arm, high, high_orientation, speed, "High above", arm)
                    await motion.move(moving_arm, hover, orientation, speed, "Hover", arm)
                    tool = (await arm.state()).tool.position
                    print(
                        "Hovering 4 cm above where the camera puts it. The jaw's centre should be "
                        "over the item's centre; note how far off and which way. "
                        f"(tool at {tool[0] * 100:.1f}, {tool[1] * 100:.1f}, {tool[2] * 100:.1f} cm world)",
                        flush=True,
                    )
                    await asyncio.sleep(5)
                    if high_orientation is not None:
                        await motion.move(moving_arm, high, high_orientation, speed, "Up", arm)
        return None

    if planning is not None:
        policy, source = await planning
    elif graph == "default":
        policy, source = DEFAULT_GRAPH, "built-in default graph"
    else:
        policy, source = parse_graph(Path(graph).read_text()), f"graph from {graph}"
        problems = graph_problems(policy, CATALOG)
        if problems:
            command_line.error_console.print("\n".join(problems), markup=False)
            return 2
    (run_directory / "graph.json").write_text(policy.model_dump_json(indent=2))
    (run_directory / "graph.mmd").write_text(to_mermaid(policy))
    print(f"Task: {task}\nPolicy: {source}\n\n{to_mermaid(policy)}\n", flush=True)

    settings = SortSettings(
        grip=grip,
        holding_opening=holding_opening,
        place_height=place_height_cm / 100,
        max_reach=max_reach_cm / 100,
        speed=speed,
        slow_speed=speed / 2,
    )
    events = (run_directory / "events.jsonl").open("w")

    def record(event: dict[str, Any]) -> None:
        print_event(event)
        events.write(json.dumps(event, default=str) + "\n")
        events.flush()

    async with StationClient(server) as station:
        if camera not in await station.camera_names():
            command_line.error_console.print(f"No camera named {camera} on the station.")
            return 2
        arm_name = await station.resolve_arm_name(requested_arm)
        arm = station.arm(arm_name)
        problem = await planner_ready(station, arm_name)
        if problem is not None:
            command_line.error_console.print(
                f"The planner cannot move the arm from its current pose ({problem}). "
                "With torque off, unfold the wrist about halfway (gripper pointing up or "
                "slightly forward, not folded against the shoulder) and run again.",
                markup=False,
            )
            return 2
        async with station.holding_lease(task) as lease:
            moving_arm = lease.arm(arm_name)
            async with powered(arm, moving_arm):
                context = SortContext(
                    station=station,
                    arm=arm,
                    moving_arm=moving_arm,
                    perception=perception,
                    classifier=classifier,
                    scene_camera=camera,
                    settings=settings,
                    run_directory=run_directory,
                )
                if wrist_align:
                    from gap.wristalign import WristAligner, load_grasp_pixel

                    pixel = load_grasp_pixel(wrist_file)
                    if pixel is None:
                        command_line.error_console.print(f"No {wrist_file}: run --teach-grasp-pixel first.")
                        return 2
                    context.wrist = WristAligner(
                        station, arm, moving_arm, detector, wrist_camera, pixel,
                        speed=speed, run_directory=run_directory,
                    )
                outcome = await run_graph(policy, CATALOG, context, max_steps=max_steps, on_event=record)
    events.close()
    print(f"\nOutcome: {outcome.status} ({outcome.reason}).")
    for entry in context.sorted_items:
        print(f"  sorted {entry['label']} -> {entry['category']}: {entry['reason']}")
    print(f"Run saved to {run_directory}")
    return None


if __name__ == "__main__":
    command_line()
