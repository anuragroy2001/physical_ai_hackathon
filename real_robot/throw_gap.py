"""Graph-as-policy ball throwing.

Gemini turns the operator's instruction into a graph of local skills, and that is all
it does. A local executor walks the graph, SAM 3 and table geometry judge the camera
frames, and robot motion goes through the Hebbian RUA station.

    # Real arm: Gemini writes the graph, SAM 3 sees (run calibrate_table.py first):
    uv run python throw_gap.py "Land a ball in the bin, six tries" \\
        --camera overhead --bin-prompt "blue box" --ball-prompt "tissue ball"

    # See the graph Gemini writes without touching a robot:
    uv run python throw_gap.py "Land a ball in the bin" --plan-only

    # Dry run in simulation with no model at all:
    uv run python throw_gap.py --camera sim_overview --graph default \\
        --perception scripted --scripted-landings short,long,in

Clear the space in front of, above and behind the arm before running on hardware.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from cyclopts import App, Parameter
from pydantic import ValidationError

from gap.graph import (
    PolicyGraph,
    describe_catalog,
    graph_problems,
    parse_graph,
    run_graph,
    to_mermaid,
)
from gap.power import powered
from gap.perception import (
    GeminiPerception,
    Perception,
    PerceptionError,
    ScriptedPerception,
)
from gap.skills import CATALOG, DEFAULT_GRAPH, ThrowContext
from gap.throwing import ThrowSettings
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())

DEFAULT_TASK = "Throw a tissue ball into the bin. Give up after six throws."


def gemini_key_is_set() -> bool:
    return any(
        os.environ.get(name, "").strip() for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )


async def plan_graph(planner: Perception, task: str) -> tuple[PolicyGraph, str]:
    """Ask the planner for a graph, give it one chance to repair a rejected one."""
    catalog = describe_catalog(CATALOG)
    feedback: str | None = None
    problems: list[str] = []
    for _ in range(2):
        try:
            text = await planner.plan_graph(task, catalog, feedback)
        except PerceptionError as error:
            return DEFAULT_GRAPH, f"built-in default graph; {error}"
        if text is None:
            return DEFAULT_GRAPH, "built-in default graph (no planner)"
        try:
            graph = parse_graph(text)
            problems = graph_problems(graph, CATALOG)
        except ValidationError as error:
            problems = [str(error)]
        if not problems:
            return graph, "graph written by Gemini"
        feedback = "\n".join(problems) + f"\n\nYour previous reply:\n{text}"
    return (
        DEFAULT_GRAPH,
        "built-in default graph; Gemini's graph was rejected twice: " + "; ".join(problems),
    )


def print_event(event: dict[str, Any]) -> None:
    step = f"[{event['step']:2d}] {event['node']:<10}"
    if "end" in event:
        print(f"{step} END {event['end']}: {event['reason']}", flush=True)
    elif "fault" in event:
        print(f"{step} {event['skill']} FAULT: {event['fault']}", flush=True)
    else:
        print(
            f"{step} {event['skill']} -> {event['outcome']} "
            f"({event['seconds']}s) {event['detail']}",
            flush=True,
        )


@command_line.default
async def main(
    task: str = DEFAULT_TASK,
    /,
    *,
    camera: Annotated[
        str | None, Parameter(help="Fixed camera that sees the bin and landing area.")
    ] = None,
    wrist_camera: Annotated[
        str | None, Parameter(help="Wrist camera, to check a ball was loaded.")
    ] = None,
    camera_note: Annotated[
        str, Parameter(help="Where the scene camera is and which way the robot faces.")
    ] = "",
    graph: Annotated[
        str, Parameter(help="'gemini', 'default', or a path to a graph JSON file.")
    ] = "gemini",
    perception: Annotated[
        Literal["sam3", "gemini", "scripted"],
        Parameter(help="Who judges the camera frames."),
    ] = "sam3",
    calibration: Annotated[
        Path, Parameter(help="Camera-to-table calibration from calibrate_table.py.")
    ] = Path("calibration.json"),
    wrist_only: Annotated[
        bool,
        Parameter(
            help="Use the wrist camera alone: no fixed camera and no calibration file.",
            negative=False,
        ),
    ] = False,
    bin_width_cm: Annotated[
        float, Parameter(help="Width of the bin, for --wrist-only.")
    ] = 15.0,
    sam3_model: Annotated[
        str | None,
        Parameter(help="SAM 3 model folder or Hub ID. Default: ./sam3 if it holds one."),
    ] = None,
    bin_prompt: Annotated[str, Parameter(help="SAM 3 text prompt for the bin.")] = "bin",
    ball_prompt: Annotated[
        str, Parameter(help="SAM 3 text prompt for a ball.")
    ] = "crumpled tissue",
    look_joints: Annotated[
        str | None,
        Parameter(help='Look pose for --wrist-only as "shoulder_lift,elbow_flex,wrist_flex" rad.'),
    ] = None,
    initial_speed: Annotated[
        float, Parameter(help="Swing speed of the first throw in --wrist-only, rad/s.")
    ] = 1.4,
    scripted_landings: Annotated[
        str, Parameter(help="Verdicts for --perception scripted, in throw order.")
    ] = "short,long,in",
    plan_only: Annotated[
        bool, Parameter(help="Write and print the graph, then exit.", negative=False)
    ] = False,
    model: Annotated[str | None, Parameter(help="Gemini model ID.")] = None,
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
    requested_arm: Annotated[str | None, Parameter(name="--arm")] = None,
    grip: Annotated[float, Parameter(help="Gripper opening while holding.")] = 0.1,
    release_offset: Annotated[
        float, Parameter(help="Release timing offset in seconds, from throw_probe.py.")
    ] = -0.2,
    metres_per_speed: Annotated[
        float, Parameter(help="Landing distance per rad/s of swing speed.")
    ] = 0.25,
    max_steps: Annotated[int, Parameter(help="Executor step limit.")] = 60,
) -> int | None:
    load_environment()
    model = model or os.environ.get("GEMINI_MODEL") or "gemini-4-carbon"
    needs_gemini = graph == "gemini" or (perception == "gemini" and not plan_only)
    if needs_gemini and not gemini_key_is_set():
        command_line.error_console.print(
            "Set GEMINI_API_KEY (for example in .env), or pass --graph default "
            "--perception scripted for a dry run."
        )
        return 2
    if wrist_only and camera is None:
        camera = "wrist"
    if not plan_only and camera is None:
        command_line.error_console.print("Pass the scene camera with --camera")
        return 2
    needs_calibration = perception == "sam3" and not wrist_only
    if not plan_only and needs_calibration and not calibration.is_file():
        command_line.error_console.print(
            f"No calibration at {calibration}. Run calibrate_table.py --camera {camera} first."
        )
        return 2

    gemini = GeminiPerception(model, camera_note) if needs_gemini else None
    if graph == "gemini":
        assert gemini is not None
        policy, source = await plan_graph(gemini, task)
    elif graph == "default":
        policy, source = DEFAULT_GRAPH, "built-in default graph"
    else:
        policy = parse_graph(Path(graph).read_text())
        source = f"graph loaded from {graph}"
        problems = graph_problems(policy, CATALOG)
        if problems:
            command_line.error_console.print("\n".join(problems), markup=False)
            return 2

    run_directory = Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    run_directory.mkdir(parents=True)
    (run_directory / "graph.json").write_text(policy.model_dump_json(indent=2))
    (run_directory / "graph.mmd").write_text(to_mermaid(policy))
    print(f"Task: {task}\nPolicy: {source}\n")
    print(to_mermaid(policy), "\n", flush=True)
    if plan_only:
        print(f"Saved to {run_directory}")
        return None

    assert camera is not None
    judge: Perception
    if perception == "sam3":
        from gap.vision import LocalPerception, Sam3Detector, TableCalibration

        local_model = Path("sam3")
        if sam3_model is None:
            # A Transformers-format copy in ./sam3 wins over the Hugging Face cache.
            has_local = all(
                (local_model / name).is_file() for name in ("config.json", "model.safetensors")
            )
            sam3_model = str(local_model) if has_local else "facebook/sam3"
        print(f"Loading SAM 3 from {sam3_model}...", flush=True)
        if wrist_only:
            from gap.wrist import WristPerception

            judge = WristPerception(
                Sam3Detector(sam3_model),
                bin_prompt=bin_prompt,
                ball_prompt=ball_prompt,
                bin_width_m=bin_width_cm / 100,
                debug_directory=run_directory,
            )
        else:
            judge = LocalPerception(
                Sam3Detector(sam3_model),
                TableCalibration.load(calibration),
                bin_prompt=bin_prompt,
                ball_prompt=ball_prompt,
                debug_directory=run_directory,
            )
    elif perception == "gemini":
        assert gemini is not None
        judge = gemini
    else:
        judge = ScriptedPerception([v for v in scripted_landings.split(",") if v])
    settings = ThrowSettings(
        grip=grip, release_offset_seconds=release_offset, metres_per_speed=metres_per_speed
    )
    events = (run_directory / "events.jsonl").open("w")

    def record(event: dict[str, Any]) -> None:
        print_event(event)
        events.write(json.dumps(event) + "\n")
        events.flush()

    async with StationClient(server) as station:
        available = await station.camera_names()
        missing = [name for name in (camera, wrist_camera) if name and name not in available]
        if missing:
            command_line.error_console.print(
                f"No camera named {', '.join(missing)}. "
                f"The station has: {', '.join(available) or 'none'}",
                markup=False,
            )
            return 2
        arm_name = await station.resolve_arm_name(requested_arm)
        arm = station.arm(arm_name)
        async with station.holding_lease(task) as lease:
            moving_arm = lease.arm(arm_name)
            async with powered(arm, moving_arm):
                context = ThrowContext(
                    station=station,
                    arm=arm,
                    moving_arm=moving_arm,
                    perception=judge,
                    scene_camera=camera,
                    wrist_camera=wrist_camera,
                    settings=settings,
                    run_directory=run_directory,
                    look_pose=wrist_only and perception == "sam3",
                )
                if wrist_only:
                    context.speed = initial_speed
                if look_joints is not None:
                    lift, elbow, wrist = (float(v) for v in look_joints.split(","))
                    context.look_pitch = (lift, elbow, wrist)
                outcome = await run_graph(
                    policy, CATALOG, context, max_steps=max_steps, on_event=record
                )
                if outcome.status == "fault":
                    print("Robot execution stopped after a fault or an uncertain outcome.")
    events.close()

    print(f"\nResult: {outcome.status} - {outcome.reason} ({outcome.steps} steps)")
    for throw in context.history:
        print(
            f"  throw {throw['throw']}: {throw['heading_degrees']:+.1f} deg, "
            f"{throw['speed']:.2f} rad/s -> {throw['verdict']}"
        )
    (run_directory / "result.json").write_text(
        json.dumps(
            {"status": outcome.status, "reason": outcome.reason, "throws": context.history},
            indent=2,
        )
    )
    print(f"Saved to {run_directory}", file=sys.stderr)
    return 0 if outcome.status == "success" else 1


if __name__ == "__main__":
    command_line()
