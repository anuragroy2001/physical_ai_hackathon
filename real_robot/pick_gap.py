"""Graph-as-policy pick and place with the wrist camera: tissues into the bowl.

Gemini turns the instruction into a graph of local skills. A local executor walks it,
SAM 3 finds the bowl and the tissues in wrist-camera frames, and the gripper is guided
by visual servoing, so no camera calibration is needed. Start with the arm resting,
torque off; it returns to rest and switches torque off when it ends.

    uv run python pick_gap.py "Put the tissue in the bowl."
    uv run python pick_gap.py "Put every tissue in the bowl." --bin-prompt "glass bowl"
    uv run python pick_gap.py --plan-only "Put every tissue in the bowl."

Check the view first with look.py. Values that start with a minus need "=":
--look-joints=-1.0,0.52,1.45
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Annotated, Any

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
from gap.perception import GeminiPerception, PerceptionError
from gap.pickplace import DEFAULT_PICK_GRAPH, PICK_CATALOG, PICK_RULES, PickContext
from gap.power import powered
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())

DEFAULT_TASK = "Put the tissue in the bowl."


async def plan(planner: GeminiPerception, task: str) -> tuple[PolicyGraph, str]:
    """Ask Gemini for a graph, give it one chance to repair a rejected one."""
    catalog = describe_catalog(PICK_CATALOG)
    feedback: str | None = None
    problems: list[str] = []
    for _ in range(2):
        try:
            text = await planner.plan_graph(task, catalog, feedback, rules=PICK_RULES)
        except PerceptionError as error:
            return DEFAULT_PICK_GRAPH, f"built-in default graph; {error}"
        try:
            graph = parse_graph(text or "")
            problems = graph_problems(graph, PICK_CATALOG)
        except ValidationError as error:
            problems = [str(error)]
        if not problems:
            return graph, "graph written by Gemini"
        feedback = "\n".join(problems) + f"\n\nYour previous reply:\n{text}"
    return (
        DEFAULT_PICK_GRAPH,
        "built-in default graph; Gemini's graph was rejected twice: " + "; ".join(problems),
    )


def fractions(text: str) -> tuple[float, float]:
    across, down = (float(v) for v in text.split(","))
    return across, down


def print_event(event: dict[str, Any]) -> None:
    step = f"[{event['step']:2d}] {event['node']:<12}"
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
    camera: Annotated[str, Parameter(help="Wrist camera name.")] = "wrist",
    bin_prompt: Annotated[str, Parameter(help="SAM 3 text prompt for the bowl.")] = "glass bowl",
    ball_prompt: Annotated[
        str, Parameter(help="SAM 3 text prompt for a tissue.")
    ] = "crumpled tissue",
    graph: Annotated[
        str, Parameter(help="'gemini', 'default', or a path to a graph JSON file.")
    ] = "gemini",
    plan_only: Annotated[
        bool, Parameter(help="Write and print the graph, then exit.", negative=False)
    ] = False,
    look_joints: Annotated[
        str | None,
        Parameter(help='Look pose as "shoulder_lift,elbow_flex,wrist_flex" in rad.'),
    ] = None,
    grasp_pixel: Annotated[
        str, Parameter(help='Where a graspable object sits in the image, as "across,down".')
    ] = "0.51,0.60",
    drop_pixel: Annotated[
        str, Parameter(help='Where the bowl centre sits when the fingertips are over it.')
    ] = "0.48,0.62",
    grasp_height: Annotated[float, Parameter(help="Tool height when closing, m.")] = 0.03,
    approach_height: Annotated[float, Parameter(help="Tool height for the fine line-up, m.")] = 0.07,
    trust_grasp: Annotated[
        bool,
        Parameter(help="Skip the in-gripper check after a grasp.", negative=False),
    ] = False,
    drop_extra_cm: Annotated[
        float, Parameter(help="Extra reach over the bowl before releasing, cm.")
    ] = 4.0,
    model: Annotated[str | None, Parameter(help="Gemini model ID.")] = None,
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
    max_steps: Annotated[int, Parameter(help="Executor step limit.")] = 60,
) -> int | None:
    load_environment()
    model = model or os.environ.get("GEMINI_MODEL") or "gemini-4-carbon"
    if graph == "gemini":
        if not any(os.environ.get(n, "").strip() for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY")):
            command_line.error_console.print("Set GEMINI_API_KEY, or pass --graph default.")
            return 2
        policy, source = await plan(GeminiPerception(model), task)
    elif graph == "default":
        policy, source = DEFAULT_PICK_GRAPH, "built-in default graph"
    else:
        policy = parse_graph(Path(graph).read_text())
        source = f"graph loaded from {graph}"
        problems = graph_problems(policy, PICK_CATALOG)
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

    from gap.vision import Sam3Detector
    from gap.wrist import LOOK_PITCH_RADIANS, WristPerception

    print("Loading SAM 3...", flush=True)
    vision = WristPerception(
        Sam3Detector(), bin_prompt=bin_prompt, ball_prompt=ball_prompt, debug_directory=run_directory
    )
    pitch = (
        tuple(float(v) for v in look_joints.split(",")) if look_joints else LOOK_PITCH_RADIANS
    )
    events = (run_directory / "events.jsonl").open("w")

    def record(event: dict[str, Any]) -> None:
        print_event(event)
        events.write(json.dumps(event) + "\n")
        events.flush()

    async with StationClient(server) as station:
        available = await station.camera_names()
        if camera not in available:
            command_line.error_console.print(
                f"No camera named {camera}. The station has: {', '.join(available) or 'none'}",
                markup=False,
            )
            return 2
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)
        async with station.holding_lease(task) as lease:
            moving_arm = lease.arm(arm_name)
            async with powered(arm, moving_arm):
                context = PickContext(
                    station=station,
                    arm=arm,
                    moving_arm=moving_arm,
                    vision=vision,
                    camera=camera,
                    look_pitch=pitch,  # type: ignore[arg-type]
                    grasp_pixel=fractions(grasp_pixel),
                    drop_pixel=fractions(drop_pixel),
                    grasp_height=grasp_height,
                    approach_height=approach_height,
                    trust_grasp=trust_grasp,
                    drop_extra_reach=drop_extra_cm / 100,
                    run_directory=run_directory,
                )
                outcome = await run_graph(
                    policy, PICK_CATALOG, context, max_steps=max_steps, on_event=record
                )
                if outcome.status == "fault":
                    print("Robot execution stopped after a fault or an uncertain outcome.")
    events.close()

    print(f"\nResult: {outcome.status} - {outcome.reason} ({outcome.steps} steps)")
    print(f"  tissues placed: {context.placed}, grasp attempts: {context.attempts}")
    (run_directory / "result.json").write_text(
        json.dumps(
            {
                "status": outcome.status,
                "reason": outcome.reason,
                "placed": context.placed,
                "attempts": context.attempts,
            },
            indent=2,
        )
    )
    print(f"Saved to {run_directory}", file=sys.stderr)
    return 0 if outcome.status == "success" else 1


if __name__ == "__main__":
    command_line()
