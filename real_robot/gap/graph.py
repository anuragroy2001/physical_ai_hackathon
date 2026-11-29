"""The policy graph: its schema, validation against a skill catalog, and the executor.

A graph is a set of named nodes. A skill node runs one local skill and names the
next node for each outcome that skill can return. An end node stops the run. The
executor never consults a model between nodes; a skill may call one internally.
"""

import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError


class SkillNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill: str
    params: dict[str, Any] = {}
    on: dict[str, str]


class EndNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    end: Literal["success", "failure"]
    reason: str = ""


class PolicyGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: str
    nodes: dict[str, SkillNode | EndNode]


@dataclass(frozen=True)
class SkillResult:
    outcome: str
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class SkillFault(Exception):
    """The robot faulted or a motion's outcome is uncertain; the run must stop."""


@dataclass(frozen=True)
class Skill[Context]:
    name: str
    description: str
    outcomes: tuple[str, ...]
    params: type[BaseModel]
    run: Callable[[Context, Any], Awaitable[SkillResult]]


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def describe_catalog(catalog: Mapping[str, Skill[Any]]) -> str:
    """The skill list as the planner sees it."""
    lines = []
    for skill in catalog.values():
        properties = skill.params.model_json_schema().get("properties", {})
        params = (
            json.dumps(
                {
                    name: {
                        key: value
                        for key, value in schema.items()
                        if key in ("type", "default", "minimum", "maximum", "description")
                    }
                    for name, schema in properties.items()
                }
            )
            if properties
            else "none"
        )
        lines.append(
            f"- {skill.name}: {skill.description}\n"
            f"  params: {params}\n"
            f"  outcomes: {', '.join(skill.outcomes)}"
        )
    return "\n".join(lines)


def parse_graph(text: str) -> PolicyGraph:
    """Parse a model's JSON reply, tolerating a Markdown code fence around it."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    return PolicyGraph.model_validate_json(stripped)


def graph_problems(graph: PolicyGraph, catalog: Mapping[str, Skill[Any]]) -> list[str]:
    """Everything that would stop the executor from walking this graph to an end."""
    problems: list[str] = []
    if graph.start not in graph.nodes:
        problems.append(f"start names an unknown node {graph.start!r}")
    for node_id, node in graph.nodes.items():
        if isinstance(node, EndNode):
            continue
        skill = catalog.get(node.skill)
        if skill is None:
            problems.append(f"{node_id}: unknown skill {node.skill!r}")
            continue
        try:
            skill.params.model_validate(node.params)
        except ValidationError as error:
            problems.append(f"{node_id}: invalid params for {node.skill}: {error}")
        missing = sorted(set(skill.outcomes) - set(node.on))
        extra = sorted(set(node.on) - set(skill.outcomes))
        if missing:
            problems.append(f"{node_id}: no edge for outcome(s) {', '.join(missing)}")
        if extra:
            problems.append(
                f"{node_id}: {node.skill} never returns outcome(s) {', '.join(extra)}"
            )
        for outcome, target in node.on.items():
            if target not in graph.nodes:
                problems.append(f"{node_id}: {outcome} leads to unknown node {target!r}")
    if problems:
        return problems

    def successors(node_id: str) -> list[str]:
        node = graph.nodes[node_id]
        return [] if isinstance(node, EndNode) else list(node.on.values())

    reachable: set[str] = set()
    frontier = [graph.start]
    while frontier:
        node_id = frontier.pop()
        if node_id not in reachable:
            reachable.add(node_id)
            frontier.extend(successors(node_id))
    if not any(
        isinstance(graph.nodes[node_id], EndNode) and graph.nodes[node_id].end == "success"
        for node_id in reachable
    ):
        problems.append("no success end is reachable from the start node")
    # A reachable node that cannot reach any end would trap the executor in a loop.
    can_end = {
        node_id for node_id, node in graph.nodes.items() if isinstance(node, EndNode)
    }
    changed = True
    while changed:
        changed = False
        for node_id in graph.nodes:
            if node_id not in can_end and any(
                target in can_end for target in successors(node_id)
            ):
                can_end.add(node_id)
                changed = True
    for node_id in sorted(reachable - can_end):
        problems.append(f"{node_id}: no path from here reaches an end node")
    return problems


def to_mermaid(graph: PolicyGraph) -> str:
    lines = ["flowchart TD"]
    for node_id, node in graph.nodes.items():
        if isinstance(node, EndNode):
            lines.append(f'  {node_id}(["{node.end}: {node.reason or node_id}"])')
        else:
            params = ", ".join(f"{name}={value}" for name, value in node.params.items())
            label = node.skill + (f"<br/>{params}" if params else "")
            lines.append(f'  {node_id}["{label}"]')
    for node_id, node in graph.nodes.items():
        if isinstance(node, SkillNode):
            for outcome, target in node.on.items():
                lines.append(f"  {node_id} -- {outcome} --> {target}")
    lines.append(f"  start(( )) --> {graph.start}")
    return "\n".join(lines)


@dataclass(frozen=True)
class RunOutcome:
    status: Literal["success", "failure", "fault", "step_limit"]
    reason: str
    steps: int


type EventSink = Callable[[dict[str, Any]], None]


async def run_graph[Context](
    graph: PolicyGraph,
    catalog: Mapping[str, Skill[Context]],
    context: Context,
    *,
    max_steps: int = 60,
    on_event: EventSink = lambda event: None,
) -> RunOutcome:
    """Walk the graph from its start node until an end node, a fault or the step limit."""
    problems = graph_problems(graph, catalog)
    if problems:
        raise ValueError("Refusing an invalid graph: " + "; ".join(problems))
    node_id = graph.start
    for step in range(1, max_steps + 1):
        node = graph.nodes[node_id]
        if isinstance(node, EndNode):
            on_event({"step": step, "node": node_id, "end": node.end, "reason": node.reason})
            return RunOutcome(node.end, node.reason or node_id, step - 1)
        skill = catalog[node.skill]
        started = time.monotonic()
        try:
            result = await skill.run(context, skill.params.model_validate(node.params))
        except SkillFault as fault:
            on_event({"step": step, "node": node_id, "skill": node.skill, "fault": str(fault)})
            return RunOutcome("fault", f"{node_id}: {fault}", step)
        if result.outcome not in node.on:
            raise RuntimeError(
                f"{node.skill} returned undeclared outcome {result.outcome!r}"
            )
        next_id = node.on[result.outcome]
        on_event(
            {
                "step": step,
                "node": node_id,
                "skill": node.skill,
                "params": node.params,
                "outcome": result.outcome,
                "detail": result.detail,
                "data": result.data,
                "seconds": round(time.monotonic() - started, 2),
                "next": next_id,
            }
        )
        node_id = next_id
    return RunOutcome("step_limit", f"stopped after {max_steps} steps", max_steps)
