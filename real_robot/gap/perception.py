"""What the policy sees: Gemini writes the graph and judges camera frames.

`GeminiPerception` is the real thing. `ScriptedPerception` returns canned answers so
the graph, executor and motion can be exercised without a model or a real scene.
"""

from collections import deque
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError


class BinEstimate(BaseModel):
    model_config = ConfigDict(extra="ignore")
    visible: bool
    # World yaw from the robot base to the bin: 0 is straight ahead, positive is left.
    heading_degrees: float = 0.0
    distance_m: float = 0.0
    note: str = ""


class GraspCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")
    holding: bool
    note: str = ""


class Landing(BaseModel):
    model_config = ConfigDict(extra="ignore")
    verdict: Literal["in", "short", "long", "left", "right", "unclear"]
    # Where the ball came to rest relative to the bin, as the robot sees it:
    # positive range is beyond the bin, positive lateral is to the robot's left.
    range_error_cm: float | None = None
    lateral_error_cm: float | None = None
    # Measured distances from the arm, when perception is calibrated to the table.
    landing_distance_m: float | None = None
    bin_distance_m: float | None = None
    # How far left (+) of the bin the ball lies, as an angle seen from the arm.
    bearing_error_degrees: float | None = None
    note: str = ""


class Verification(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ball_in_bin: bool
    note: str = ""


class PerceptionError(Exception):
    """The model could not be reached or did not give a usable answer."""


class Perception(Protocol):
    async def plan_graph(
        self, instruction: str, catalog: str, feedback: str | None = None
    ) -> str | None: ...

    async def locate_bin(self, image: bytes) -> BinEstimate: ...

    async def check_grasp(self, image: bytes) -> GraspCheck: ...

    async def judge_landing(self, before: bytes, after: bytes) -> Landing: ...

    async def verify_in_bin(self, image: bytes) -> Verification: ...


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
{rules}"""

THROW_RULES = """\
- Loops are how you retry. Every loop must be able to exit: adjust_aim counts throws
  and returns "exhausted" at its limit, so a throwing loop must pass through it.
- The gripper holds one ball, so load a ball before every throw.
- A judgement from one frame can be wrong. Reach a success end only after an
  independent verify_in_bin confirms it.
"""

LOCATE_PROMPT = """\
This camera frame shows a robot arm's workspace. Find the bin (the open container the
robot should throw a ball into).

{camera_note}

Estimate the bin opening's centre relative to the robot's base:
- heading_degrees: direction from the base to the bin. 0 is straight ahead of the
  robot, positive is to the robot's left, negative to its right.
- distance_m: horizontal distance from the base to the bin centre. The arm is about
  0.4 m long when fully stretched; use it as a scale.

Reply with JSON only:
{{"visible": true|false, "heading_degrees": number, "distance_m": number, "note": "<one sentence>"}}
Set visible to false if you cannot see a bin.
"""

GRASP_PROMPT = """\
This frame is from a camera mounted on a robot gripper, looking along its fingers.
Is a crumpled tissue ball held between the fingers right now?

Reply with JSON only: {"holding": true|false, "note": "<one sentence>"}
"""

LANDING_PROMPT = """\
A robot arm just threw one crumpled tissue ball at a bin. The first image was taken
just before the throw and the second after the ball came to rest. Balls from earlier
throws may be lying around: compare the two images to find the ball that is new.

{camera_note}

Judge where the new ball ended up relative to the bin, from the robot's point of view
(the robot throws away from its base):
- "in": the new ball is inside the bin.
- "short": it stopped between the robot and the bin. "long": it went past the bin.
- "left" / "right": it is mainly to the robot's left / right of the bin.
- "unclear": you cannot find a new ball.
Also estimate the miss in centimetres, using the bin's size as a scale:
- range_error_cm: positive if beyond the bin, negative if short of it.
- lateral_error_cm: positive if to the robot's left of the bin, negative if right.

Reply with JSON only:
{{"verdict": "in"|"short"|"long"|"left"|"right"|"unclear", "range_error_cm": number|null, "lateral_error_cm": number|null, "note": "<one sentence>"}}
"""

VERIFY_PROMPT = """\
This camera frame shows a bin in a robot's workspace. Look only at the inside of the
bin. Is there at least one crumpled tissue ball inside it?

{camera_note}

Reply with JSON only: {{"ball_in_bin": true|false, "note": "<one sentence>"}}
Answer false if you cannot see inside the bin.
"""


class GeminiPerception:
    def __init__(self, model: str, camera_note: str = "") -> None:
        from google import genai

        self._client = genai.Client().aio
        self._model = model
        self._camera_note = (
            f"About the camera: {camera_note}" if camera_note else ""
        )

    async def _generate(self, prompt: str, images: list[bytes]) -> str:
        from google.genai import errors, types

        parts: list[object] = [
            types.Part.from_bytes(data=image, mime_type="image/jpeg") for image in images
        ]
        try:
            response = await self._client.models.generate_content(
                model=self._model,
                contents=[*parts, prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
        except errors.APIError as error:
            raise PerceptionError(f"Gemini request failed: {error}") from error
        return response.text or ""

    async def _ask[Answer: BaseModel](
        self, prompt: str, images: list[bytes], answer: type[Answer]
    ) -> Answer:
        text = await self._generate(prompt, images)
        try:
            return answer.model_validate_json(_unfenced(text))
        except ValidationError as error:
            # One retry with the validation error; a second failure is the caller's.
            retry = f"{prompt}\nYour last reply was not valid:\n{error}\nReply again."
            text = await self._generate(retry, images)
            try:
                return answer.model_validate_json(_unfenced(text))
            except ValidationError as second:
                raise PerceptionError(f"Gemini's reply was not usable: {second}") from second

    async def plan_graph(
        self,
        instruction: str,
        catalog: str,
        feedback: str | None = None,
        rules: str = THROW_RULES,
    ) -> str | None:
        prompt = PLANNER_PROMPT.format(instruction=instruction, catalog=catalog, rules=rules)
        if feedback:
            prompt += f"\nYour previous graph was rejected:\n{feedback}\nFix it.\n"
        return await self._generate(prompt, [])

    async def locate_bin(self, image: bytes) -> BinEstimate:
        prompt = LOCATE_PROMPT.format(camera_note=self._camera_note)
        return await self._ask(prompt, [image], BinEstimate)

    async def check_grasp(self, image: bytes) -> GraspCheck:
        return await self._ask(GRASP_PROMPT, [image], GraspCheck)

    async def judge_landing(self, before: bytes, after: bytes) -> Landing:
        prompt = LANDING_PROMPT.format(camera_note=self._camera_note)
        return await self._ask(prompt, [before, after], Landing)

    async def verify_in_bin(self, image: bytes) -> Verification:
        prompt = VERIFY_PROMPT.format(camera_note=self._camera_note)
        return await self._ask(prompt, [image], Verification)


def _unfenced(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    return stripped


SCRIPTED_ERRORS_CM: dict[str, tuple[float | None, float | None]] = {
    "in": (0.0, 0.0),
    "short": (-12.0, 0.0),
    "long": (10.0, 0.0),
    "left": (0.0, 8.0),
    "right": (0.0, -8.0),
    "unclear": (None, None),
}


class ScriptedPerception:
    """Canned answers for dry runs: no model, no real scene."""

    def __init__(
        self,
        landings: list[str],
        *,
        heading_degrees: float = 0.0,
        distance_m: float = 0.45,
    ) -> None:
        unknown = sorted(set(landings) - set(SCRIPTED_ERRORS_CM))
        if unknown:
            raise ValueError(f"Unknown scripted landing(s): {', '.join(unknown)}")
        self._landings = deque(landings)
        self._bin = BinEstimate(
            visible=True,
            heading_degrees=heading_degrees,
            distance_m=distance_m,
            note="scripted",
        )
        self._last = "unclear"

    async def plan_graph(
        self, instruction: str, catalog: str, feedback: str | None = None
    ) -> str | None:
        return None

    async def locate_bin(self, image: bytes) -> BinEstimate:
        return self._bin

    async def check_grasp(self, image: bytes) -> GraspCheck:
        return GraspCheck(holding=True, note="scripted")

    async def judge_landing(self, before: bytes, after: bytes) -> Landing:
        self._last = self._landings.popleft() if self._landings else "unclear"
        range_error, lateral_error = SCRIPTED_ERRORS_CM[self._last]
        return Landing.model_validate(
            {
                "verdict": self._last,
                "range_error_cm": range_error,
                "lateral_error_cm": lateral_error,
                "note": "scripted",
            }
        )

    async def verify_in_bin(self, image: bytes) -> Verification:
        return Verification(ball_in_bin=self._last == "in", note="scripted")
