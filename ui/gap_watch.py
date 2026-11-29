"""Run a graph-as-policy harness unchanged and log what it does, step by step, for the UI (ui/server.py).

Works with any script built on real_robot/gap: pick_gap.py, sort_table.py, or a wrapper such as the sim's
SAM 3 adapter. The script runs exactly as it would on its own; this only adds hooks when the gap modules are
imported, and every hook is best effort (a hook that no longer fits is skipped with a warning).

What gets logged (one JSON object per line, ui/runs/<time>.jsonl, ui/runs/latest.jsonl points to it):
  gemini_request / gemini_response   each Gemini call: seconds, thought summary, reply text (the planned graph)
  graph                              the policy graph the executor walks, with each skill's description
  step_start / step_end / end        each node: skill, params, outcome, detail, seconds
  action                             look, turn, reach, lower, lift, gripper moves inside a step
  frame                              a camera frame the harness took (file name in the run directory)
  detect                             SAM 3 results on that frame: boxes, scores, share of the frame
  servo                              the visual servo's own trace (where the object is, how far off target)
  run_directory / result             where the harness saves frames, and how it ended

  cd real_robot   # or the folder the harness normally runs from
  uv run python ../ui/gap_watch.py pick_gap.py "Put every tissue in the bowl."
  uv run python ../ui/gap_watch.py path/to/your_wrapper.py --camera sim_wrist ...   (e.g. a SAM 3 adapter for the sim)

Options before the script: --no-thoughts (send Gemini exactly what the harness sends), --trace PATH.
"""

import contextvars
import dataclasses
import functools
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys
import time
from pathlib import Path

UI = Path(__file__).resolve().parent
RUNS = UI / "runs"
THOUGHTS = True
_depth = contextvars.ContextVar("gap_watch_depth", default=0)
_step = {"n": 0, "node": None}


class Trace:
    def __init__(self, path: Path | None = None) -> None:
        RUNS.mkdir(parents=True, exist_ok=True)
        self.path = path or RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self.file = self.path.open("a")
        if path is None:
            latest = RUNS / "latest.jsonl"
            latest.unlink(missing_ok=True)
            latest.symlink_to(self.path.name)

    def __call__(self, event: str, **fields) -> None:
        row = {"t": round(time.time(), 3), "event": event, "step": _step["n"], **fields}
        self.file.write(json.dumps(row, default=str) + "\n")
        self.file.flush()


trace: Trace


def _warn(what: str, error: Exception) -> None:
    print(f"gap_watch: {what} hook off ({error!r})", file=sys.stderr)


def _short(text, limit=4000):
    text = text if isinstance(text, str) else json.dumps(text, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


# ---------------------------------------------------------------- Gemini

def hook_gemini() -> None:
    try:
        from google.genai import models, types
    except Exception as error:
        return _warn("Gemini", error)
    original = models.AsyncModels.generate_content

    @functools.wraps(original)
    async def generate_content(self, *args, **kwargs):
        contents = kwargs.get("contents")
        prompt = next((c for c in reversed(contents or []) if isinstance(c, str)), "")
        kind = "plan" if "control policy for a robot arm" in prompt else "ask"
        images = sum(1 for c in contents or [] if not isinstance(c, str))
        if THOUGHTS:
            config = kwargs.get("config")
            try:
                if config is None:
                    config = types.GenerateContentConfig()
                if getattr(config, "thinking_config", None) is None:
                    config = config.model_copy(update={"thinking_config": types.ThinkingConfig(include_thoughts=True)})
                kwargs["config"] = config
            except Exception as error:
                _warn("Gemini thoughts", error)
        trace("gemini_request", kind=kind, model=str(kwargs.get("model")), images=images,
              rejected_before="previous graph was rejected" in prompt, prompt=_short(prompt, 6000))
        t0 = time.time()
        try:
            response = await original(self, *args, **kwargs)
        except Exception as error:
            trace("gemini_error", kind=kind, seconds=round(time.time() - t0, 2), error=_short(repr(error), 600))
            raise
        thoughts, text = [], []
        try:
            for part in response.candidates[0].content.parts or []:
                if getattr(part, "text", None):
                    (thoughts if getattr(part, "thought", False) else text).append(part.text)
        except Exception:
            text = [getattr(response, "text", "") or ""]
        usage = getattr(response, "usage_metadata", None)
        trace("gemini_response", kind=kind, seconds=round(time.time() - t0, 2), thought="\n".join(thoughts),
              text=_short("".join(text), 12000),
              usage=usage.model_dump(exclude_none=True) if hasattr(usage, "model_dump") else None)
        return response

    models.AsyncModels.generate_content = generate_content


# ---------------------------------------------------------------- arm

def hook_arm() -> None:
    try:
        from hebbian_rua.client.station_client import LeasedArm
    except Exception as error:
        return _warn("gripper", error)
    original = LeasedArm.set_gripper

    @functools.wraps(original)
    async def set_gripper(self, opening, *args, **kwargs):
        result = await original(self, opening, *args, **kwargs)
        trace("action", kind="gripper", value=float(opening), what="close the gripper" if opening < 0.5 else "open the gripper",
              ok=bool(getattr(result, "completed", True)), detail=_short(getattr(result, "detail", "") or "", 300))
        return result

    LeasedArm.set_gripper = set_gripper


# ---------------------------------------------------------------- gap modules

def _wrap_action(cls, name: str, describe) -> None:
    original = getattr(cls, name, None)
    if original is None:
        return

    @functools.wraps(original)
    async def wrapper(self, *args, **kwargs):
        token = _depth.set(_depth.get() + 1)
        t0 = time.time()
        try:
            result = await original(self, *args, **kwargs)
        finally:
            _depth.reset(token)
        if _depth.get() == 0:  # log the outermost move only: look() calls go(), reach() calls slide()
            try:
                trace("action", kind=name, what=describe(*args, result=result), seconds=round(time.time() - t0, 2))
            except Exception:
                pass
        return result

    setattr(cls, name, wrapper)


def _cm(v) -> str:
    return f"{float(v) * 100:+.1f} cm"


def patch_pickplace(module) -> None:
    ctx = getattr(module, "PickContext", None)
    if ctx is not None:
        _wrap_action(ctx, "look", lambda h, result=None: f"hold the look pose, heading {float(h) + 0.0:+.0f} deg".replace("-0 ", "+0 "))
        _wrap_action(ctx, "turn", lambda d, result=None: f"turn the base {float(d):+.1f} deg")
        _wrap_action(ctx, "reach", lambda m, result=None: f"reach {_cm(m)} along the heading"
                     + (f" (went {_cm(result)})" if isinstance(result, float) else ""))
        _wrap_action(ctx, "lower_to", lambda h, result=None: f"bring the tool to {float(h) * 100:.1f} cm above the table"
                     + (f" (reached {float(result) * 100:.1f} cm)" if isinstance(result, float) else ""))
        _wrap_action(ctx, "go", lambda j, result=None: "move to joints " + ", ".join(f"{v:+.2f}" for v in j))

        original_frame = ctx.frame

        @functools.wraps(original_frame)
        async def frame(self, label, *args, **kwargs):
            image = await original_frame(self, label, *args, **kwargs)
            name = f"{self.frames:03d}-{label}.jpg" if getattr(self, "run_directory", None) else None
            trace("frame", label=label, file=name, size=list(image.size))
            return image

        ctx.frame = frame
        original_init = ctx.__init__

        @functools.wraps(original_init)
        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if getattr(self, "run_directory", None) is not None:
                trace("run_directory", path=str(Path(self.run_directory).resolve()), camera=getattr(self, "camera", None))

        ctx.__init__ = __init__
    if hasattr(module, "trace"):
        original_trace = module.trace

        def servo_trace(message: str) -> None:
            trace("servo", text=message.strip())
            original_trace(message)

        module.trace = servo_trace


def _detections(found, image) -> list[dict]:
    area = image.width * image.height
    out = []
    for d in found or []:
        try:
            out.append({"score": round(float(d.score), 3), "box": [round(float(v), 1) for v in d.box],
                        "share": round(float(d.area) / area, 4)})
        except Exception:
            pass
    return out


def _watch_detector(perception) -> None:
    """Log every raw SAM 3 call (before the harness filters by size or score), with its time."""
    detector = getattr(perception, "_detector", None)
    if detector is None or getattr(detector, "_gap_watched", False):
        return
    original = detector.detect

    def detect(image, prompt, threshold=None):
        t0 = time.time()
        found = original(image, prompt, threshold)
        try:
            vision = sys.modules.get("gap.vision")
            limits = {k: getattr(vision, n, None) for k, n in (("ball_max_share", "BALL_MAX_IMAGE_SHARE"),
                      ("ball_score", "BALL_SCORE_THRESHOLD"), ("bin_score", "BIN_SCORE_THRESHOLD"))}
            trace("detect", prompt=prompt, threshold=threshold, seconds=round(time.time() - t0, 2),
                  size=[image.width, image.height], found=_detections(found, image), limits=limits)
        except Exception:
            pass
        return found

    detector.detect = detect
    try:
        detector._gap_watched = True
    except Exception:
        pass


def _wrap_init(cls) -> None:
    original = cls.__dict__.get("__init__")
    if original is None:
        return

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        _watch_detector(self)

    cls.__init__ = __init__


def patch_vision(module) -> None:
    if hasattr(module, "LocalPerception"):
        _wrap_init(module.LocalPerception)
    trace("limits", ball_max_share=getattr(module, "BALL_MAX_IMAGE_SHARE", None),
          ball_score=getattr(module, "BALL_SCORE_THRESHOLD", None), bin_score=getattr(module, "BIN_SCORE_THRESHOLD", None))


def patch_wrist(module) -> None:
    if hasattr(module, "WristPerception"):
        _wrap_init(module.WristPerception)
        prompts = {k: v for k, v in vars(module).items() if k.isupper() and isinstance(v, (int, float, tuple))}
        trace("wrist_settings", **{k: v for k, v in prompts.items() if not k.startswith("_")})


def patch_graph(module) -> None:
    original = module.run_graph

    @functools.wraps(original)
    async def run_graph(graph, catalog, context, *, max_steps=60, on_event=lambda e: None):
        try:
            trace("graph", graph=graph.model_dump(mode="json"), max_steps=max_steps,
                  skills={n: {"description": s.description, "outcomes": list(s.outcomes)} for n, s in catalog.items()})
        except Exception as error:
            _warn("graph", error)

        def wrap(skill):
            @functools.wraps(skill.run)
            async def run(ctx, params):
                _step["n"] += 1
                node = _step["node"]
                trace("step_start", node=node, skill=skill.name, params=params.model_dump(mode="json"))
                return await skill.run(ctx, params)
            return dataclasses.replace(skill, run=run)

        watched = {n: wrap(s) for n, s in catalog.items()}
        # the executor does not say which node it is on before running it; follow the graph ourselves
        _step["node"] = graph.start

        def sink(event):
            trace("end" if "end" in event else "step_end", **{k: v for k, v in event.items() if k != "step"})
            if "next" in event:
                _step["node"] = event["next"]
            on_event(event)

        outcome = await original(graph, watched, context, max_steps=max_steps, on_event=sink)
        trace("result", status=outcome.status, reason=outcome.reason, steps=outcome.steps,
              placed=getattr(context, "placed", None), attempts=getattr(context, "attempts", None))
        return outcome

    module.run_graph = run_graph


PATCHES = {"gap.graph": patch_graph, "gap.pickplace": patch_pickplace, "gap.vision": patch_vision,
           "gap.wrist": patch_wrist}


class _Hook(importlib.abc.MetaPathFinder):
    """Apply PATCHES right after a gap module is executed, before anything does `from gap.x import y`."""

    def find_spec(self, name, path, target=None):
        if name not in PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader_exec = spec.loader.exec_module

        def exec_module(module):
            loader_exec(module)
            try:
                PATCHES[name](module)
            except Exception as error:
                _warn(name, error)

        spec.loader.exec_module = exec_module
        return spec


def main() -> None:
    global trace, THOUGHTS
    argv = sys.argv[1:]
    path = None
    while argv and argv[0].startswith("--"):
        flag = argv.pop(0)
        if flag == "--no-thoughts":
            THOUGHTS = False
        elif flag == "--trace":
            path = Path(argv.pop(0)).resolve()
        else:
            sys.exit(f"gap_watch: unknown option {flag} (options go before the script)")
    if not argv:
        sys.exit(__doc__)
    script = Path(argv[0]).resolve()
    trace = Trace(path)
    print(f"gap_watch: trace {trace.path}", file=sys.stderr, flush=True)
    task = next((a for a in reversed(argv[1:]) if not a.startswith("-")), "")
    trace("start", script=str(script), argv=argv[1:], task=task, cwd=os.getcwd(),
          station=os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792").rstrip("/"))
    already = [m for m in PATCHES if m in sys.modules]
    if already:
        print(f"gap_watch: already imported, not hooked: {already}", file=sys.stderr)
    sys.meta_path.insert(0, _Hook())
    hook_gemini()
    hook_arm()
    sys.argv = [str(script), *argv[1:]]
    sys.path.insert(0, str(script.parent))
    code = 0
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exit_:
        code = exit_.code if isinstance(exit_.code, int) else (0 if exit_.code is None else 1)
    finally:
        trace("exit", code=code)
    sys.exit(code)


if __name__ == "__main__":
    main()
