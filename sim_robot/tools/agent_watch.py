"""Run the team's official agent (real_robot/agent_quickstart.py) unchanged, and log what it thinks as it runs.

Same arguments as real_robot/scripts/agent.sh. The agent's own code is imported and run as is; this only wraps
two calls at runtime to write a trace:
  - each Gemini request (start time) and response: thought summaries, text, function calls, seconds waited.
    To get thought summaries it asks Gemini for them (generation_config thinking_summaries="auto"), which adds
    output tokens but not actions; --no-thought-summaries sends exactly what scripts/agent.sh sends.
  - each batch of robot tool calls: names and arguments, results, and the agent's current plan and notes
The trace goes to runs/agent_trace/<time>.jsonl (and runs/agent_trace/latest.jsonl points to it);
tools/live_view.py shows it next to the cameras, including "waiting for the model for N s".

  uv run --project ../real_robot python tools/agent_watch.py --camera sim_ext --camera sim_wrist "Put every ..."
  (model defaults to GEMINI_MODEL or gemini-4-carbon; the key comes from real_robot/.env)
"""

import contextvars
import functools
import json
import os
import sys
import time
from pathlib import Path

SIM_ROBOT = Path(__file__).resolve().parents[1]
REAL_ROBOT = SIM_ROBOT.parent / "real_robot"
TRACE_DIR = SIM_ROBOT / "runs" / "agent_trace"
# The SDK's subclass create() calls the base class's; log only the outermost call (11-29: every request was logged twice).
_IN_CREATE = contextvars.ContextVar("in_create", default=False)


class Trace:
    def __init__(self) -> None:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = TRACE_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self.file = self.path.open("a")
        latest = TRACE_DIR / "latest.jsonl"
        latest.unlink(missing_ok=True)
        latest.symlink_to(self.path.name)
        self.turn = 0

    def write(self, event: str, **fields) -> None:
        self.file.write(json.dumps({"t": round(time.time(), 2), "event": event, "turn": self.turn, **fields}, default=str) + "\n")
        self.file.flush()


def _short(value, limit=600):
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


def _steps(response) -> list[dict]:
    """Thought summaries, text and function calls from a Gemini Interactions response."""
    out = []
    for step in getattr(response, "steps", None) or []:
        kind = getattr(step, "type", None)
        data = step.model_dump(mode="json", exclude_none=True) if hasattr(step, "model_dump") else {}
        if kind == "thought":
            parts = [p.get("text", "") for p in (data.get("summary") or []) if isinstance(p, dict)]
            if parts:  # without a requested summary Gemini returns only an opaque signature
                out.append({"type": "thought", "text": _short("\n".join(parts), 2000)})
        elif kind == "model_output":
            for item in data.get("content") or []:
                if item.get("type") == "text":
                    out.append({"type": "text", "text": _short(item.get("text", ""), 2000)})
        elif kind == "function_call":
            out.append({"type": "call", "name": data.get("name"), "arguments": _short(data.get("arguments", {}))})
    return out


THOUGHT_SUMMARIES = True  # ask Gemini to return a summary of its thinking (adds output tokens; actions unchanged)


def install(trace: Trace) -> list[str]:
    """Wrap the two calls; best effort. The hooks reach into the official agent and into google-genai internals,
    which can change with either one's next version: a hook that no longer fits is skipped with a warning and the
    agent runs exactly as without it. Returns the hooks that are on."""
    import agent_quickstart as aq
    on: list[str] = []
    try:
        from google.genai._gaos import interactions as gi
        from google.genai._gaos import google_genai as gg
    except Exception as error:  # SDK layout changed
        print(f"agent_watch: Gemini trace off ({error!r})", file=sys.stderr)
        gi = gg = None

    def wrap_create(cls):
        original = cls.__dict__.get("create")
        if original is None:
            return

        @functools.wraps(original)
        async def create(self, *args, **kwargs):
            if _IN_CREATE.get():
                return await original(self, *args, **kwargs)
            token = _IN_CREATE.set(True)
            try:
                return await _logged(self, *args, **kwargs)
            finally:
                _IN_CREATE.reset(token)

        async def _logged(self, *args, **kwargs):
            if THOUGHT_SUMMARIES:
                config = dict(kwargs.get("generation_config") or {})
                config.setdefault("thinking_summaries", "auto")
                kwargs["generation_config"] = config
            trace.turn += 1
            trace.write("model_request", model=str(kwargs.get("model")))
            t0 = time.time()
            try:
                response = await original(self, *args, **kwargs)
            except Exception as error:
                trace.write("model_error", seconds=round(time.time() - t0, 1), error=_short(repr(error)))
                raise
            usage = getattr(response, "usage", None)
            trace.write("model_response", seconds=round(time.time() - t0, 1), steps=_steps(response),
                        usage=usage.model_dump(mode="json", exclude_none=True) if hasattr(usage, "model_dump") else None)
            return response

        setattr(cls, "create", create)

    if gi is not None:
        for cls in (getattr(gi, "AsyncInteractions", None), getattr(gg, "AsyncGeminiNextGenInteractions", None)):
            if cls is not None and "create" in cls.__dict__:
                wrap_create(cls)
                on.append(f"gemini:{cls.__name__}")
        if not any(h.startswith("gemini") for h in on):
            print("agent_watch: Gemini trace off (no AsyncInteractions.create found)", file=sys.stderr)

    tools_cls = getattr(aq, "AgentRobotTools", None)
    if tools_cls is None or not hasattr(tools_cls, "execute"):
        print("agent_watch: tool trace off (agent_quickstart has no AgentRobotTools.execute)", file=sys.stderr)
        return on
    original_execute = tools_cls.execute

    @functools.wraps(original_execute)
    async def execute(self, calls, *args, **kwargs):
        try:
            trace.write("tools_start", calls=[{"name": getattr(c, "name", "?"), "arguments": _short(getattr(c, "arguments", {}))} for c in calls])
        except Exception:
            pass
        t0 = time.time()
        results = await original_execute(self, calls, *args, **kwargs)
        try:
            plan = getattr(self, "plan", None)
            notes = getattr(self, "notes", None)
            trace.write("tools_done", seconds=round(time.time() - t0, 1),
                        results=[{"name": getattr(getattr(r, "call", None), "name", "?"), "error": bool(getattr(r, "is_error", False)),
                                  "text": _short(getattr(r, "text", "") or "", 400)} for r in results],
                        plan=plan.model_dump(mode="json") if hasattr(plan, "model_dump") else plan,
                        notes=list(notes) if notes else None)
        except Exception as error:  # never let tracing break the run
            print(f"agent_watch: could not log tool results ({error!r})", file=sys.stderr)
        return results

    tools_cls.execute = execute
    on.append("tools")
    return on


def main() -> None:
    sys.path.insert(0, str(REAL_ROBOT))
    os.chdir(REAL_ROBOT)
    try:
        from dotenv import load_dotenv
        load_dotenv(REAL_ROBOT / ".env")
    except ImportError:
        pass
    trace = Trace()
    hooks = install(trace)
    print(f"agent_watch: hooks on: {', '.join(hooks) or 'none (running the agent without a trace)'}", file=sys.stderr, flush=True)
    import agent_quickstart as aq
    global THOUGHT_SUMMARIES
    argv = sys.argv[1:]
    if "--no-thought-summaries" in argv:  # run exactly like scripts/agent.sh
        THOUGHT_SUMMARIES = False
        argv.remove("--no-thought-summaries")
    if "--provider" not in argv:
        argv = ["--provider", "gemini"] + argv
    if "--model" not in argv:
        argv = ["--model", os.environ.get("GEMINI_MODEL", "gemini-4-carbon")] + argv
    task = next((a for a in reversed(argv) if not a.startswith("--")), "")
    trace.write("start", argv=argv, task=task)
    print(f"agent trace: {trace.path}", file=sys.stderr, flush=True)
    try:
        aq.command_line(argv)
    finally:
        trace.write("end")


if __name__ == "__main__":
    main()
