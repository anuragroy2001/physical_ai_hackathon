"""Sim-only episode hooks for ANY harness: reset the tissue scene, score it from ground truth.

The robot side needs no adapter: the sim is a RUA station, the same API as the real arm. These two
calls are the only sim-specific part, over the scene socket (<work_dir>/scene.ctl.sock, JSON lines).
stdlib only, so a harness in any environment can import it (or speak the socket protocol directly).

    import sys; sys.path.insert(0, "<repo>/sim_robot")   # then: import episode
    from episode import reset_random, reset, score
    layout = reset_random(seed=3, balls=3)      # {"bowl": [x, y], "balls": [[x, y], ...]}
    ... run the harness against the station ...
    print(score())                              # {"in_bowl": 2, "balls": 3}
"""

import json
import os
import math
import random
import socket
from pathlib import Path

WORK_DIRECTORY = Path(os.environ.get("HEBBIAN_SIM_DIR", "/tmp/hebbian-station"))  # station --work-directory


def request(message: dict, work_directory: Path = WORK_DIRECTORY) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(str(work_directory / "scene.ctl.sock"))
        with s.makefile("rwb") as stream:
            stream.write(json.dumps(message).encode() + b"\n")
            stream.flush()
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def state(work_directory: Path = WORK_DIRECTORY) -> dict:
    """Ground truth: ball and bowl positions, jaw, contacts, external-camera model."""
    return request({"op": "state"}, work_directory)


def reset(bowl: list[float], balls: list[list[float]], work_directory: Path = WORK_DIRECTORY, *,
          bowl_2: list[float] | None = None, blocks: list[list[float]] | None = None) -> dict:
    """Place the bowl and these balls (x, y in metres); extra balls in the scene are parked off the table.
    Two-bowl scenes: bowl_2 and blocks likewise (unlisted ones parked)."""
    return request({"op": "reset", "bowl": bowl, "balls": balls, "bowl_2": bowl_2, "blocks": blocks or []},
                   work_directory)


TASK_FILE = Path(__file__).resolve().parent / "scene" / "task.json"


def reset_random(seed: int | None = None, balls: int = 3, work_directory: Path = WORK_DIRECTORY) -> dict:
    """Random layout from scene/task.json ('layout'), sized from the scene's own objects: bowl and tissues inside
    the ranges, tissues clear of the bowl and of each other by their own size plus 'clearance'. If the requested
    number of tissues does not fit (real-size tissues beside a 14 cm bowl), fewer are placed."""
    rng = random.Random(seed)
    lay = json.loads(TASK_FILE.read_text())["layout"]
    st = state(work_directory)
    bowl_r = st["bowl"]["radius"] + lay["clearance"]
    ball_r = st.get("ball_radius", 0.015)
    while True:
        bowl = [rng.uniform(*lay["bowl_x"]), rng.uniform(*lay["bowl_y"])]
        pts: list[list[float]] = []
        for _ in range(400):
            p = [rng.uniform(*lay["tissue_x"]), rng.uniform(*lay["tissue_y"])]
            if math.dist(p, bowl) > bowl_r + ball_r + lay["clearance"] and all(
                    math.dist(p, q) > 2 * ball_r + lay["clearance"] for q in pts):
                pts.append(p)
            if len(pts) == balls:
                reset(bowl, pts, work_directory)
                return {"bowl": bowl, "balls": pts}
        if balls > 1:
            balls -= 1


def _polar(rng: random.Random, spec: dict) -> list[float]:
    r, h = rng.uniform(*spec["r"]), math.radians(rng.uniform(*spec["heading"]))
    return [r * math.cos(h), r * math.sin(h)]


def reset_sort(seed: int | None = None, tissues: int = 2, blocks: int = 1,
               work_directory: Path = WORK_DIRECTORY) -> dict:
    """Random two-bowl layout from scene/task.json ('layout_two_bowls'): the tissue bowl and bowl_2 on either side,
    tissues and blocks between them, all clear of each other by their own sizes plus 'clearance'. Needs a scene
    started with --bowl-2-model and --blocks."""
    rng = random.Random(seed)
    lay = json.loads(TASK_FILE.read_text())["layout_two_bowls"]
    st = state(work_directory)
    if st.get("bowl_2") is None:
        raise RuntimeError("this scene has no bowl_2: start it with --bowl-2-model metal --blocks 1")
    c = lay["clearance"]
    ball_r = st.get("ball_radius", 0.015)
    block_r = max(st["block_size_m"][:2]) / 2 * math.sqrt(2) if st.get("block_size_m") else 0.03
    for _ in range(1000):
        bowl, bowl_2 = _polar(rng, lay["bowl"]), _polar(rng, lay["bowl_2"])
        placed: list[tuple[list[float], float]] = [(bowl, st["bowl"]["radius"]), (bowl_2, st["bowl_2"]["radius"])]
        if math.dist(bowl, bowl_2) < placed[0][1] + placed[1][1] + c:
            continue
        items = []
        keepout = lay.get("keepout", [])
        for r in [ball_r] * tissues + [block_r] * blocks:
            for _ in range(300):
                p = _polar(rng, lay["items"])
                if any(k["x"][0] - r < p[0] < k["x"][1] + r and k["y"][0] - r < p[1] < k["y"][1] + r for k in keepout):
                    continue
                if all(math.dist(p, q) > r + qr + c for q, qr in placed):
                    placed.append((p, r))
                    items.append(p)
                    break
        if len(items) == tissues + blocks:
            out = {"bowl": bowl, "balls": items[:tissues], "bowl_2": bowl_2, "blocks": items[tissues:]}
            reset(bowl, out["balls"], work_directory, bowl_2=bowl_2, blocks=out["blocks"])
            return out
    raise RuntimeError("no layout fits: fewer items, or widen layout_two_bowls in scene/task.json")


def score(work_directory: Path = WORK_DIRECTORY) -> dict:
    """Tissues in the bowl; in two-bowl scenes also blocks in bowl_2 and anything in the wrong bowl."""
    t = state(work_directory)

    def inside(p, b):
        return b is not None and math.dist(p[:2], b["centre"][:2]) < b["radius"]

    on_table = [b for b in t["balls"] if abs(b[0]) < 0.6 and abs(b[1]) < 0.6]
    out = {"in_bowl": sum(inside(b, t["bowl"]) for b in on_table), "balls": len(on_table)}
    if t.get("bowl_2") is not None:
        blocks = [b for b in t.get("blocks", []) if abs(b[0]) < 0.6 and abs(b[1]) < 0.6]
        out.update(blocks_in_bowl_2=sum(inside(b, t["bowl_2"]) for b in blocks), blocks=len(blocks),
                   wrong_bowl=sum(inside(b, t["bowl_2"]) for b in on_table) + sum(inside(b, t["bowl"]) for b in blocks))
    return out
