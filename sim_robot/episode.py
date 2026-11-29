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


def reset(bowl: list[float], balls: list[list[float]], work_directory: Path = WORK_DIRECTORY) -> dict:
    """Place the bowl and these balls (x, y in metres); extra balls in the scene are parked off the table."""
    return request({"op": "reset", "bowl": bowl, "balls": balls}, work_directory)


def reset_random(seed: int | None = None, balls: int = 3, work_directory: Path = WORK_DIRECTORY) -> dict:
    """Random layout the SO-101 can actually solve, sized from the scene's own objects.
    Bowl: x 0.18-0.24, |y| <= 0.04. A drop has to clear the rim (6.4 cm for the SAM 3D bowl, the tissue hangs
    ~2.6 cm below the tool point), which takes a gripper tilted 30-60 deg, reachable only within ~5 cm of the
    base's centreline (sim scan 11-29). Tissues: straight-down reach band x 0.15-0.24, |y| <= 0.12, clear of
    the bowl and of each other by their own size."""
    rng = random.Random(seed)
    st = state(work_directory)
    bowl_r = st["bowl"]["radius"] + 0.01
    ball_r = st.get("ball_radius", 0.015)
    while True:
        bowl = [rng.uniform(0.18, 0.24), rng.uniform(-0.04, 0.04)]
        pts: list[list[float]] = []
        for _ in range(400):
            p = [rng.uniform(0.15, 0.24), rng.uniform(-0.12, 0.12)]
            if math.dist(p, bowl) > bowl_r + ball_r + 0.01 and all(math.dist(p, q) > 2 * ball_r + 0.01 for q in pts):
                pts.append(p)
            if len(pts) == balls:
                reset(bowl, pts, work_directory)
                return {"bowl": bowl, "balls": pts}
        if balls > 1 and ball_r > 0.035:
            balls -= 1  # real-size tissues: not every count fits in the reach band beside a 14 cm bowl


def score(work_directory: Path = WORK_DIRECTORY) -> dict:
    t = state(work_directory)
    bx, by, _ = t["bowl"]["centre"]
    on_table = [b for b in t["balls"] if abs(b[0]) < 0.6 and abs(b[1]) < 0.6]
    return {"in_bowl": sum(math.dist(b[:2], (bx, by)) < t["bowl"]["radius"] for b in on_table), "balls": len(on_table)}
