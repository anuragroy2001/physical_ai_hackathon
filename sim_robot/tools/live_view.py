"""Live view of the sim: polls the station's cameras and serves an auto-refreshing page.

The MuJoCo fixture is headless; it renders a camera only when a client asks for a snapshot. This
asks for sim_ext, sim_wrist and sim_overview every --period seconds (read-only, no lease, so it runs
next to any harness) and serves them at http://127.0.0.1:<port>/ with the ground-truth scene state.

  uv run --project ../real_robot python tools/live_view.py      (from sim_robot/; then open http://127.0.0.1:8800/)
"""

import asyncio
import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cyclopts

SIM_ROBOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROBOT))
sys.path.insert(0, str(SIM_ROBOT / "scene"))
import episode  # noqa: E402

from hebbian_rua import StationClient  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>Tissue sim live</title>
<style>body{margin:0;background:#111;color:#ddd;font:13px system-ui;padding:8px}
.g{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0}img{width:min(46vw,640px);display:block;border:1px solid #333}
pre{white-space:pre-wrap;color:#9c9}</style>
<div class="g">%s</div><pre id="s"></pre>
<script>
setInterval(()=>{const t=Date.now();document.querySelectorAll('img').forEach(i=>i.src=i.dataset.src+'?'+t);
fetch('state.json?'+t).then(r=>r.text()).then(x=>document.getElementById('s').textContent=x).catch(()=>{})},%d);
</script>"""


async def poll(folder: Path, cameras: list[str], period: float) -> None:
    async with StationClient() as station:
        while True:
            for name in cameras:
                try:
                    data = bytes((await station.camera_jpeg(name)).jpeg)
                    tmp = folder / f".{name}.jpg"
                    tmp.write_bytes(data)
                    tmp.replace(folder / f"{name}.jpg")
                except Exception as error:  # station restarting etc.: keep the last frame
                    print(name, error, flush=True)
            try:
                t = episode.state()
                summary = {"balls_xyz_mm": [[round(a * 1000) for a in b] for b in t["balls"]],
                           "bowl_xyz_mm": [round(a * 1000) for a in t["bowl"]["centre"]],
                           "score": episode.score(), "jaw_angle_rad": round(t["jaw"]["angle"], 3), "sim_time_s": round(t["time"], 1)}
                (folder / "state.json").write_text(json.dumps(summary, indent=1))
            except Exception as error:
                (folder / "state.json").write_text(f"scene socket: {error}")
            await asyncio.sleep(period)


command_line = cyclopts.App()


@command_line.default
def main(*, port: int = 8800, period: float = 0.5, cameras: list[str] = ["sim_ext", "sim_wrist", "sim_overview"],
         folder: Path = Path("/tmp/hebbian-live")) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    figures = "".join(f'<figure><img data-src="{c}.jpg" src="{c}.jpg"><figcaption>{c}</figcaption></figure>' for c in cameras)
    (folder / "index.html").write_text(PAGE % (figures, int(period * 1000)))
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(SimpleHTTPRequestHandler, directory=str(folder)))
    server.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"live view: http://127.0.0.1:{port}/", flush=True)
    asyncio.run(poll(folder, cameras, period))


if __name__ == "__main__":
    command_line()
