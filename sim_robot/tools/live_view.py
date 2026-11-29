"""Live view of the sim: cameras, scene state and (when run through tools/agent_watch.py) what the agent is thinking.

The MuJoCo fixture is headless; it renders a camera only when a client asks for a snapshot. This asks for
sim_ext, sim_wrist and sim_overview every --period seconds (read-only, no lease, so it runs next to any harness)
and serves them at http://127.0.0.1:<port>/ with the ground-truth scene state. If an agent trace exists
(runs/agent_trace/latest.jsonl, written by tools/agent_watch.py), the page also shows the agent's status
("waiting for Gemini 37 s", "running action_sequence"), its latest thoughts and text, plan, notes, and recent
tool calls with their results.

  uv run --project ../real_robot python tools/live_view.py      (from sim_robot/; then open http://127.0.0.1:8800/)
"""

import asyncio
import json
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cyclopts

SIM_ROBOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROBOT))
sys.path.insert(0, str(SIM_ROBOT / "scene"))
import episode  # noqa: E402

from hebbian_rua import StationClient  # noqa: E402

TRACE = SIM_ROBOT / "runs" / "agent_trace" / "latest.jsonl"

PAGE = """<!doctype html><meta charset="utf-8"><title>Tissue sim live</title>
<style>
body{margin:0;background:#111;color:#ddd;font:13px/1.45 system-ui;padding:8px}
.wrap{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
.cams{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;flex:1 1 640px;min-width:0}
figure{margin:0}img{width:100%%;display:block;border:1px solid #333}figcaption{color:#888;font-size:12px}
.side{flex:0 1 460px;min-width:300px;display:flex;flex-direction:column;gap:8px}
.box{background:#1a1a1a;border:1px solid #333;border-radius:6px;padding:8px 10px}
.box h4{margin:0 0 4px;font-size:12px;color:#8ab;text-transform:uppercase;letter-spacing:.06em}
#status{font-size:16px;color:#fd8}.ev{border-top:1px solid #2a2a2a;padding:4px 0}
.thought{color:#c9b6ff}.text{color:#eee}.call{color:#8fd}.res{color:#aaa}.err{color:#f88}
pre{white-space:pre-wrap;margin:0;color:#9c9;font-size:12px}
</style>
<div class="wrap"><div class="cams">%s</div>
<div class="side">
 <div class="box"><h4>Agent</h4><div id="status">no agent trace yet (run tools/agent_watch.py)</div></div>
 <div class="box"><h4>Plan</h4><pre id="plan">-</pre></div>
 <div class="box"><h4>Notes</h4><pre id="notes">-</pre></div>
 <div class="box"><h4>Recent (newest first)</h4><div id="events"></div></div>
 <div class="box"><h4>Scene</h4><pre id="s"></pre></div>
</div></div>
<script>
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function tick(){const t=Date.now();document.querySelectorAll('img').forEach(i=>i.src=i.dataset.src+'?'+t);
fetch('state.json?'+t).then(r=>r.text()).then(x=>document.getElementById('s').textContent=x).catch(()=>{});
fetch('agent.json?'+t).then(r=>r.json()).then(a=>{if(!a)return;
 document.getElementById('status').textContent=a.status;
 document.getElementById('plan').textContent=a.plan?JSON.stringify(a.plan,null,1):'-';
 document.getElementById('notes').textContent=a.notes?a.notes.join('\\n'):'-';
 document.getElementById('events').innerHTML=a.events.map(e=>'<div class="ev"><span class="res">turn '+e.turn+' &middot; '+esc(e.ago)+'</span><br>'+
   e.items.map(i=>'<div class="'+i.cls+'">'+esc(i.text)+'</div>').join('')+'</div>').join('');}).catch(()=>{});}
setInterval(tick,%d);tick();
</script>"""


def agent_summary(now: float) -> dict | None:
    if not TRACE.exists():
        return None
    try:
        rows = [json.loads(line) for line in TRACE.read_text().splitlines() if line.strip()]
    except Exception:
        return None
    if not rows:
        return None
    last = rows[-1]
    since = now - last["t"]
    status = {
        "start": "starting",
        "model_request": f"waiting for Gemini: {since:.0f} s (turn {last['turn']})",
        "model_response": f"got Gemini's reply after {last.get('seconds', 0):.0f} s; acting",
        "tools_start": "running " + ", ".join(c["name"] for c in last.get("calls", [])) + f": {since:.0f} s",
        "tools_done": "tools done; sending the result to Gemini",
        "model_error": "Gemini error: " + str(last.get("error", "")),
        "end": "finished",
    }.get(last["event"], last["event"])
    plan = notes = None
    events = []
    for r in rows:
        if r["event"] == "tools_done":
            plan = r.get("plan") or plan
            notes = r.get("notes") or notes
    for r in reversed(rows[-40:]):
        items = []
        if r["event"] == "model_response":
            items.append({"cls": "res", "text": f"Gemini replied after {r.get('seconds', 0):.0f} s"})
            for s in r.get("steps", []):
                if s["type"] == "thought":
                    items.append({"cls": "thought", "text": "thinks: " + str(s.get("text", ""))})
                elif s["type"] == "text":
                    items.append({"cls": "text", "text": "says: " + str(s.get("text", ""))})
                elif s["type"] == "call":
                    items.append({"cls": "call", "text": f"calls {s.get('name')} {s.get('arguments', '')}"})
        elif r["event"] == "tools_done":
            for res in r.get("results", []):
                items.append({"cls": "err" if res.get("error") else "res", "text": f"{res.get('name')} -> {res.get('text', '')}"})
        elif r["event"] in ("model_error", "end", "start"):
            items.append({"cls": "err" if r["event"] == "model_error" else "res", "text": r["event"] + (": " + str(r.get("task") or r.get("error") or "") if r["event"] != "end" else "")})
        if items:
            events.append({"turn": r["turn"], "ago": f"{now - r['t']:.0f} s ago", "items": items})
        if len(events) >= 12:
            break
    return {"status": status, "plan": plan, "notes": notes, "events": events}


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
            tmp = folder / ".agent.json"
            tmp.write_text(json.dumps(agent_summary(time.time())))
            tmp.replace(folder / "agent.json")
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
