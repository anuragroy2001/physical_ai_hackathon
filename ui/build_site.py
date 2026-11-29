"""Build the static copy of the UI for GitHub Pages: the recorded runs in media/ and the 3D reconstruction page.

No server on Pages, so there is no live mode: the Sim and Real pages play the recorded runs (media/sim_rollout,
media/real_video) with their graphs, and the 3D page is copied as is. Paths become relative so the site works
under https://<owner>.github.io/<repo>/.

  out/index.html  real.html  recon.html      the three pages (tabs link to each other)
  out/static/                                 page code, styles and the 3D assets
  out/media/                                  only the runs the pages list (videos, harness frames)
  out/api/episodes-<sim|real>.json            the run lists
  out/api/episode-<sim|real>-<id>.json        each run: manifest, trace, video and frame URLs

  python ui/build_site.py              # writes ui/_site/
  python ui/build_site.py --out /tmp/site
Publish by committing the folder's contents to the gh-pages branch (see ui/README.md).
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

UI = Path(__file__).resolve().parent
REPO = UI.parent
STATIC = UI / "static"
sys.path.insert(0, str(UI))
import server  # noqa: E402  (episodes / episode: the same reading the live server does)

TEXT = {".html", ".js", ".css"}


def rewrite(text: str) -> str:
    """Absolute server paths -> paths relative to the site root (all pages sit at the root)."""
    text = text.replace('"/static/', '"static/').replace("'/static/", "'static/").replace("`/static/", "`static/")
    text = re.sub(r'href="/sim"', 'href="index.html"', text)
    text = re.sub(r'href="/real"', 'href="real.html"', text)
    text = re.sub(r'href="/recon"', 'href="recon.html"', text)
    return text


def page(src: Path, static_flag: bool) -> str:
    html = rewrite(src.read_text())
    if static_flag:  # app.js reads window.STATIC_SITE before anything else
        html = html.replace('<script src="static/app.js"></script>',
                            '<script>window.STATIC_SITE = true;</script>\n<script src="static/app.js"></script>')
    return html


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=UI / "_site")
    ap.add_argument("--media", type=Path, default=REPO / "media")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "api").mkdir(parents=True)

    for f in STATIC.rglob("*"):
        if f.is_file() and ".DS_Store" not in f.name:
            dst = out / "static" / f.relative_to(STATIC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix in TEXT:
                dst.write_text(rewrite(f.read_text()))
            else:
                shutil.copy2(f, dst)
    (out / "index.html").write_text(page(STATIC / "index.html", True))
    (out / "real.html").write_text(page(STATIC / "index.html", True))
    (out / "recon.html").write_text(page(STATIC / "recon.html", False))

    total = 0
    for kind in ("sim", "real"):
        listed = server.episodes(args.media, kind)
        (out / "api" / f"episodes-{kind}.json").write_text(json.dumps(listed))
        for summary in listed:
            e = server.episode(args.media, kind, summary["id"])
            if e is None:
                continue
            base = e["frames"].rsplit("/run/", 1)[0].lstrip("/")          # media/<kind dir>[/<id>]
            folder = args.media.parent / base
            for c in e.get("cameras", []):                                   # the videos
                src = folder / f"{c}.mp4"
                (out / base).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out / base / src.name)
                total += src.stat().st_size
            if (folder / "run").is_dir():                                    # harness frames for the corner view
                for f in (folder / "run").iterdir():
                    if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                        (out / base / "run").mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, out / base / "run" / f.name)
                        total += f.stat().st_size
            e["videos"] = {c: u.lstrip("/") for c, u in e["videos"].items()}
            e["frames"] = e["frames"].lstrip("/")
            (out / "api" / f"episode-{kind}-{summary['id']}.json").write_text(json.dumps(e, default=str))
            print(f"{kind}: {summary['id']}")
    (out / ".nojekyll").write_text("")  # serve files and folders as they are (no Jekyll)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"wrote {out}  ({size / 1e6:.1f} MB, media {total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
