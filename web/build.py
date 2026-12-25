"""Puts the page together: the files of web/, the networks, the placed chip and what else it reads, in one folder that any web server can show.

    python web/build.py                       # build/site
    python web/build.py --serve               # and look at it: http://localhost:8000
"""
import argparse
import functools
import http.server
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet.data import CLASSES, TITLES
from camnet.nets import MODES, NETS, TASKS

SHOWN = ("mnist", "fashion", "cifar10", "tinyimagenet")


def tables():
    """What web/camera.js has to know about the networks: camnet/nets.py as JSON."""
    names = dict(CLASSES, tinyimagenet=(ROOT / "weights" / "tinyimagenet_classes.txt").read_text().split("\n")[:200])
    tasks = {t: dict(title=TITLES[t], net=v["net"], colours=v["colours"], sizes=v["sizes"], modes=MODES[t], names=list(names[t])) for t, v in TASKS.items() if t in MODES and t in TITLES}
    return dict(nets={k: NETS[k] for k in ("S", "M", "L")}, tasks=tasks)


def build(out):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in sorted((ROOT / "web").iterdir()):
        if f.suffix in (".html", ".js", ".css", ".wasm", ".woff2", ".svg", ".png", ".jpg", ".npz", ".txt"):
            shutil.copy(f, out)
    for t in SHOWN:
        shutil.copy(ROOT / "weights" / f"{t}.npz", out)
    if (ROOT / "weights" / "mine.npz").exists():                                    # own classes, in a fork: docs/17-your-classes.md
        shutil.copy(ROOT / "weights" / "mine.npz", out)
    z = np.load(ROOT / "results" / "overlay_cells_multi.npz")                       # place and part of every cell in overlay/smartcam.bit
    np.savez_compressed(out / "chip.npz", cells=z["cells"], chip=z["chip"])
    shutil.copy(ROOT / "pynq" / "smoke.npz", out)
    own = (out / "mine.npz").exists()
    (out / "networks.json").write_text(json.dumps(dict(tables(), own=own), separators=(",", ":")))
    return sum(f.stat().st_size for f in out.iterdir())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT / "build" / "site")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"{a.folder}: {build(a.folder) / 1e6:.1f} MB")
    if a.serve:
        print(f"http://localhost:{a.port}   (stop: Ctrl-C)")
        http.server.ThreadingHTTPServer(("", a.port), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(a.folder))).serve_forever()


if __name__ == "__main__":
    main()
