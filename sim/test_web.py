"""The camera in the browser against the reference: web/engine.wasm and web/camera.js have to give the numbers of camnet/ and of ps/, all of them.

    python sim/test_web.py                    # needs Node.js, version 18 or newer; no dataset, no browser

Python makes the pictures and the right answers, web/test.mjs asks the JavaScript version and compares: sums and maps of every profile of every network, the
way from a frame to the picture of a network, the clocks of the chip. A network that JavaScript has taught comes back and has to work here.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "web"), str(ROOT / "pynq")]
from build import tables
from camnet import data, teach
from camnet.clocks import frame_clocks
from camnet.integers import Network, run
from camnet.synthetic import stimuli

NETWORKS = ("mnist", "fashion", "cifar10", "tinyimagenet", "shapes", "cifar10_w4")
OUT = ROOT / "build" / "web"


def frames(rng):
    """Frames of a camera [h, w, 4]: noise, smooth light, a dark room, a digit on paper, and sizes that do not divide."""
    out = []
    for k, (h, w) in enumerate(((480, 640), (241, 322), (97, 131), (720, 404), (360, 360), (66, 64))):
        y, x = np.mgrid[0:h, 0:w] / max(h, w)
        f = np.stack([200 * x + 30, 160 * y + 60, 255 * (1 - x) * (1 - y)], 2) * (0.2 if k == 1 else 1) + rng.normal(0, 6, (h, w, 3))
        if k in (0, 4):                                                       # ink on paper with a shadow
            f = 210 - 60 * x[..., None] + rng.normal(0, 3, (h, w, 1)) * np.ones(3)
            cy, cx, r = h * (0.4 + 0.1 * k / 4), w * 0.45, h / 5
            ring = np.abs(np.hypot(np.arange(h)[:, None] - cy, np.arange(w)[None] - cx) - r) < h / 40
            f[ring] = (40, 45, 60)
        out.append(np.dstack([np.clip(f, 0, 255), np.full((h, w), 255)]).astype(np.uint8))
    return out


def gain_for(frame):
    """What pynq/camera.py does with a dark frame, as a number."""
    from camera import brighten

    return int(getattr(brighten(frame), "gain", 256))


def reference():
    rng, arrays, jobs, clocks = np.random.default_rng(16), {}, [], {}
    for name in NETWORKS:
        net = Network.load(name)
        clocks[name] = {p: dict(total=frame_clocks(v)[0], rows=[r["clocks"] for r in frame_clocks(v)[1]]) for p, v in net.profiles.items()}
        for p, v in net.profiles.items():
            s = list(stimuli(v.size, net.colours).values())
            x = np.stack([s[i] for i in rng.choice(len(s), 6, replace=False)] + [rng.integers(0, 256, (v.size, v.size, net.colours)).astype(np.uint8) for _ in range(2)])
            trace, key = [], f"{name}.{p}"
            arrays[key + ".x"], arrays[key + ".sums"] = x, run(net, p, x, trace).astype(np.int32)
            arrays[key + ".maps"] = np.concatenate([m[-1:].reshape(-1) for m in trace[1::2]]).astype(np.uint8)            # of the last picture, after every layer
            jobs.append(key)
    frame_jobs = []
    for i, f in enumerate(frames(rng)):
        arrays[f"frame{i}"], rgb = f, f[:, :, :3]
        arrays[f"frame{i}.digit"], arrays[f"frame{i}.garment"] = data.cut_out(rgb, True), data.cut_out(rgb, False)
        for size, colours, gain in ((16, 1, 256), (32, 3, 256), (24, 3, 700), (64, 3, 256), (32, 1, 300)):
            arrays[f"frame{i}.{size}.{colours}.{gain}"] = data.prepare(rgb, size, colours, gain)
        frame_jobs.append(dict(name=f"frame{i}", gain=gain_for(rgb)))
    shots, y, names = lesson(rng)
    arrays["lesson.frames"], arrays["lesson.y"] = shots, y.astype(np.int32)
    for m, s in teach.Eyes(Network.load("tinyimagenet"))(shots[..., :3]).items():
        arrays[f"lesson.{m}"] = s
    return arrays, dict(networks=NETWORKS, jobs=jobs, clocks=clocks, frames=frame_jobs, tables=tables(), lesson=dict(names=names))


def lesson(rng, each=24):
    """Three things in front of a camera, made by hand: a ball, a box and a striped cloth, in many colours, places and sizes."""
    out, y, (h, w) = [], [], (120, 160)
    v, u = np.mgrid[0:h, 0:w]
    for k in range(3 * each):
        what, ground, ink = k % 3, rng.uniform(40, 220, 3), rng.uniform(40, 220, 3)
        cy, cx, r = rng.uniform(40, 80), rng.uniform(55, 105), rng.uniform(18, 34)
        shape = (np.hypot(v - cy, u - cx) < r, np.maximum(abs(v - cy), abs(u - cx)) < r, (np.maximum(abs(v - cy), abs(u - cx)) < 1.5 * r) & ((u + v) // 7 % 2 == 0))[what]
        f = np.where(shape[..., None], ink, ground) * (1 - 0.3 * u / w)[..., None] + rng.normal(0, 5, (h, w, 3))
        out.append(np.dstack([np.clip(f, 0, 255), np.full((h, w), 255)]).astype(np.uint8))
        y.append(what)
    return np.stack(out), np.array(y), ["ball", "box", "striped cloth"]


def back():
    """The network that JavaScript has taught: Python reads the file, the reference and the simulated chip give its sums, and Python's own lesson with the
    same pictures ends in nearly the same network."""
    from smartcam import SmartCamera, open_board

    z, said = np.load(OUT / "reference.npz"), json.loads((OUT / "mine.json").read_text())
    net, shots, y = Network.load(OUT / "mine.npz"), z["lesson.frames"][..., :3], z["lesson.y"]
    net.check()
    os.environ["SMARTCAM_SIMULATE"] = "1"
    cam, wrong, n = SmartCamera(open_board(), nets={"mine": net}), 0, 0
    for m, answers in said["answers"].items():
        x = np.stack([data.prepare(f, net.profiles[net.about["modes"][m]].size, 3, data.daylight(f)) for f in shots])
        right = np.array([a["sums"] for a in answers])
        wrong, n = wrong + int((run(net, net.about["modes"][m], x) != right).sum()), n + right.size
        for i in range(0, len(shots), 9):                                      # the chip is slow in a simulation: some of the pictures
            a = cam.select(mode=m)(x[i])
            wrong, n = wrong + int((cam.logic.run("mine", cam.profile, x[i])[0] != right[i]).sum()) + (abs(a.confidence - answers[i]["confidence"]) > 1e-9), n + right.shape[1] + 1
    own, exam = teach.learn(Network.load("tinyimagenet"), {m: z[f"lesson.{m}"] for m in said["answers"]}, y, net.about["names"])
    apart = int(np.abs(own.fc.astype(int) - net.fc).max())
    print(f"the taught network in Python and in the simulated chip: {n:,} numbers compared, {wrong} wrong; weights at most {apart} step apart from those of a lesson in Python; "
          f"exam: {100 * said['exam']['accurate']:.0f} % in JavaScript, {100 * exam['accurate']:.0f} % in Python")
    return wrong == 0 and apart <= 2 and all(abs(exam[m] - said["exam"][m]) < 0.05 for m in exam)


def main(wasm=ROOT / "web" / "engine.wasm"):
    node = shutil.which("node")
    if not node:
        print("Node.js is missing")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    arrays, about = reference()
    np.savez_compressed(OUT / "reference.npz", **arrays)
    (OUT / "reference.json").write_text(json.dumps(about))
    if subprocess.run([node, str(ROOT / "web" / "test.mjs"), str(wasm), str(OUT)], cwd=ROOT).returncode:
        return 1
    return not back()


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:2])))
