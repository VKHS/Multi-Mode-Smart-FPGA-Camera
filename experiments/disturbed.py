"""The real test pictures with computed disturbances: what does each mode stand, and what does the adaptive mode do about it?

    python experiments/disturbed.py                              # all networks, an hour on two cores; results/synthetic_disturbed.{json,csv}
    python experiments/disturbed.py mnist_sturdy --only noise "out of focus"     # one of weights/*.npz, some disturbances; all other results stay
    python experiments/disturbed.py cifar10 --pictures 500       # a quick look; fewer than 2,000 pictures go to build/ and not to results/

One thing changes at a time, in known steps from "not at all" to "ruined". The pictures and their labels are real, the disturbance is synthetic, so the results
carry data = "synthetic disturbance". Lengths are given for a picture of 32 pixels and grow with it for Tiny ImageNet. The networks were not trained for any of
this, apart from the small shifts and mirrored pictures of chapter 4. The exception is mnist_sturdy, which has seen the first four disturbances in training.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import data
from camnet.clocks import frame_clocks
from camnet.engine import Engine
from camnet.integers import Network
from camnet.nets import MODES, tagged
from camnet.synthetic import keys_of, normal, stimuli
from experiments.synthetic import LIMIT, interval


def warp(x, ys, xs):
    """Pictures [n, s, s, c] of floats at the places (ys, xs) [s, s] in pixels, between the pixels linearly, outside of the picture its rim."""
    s = x.shape[1]
    ys, xs = np.clip(ys, 0, s - 1), np.clip(xs, 0, s - 1)
    y0, x0 = np.minimum(ys.astype(int), s - 2), np.minimum(xs.astype(int), s - 2)
    fy, fx = (ys - y0)[None, ..., None].astype(np.float32), (xs - x0)[None, ..., None].astype(np.float32)
    return (x[:, y0, x0] * (1 - fy) + x[:, y0 + 1, x0] * fy) * (1 - fx) + (x[:, y0, x0 + 1] * (1 - fy) + x[:, y0 + 1, x0 + 1] * fy) * fx


def turned(x, degrees):
    s, a = x.shape[1], math.radians(degrees)
    y, u = np.mgrid[:s, :s] - (s - 1) / 2
    return warp(x, y * math.cos(a) + u * math.sin(a) + (s - 1) / 2, u * math.cos(a) - y * math.sin(a) + (s - 1) / 2)


def smaller(x, size):
    """The object at `size` times its size in the middle; around it the rim of the picture goes on. A pixel is the mean of the area that it covers, as behind a lens."""
    s = x.shape[1]
    edges, left = (np.arange(s + 1) - s / 2) / size + s / 2, np.arange(s, dtype=float)
    right = left + 1
    left[0], right[-1] = -np.inf, np.inf
    w = (np.clip(np.minimum(edges[1:, None], right[None]) - np.maximum(edges[:-1, None], left[None]), 0, None) * size).astype(np.float32)
    return np.einsum("lk,nikc->nilc", w, np.einsum("ij,njkc->nikc", w, x, optimize=True), optimize=True)


def both_ways(f):
    """Half of the pictures in one direction, half in the other."""
    def g(x, v):
        out = np.empty_like(x)
        out[0::2], out[1::2] = f(x[0::2], v), f(x[1::2], -v)
        return out
    return g


def moved(x, pixels):
    """In eight directions, by whole pixels: a shift between two pixels would blur the picture as well."""
    s, out = x.shape[1], np.empty_like(x)
    d, at = round(pixels * s / 32), np.arange(s)
    e = round(0.7071 * d)
    for k, (dy, dx) in enumerate(((0, d), (0, -d), (d, 0), (-d, 0), (e, e), (e, -e), (-e, e), (-e, -e))):
        out[k::8] = x[k::8][:, np.clip(at + dy, 0, s - 1)][:, :, np.clip(at + dx, 0, s - 1)]
    return out


def blurred(x, sigma):
    if sigma == 0:
        return x
    sigma = sigma * x.shape[1] / 32
    r = max(1, int(3 * sigma + 0.5))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w = (w / w.sum()).astype(np.float32)
    for axis in (1, 2):
        p = np.pad(x, [(r, r) if a == axis else (0, 0) for a in range(4)], mode="edge")
        x = sum(v * np.take(p, np.arange(k, k + x.shape[axis]), axis) for k, v in enumerate(w))
    return x


def noisy(x, sigma):
    if sigma == 0:
        return x
    n = normal(keys_of(np.arange(len(x))), x[0].size).reshape(x.shape).astype(np.float32) / 4096
    return x + sigma * n


def covered(x, share):
    """A grey square, another place for every picture. share: of the side of the picture."""
    s, side = x.shape[1], round(share * x.shape[1])
    if side == 0:
        return x
    k = np.arange(len(x))
    top, left = (k * 7) % (s - side + 1), (k * 13) % (s - side + 1)
    at = np.arange(s)
    hole = ((at[None] >= top[:, None]) & (at[None] < top[:, None] + side))[:, :, None] & ((at[None] >= left[:, None]) & (at[None] < left[:, None] + side))[:, None]
    return np.where(hole[..., None], np.float32(128), x)


def shadow(x, depth):
    """A slope of light from one side to the other: full on one side, 1 - depth on the other."""
    s = x.shape[1]
    slope = (1 - depth * np.arange(s) / (s - 1)).astype(np.float32)
    out = x * slope[None, None, :, None]
    out[1::2] = x[1::2] * slope[::-1][None, None, :, None]
    return out


def flat(x, contrast):
    middle = x.mean((1, 2, 3), keepdims=True)
    return middle + contrast * (x - middle)


# name: (what is on the axis, function, levels from "not at all" to "ruined")
DISTURBANCES = {
    "less light": ("brightness, %", lambda x, v: x * v / 100, (100, 70, 50, 35, 25, 18, 12, 8)),
    "less contrast": ("contrast, %", lambda x, v: flat(x, v / 100), (100, 70, 50, 35, 25, 18, 12, 8)),
    "noise": ("noise, grey levels", noisy, (0, 8, 16, 24, 32, 48, 64, 96)),
    "out of focus": ("blur, pixels of 32", blurred, (0, 0.5, 0.75, 1, 1.25, 1.5, 2, 3)),
    "off the middle": ("shift, pixels of 32", moved, (0, 1, 2, 3, 4, 6, 8, 11)),
    "turned": ("angle, degrees", both_ways(turned), (0, 5, 10, 15, 20, 30, 45, 60)),
    "farther away": ("size, %", lambda x, v: smaller(x, v / 100), (100, 90, 80, 70, 60, 50, 40, 30)),
    "partly covered": ("side of the square, %", lambda x, v: covered(x, v / 100), (0, 10, 20, 30, 40, 50, 60, 70)),
    "half in shadow": ("shadow, %", lambda x, v: shadow(x, v / 100), (0, 25, 50, 70, 80, 90, 95, 100)),
}


NETWORKS = [*tagged("real"), "mnist_sturdy"]


def disturb(x, name, level):
    """Pictures of bytes -> pictures of bytes."""
    f = DISTURBANCES[name][1]
    return np.clip(np.rint(np.concatenate([f(x[i:i + 512].astype(np.float32), level) for i in range(0, len(x), 512)])), 0, 255).astype(np.uint8)


# who has the last word after a second look: function (probabilities of the fast mode, of the accurate mode) -> probabilities
RULES = {
    "auto": lambda p, q: q,                                             # the accurate network, whatever the first one said
    "auto, the surer one": lambda p, q: np.where((q.max(1) >= p.max(1))[:, None], q, p),
    "auto, both together": lambda p, q: (p + q) / 2,
}


class Camera:
    """The modes of one network, as in pynq/smartcam.py, on many pictures at once."""

    def __init__(self, name):
        self.net = Network.load(name)
        self.engine, self.modes = Engine(self.net), MODES[self.net.task]
        self.clocks = {m: frame_clocks(self.net.profiles[n])[0] for m, n in self.modes.items()}

    def __call__(self, x):
        p = {}
        for m, name in self.modes.items():
            z = self.engine(name, data.resize(x, self.net.profiles[name].size)) * self.net.logit[name]
            z = np.exp(z - z.max(1, keepdims=True))
            p[m] = z / z.sum(1, keepdims=True)
        out = {m: (q.argmax(1), q.max(1), np.full(len(x), float(self.clocks[m]))) for m, q in p.items()}
        again = p["fast"].max(1) < LIMIT
        for rule, f in RULES.items():
            q = np.where(again[:, None], f(p["fast"], p["accurate"]), p["fast"])
            out[rule] = q.argmax(1), q.max(1), self.clocks["fast"] + again * float(self.clocks["accurate"])
        return out


def study(network, n, names):
    cam, rows = Camera(network), []
    d = data.load(cam.net.task, "test")
    x, y = d.x_test[:n], d.y_test[:n]
    for name in names:
        for level in DISTURBANCES[name][2]:
            for mode, (a, c, t) in cam(disturb(x, name, level)).items():
                hit = int((a == y).sum())
                lo, hi = interval(hit, len(y))
                rows.append(dict(network=network, disturbance=name, level=level, mode=mode, pictures=len(y), right=hit, accuracy=hit / len(y), low=lo, high=hi, confidence=float(c.mean()),
                                 sure=float((c >= LIMIT).mean()), sure_and_wrong=float(((c >= LIMIT) & (a != y)).mean()), clocks=float(t.mean())))
    # pictures with nothing in them: what does the network say, and how sure is it?
    empty = {k: v for k, v in stimuli(x.shape[1], x.shape[3]).items() if k in ("black", "white", "middle grey", "checks", "lines across", "lines upright", "slope", "noise")}
    said = cam(np.stack(list(empty.values())))
    nothing = {k: {m: [d.classes[a[i]], round(float(c[i]), 3)] for m, (a, c, _) in said.items()} for i, k in enumerate(empty)}
    return rows, nothing


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("networks", nargs="*", default=NETWORKS)
    ap.add_argument("--pictures", type=int, default=2000)
    ap.add_argument("--only", nargs="+", choices=list(DISTURBANCES), default=list(DISTURBANCES))
    a = ap.parse_args()
    rows, nothing, t = {}, {}, time.time()
    for network in a.networks:
        r, nothing[network] = study(network, a.pictures, a.only)
        rows[network] = r
        at = lambda name, level, mode: next(100 * v["accuracy"] for v in r if (v["disturbance"], v["level"], v["mode"]) == (name, level, mode))
        shown = (*MODES["mnist"], *RULES)
        print(f"{network}, {time.time() - t:.0f} s: undisturbed " + ", ".join(f"{m} {at(a.only[0], DISTURBANCES[a.only[0]][2][0], m):.1f}" for m in shown), flush=True)
        for name in a.only:
            levels = DISTURBANCES[name][2]
            print(f"    {name:15s} at {levels[4]:>4}: " + ", ".join(f"{m} {at(name, levels[4], m):.1f}" for m in shown), flush=True)
    file = ROOT / ("results" if a.pictures >= 2000 else "build") / "synthetic_disturbed.json"
    file.parent.mkdir(exist_ok=True)
    old = json.loads(file.read_text()) if file.exists() else dict(nothing={}, rows=[])
    nothing = {n: nothing.get(n) or old["nothing"].get(n) for n in NETWORKS if n in nothing or n in old["nothing"]}
    known = {}
    for r in [*old["rows"], *(r for n in rows.values() for r in n)]:                                  # what is new takes the place of what was there
        known[r["network"], r["disturbance"], r["level"], r["mode"]] = r
    lines = [r for n in NETWORKS for name in DISTURBANCES for r in known.values() if (r["network"], r["disturbance"]) == (n, name)]
    file.write_text(json.dumps(dict(data="synthetic disturbance", pictures=a.pictures, limit=LIMIT, nothing=nothing, rows=lines), indent=1) + "\n")
    with open(file.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(lines[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.5f}" if isinstance(v, float) and k != "level" else v for k, v in r.items()} for r in lines)
    print(f"{sum(q['pictures'] for r in rows.values() for q in r if q['mode'] == 'fast'):,} disturbed pictures, {time.time() - t:.0f} s")
    return rows


if __name__ == "__main__":
    main()
