"""The synthetic dataset "shapes": how good are the modes compared with the best that is possible, and how honest is their confidence?

    python experiments/synthetic.py                       # six minutes on two cores; results/synthetic_*.{json,csv}
    python experiments/synthetic.py --pictures 200        # a quick look, nothing is written
    python experiments/synthetic.py --check               # everything, and the answers have to be those in results/synthetic_pictures.csv
    python experiments/synthetic.py --rounding build/train/shapes_float.pt       # needs PyTorch: what do the integers lose where a picture is faint?

The generator knows the truth, so three questions can be asked that no real dataset answers:

    limit        how often is the best possible observer right (camnet/synthetic.py: Observer)? What is missing up to 100 % is not the fault of a network
    truth        with which probability is the answer of a mode right, picture by picture? The network only claims a confidence, the observer knows
    one factor   contrast, size, place or angle change, and everything else stays the same, down to the noise of every pixel

All answers come from the C++ engine, the integers of the chip. Clocks are those of the 100 MHz design (camnet/clocks.py).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import data
from camnet.clocks import frame_clocks
from camnet.engine import Engine
from camnet.integers import WEIGHTS, Network
from camnet.nets import MODES
from camnet.synthetic import AREAS, KINDS, REACH, SIGMAS, Observer, shapes, with_noise

STORED = ROOT / "results" / "synthetic_pictures.csv"
LIMIT = 0.8                                                           # below this confidence the adaptive mode asks a second time, as in pynq/smartcam.py
SIGMA = 16                                                            # grey levels of noise in the sweeps
STEPS = (4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 27, 32, 38, 45, 64, 91)        # contrast in grey levels, -12 ... 15 dB above the noise


def decibel(ratio):
    return 20 * np.log10(ratio)


def interval(right, n, z=1.96):
    """95 % interval of a share (Wilson)."""
    p, d = right / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(middle - half), float(middle + half)


class Modes:
    """The four modes and the adaptive one on the same pictures: answer, confidence and clocks of every picture."""

    def __init__(self, net):
        self.net, self.engine, self.names = net, Engine(net), MODES["shapes"]
        self.clocks = {m: frame_clocks(net.profiles[n])[0] for m, n in self.names.items()}

    def profile(self, name, x):
        z = self.engine(name, data.resize(x, self.net.profiles[name].size)) * self.net.logit[name]
        p = np.exp(z - z.max(1, keepdims=True))
        return p.argmax(1), p.max(1) / p.sum(1)

    def __call__(self, x):
        out = {m: (*self.profile(n, x), np.full(len(x), self.clocks[m])) for m, n in self.names.items()}
        (a, c, t), (a2, c2, t2) = out["fast"], out["accurate"]
        again = c < LIMIT
        out["auto"] = np.where(again, a2, a), np.where(again, c2, c), t + again * t2
        return out


class Study:
    def __init__(self, net, pictures):
        self.modes, self.n, self.rows = Modes(net), pictures, []
        self.best = {32: Observer(32), 16: Observer(16)}

    def add(self, sweep, value, x, y, answers, limits=None):
        """One line per mode and condition; limits: {name: posterior} of the observers."""
        for mode, (a, c, t) in answers.items():
            hit = int((a == y).sum())
            lo, hi = interval(hit, len(y))
            self.rows.append(dict(sweep=sweep, value=value, observer=mode, pictures=len(y), right=hit, accuracy=hit / len(y), low=lo, high=hi, confidence=float(c.mean()),
                                  sure=float((c >= LIMIT).mean()), clocks=float(t.mean())))
        for name, p in (limits or {}).items():
            hit = int((p.argmax(1) == y).sum())
            lo, hi = interval(hit, len(y))
            self.rows.append(dict(sweep=sweep, value=value, observer=name, pictures=len(y), right=hit, accuracy=hit / len(y), low=lo, high=hi, confidence=float(p.max(1).mean()),
                                  sure=float((p.max(1) >= LIMIT).mean()), clocks=""))

    def limits(self, x, how):
        return {f"best, {s} pixels": o.posterior(data.resize(x, s), how) for s, o in self.best.items()}


def standard(s, file=None):
    """The test set of the dataset: every profile by counting and by the truth, and one line per picture for a table."""
    n = 10000 if s.n >= 1000 else 10 * s.n
    x, y, how = shapes(n, "test")
    answers, limits = s.modes(x), s.limits(x, how)
    s.add("standard", "", x, y, answers, limits)
    truth, coarse = limits["best, 32 pixels"], limits["best, 16 pixels"]
    at = np.arange(n)
    out = dict(pictures=n, profiles={}, modes={}, best={k: dict(accuracy=float((p.argmax(1) == y).mean()), promised=float(p.max(1).mean())) for k, p in limits.items()})
    for name in s.modes.net.profiles:
        a, c = s.modes.profile(name, x)
        out["profiles"][name] = dict(counted=float((a == y).mean()), true=float(truth[at, a].mean()), confidence=float(c.mean()))
    out["known"] = truth.max(1).mean().item()
    for mode, (a, c, t) in answers.items():
        p = truth[at, a]                                                                          # the probability that this answer is right, given the picture
        k = np.clip((c * 10).astype(int), 0, 9)
        bins = [dict(confidence=float(c[k == b].mean()), truth=float(p[k == b].mean()), counted=float((a == y)[k == b].mean()), pictures=int((k == b).sum())) for b in range(10) if (k == b).any()]
        out["modes"][mode] = dict(counted=float((a == y).mean()), counted_error=float(np.sqrt(((a == y).mean() * (1 - (a == y).mean())) / n)), true=float(p.mean()), true_error=float(p.std() / np.sqrt(n)),
                                  confidence=float(c.mean()), bins=bins, distance=float(np.abs(c - p).mean()), clocks=float(t.mean()))
    # what the second looks of the adaptive mode are spent on
    (a1, c1, _), (a2, _, _) = answers["fast"], answers["accurate"]
    again, clear = c1 < LIMIT, truth.max(1) >= LIMIT
    part = lambda m: float(m.mean())
    out["second looks"] = {
        "sure and right": part(~again & (a1 == y)), "sure and wrong": part(~again & (a1 != y)),
        "asked, corrected": part(again & (a1 != y) & (a2 == y)), "asked, right before and after": part(again & (a1 == y) & (a2 == y)),
        "asked, made worse": part(again & (a1 == y) & (a2 != y)), "asked, still wrong, but it could be known": part(again & (a1 != y) & (a2 != y) & clear),
        "asked, still wrong, nobody can be sure": part(again & (a1 != y) & (a2 != y) & ~clear), "asked": part(again), "asked, nobody can be sure": part(again & ~clear), "nobody can be sure": part(~clear)}
    if file:
        with open(file, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["picture", "class", "turn", "area", "dx", "dy", "noise", "contrast", "background", "best", "best_p", "true_p", "best16", "best16_p"]
                       + [f"{m}{k}" for m in answers for k in ("", "_confidence", "_true_p")] + ["auto_clocks"])
            for i in range(n):
                w.writerow([i, KINDS[y[i]], how.turn[i], how.area[i], how.dx[i], how.dy[i], how.sigma[i], how.contrast[i], how.background[i], KINDS[truth[i].argmax()], f"{truth[i].max():.4f}",
                            f"{truth[i, y[i]]:.4f}", KINDS[coarse[i].argmax()], f"{coarse[i].max():.4f}"]
                           + [v for a, c, _ in answers.values() for v in (KINDS[a[i]], f"{c[i]:.4f}", f"{truth[i, a[i]]:.4f}")] + [answers["auto"][2][i]])
    return out


def threshold(ratio, right, goal=0.75):
    """The ratio of contrast and noise in dB at which a share `goal` of the answers is right: a line between the two steps around it. right [steps, pictures]."""
    p, x = right.mean(1), decibel(np.asarray(ratio))
    p = np.maximum.accumulate(p)
    if p[-1] < goal or p[0] > goal:
        return float("nan")
    k = int(np.argmax(p >= goal))
    return float(x[k]) if k == 0 or p[k] == p[k - 1] else float(x[k - 1] + (goal - p[k - 1]) / (p[k] - p[k - 1]) * (x[k] - x[k - 1]))


def contrast(s):
    """Fainter and fainter shapes in the same noise."""
    _, y, how = shapes(s.n, background=80, sigma=SIGMA, contrast=STEPS[0])
    right = {}
    for c in STEPS:
        x, h = with_noise(how, contrast=c)
        answers, limits = s.modes(x), s.limits(x, h)
        s.add("contrast", c, x, y, answers, limits)
        for m, (a, _, _) in answers.items():
            right.setdefault(m, []).append(a == y)
        for m, p in limits.items():
            right.setdefault(m, []).append(p.argmax(1) == y)
    ratio, rng, out = np.array(STEPS) / SIGMA, np.random.default_rng(1), {}
    draws = [rng.integers(0, len(y), len(y)) for _ in range(400)]                                 # the same pictures are drawn for every observer
    right = {m: np.array(r) for m, r in right.items()}
    many = {m: np.array([threshold(ratio, r[:, d]) for d in draws]) for m, r in right.items()}
    for m, r in right.items():
        lost = many[m] - many["best, 32 pixels"]
        out[m] = dict(threshold=threshold(ratio, r), interval=[float(v) for v in np.nanpercentile(many[m], [2.5, 97.5])],
                      behind=threshold(ratio, r) - threshold(ratio, right["best, 32 pixels"]), behind_interval=[float(v) for v in np.nanpercentile(lost, [2.5, 97.5])])
    return out


def loudness(s):
    """The same ratio of contrast and noise at different levels of both. To the observer it is all one; a network that computes in steps of one grey level may
    lose what is smaller than a step."""
    _, y, how = shapes(s.n, first=100000, background=110, sigma=4, contrast=4)
    for sigma in SIGMAS:
        x, h = with_noise(how, first=100000, sigma=sigma, contrast=round(1.5 * sigma))
        s.add("level", sigma, x, y, s.modes(x), s.limits(x, h))


def rounding(path, n):
    """The network before its rounding, from a checkpoint of the training, on the pictures of loudness()."""
    sys.path.insert(0, str(ROOT / "train"))
    import torch
    from export import load_checkpoint
    from supernet import resize

    net, _ = load_checkpoint(path)
    assert not net.quantise
    whole, out = Modes(Network.load(WEIGHTS / "shapes.npz")), {}
    _, y, how = shapes(n, first=100000, background=110, sigma=4, contrast=4)
    for sigma in SIGMAS:
        x, _ = with_noise(how, first=100000, sigma=sigma, contrast=round(1.5 * sigma))
        integer, t = whole(x), torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
        out[sigma] = {}
        for m, name in MODES["shapes"].items():
            p = next(q for q in net.profiles if q.name == name)
            with torch.no_grad():
                a = np.concatenate([net(resize(t[i:i + 500], p.size), p).argmax(1).numpy() for i in range(0, n, 500)])
            out[sigma][m] = dict(real=float((a == y).mean()), integers=float((integer[m][0] == y).mean()), other_answers=float((a != integer[m][0]).mean()))
        print(f"noise {sigma}: " + ", ".join(f"{m} {100 * v['real']:.1f} -> {100 * v['integers']:.1f}" for m, v in out[sigma].items()), flush=True)
    (ROOT / "results" / "synthetic_rounding.json").write_text(json.dumps(dict(data="synthetic", pictures=n, noise=out), indent=1) + "\n")


def sizes(s):
    """Areas inside and outside of what the network has seen in training (48 ... 136 pixels), contrast 1.5 times the noise."""
    for area in (24, 34, *AREAS, 192, 272):
        x, y, how = shapes(s.n, first=200000, background=80, sigma=SIGMA, contrast=24, area=area, **(dict(dx=0, dy=0) if area > 200 else {}))
        reach = 0 if area > 200 else REACH
        limits = {f"best, {k} pixels": Observer(k, areas=(area,), reach=reach).posterior(data.resize(x, k), how) for k in (32, 16)}
        s.add("area", area, x, y, s.modes(x), limits)


def places(s):
    """Farther and farther from the middle, contrast three times the noise. The training pictures go four pixels to every side."""
    for d in range(0, 13):
        side = np.arange(s.n) % 4
        off = (np.arange(s.n) * 7919 // 4) % (2 * d + 1) - d                                      # the shape sits on the rim of a square, 2 d + 1 pixels wide
        dx, dy = np.where(side == 0, d, np.where(side == 1, -d, off)), np.where(side == 2, d, np.where(side == 3, -d, off))
        x, y, _ = shapes(s.n, first=300000, background=80, sigma=SIGMA, contrast=48, area=68, dx=dx, dy=dy)
        s.add("place", d, x, y, s.modes(x))


def angles(s):
    """All 64 angles, of which every fourth one was in the training pictures."""
    for turn in range(0, 16):
        steps = turn + 16 * (np.arange(s.n) % 4)
        x, y, _ = shapes(s.n, first=400000, background=80, sigma=SIGMA, contrast=32, turn=steps)
        s.add("angle", 360 / 64 * turn, x, y, s.modes(x))


def nothing(s):
    """Noise without a shape: there is no right answer, and nobody should be sure of one."""
    out = {}
    for sigma in SIGMAS:
        x, _, how = shapes(s.n, first=500000, sigma=sigma, contrast=0, background=110)
        limit = s.best[32].posterior(x, how).max(1)
        out[sigma] = {m: dict(confidence=float(c.mean()), sure=float((c >= LIMIT).mean())) for m, c in [*((m, c) for m, (_, c, _) in s.modes(x).items()), ("best, 32 pixels", limit)]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pictures", type=int, default=4000, help="per condition")
    ap.add_argument("--check", action="store_true", help="compare every answer with the stored table")
    ap.add_argument("--rounding", metavar="CHECKPOINT", help="only this: accuracy before and after the rounding")
    a = ap.parse_args()
    if a.rounding:
        rounding(a.rounding, a.pictures)
        return {}
    stored = STORED.read_text() if a.check else None
    t, full = time.time(), a.pictures >= 4000
    s = Study(Network.load(WEIGHTS / "shapes.npz"), a.pictures)
    out = dict(data="synthetic", pictures=a.pictures, noise=SIGMA, limit=LIMIT, clocks=s.modes.clocks)
    out["standard"] = standard(s, STORED if full else None)
    best = out["standard"]["best"]["best, 32 pixels"]["accuracy"]
    print(f"standard set: best possible {100 * best:.1f} %, " + ", ".join(f"{m} {100 * v['counted']:.1f} (by the truth {100 * v['true']:.1f})" for m, v in out["standard"]["modes"].items()), flush=True)
    out["contrast"] = contrast(s)
    print("75 % right at " + ", ".join(f"{m} {v['threshold']:.1f} dB" for m, v in out["contrast"].items()), flush=True)
    for part in (loudness, sizes, places, angles):
        part(s)
    out["nothing"] = nothing(s)
    for sweep in ("level", "area", "place", "angle"):
        rows = [r for r in s.rows if r["sweep"] == sweep and r["observer"] in ("accurate", "best, 32 pixels")]
        print(sweep, "  ".join(f"{r['value']}: {100 * r['accuracy']:.0f}" for r in rows if r["observer"] == "accurate"), flush=True)
    print(f"{sum(r['pictures'] for r in s.rows if r['observer'] == 'fast'):,} pictures, {time.time() - t:.0f} s")
    if full:
        (ROOT / "results" / "synthetic_shapes.json").write_text(json.dumps(out, indent=1) + "\n")
        with open(ROOT / "results" / "synthetic_conditions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(s.rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows({k: f"{v:.5f}" if isinstance(v, float) else v for k, v in r.items()} for r in s.rows)
    if a.check:
        out["check"] = compare(stored, STORED.read_text())
        print("compared with the stored table: {cells:,} answers and confidences, {different} differ; largest difference of a true probability {largest:.4f}".format(**out["check"]))
    return out


def compare(old, new):
    """Two tables of pictures. The answers of the networks are integers and must be equal; the probabilities of the observer are sums of rounded numbers."""
    a, b = (list(csv.DictReader(t.splitlines())) for t in (old, new))
    assert len(a) == len(b) and a[0].keys() == b[0].keys()
    exact = [k for k in a[0] if not k.startswith("best") and not k.endswith("true_p") and k != "true_p"]
    soft = [k for k in a[0] if k.endswith("_p") and k not in exact]
    return dict(cells=len(a) * len(exact), different=sum(p[k] != q[k] for p, q in zip(a, b) for k in exact), largest=max(abs(float(p[k]) - float(q[k])) for p, q in zip(a, b) for k in soft))


if __name__ == "__main__":
    r = main().get("check")
    sys.exit(bool(r) and (r["different"] > 0 or r["largest"] > 0.01))
