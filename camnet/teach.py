"""Your own classes, in seconds: the layers of a trained network stay as they are and serve as eyes, and only its last step, the classifier, learns.

    python -m camnet.teach photos/ mine.npz              # photos/<class>/*.jpg, twenty or more pictures of each class
    python3 pynq/camera.py --network mine.npz            # on the board; with --simulate on a PC

What the last layer of a network sees in a picture is a list of 256 numbers, the sums of its maps. The classifier multiplies them with one row of weights per
class and adds an offset. Nothing else has to be learned, so a few dozen pictures are enough and no gradient passes through a layer. The result is an ordinary
network file: the same layers, other classes, all four modes, for the same bitstream. The page of this project (web/) does the same in a browser.

All modes share the weights of the classifier, and the narrow ones read its first columns. So the weights are learned for all modes at the same time.
More pictures and ten minutes of time? train/mine.py lets the layers learn as well.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import daylight
from .engine import Engine, prepare
from .integers import Network
from .nets import MODES, TASKS

SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DECAY = 0.01                                              # pulls the weights towards zero; experiments/own.py


# ------------------------------------------------------------------ pictures
def photo(path):
    """A picture file -> [h, w, 3] bytes, the way up in which the telephone was held."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def folder(path):
    """photos/<class>/<picture> -> (names of the classes, [(class, file)]), in the order of the alphabet."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"there is no folder {path}")
    names = sorted(p.name for p in path.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    files = [(k, f) for k, n in enumerate(names) for f in sorted((path / n).rglob("*")) if f.suffix.lower() in SUFFIXES and not f.name.startswith(".")]
    few = [f"{n}: {c}" for k, n in enumerate(names) for c in [sum(j == k for j, _ in files)] if c < 5]
    if len(names) < 2 or few:
        raise ValueError(f"{path} has to hold one folder per class, at least two, with five pictures or more in each" + (f" ({', '.join(few)})" if few else ""))
    return names, files


# ------------------------------------------------------------------ what the network sees
class Eyes:
    """The layers of a network with a classifier that hands the sums of all channels on, one per "class"."""

    def __init__(self, net):
        n, task = net.fc.shape[1], f"{net.task} eyes"
        TASKS[task] = {k: v for k, v in dict(TASKS[net.task], classes=n).items() if k != "tag"}
        self.net, self.modes = net, MODES[net.task]
        self.engine = Engine(Network(task, net.dw, net.pw, np.eye(n, dtype=np.int8), net.bits, net.own, {p: np.zeros(n, np.int32) for p in net.own}, net.logit, top=net.top))

    def __call__(self, frames):
        """Frames of any size, one after the other -> {mode: sums [n, channels]}, each frame prepared as the camera does it."""
        small = {m: [] for m in self.modes}
        for f in frames:
            gain = daylight(f)
            for m, p in self.modes.items():
                small[m].append(prepare(f, self.net.profiles[p].size, self.net.colours, gain))
        return {m: self.engine(p, np.stack(small[m]))[:, : self.net.profiles[p].layers()[-1].outputs] for m, p in self.modes.items()}


# ------------------------------------------------------------------ the classifier
def probabilities(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fit(seen, y, classes, decay=DECAY, steps=300, rate=0.05):
    """Softmax regression with one matrix for all modes. seen: one array [n, channels] per mode, numbers around one.

    Returns weights [classes, most channels] and a row of offsets per mode. Every class counts the same, however many pictures it has. The problem has one
    minimum, so nothing depends on where the search starts.
    """
    most = max(s.shape[1] for s in seen)
    p = [np.zeros((classes, most)), np.zeros((len(seen), classes))]
    share = np.bincount(y, minlength=classes)
    weight = (1 / classes / np.maximum(1, share))[y][:, None] / len(seen)
    right = np.eye(classes)[y]
    m, v = [np.zeros_like(a) for a in p], [np.zeros_like(a) for a in p]
    for t in range(1, steps + 1):
        g = [decay * p[0], np.zeros_like(p[1])]
        for k, s in enumerate(seen):
            d = (probabilities(s @ p[0][:, : s.shape[1]].T + p[1][k]) - right) * weight
            g[0][:, : s.shape[1]] += d.T @ s
            g[1][k] += d.sum(0)
        step = rate * 0.5 * (1 + np.cos(np.pi * t / steps))
        for i in range(2):                                                                  # Adam
            m[i] += 0.1 * (g[i] - m[i])
            v[i] += 0.001 * (g[i] * g[i] - v[i])
            p[i] -= step * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    return p


def folds(y, n=5):
    """A number from 0 to n - 1 for every picture. Neighbours stay together: pictures taken one right after the other are nearly the same, and an exam
    with the pictures of the lesson is worth nothing."""
    out = np.zeros(len(y), int)
    for c in np.unique(y):
        at = np.flatnonzero(y == c)
        out[at] = np.arange(len(at)) * n // len(at)
    return out


def learn(base, seen, y, names, task="mine", decay=DECAY):
    """The layers of `base` with a classifier for `names`. seen: {mode: sums} of the pictures (Eyes); y: their classes.

    An exam comes first: five times, a classifier learns from four fifths of the pictures and says what it takes the last fifth for. That tells how many
    answers to expect to be right, and how sure the network may be of them: one factor on all sums, for which the exam is most probable.
    Returns (Network, {mode: share of right answers in the exam}).
    """
    y, classes, modes = np.asarray(y), len(names), MODES[base.task]
    value = np.array([base.logit[p] for p in modes.values()])
    real = [seen[m] * v for m, v in zip(modes, value)]
    unit = np.sqrt(np.mean(real[-1] ** 2))
    real = [r / unit for r in real]
    part, z = folds(y), [np.zeros((len(y), classes)) for _ in modes]
    for f in range(5):
        w, b = fit([r[part != f] for r in real], y[part != f], classes, decay)
        for k, r in enumerate(real):
            z[k][part == f] = r[part == f] @ w[:, : r.shape[1]].T + b[k]
    exam = {m: float((q.argmax(1) == y).mean()) for m, q in zip(modes, z)}
    surer = np.exp(np.linspace(-1, 3, 81))
    loss = [np.mean([-np.log(probabilities(q * s)[np.arange(len(y)), y] + 1e-12).mean() for q in z]) for s in surer]
    surer = surer[int(np.argmin(loss))]
    w, b = fit(real, y, classes, decay)
    one = np.abs(w).max() / 127
    logit = {p: float(surer * one * v / unit) for p, v in zip(modes.values(), value)}
    bias = {p: np.rint(surer * b[k] / logit[p]).astype(np.int32) for k, p in enumerate(modes.values())}
    row = TASKS[base.task]
    about = dict(net=row["net"], colours=row["colours"], sizes=list(row["sizes"]), modes=dict(modes), names=list(names), base=base.task)
    net = Network(task, base.dw, base.pw, np.rint(w / one).astype(np.int8), base.bits, {p: base.own[p] for p in modes.values()}, bias, logit, dict(exam=exam), base.top, about)
    net.check()
    return net, exam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", help="a folder with one folder of pictures per class")
    ap.add_argument("network", nargs="?", default="mine.npz", help="the file to write (mine.npz)")
    ap.add_argument("--report", help="write the result of the exam as JSON")
    ap.add_argument("--base", default="tinyimagenet", choices=["tinyimagenet", "cifar10"], help="whose layers? tinyimagenet has seen 200 kinds of things, cifar10 is smaller")
    a = ap.parse_args()
    try:
        names, files = folder(a.photos)
    except ValueError as e:
        ap.error(str(e))
    base = Network.load(a.base)
    seen = Eyes(base)(photo(f) for _, f in files)
    y = np.array([k for k, _ in files])
    net, exam = learn(base, seen, y, names)
    net.save(a.network)
    print(f"{len(files)} pictures of {len(names)} classes: " + ", ".join(f"{n} {c}" for n, c in zip(names, np.bincount(y))))
    print("right answers for pictures that were not in the lesson: " + ", ".join(f"{m} {100 * v:.0f} %" for m, v in exam.items()))
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(dict(names=names, pictures=np.bincount(y).tolist(), classifier=exam), indent=1) + "\n")
    print(f"-> {a.network}, for example: python3 pynq/camera.py --network {a.network}")


if __name__ == "__main__":
    sys.exit(main())
