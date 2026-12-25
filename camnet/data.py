"""The datasets of the project as arrays of bytes: four of real pictures, from simple to medium, and one of computed ones.

    from camnet import data
    d = data.load("cifar10")            # d.x_train [50000, 32, 32, 3], d.y_train, d.x_test, d.y_test, d.classes

| name         | images                    | content                               |
|--------------|---------------------------|---------------------------------------|
| mnist        | 60,000 + 10,000, 28 x 28  | handwritten digits, grey              |
| fashion      | 60,000 + 10,000, 28 x 28  | clothes, grey                         |
| cifar10      | 50,000 + 10,000, 32 x 32  | animals and vehicles, colour          |
| tinyimagenet | 100,000 + 10,000, 64 x 64 | 200 classes of ImageNet, colour       |
| shapes       | 60,000 + 10,000, 32 x 32  | ten shapes in noise, grey, synthetic  |

Files are downloaded on first use into data/ and unpacked into one .npz per set; load(name, "test") fetches and stores the test pictures alone, which
is enough for the board. The shapes are not downloaded but computed (camnet/synthetic.py), which takes a few seconds. Every source, the official server or
a mirror on GitHub, has to give the same bytes: the SHA-256 of the arrays is checked. The two grey sets get a black border of two pixels and become 32 x 32.
"""
from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import math
import pickle
import shutil
import struct
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = "https://raw.githubusercontent.com"

CLASSES = {
    "mnist": list("0123456789"),
    "fashion": ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "shapes": ["disc", "ring", "half disc", "crescent", "triangle", "square", "frame", "plus", "star", "bar"],
}
TITLES = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10", "tinyimagenet": "Tiny ImageNet", "shapes": "Shapes, synthetic"}
SIZE = {"mnist": 32, "fashion": 32, "cifar10": 32, "tinyimagenet": 64, "shapes": 32}
# SHA-256 over the arrays x_train, y_train, x_test, y_test; for Tiny ImageNet over the JPEG files
DIGEST = {
    "mnist": "06b0d1f124c4e5fa796686ade41a9b778edacc8622f2195a352ef479ad44fc16",
    "fashion": "ca3ab2a37f845e1b8ae23cab1b51749a3011ba3bf1d9016176d75cbaabac376f",
    "cifar10": "80387ddb9a0edf3fc4a964ee3770296169bb26a651050df20035579673099660",
    "tinyimagenet": "3259d2c7c58fa40cbf37a29cafad00d54c08b5723747349f39bccdd117b873e6",
    "shapes": "c406677133475278b56f284fc38d55af76036f249c96366ac0dd8c5bbd2ad2da",
}
TEST_DIGEST = {                                                    # the same for the test pictures and labels alone
    "mnist": "c3f9adf9c66efb572b1f9326c3a511b45910c7173b97be66ceceeeeaef6b802b",
    "fashion": "9f1ec356a747bfe4ebab3cfb722d3694c9ca737e2570f6f90cf31d7b6fd689d4",
    "cifar10": "8193b3fbce55bec361cd1b8fd4880cb1649832dc4d6de6da1e7a21847a4843aa",
    "tinyimagenet": "288d5451825af61cffca983925d3e656665da0bd5d89fb16a0059af82de9baa3",
    "shapes": "5970eadb1b79752fc1ab89996694af5eb15977682fe5c5b1c5eed5d6d9bbb968",
}


@dataclass
class Dataset:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    classes: list

    @property
    def channels(self):
        return self.x_test.shape[3]


def _busy(e):
    """Is this an error that goes away by itself? Too many requests, a server with a problem, a connection that broke."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (TimeoutError, ConnectionError, http.client.HTTPException)) or isinstance(getattr(e, "reason", None), (TimeoutError, ConnectionError))


def _get(urls, limit=600, waits=(0, 3, 10, 30)):
    """The first address that answers, as a file object. Large files go to the disk: the board has 512 MB of memory. If all of them fail and one is only
    busy, they are asked again after a while."""
    error = None
    for wait in waits:
        time.sleep(wait)
        again = False
        for u in urls:
            try:
                print(f"  {u}", file=sys.stderr, flush=True)
                f = tempfile.SpooledTemporaryFile(max_size=32 << 20, dir=DATA)
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=limit) as r:
                    shutil.copyfileobj(r, f, 1 << 20)
                f.seek(0)
                return f
            except Exception as e:                                 # next mirror
                error, again = e, again or _busy(e)
        if not again:
            break
    raise RuntimeError(f"none of the sources answered: {error}")


# ------------------------------------------------------------------ the two grey sets: IDX files
def _idx(raw):
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    _, kind, dims = struct.unpack(">HBB", raw[:4])
    shape = struct.unpack(f">{dims}I", raw[4:4 + 4 * dims])
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * dims).reshape(shape)


def _grey(name, test_only):
    out = []
    for f in ["train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"][2 * test_only:]:
        if name == "mnist":
            urls = [f"https://ossci-datasets.s3.amazonaws.com/mnist/{f}.gz", f"https://storage.googleapis.com/cvdf-datasets/mnist/{f}.gz",
                    f"{RAW}/wichtounet/mnist/master/{f}"]
        else:
            urls = [f"{RAW}/zalandoresearch/fashion-mnist/master/data/fashion/{f}.gz", f"http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/{f}.gz"]
        out.append(_idx(_get(urls).read()))
    return [a[..., None] if a.ndim == 3 else a for a in out]


# ------------------------------------------------------------------ CIFAR-10
def _bigarray(raw):
    """An array of 32-bit floats that OCaml has written (the format of the mirror owlbarn/owl_dataset)."""
    raw = gzip.decompress(raw)
    at = raw.index(b"_bigarr02\0") + 10 + 12
    dims, _flags = struct.unpack(">II", raw[at:at + 8])
    at += 8
    shape = struct.unpack(f">{dims}H", raw[at:at + 2 * dims])
    return np.frombuffer(raw, ">f4", int(np.prod(shape)), at + 2 * dims).reshape(shape)


def _cifar10(test_only):
    x, y = [], []
    try:
        wanted = [f"cifar-10-batches-py/{b}" for b in [f"data_batch_{i}" for i in range(1, 6)] * (not test_only) + ["test_batch"]]
        with tarfile.open(fileobj=_get(["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"]), mode="r:gz") as t:
            found = {m.name: pickle.load(t.extractfile(m), encoding="bytes") for m in t if m.name in wanted}
        for b in wanted:
            x.append(found[b][b"data"])
            y.append(np.array(found[b][b"labels"], np.uint8))
    except RuntimeError:
        base, x, y = f"{RAW}/owlbarn/owl_dataset/master/cifar10_", [], []
        for b in [f"train{i}" for i in range(1, 6)] * (not test_only) + ["test"]:
            x.append(np.rint(_bigarray(_get([f"{base}{b}_data.gz"]).read()) * 255).astype(np.uint8))
            y.append(_bigarray(_get([f"{base}{b}_labels.gz"]).read()).astype(np.uint8).reshape(-1))
    x = [v.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1) for v in x]
    return [x[0], y[0]] if test_only else [np.concatenate(x[:5]), np.concatenate(y[:5]), x[5], y[5]]


# ------------------------------------------------------------------ Tiny ImageNet
def _tiny(test_only):
    z = zipfile.ZipFile(_get(["http://cs231n.stanford.edu/tiny-imagenet-200.zip"]))
    return tiny_files(lambda p: z.read(f"tiny-imagenet-200/{p}"), test_only)


def tiny_files(read, test_only=False):
    """Pictures in the order of the class list, decoded by Pillow. The check covers the JPEG files: decoders differ in the last bit."""
    from PIL import Image

    h, raw = hashlib.sha256(), read

    def read(p):
        b = raw(p)
        h.update(b)
        return b

    ids = read("wnids.txt").decode().split()
    words = dict(l.split("\t") for l in read("words.txt").decode().splitlines() if "\t" in l)
    pic = lambda p: np.asarray(Image.open(io.BytesIO(read(p))).convert("RGB"))
    out = []
    if not test_only:
        out = [np.stack([pic(f"train/{c}/images/{c}_{i}.JPEG") for c in ids for i in range(500)]), np.repeat(np.arange(200), 500).astype(np.uint8)]
    val = [l.split("\t")[:2] for l in read("val/val_annotations.txt").decode().splitlines()]
    out += [np.stack([pic(f"val/images/{f}") for f, _ in val]), np.array([ids.index(c) for _, c in val], np.uint8)]
    if h.hexdigest() != (TEST_DIGEST if test_only else DIGEST)["tinyimagenet"]:
        raise RuntimeError(f"tinyimagenet: the files are not the expected ones (SHA-256 {h.hexdigest()})")
    (DATA / "tinyimagenet_classes.txt").write_text("\n".join(words[c].split(",")[0] for c in ids) + "\n")
    return out


def _shapes(test_only):
    from . import synthetic

    return synthetic.dataset(test_only)


# ------------------------------------------------------------------ interface
SOURCES = {"mnist": lambda t: _grey("mnist", t), "fashion": lambda t: _grey("fashion", t), "cifar10": _cifar10, "tinyimagenet": _tiny, "shapes": _shapes}


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def fetch(name, test_only=False, source=None):
    """Download (or compute), check and store one dataset; returns the path of its .npz. The complete set serves both purposes."""
    path, small = DATA / f"{name}.npz", DATA / f"{name}_test.npz"
    if path.exists():
        return path
    if test_only:
        path = small
        if path.exists():
            return path
    DATA.mkdir(exist_ok=True)
    arrays = (source or SOURCES[name])(test_only)
    if name != "tinyimagenet" and digest(arrays) != (TEST_DIGEST if test_only else DIGEST)[name]:
        raise RuntimeError(f"{name}: the files are not the expected ones (SHA-256 {digest(arrays)})")
    np.savez(path, **dict(zip(("x_train", "y_train", "x_test", "y_test")[2 * test_only:], arrays)))
    return path


def load(name, split="both"):
    z = np.load(fetch(name, split == "test"))
    x = {}
    for part in ("train", "test"):
        if split in ("both", part):
            a = z[f"x_{part}"]
            pad = (SIZE[name] - a.shape[1]) // 2
            x[part] = (np.pad(a, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else a), z[f"y_{part}"].astype(np.int64)
        else:
            x[part] = (None, None)
    classes = CLASSES.get(name) or (ROOT / "weights" / "tinyimagenet_classes.txt").read_text().split("\n")[:200]
    return Dataset(name, *x["train"], *x["test"], classes)


def area_sums(x, size):
    """Square pictures [n, s, s, c] of bytes -> weighted sums [n, size, size, c], s * s times the area average.

    Output pixel j covers the interval [j s, (j + 1) s) on a line where every input pixel is `size` long, so all weights are whole numbers.
    """
    s = x.shape[1]
    j, i = np.arange(size)[:, None], np.arange(s)[None]
    w = np.clip(np.minimum((i + 1) * size, (j + 1) * s) - np.maximum(i * size, j * s), 0, None).astype(np.int32)      # rows sum to s
    t = np.tensordot(x.astype(np.int32), w, ([1], [1]))                        # [n, s, c, size]
    return np.tensordot(t, w, ([1], [1])).transpose(0, 2, 3, 1)               # [n, size, size, c]


def resize(x, size):
    """Area average of square pictures [n, s, s, c] of bytes, in integers: the same result on every machine."""
    s = x.shape[1]
    return x if s == size else ((area_sums(x, size) + s * s // 2) // (s * s)).astype(np.uint8)


def middle(frame, s):
    h, w = frame.shape[:2]
    return frame[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]


def grey(x):
    """[..., 1 or 3] -> [..., 1]"""
    return x if x.shape[-1] == 1 else ((x.astype(np.uint16) * np.array([77, 150, 29], np.uint16)).sum(-1, dtype=np.uint16) >> 8).astype(np.uint8)[..., None]


def prepare(frame, size, colours, gain=256):
    """A frame of the camera [h, w, 1 or 3] -> what the network reads: the middle square, grey or in colour, as an area average. ps/frame.h does the same faster.
    gain: brightness in 1/256, for dark frames; it acts on the exact sums, so there is only one rounding."""
    s, c = min(frame.shape[:2]), frame.shape[2]
    x = middle(frame, s)
    x = (grey(x) if c > colours else x)[None]
    x = resize(x, size)[0] if gain == 256 else np.minimum(255, (area_sums(x, size)[0].astype(np.int64) * gain + 128 * s * s) // (256 * s * s)).astype(np.uint8)
    return np.repeat(x, 3, 2) if c < colours else x


def daylight(frame):
    """The gain, in 1/256, that makes a dark frame bright: its lightest parts rise to 220. The datasets hold hardly any dark pictures. At a quarter of the
    brightness the accurate network falls from 89 to 23 %, and with this step it stays at 87 % (experiments/live.py). Bright pictures stay as they are."""
    step = max(1, min(frame.shape[:2]) // 48)
    top = np.percentile(frame[::step, ::step].max(2), 98)
    return 256 if top >= 160 else int(256 * min(20.0, 220 / max(1.0, top)))


# ---------------------------------------------------------------------- an object, cut out
def nearest_run(line, gap):
    """First and last position of the stretch of True that is closest to the middle; gaps up to `gap` belong to it. None if there is no True at all."""
    at, half = np.flatnonzero(line), len(line) / 2
    if not len(at):
        return None
    runs = [(int(r[0]), int(r[-1])) for r in np.split(at, np.flatnonzero(np.diff(at) > gap) + 1)]
    return min(runs, key=lambda r: (max(r[0] - half, half - r[1], 0), r[0] - r[1]))


def cut_out(frame, digit, trace=None):
    """A digit on paper (digit=True) or a garment on a dark ground -> a square grey picture [side, side] as the datasets have it, wherever the object lies in the
    middle square of the frame and however large it is. The makers of the datasets have done the same: digits fill 20 of 28 pixels around their centre of
    mass, clothes 28 of 28. ps/frame.h does it faster, with the same whole numbers.

    1. The square in grey, reduced by a whole factor to 160 pixels or a little more. If its edge is bright, it is paper and becomes its negative.
    2. The ground goes away. On paper it is uneven because of shadows: for each of 8 x 8 blocks the brightness that a third of its pixels stay below, the
       smallest one among the neighbours, and straight lines between the blocks. For clothes it is the middle brightness of the edge.
    3. What is left is stretched so that the brightest pixels reach the top; for digits the lowest quarter, the rest of the shadows, becomes black.
    4. The object is the stretch of columns with ink that is closest to the middle, then the same for the rows.

    trace: a list for the pictures in between, for figures/scripts/tests.py.
    """
    s = min(frame.shape[:2])
    f = max(1, s // 160)
    n = s // f
    x = (grey(middle(frame, n * f)).reshape(n, f, n, f).sum((1, 3), dtype=np.int32) + f * f // 2) // (f * f)
    edge = np.partition(np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]]), 2 * n)[2 * n]
    if edge > 127:
        x, edge = 255 - x, 255 - edge
    if digit:
        b = n // 8
        g = np.partition(x[:8 * b, :8 * b].reshape(8, b, 8, b).transpose(0, 2, 1, 3).reshape(8, 8, -1), b * b // 3, 2)[..., b * b // 3]
        g = np.pad(g, 1, mode="edge")
        g = np.min([g[i:i + 8, j:j + 8] for i in range(3) for j in range(3)], 0)
        t = np.clip(2 * np.arange(n) + 1 - b, 0, 14 * b)
        k = np.minimum(t // (2 * b), 6)
        w = (t - 2 * b * k) * 256 // (2 * b)
        across = g[:, k] * (256 - w) + g[:, k + 1] * w
        y = x - (across[k] * (256 - w)[:, None] + across[k + 1] * w[:, None] >> 16) - 8
    else:
        y = x - edge - 10
    last = n * n - max(1, n * n // 737)
    z = np.clip(y * 256 // max(20, int(np.partition(y.ravel(), last)[last])), 0, 256)
    ink = z > (90 if digit else 26)
    if digit:
        z = np.clip((z - 64) * 256 // 141, 0, 256)
    z8 = (z * 255 >> 8).astype(np.uint8)
    if trace is not None:
        trace += [x, x - y, z8]
    rows, columns = None, nearest_run(ink.sum(0) >= 2, n // 16)
    if columns:
        rows = nearest_run(ink[:, columns[0]:columns[1] + 1].sum(1) >= 2, n // 8)
    if rows:
        columns = nearest_run(ink[rows[0]:rows[1] + 1].sum(0) >= 2, n // 16) or columns
    if not rows or max(rows[1] - rows[0], columns[1] - columns[0]) < n // 12:                    # nothing there
        return z8
    part = slice(rows[0], rows[1] + 1), slice(columns[0], columns[1] + 1)
    h, w = z[part].shape
    side, my, mx, all_ = math.floor(max(h, w) * 32 / (20.5 if digit else 28.0) + 0.5), (h - 1) / 2, (w - 1) / 2, int(z[part].sum())
    if digit and all_:
        my, mx = int(z[part].sum(1) @ np.arange(h)) / all_, int(z[part].sum(0) @ np.arange(w)) / all_
    top, left = (min(max(0, math.floor((side - 1) / 2 - m + 0.5)), side - q) for m, q in ((my, h), (mx, w)))
    if trace is not None:
        trace += [(columns, rows)]
    out = np.zeros((side, side), np.uint8)
    out[top:top + h, left:left + w] = z8[part]
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Fetch datasets into data/")
    ap.add_argument("names", nargs="*", default=["mnist", "fashion", "cifar10"])
    ap.add_argument("--test", action="store_true", help="only the test pictures")
    ap.add_argument("--tiny", type=Path, help="an unpacked folder tiny-imagenet-200, if the server in Stanford does not answer (data/README.md)")
    a = ap.parse_args()
    test = a.test
    if a.tiny:
        fetch("tinyimagenet", test, source=lambda t: tiny_files(lambda p: (a.tiny / p).read_bytes(), t))
    for n in a.names:
        d = load(n, "test" if test else "both")
        print(f"{TITLES[n]}: " + ("" if test else f"{len(d.x_train):,} training and ") + f"{len(d.x_test):,} test pictures of {d.x_test.shape[1:]}, {len(d.classes)} classes")
