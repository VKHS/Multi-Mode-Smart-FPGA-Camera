"""Own classes, measured: how many photos does a new classifier need, and how honest is its exam?

    python experiments/own.py                    # six minutes on two cores; results/own_classes.json. Downloads 43 MB of photos once
    python experiments/own.py --layers           # all layers learn on (train/mine.py): an hour, needs PyTorch; results/own_layers.json

The photos are TrashNet (Gary Thung and Mindy Yang, MIT licence): 2,527 pictures of six kinds of waste, taken with telephones. Nobody of this project has seen
them before, and glass and clear plastic look alike to people too. For every number of photos per class, ten lessons with photos drawn by lot. A fifth of
each class is never in the lesson and judges it. Its photos follow one another, because neighbours often show the same thing from another side; ten more
lessons, with the photos of the exam drawn by lot, show how much too good an exam looks without this care. Every step is the one of camnet/teach.py, up to
the integers of the classifier.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import teach
from camnet.integers import Network
from camnet.nets import MODES

URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
FILE, LIMIT = ROOT / "data" / "trashnet.zip", 0.8


def photos():
    """(names of the classes, [(class, number in the name of its file, picture as a file)]) in a fixed order."""
    if not FILE.exists():
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    if hashlib.sha256(FILE.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(f"{FILE} is not the expected file")
    z, out = zipfile.ZipFile(FILE), []
    for n in z.namelist():
        m = re.fullmatch(r"dataset-resized/([a-z]+)/[a-z]+(\d+)\.jpg", n)
        if m:
            out.append((m[1], int(m[2]), n))
    names = sorted({c for c, _, _ in out})
    return names, [(names.index(c), i, io.BytesIO(z.read(n))) for c, i, n in sorted(out)]


def unpack(folder):
    """The photos as folders, for camnet/teach.py and train/mine.py."""
    names, files = photos()
    for k, i, f in files:
        p = Path(folder) / names[k] / f"{i:03d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f.getvalue())
    print(f"{folder}: " + ", ".join(f"{n} {sum(k == j for k, _, _ in files)}" for j, n in enumerate(names)))


def layers():
    """train/mine.py with 30, 100 and all photos of each class in the lesson, and always the same exam."""
    folder, out = ROOT / "build" / "trashnet", {}
    unpack(folder)
    for each in (30, 100, None):
        report = ROOT / "build" / f"own_{each or 'all'}.json"
        subprocess.run([sys.executable, str(ROOT / "train" / "mine.py"), str(folder), str(report.with_suffix(".npz")), "--report", str(report), *(["--each", str(each)] if each else [])], check=True)
        out[str(each or "all")] = json.loads(report.read_text())
    (ROOT / "results" / "own_layers.json").write_text(json.dumps(out, indent=1) + "\n")


def judge(net, seen, y):
    """The integer classifier on what the layers have seen -> {mode: (share of right answers, mean confidence, mean of the shares of the classes)}, with the
    adaptive mode."""
    p = {}
    for m, name in net.about["modes"].items():
        s = seen[m]
        p[m] = teach.probabilities((s.astype(np.int64) @ net.fc[:, : s.shape[1]].T.astype(np.int64) + net.bias[name]) * net.logit[name])
    again = p["fast"].max(1) < LIMIT
    p["auto"] = np.where(again[:, None], p["accurate"], p["fast"])
    hit = {m: q.argmax(1) == y for m, q in p.items()}
    return {m: (float(hit[m].mean()), float(q.max(1).mean()), float(np.mean([hit[m][y == k].mean() for k in np.unique(y)]))) for m, q in p.items()}, float(again.mean())


def fifth(at, rng, together):
    """The numbers of the photos of one class -> those for the exam."""
    n = round(0.2 * len(at))
    return at[rng.integers(len(at) - n + 1):][:n] if together else rng.permutation(at)[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--unpack", metavar="FOLDER", help="only write the photos into folders, one per class")
    ap.add_argument("--layers", action="store_true", help="let all layers learn on instead")
    a = ap.parse_args()
    if a.unpack:
        return unpack(a.unpack)
    if a.layers:
        return layers()
    t = time.time()
    names, files = photos()
    y, base = np.array([k for k, _, _ in files]), Network.load("tinyimagenet")
    seen = teach.Eyes(base)(teach.photo(f) for _, _, f in files)
    print(f"{len(y)} photos, {time.time() - t:.0f} s", flush=True)
    rows = []
    for each, together in ((5, True), (10, True), (20, True), (50, True), (100, True), (None, True), (None, False)):
        for draw in range(a.draws):
            rng = np.random.default_rng(draw)
            exam = np.concatenate([fifth(np.flatnonzero(y == k), rng, together) for k in range(len(names))])
            rest = np.setdiff1d(np.arange(len(y)), exam)
            lesson = np.concatenate([np.sort(rng.permutation(rest[y[rest] == k])[:each]) for k in range(len(names))])     # in the order in which they were taken
            start = time.time()
            net, own = teach.learn(base, {m: s[lesson] for m, s in seen.items()}, y[lesson], names)
            got, asked = judge(net, {m: s[exam] for m, s in seen.items()}, y[exam])
            rows.append(dict(each=each, together=together, draw=draw, photos=len(lesson), exam=len(exam), right={m: v[0] for m, v in got.items()}, confidence={m: v[1] for m, v in got.items()}, classes={m: v[2] for m, v in got.items()},
                             own_exam=own, asked=asked, seconds=time.time() - start))
        now = [r for r in rows if r["each"] == each and r["together"] == together]
        print(f"{each or 'all':>4} per class{'' if together else ', exam by lot'}: " + ", ".join(f"{m} {100 * np.mean([r['right'][m] for r in now]):.1f}" for m in (*MODES['tinyimagenet'], "auto"))
              + f"; own exam {100 * np.mean([r['own_exam']['accurate'] for r in now]):.1f}, confidence {100 * np.mean([r['confidence']['accurate'] for r in now]):.1f}, second look {100 * np.mean([r['asked'] for r in now]):.0f} %, {time.time() - t:.0f} s", flush=True)
    out = dict(data="real", photos="TrashNet", names=names, count=np.bincount(y).tolist(), draws=a.draws, limit=LIMIT, rows=rows)
    (ROOT / "results" / "own_classes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
