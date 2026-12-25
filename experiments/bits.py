"""Which section of a network needs its bits? One section at a time, and all together, with coarser weights. No training in between.

    python experiments/bits.py cifar10 --pictures 5000

A weight of eight bits is moved to the nearest value that b bits could express (the scale of every channel stays). The arithmetic does not change, so the
C++ engine computes the accuracy. The last rows belong to the choice of this project, four bits for the large pointwise layers: first only rounded, then
with the network that was trained that way (weights/cifar10_w4.npz).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import data
from camnet.engine import Engine
from camnet.integers import WEIGHTS, Network
from camnet.nets import MODES


def coarse(w, bits):
    """int8 -> the same range in 2^bits - 1 steps, written as int8 again."""
    step = 127 / (2 ** (bits - 1) - 1)
    return np.clip(np.rint(np.rint(w / step) * step), -127, 127).astype(np.int8)


def sections(net):
    n = len(net.pw)
    out = {"depthwise, all layers": [("dw", i) for i in range(n)]}
    out.update({f"pointwise {i + 1}": [("pw", i)] for i in range(n)})
    out["classifier"] = [("fc", None)]
    return out


def chosen(net):
    """The layers that get four bits: every pointwise layer but the first."""
    return [("pw", i) for i in range(1, len(net.pw))]


def size(net, parts):
    return int(sum((net.fc if kind == "fc" else getattr(net, kind)[i]).size for kind, i in parts))


def choice(net, names, d, pictures):
    """Four and three bits in the chosen layers on some pictures, the trained network on the same ones, and the four modes on the complete test set."""
    x = {s: data.resize(d.x_test, s) for s in {net.profiles[n].size for n in MODES[net.task].values()}}
    some = {s: v[:pictures] for s, v in x.items()}
    out = dict(chosen={bits: accuracy(net, chosen(net), bits, names, some, d.y_test[:pictures]) for bits in (4, 3)})
    out["chosen"]["weights"] = size(net, chosen(net))
    if (WEIGHTS / f"{net.task}_w4.npz").exists():
        out["chosen"]["trained"] = accuracy(Network.load(WEIGHTS / f"{net.task}_w4.npz"), [], 8, names, some, d.y_test[:pictures])
    out["modes"] = {4: accuracy(net, chosen(net), 4, sorted(set(MODES[net.task].values())), x, d.y_test)}
    return out


def accuracy(net, parts, bits, names, x, y):
    """Accuracy of the profiles `names` with the given parts at `bits` bits."""
    new = Network(net.task, list(net.dw), list(net.pw), net.fc, net.bits, net.own, net.bias, net.logit)
    for kind, i in parts:
        if kind == "fc":
            new.fc = coarse(net.fc, bits)
        else:
            getattr(new, kind)[i] = coarse(getattr(net, kind)[i], bits)
    e = Engine(new)
    return {n: float((e(n, x[net.profiles[n].size]).argmax(1) == y).mean()) for n in names}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("--pictures", type=int, default=5000)
    a = ap.parse_args()
    net, d = Network.load(WEIGHTS / f"{a.task}.npz"), data.load(a.task, "test")
    names = [MODES[a.task][m] for m in ("accurate", "fast")]
    x = {s: data.resize(d.x_test[:a.pictures], s) for s in {net.profiles[n].size for n in names}}
    y = d.y_test[:a.pictures]
    parts = sections(net)
    everything = [p for v in parts.values() for p in v]
    out = dict(task=a.task, pictures=a.pictures, profiles=names, reference=accuracy(net, [], 8, names, x, y), sections={}, everything={})
    print("reference", out["reference"], flush=True)
    for bits in (7, 6, 5, 4, 3):
        out["everything"][bits] = accuracy(net, everything, bits, names, x, y)
        print(f"{bits} bits everywhere", out["everything"][bits], flush=True)
    for k, v in parts.items():
        out["sections"][k] = {bits: accuracy(net, v, bits, names, x, y) for bits in (4, 3)}
        out["sections"][k]["weights"] = size(net, v)
        print(f"{k:24s}", {b: {n: round(100 * q, 2) for n, q in r.items()} for b, r in out["sections"][k].items() if b != "weights"}, flush=True)
    out.update(choice(net, names, d, a.pictures))
    print("pointwise layers but the first", out["chosen"], "\nthe modes on the complete test set, four bits, rounded only", out["modes"][4], flush=True)
    (ROOT / "results" / f"bits_{a.task}.json").write_text(json.dumps(out, indent=1) + "\n")
