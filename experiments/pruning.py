"""Pruning without training: single weights become zero, the smallest ones of every output channel. What does it cost, and what would it save?

    python -m camnet.data cifar10                    # with the training pictures
    python experiments/pruning.py cifar10

A removed weight also removes the mean of its products from the sum. The offset of the channel takes it over; the means come from training pictures.
The arithmetic does not change, so the C++ engine computes the accuracy on the complete test set. The first pointwise layer and the depthwise filters
stay as they are.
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
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import MODES


def pruned(net, name, share, means):
    """The profile `name` with the given share of zeros in every row of its pointwise layers 2 ... and the number of products that are left."""
    p = net.profiles[name]
    new = Network(net.task, net.dw, list(net.pw), net.fc, net.bits, {**net.own, name: list(net.own[name])}, net.bias, net.logit)
    left = 0
    for i, l in enumerate(p.layers()):
        w = net.pw[i][:l.outputs, :l.inputs].astype(np.int32)
        if i and share:
            cut = np.argsort(np.abs(w), 1, kind="stable")[:, :round(share * l.inputs)]
            gone = np.zeros_like(w)
            np.put_along_axis(gone, cut, np.take_along_axis(w, cut, 1), 1)
            w = w - gone
            full = net.pw[i].copy()
            full[:l.outputs, :l.inputs] = w
            new.pw[i] = full
            o = list(net.own[name][i])
            o[3] = o[3] + np.rint(gone @ means[i]).astype(o[3].dtype)
            new.own[name][i] = tuple(o)
        left += l.out_size ** 2 * (9 * l.inputs + l.outputs * (l.inputs - (round(share * l.inputs) if i else 0)))
    return new, left + p.macs - sum(l.out_size ** 2 * l.inputs * (9 + l.outputs) for l in p.layers())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("--shares", type=float, nargs="+", default=[0, .25, .5, .625, .75, .875])
    a = ap.parse_args()
    net, name, trace = Network.load(WEIGHTS / f"{a.task}.npz"), MODES[a.task]["accurate"], []
    size = net.profiles[name].size
    train = data.load(a.task)
    run(net, name, data.resize(train.x_train[:400], size), trace)
    means = [t.astype(np.float64).mean((0, 1, 2)) for t in trace[::2]]           # the inputs of every pointwise step
    x, y, rows = data.resize(train.x_test, size), train.y_test, []
    for share in a.shares:
        new, left = pruned(net, name, share, means)
        rows.append(dict(zeros=share, accuracy=float((Engine(new)(name, x).argmax(1) == y).mean()), macs=int(left)))
        print(f"{100 * share:5.1f} % zeros: {100 * rows[-1]['accuracy']:.2f} %, {left / 1e6:.2f} million products left", flush=True)
    (ROOT / "results" / f"pruning_{a.task}.json").write_text(json.dumps(dict(task=a.task, profile=name, pictures=len(y), rows=rows), indent=1) + "\n")
