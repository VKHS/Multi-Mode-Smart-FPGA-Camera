"""Chooses the pictures of the smoke test and stores them with the right sums in pynq/smoke.npz (needs the datasets, takes a minute).

One test picture per class of MNIST, Fashion-MNIST and CIFAR-10. For three classes of each set it is one on which the fast network is not sure and the
accurate one is right, so that the adaptive mode has something to do; for the others it is a clear one. Ten of the CIFAR-10 pictures, enlarged, also
stand for Tiny ImageNet: there only the sums count. The sums come from camnet/integers.py, the reference of the whole project.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pynq")]
from camnet import data
from camnet.engine import Engine
from camnet.integers import Network, run
from camnet.nets import MODES

LIMIT, HARD = 0.8, (2, 5, 8)                                       # limit of the adaptive mode; classes with a hard picture


def confidence(net, name, x):
    z = Engine(net)(name, x) * net.logit[name]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p.argmax(1), p.max(1)


def main():
    out = {}
    for task in ("mnist", "fashion", "cifar10"):
        net, d = Network.load(task), data.load(task, "test")
        fast, accurate = (confidence(net, MODES[task][m], data.resize(d.x_test, net.profiles[MODES[task][m]].size)) for m in ("fast", "accurate"))
        right = accurate[0] == d.y_test
        hard, clear = right & (fast[1] < LIMIT) & (accurate[1] > 0.9), right & (fast[0] == d.y_test) & (fast[1] > 0.95)
        pick = [int(np.flatnonzero((hard if c in HARD else clear) & (d.y_test == c))[0]) for c in range(10)]
        out[f"{task}/pictures"], out[f"{task}/numbers"] = d.x_test[pick], np.array(pick, np.int32)
        for name in MODES[task].values():
            out[f"{task}/{name}"] = run(net, name, data.resize(d.x_test[pick], net.profiles[name].size))
        print(f"{task}: test pictures {pick}")
    for task, file in (("mnist", "mnist_stream"), ("fashion", "fashion_stream"), ("cifar10", "cifar10_stream")):
        net = Network.load(file)
        (name,) = net.own
        out[f"{file}/{name}"] = run(net, name, data.resize(out[f"{task}/pictures"], net.profiles[name].size))
    net = Network.load("tinyimagenet")
    big = out["cifar10/pictures"].repeat(2, 1).repeat(2, 2)
    for name in MODES["tinyimagenet"].values():
        out[f"tinyimagenet/{name}"] = run(net, name, data.resize(big, net.profiles[name].size))
    path = ROOT / "pynq" / "smoke.npz"
    np.savez_compressed(path, **{k: v if v.dtype == np.uint8 else v.astype(np.int32) for k, v in out.items()})
    print(f"-> {path.relative_to(ROOT)}, {path.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
