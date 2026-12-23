"""Accuracy of the integer networks on the complete test sets: every profile, computed by the C++ engine (the same numbers as in the chip).

    python experiments/accuracy.py mnist fashion cifar10 tinyimagenet        # weights/<name>.npz; variants such as cifar10_w4 as well
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import data
from camnet.engine import Engine
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import TASKS


def evaluate(net, d):
    out = {}
    if net.top == 255:
        e = Engine(net)
    else:                                                             # four-bit activations: not on the processor, so NumPy
        e = lambda name, x: np.concatenate([run(net, name, x[i:i + 200]) for i in range(0, len(x), 200)])
    for name, p in net.profiles.items():
        sums = e(name, data.resize(d.x_test, p.size))
        order = np.argsort(-sums, 1, kind="stable")
        z = sums * net.logit[name]
        z = np.exp(z - z.max(1, keepdims=True))
        conf = (z / z.sum(1, keepdims=True)).max(1)
        hit = order[:, 0] == d.y_test
        out[name] = dict(top1=float(hit.mean()), top5=float((order[:, :5] == d.y_test[:, None]).any(1).mean()), confidence=float(conf.mean()), macs=p.macs, weights=p.parameters)
    return out


if __name__ == "__main__":
    for variant in sys.argv[1:]:
        net = Network.load(WEIGHTS / f"{variant}.npz")
        t = time.time()
        r = evaluate(net, data.load(net.task, "test"))
        trained = net.accuracy.get("training", {})
        (ROOT / "results" / f"accuracy_{variant}.json").write_text(json.dumps(dict(data=TASKS[net.task]["tag"], task=net.task, bits=list(map(int, net.bits)), profiles=r, in_training=trained), indent=1) + "\n")
        print(f"{variant}, {time.time() - t:.0f} s: " + "  ".join(f"{k} {100 * v['top1']:.2f}" + (f" (training {100 * trained[k]:.2f})" if k in trained else "") for k, v in r.items()), flush=True)
