"""Networks and pictures for the tests: trained ones from weights/, and random ones that reach the corners of the arithmetic."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet.integers import Network, depthwise, fold, requantise, words
from camnet.nets import TASKS, WIDTHS, Profile


def random_network(task, seed=0, bits=8, names=None, extreme=False, sizes=None):
    """Random integer weights, with offsets and scales that spread every layer's results over 0 ... 255. extreme: weights of -127 and 127 only."""
    rng = np.random.default_rng(seed)
    ps = [p for p in (Profile(task, w, r) for r in sizes or TASKS[task]["sizes"] for w in WIDTHS) if names is None or p.name in names]
    full = max(ps, key=lambda p: p.width).layers()
    top = 2 ** (bits - 1) - 1
    draw = (lambda s, t: rng.choice([-t, t], s)) if extreme else (lambda s, t: np.clip(np.rint(rng.normal(0, t / 2.5, s)), -t, t))
    dw = [draw((l.inputs, 9), 127).astype(np.int8) for l in full]
    pw = [draw((l.outputs, l.inputs), 127 if i == 0 else top).astype(np.int8) for i, l in enumerate(full)]
    fc = draw((TASKS[task]["classes"], full[-1].outputs), 127).astype(np.int8)
    net = Network(task, dw, pw, fc, [8] + [bits] * (len(full) - 1), {}, {}, {})
    for p in ps:
        x = words(rng.integers(0, 256, (2, p.size, p.size, TASKS[task]["colours"]), np.uint8))
        rows = []
        net.profiles[p.name] = p
        for i, (l, (d, w)) in enumerate(zip(p.layers(), net.weights_of(p.name)[0])):
            if i == 0:
                x = np.concatenate([x] * (l.inputs // 8), 3)
            row = ()
            for part in (0, 1):
                a = depthwise(x, d, l.stride) if part == 0 else x.astype(np.int32) @ w.T.astype(np.int32)
                f = a.reshape(-1, a.shape[-1]).astype(np.float64)
                k = fold(rng.uniform(60, 140, f.shape[1]) / (f.std(0) + 1), rng.uniform(-0.5, 1.5, f.shape[1]) * f.std(0) - f.mean(0))
                x = requantise(a, *k)
                row += k
            rows.append(row)
        net.own[p.name] = rows
        net.bias[p.name] = rng.integers(-1 << 20, 1 << 20, TASKS[task]["classes"]).astype(np.int32)
        net.logit[p.name] = 1e-6
    net.check()
    return net


def random_pictures(task, size, n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, size, size, TASKS[task]["colours"]), np.uint8)
