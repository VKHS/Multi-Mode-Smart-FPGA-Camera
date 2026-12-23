"""Networks whose answers are known without running them. They are built by hand, not trained, and they fit the same commands, memories and modes.

    counter("mnist")          says how many white pixels a picture has, 0 ... 9; counter("tinyimagenet") counts the red ones up to 199
    compass("mnist")          says which way a line runs:  -  /  |  \\
    conveyor(...)             hands every byte of the picture on, one step up, down, left or right per layer
    shuffled(net, name)       the same network with its channels in another order: other multipliers and memories, the same answers

All other tests of this repository compare one version of the arithmetic with another one. An error that all of them share would stay unseen. Here the
right answer comes from outside: from a formula, or from the way the picture was made. by_the_book() is the network once more, written with nothing but
loops and Python's whole numbers.

The weights look random and are used by all lanes. The trick: channels of the same kind carry the same map, so a row of weights only has to have a known
sum over its own kind and the sum zero over every other kind. What a layer multiplies in, the scale of its result takes out again. The known sums are
small, no larger than what one white pixel is worth. So a single weight that is off by one moves a result by at least one, and rounding cannot hide it.
"""
from __future__ import annotations

import numpy as np

from .integers import Network, fold
from .nets import NETS, TASKS, WIDTHS, Profile

DIRECTIONS = "-/|\\"
LINES = np.array([[-1, -1, -1, 2, 2, 2, -1, -1, -1], [-1, -1, 2, -1, 2, -1, 2, -1, -1], [-1, 2, -1, -1, 2, -1, -1, 2, -1], [2, -1, -1, -1, 2, -1, -1, -1, 2]])


def register(name, layers, colours=1, classes=10, sizes=(16,)):
    """An architecture that is in no table: [(channels, stride)], as in camnet/nets.py."""
    NETS[name], TASKS[name] = list(layers), dict(net=name, colours=colours, classes=classes, sizes=tuple(sizes))
    return name


def mixture(rng, inputs, outputs, limit, most):
    """Weights [outputs, inputs] for channels of the kinds `inputs` and `outputs`. Up to the end of every group of eight inputs the weights of the own kind add
    up to 2 ... most, those of another kind to zero. So the rule also holds for a narrow profile, which uses the first groups only."""
    w = np.zeros((len(outputs), len(inputs)), np.int64)
    for o, own in enumerate(outputs):
        before = 0
        for g in range(0, len(inputs), 8):
            now = int(rng.integers(2, most + 1))
            for kind in set(inputs[g:g + 8]):
                at = [i for i in range(g, min(g + 8, len(inputs))) if inputs[i] == kind]
                while True:
                    v = rng.integers(-limit, limit + 1, len(at))
                    v[-1] = (now - before if kind == own else 0) - v[:-1].sum()
                    if abs(v[-1]) <= limit:
                        break
                w[o, at] = rng.permutation(v)
            before = now
    return w


def _build(task, first, kinds, answer, seed, top, limit, names):
    """The part that all have in common: from the second step on, every pixel of a map is handed on or added to its three neighbours, exactly.

    first(channel, layer) -> (nine weights, scale) of the first depthwise step; kinds: of its inputs and of all later channels;
    answer(rng, kinds of the last layer) -> weights of the classes, function (channels) -> offsets
    """
    rng, value = np.random.default_rng(seed), worth(task, top)
    small = min(limit, max(3, 2 * value - 1))                                   # a white pixel times 1 / small is at least a half: enough to be rounded up
    chosen = [p for p in (Profile(task, w, r) for r in TASKS[task]["sizes"] for w in WIDTHS) if names is None or p.name in names]
    full = max(chosen, key=lambda p: p.width).layers()
    here, dw, pw, scale = kinds[0], [], [], []
    for i, l in enumerate(full):
        if i == 0:
            rows = [first(rng, c, l) for c in range(l.inputs)]
            dw.append(np.stack([r[0] for r in rows]))
            scale.append(np.array([r[1] for r in rows]))
        else:
            w = rng.integers(2, small + 1, l.inputs)
            dw.append(w[:, None] * (np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]) if l.stride == 2 else np.eye(9, dtype=int)[4]))
            scale.append(1 / w)
        after = [kinds[1][o % len(kinds[1])] for o in range(l.outputs)]
        pw.append(mixture(rng, here, after, limit, min(limit, max(3, value))))
        own = np.array(here)[None] == np.array(after)[:, None]
        scale.append(pw[-1] * own)                                              # its partial sums are the scales of the profiles
        here = after
    fc, offsets, units = answer(rng, here)
    net = Network(task, [w.astype(np.int8) for w in dw], [w.astype(np.int8) for w in pw], fc.astype(np.int8), [8 if limit == 127 else 4] * len(full), {}, {}, {}, top=top)
    for p in chosen:
        ls = p.layers()
        net.profiles[p.name] = p
        net.own[p.name] = [fold(scale[2 * i][:l.inputs], np.zeros(l.inputs)) + fold(1 / scale[2 * i + 1][:l.outputs, :l.inputs].sum(1), np.zeros(l.outputs)) for i, l in enumerate(ls)]
        net.bias[p.name], net.logit[p.name] = offsets(ls[-1].outputs).astype(np.int32), units(ls[-1].outputs)
    net.check()
    return net


def worth(task, top=255):
    """What one white pixel adds to a map: as much as possible while a white square, all of which ends in one pixel, still fits into a byte."""
    return max(1, top >> 2 * sum(s == 2 for _, s in NETS[TASKS[task]["net"]]))


def counter(task, seed=0, top=255, limit=127, names=None):
    """The number of white pixels (in colour: of pixels with full red), up to the last class. For any other picture light() has the formula.

    A step of 2 adds two by two pixels, so the sum over a map never changes: n times what one pixel is worth, A. The score of class c is
    A n k (c - middle) - A k c^2 / 2 and a part that all classes share. It is largest for c = n.
    """
    value, colours, classes = worth(task, top), TASKS[task]["colours"], TASKS[task]["classes"]

    def first(rng, c, l):
        w = int(rng.integers(2, min(limit, max(3, 2 * value - 1)) + 1))
        return w * (np.array([0, 0, 0, 0, 1, 1, 0, 1, 1]) if l.stride == 2 else np.eye(9, dtype=int)[4]), value / (255 * w)

    def answer(rng, last):
        middle = classes // 2
        k = max(1, 105 // max(middle, classes - 1 - middle, 1))
        shared = rng.integers(-(127 - k * middle), 127 - k * middle + 1, len(last))
        c = np.arange(classes)
        return k * (c - middle)[:, None] + shared[None], lambda n: -(value * n * k * c * c // 2), lambda n: 16 / (value * n * k)

    red = [c % 8 % colours for c in range(24 if colours == 3 else 8)]
    return _build(task, first, (red, [0]), answer, seed, top, limit, names)


def light(net, name, pictures):
    """The sums of a counter for any pictures [n, r, r, colours], from the formula alone: [n, classes]."""
    value, l = worth(net.task, net.top), net.profiles[name].layers()[0]
    red = pictures[..., 0].astype(np.int64)
    if l.stride == 2:                                                           # the first step adds up four pixels before it rounds
        red = red[:, 0::2, 0::2] + red[:, 0::2, 1::2] + red[:, 1::2, 0::2] + red[:, 1::2, 1::2]
    units = ((2 * red * value + 255) // 510).sum((1, 2))
    last = net.profiles[name].layers()[-1].outputs
    return units[:, None] * net.fc[:, :last].astype(np.int64).sum(1)[None] + net.bias[name]


def compass(task="mnist", seed=0, top=255, limit=127, names=None):
    """The direction of a bright line on black, one of DIRECTIONS. Four filters look for the four directions: six for a pixel on a line of their own, at most
    two for one beside it or on any other line. What they find is added up over the picture, and the largest sum wins."""
    value, classes = worth(task, top), TASKS[task]["classes"]

    def first(rng, c, l):
        assert l.stride == 1
        w = int(rng.integers(2, limit // 2 + 1))
        return w * LINES[c % 4], 1 / (w * (1530 // value | 1))                     # 1530 = 6 * 255; an odd divisor has no ties, so all copies round alike

    def answer(rng, last):
        fc = np.stack([np.where(np.array(last) == k, 90, -30) for k in range(classes)]) + rng.integers(-30, 31, len(last))[None]
        return fc, lambda n: np.where(np.arange(classes) < 4, 0, -1 << 29), lambda n: 1 / (30 * n * value)

    return _build(task, first, ([c % 4 for c in range(8)], [0, 1, 2, 3]), answer, seed, top, limit, names)


def line(size, direction, offset, brightness=255):
    """A line one pixel wide across a black picture [r, r, 1]; offset: from the middle, in pixels."""
    y, x = np.mgrid[:size, :size]
    at = {"-": y - size // 2, "|": x - size // 2, "/": x + y - size + 1, "\\": x - y}[direction]
    return np.where(at == offset, brightness, 0).astype(np.uint8)[..., None]


def conveyor(seed=0, layers=((16, 1), (16, 2), (24, 1), (24, 1), (32, 2), (32, 1)), size=32, colours=1, classes=16):
    """Every kernel has one weight, every pointwise row as well. Returns (network, name, plan); plan[l]: (position in the kernel per input channel, source of every
    output channel, stride). moved() says what each map has to be."""
    task = register("conveyor", layers, colours, classes, (size,))
    rng, p = np.random.default_rng(seed), Profile(task, 1.0, size)
    dw, pw, own, plan = [], [], [], []
    for l in p.layers():
        at, source = rng.integers(0, 9, l.inputs), rng.permutation(np.arange(l.outputs) % l.inputs)
        at[:9] = rng.permutation(9)[:len(at[:9])]                               # all nine positions, as far as there are channels
        a, b = rng.integers(2, 128, l.inputs), rng.integers(2, 128, l.outputs)
        d, w = np.zeros((l.inputs, 9), np.int8), np.zeros((l.outputs, l.inputs), np.int8)
        d[np.arange(l.inputs), at], w[np.arange(l.outputs), source] = a, b
        dw.append(d), pw.append(w), own.append(fold(1 / a, np.zeros(l.inputs)) + fold(1 / b, np.zeros(l.outputs))), plan.append((at, source, l.stride))
    fc = rng.integers(-127, 128, (classes, l.outputs)).astype(np.int8)
    net = Network(task, dw, pw, fc, [8] * len(pw), {}, {}, {})
    net.profiles[p.name], net.own[p.name], net.bias[p.name], net.logit[p.name] = p, own, rng.integers(-1 << 20, 1 << 20, classes).astype(np.int32), 1e-6
    net.check()
    return net, p.name, plan


def moved(picture, plan):
    """The maps that a conveyor has to produce, layer by layer [r, r, channels]: pixels are only fetched from another place, or are zero outside of the map."""
    x, maps = picture[..., [c % 8 % picture.shape[2] for c in range(len(plan[0][0]))]], []
    for at, source, stride in plan:
        n = len(x)
        out = (n + stride - 1) // stride
        t = np.zeros((out, out, len(at)), np.uint8)
        for c, k in enumerate(at.tolist()):
            for i in range(out):
                for j in range(out):
                    u, v = stride * i + k // 3 - 1, stride * j + k % 3 - 1
                    if 0 <= u < n and 0 <= v < n:
                        t[i, j, c] = x[u, v, c]
        x = t[..., source]
        maps.append(x)
    return maps


def by_the_book(net, name, picture):
    """One picture [r, r, colours] through a profile, in Python's whole numbers: the lines at the top of camnet/integers.py and nothing else. Returns the sums."""
    clamp = lambda a, b, m, s: min(net.top, max(0, (a + b) * m >> s))
    prof, (weights, fc) = net.profiles[name], net.weights_of(name)
    n, colours, pixels = prof.size, picture.shape[2], picture.tolist()
    x = [[[p[c % 8 % colours] for c in range(prof.layers()[0].inputs)] for p in row] for row in pixels]
    for l, (dw, pw), own in zip(prof.layers(), weights, net.own[name]):
        dw, pw, (db, dm, ds, pb, pm, ps) = dw.tolist(), pw.tolist(), [o.tolist() for o in own]
        after = []
        for i in range(l.out_size):
            row = []
            for j in range(l.out_size):
                places = [(l.stride * i + u - 1, l.stride * j + v - 1, 3 * u + v) for u in range(3) for v in range(3)]
                places = [q for q in places if 0 <= q[0] < n and 0 <= q[1] < n]
                t = [clamp(sum(dw[c][k] * x[u][v][c] for u, v, k in places), db[c], dm[c], ds[c]) for c in range(l.inputs)]
                row.append([clamp(sum(w * v for w, v in zip(pw[o], t)), pb[o], pm[o], ps[o]) for o in range(l.outputs)])
            after.append(row)
        x, n = after, l.out_size
    totals = [sum(x[i][j][c] for i in range(n) for j in range(n)) for c in range(l.outputs)]
    return np.array([sum(w * t for w, t in zip(row, totals)) + b for row, b in zip(fc.tolist(), net.bias[name].tolist())])


def shuffled(net, name, seed=0):
    """The profile `name` of a network with the channels of every layer in a random order. Every channel then meets other multipliers, adders and
    memories, and the sums of the classes must not change by a single unit."""
    rng, ls = np.random.default_rng(seed), net.profiles[name].layers()
    weights, fc = net.weights_of(name)
    order, dw, pw, own = np.arange(ls[0].inputs), [], [], []
    for l, (d, w), o in zip(ls, weights, net.own[name]):
        after = rng.permutation(l.outputs)
        dw.append(d[order]), pw.append(w[after][:, order])
        own.append(tuple(v[order] for v in o[:3]) + tuple(v[after] for v in o[3:]))
        order = after
    out = Network(net.task, dw, pw, fc[:, order], net.bits, {}, {}, {}, top=net.top)
    out.profiles[name], out.own[name], out.bias[name], out.logit[name] = net.profiles[name], own, net.bias[name], net.logit[name]
    return out
