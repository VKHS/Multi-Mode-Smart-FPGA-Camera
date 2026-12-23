"""The integer network: the only arithmetic of this repository after training. Processor code, Verilog, HLS C++ and bitstream compute exactly this.

    activation  x    0 ... 255
    weight      w    -127 ... 127 (or -7 ... 7)
    sum         a    = sum of w x                             25 bits with sign
    result      y    = clamp(((a + b) m) >> s, 0, 255)        b: 25 bits with sign, m: 17 bits, s: 17 ... 31

b holds the offset of the normalisation and also the half that turns the shift into a rounding, so the chip needs no adder for rounding.
The classifier has no such step: its sums over all pixels, 32 bits with sign, plus an offset per class are the result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .nets import MODES, NETS, TASKS, Profile

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SUM_BITS, MUL_BITS, SHIFT_MIN, SHIFT_MAX = 25, 17, 17, 31


def fold(scale, offset):
    """Real numbers y = scale * (a + offset) -> b, m, s with clamp(((a + b) m) >> s) = clamp(round(y))."""
    scale, offset = np.asarray(scale, np.float64), np.asarray(offset, np.float64)
    small = scale < 2.0 ** -16                                        # a channel that is constant: keep its value, its step no longer matters
    value = scale * offset
    scale = np.where(small, 2.0 ** -16, scale)
    offset = np.where(small, value * 2.0 ** 16, offset)
    assert (scale < 1).all(), "a scale of one or more does not fit the shifter"
    s = np.clip(MUL_BITS - 1 - np.floor(np.log2(scale)).astype(int), SHIFT_MIN, SHIFT_MAX)
    m = np.rint(scale * 2.0 ** s).astype(np.int64)
    over = m >= 1 << MUL_BITS
    s, m = np.where(over, s - 1, s), np.where(over, m >> 1, m)
    top = (1 << SUM_BITS - 1) - 1
    b = np.clip(np.rint(offset + 0.5 / scale), -top, top).astype(np.int64)
    return b.astype(np.int32), m.astype(np.int32), s.astype(np.uint8)


def requantise(a, b, m, s, top=255):
    """The last line of the table above, for arrays whose last axis is the channel."""
    return np.clip((a.astype(np.int64) + b) * m.astype(np.int64) >> s.astype(np.int64), 0, top).astype(np.uint8)


class Network:
    """Integer weights of a task and, per profile, what belongs to it alone.

    dw[l] [inputs, 9], pw[l] [outputs, inputs], fc [classes, channels]; bits[l] of the pointwise weights
    top: largest activation, 255; 15 for the network of the design with one circuit per layer
    own[profile][l] = (b, m, s of the depthwise step, b, m, s of the pointwise step); bias[profile] [classes]; logit[profile]: value of one unit
    about: for a network with classes of its own (camnet/teach.py): its row in TASKS, its modes and the names of its classes. Otherwise None
    """

    def __init__(self, task, dw, pw, fc, bits, own, bias, logit, accuracy=None, top=255, about=None):
        self.task, self.dw, self.pw, self.fc, self.bits, self.own, self.bias, self.logit = task, dw, pw, fc, bits, own, bias, logit
        self.accuracy, self.top, self.about = accuracy or {}, top, about
        if about:
            TASKS[task] = dict(net=about["net"], colours=about["colours"], classes=len(about["names"]), sizes=tuple(about["sizes"]))
            MODES[task] = dict(about["modes"])
        self.profiles = {n: Profile(task, *self._parse(n)) for n in own}

    @staticmethod
    def _parse(name):
        w, r = name[1:].split("_r")
        return int(w) / 100, int(r)

    @property
    def colours(self):
        return TASKS[self.task]["colours"]

    def weights_of(self, name):
        """The part of the shared weights that a profile uses."""
        ls = self.profiles[name].layers()
        return [(self.dw[i][:l.inputs], self.pw[i][:l.outputs, :l.inputs]) for i, l in enumerate(ls)], self.fc[:, :ls[-1].outputs]

    # ------------------------------------------------------------------ file
    def save(self, path):
        meta = dict(task=self.task, bits=list(map(int, self.bits)), profiles=list(self.own), logit=self.logit, accuracy=self.accuracy, top=self.top)
        z = {"meta": np.frombuffer(json.dumps(dict(meta, about=self.about) if self.about else meta).encode(), np.uint8)}
        for i, (d, p) in enumerate(zip(self.dw, self.pw)):
            z[f"dw{i}"], z[f"pw{i}"] = d.astype(np.int8), p.astype(np.int8)
        z["fc"] = self.fc.astype(np.int8)
        for n, ls in self.own.items():
            for k, part in enumerate(("dwb", "dwm", "dws", "pwb", "pwm", "pws")):
                z[f"{n}.{part}"] = np.concatenate([l[k] for l in ls])
            z[f"{n}.fcb"] = self.bias[n].astype(np.int32)
        Path(path).parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **z)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.suffix:
            path = WEIGHTS / f"{path}.npz"
        z = np.load(path)
        m = json.loads(bytes(z["meta"]))
        n = len(m["bits"])
        own, bias, about = {}, {}, m.get("about")
        if about:                                                       # a file from a stranger may say anything
            cls._sound(m, about, z["fc"])
            TASKS[m["task"]] = dict(net=about["net"], colours=about["colours"], classes=len(about["names"]), sizes=tuple(about["sizes"]))
        for p in m["profiles"]:
            ls = Profile(m["task"], *cls._parse(p)).layers()
            ci, co = np.cumsum([0] + [l.inputs for l in ls]), np.cumsum([0] + [l.outputs for l in ls])
            own[p] = [tuple(z[f"{p}.{k}"][ci[i]:ci[i + 1]] for k in ("dwb", "dwm", "dws")) + tuple(z[f"{p}.{k}"][co[i]:co[i + 1]] for k in ("pwb", "pwm", "pws")) for i in range(n)]
            bias[p] = z[f"{p}.fcb"]
        return cls(m["task"], [z[f"dw{i}"] for i in range(n)], [z[f"pw{i}"] for i in range(n)], z["fc"], m["bits"], own, bias, m["logit"], m["accuracy"], m.get("top", 255), about)

    @staticmethod
    def _sound(m, about, fc):
        """An error with a reason in the place of a riddle later on."""
        names, modes = about.get("names", []), about.get("modes", {})
        if m["task"] in TASKS and "tag" in TASKS[m["task"]]:
            raise ValueError(f"a network with classes of its own cannot be called {m['task']!r}, like one of the datasets")
        if about.get("net") not in NETS or about.get("colours") not in (1, 3) or len(names) != fc.shape[0] or not set(modes.values()) <= set(m["profiles"]) or not modes:
            raise ValueError("the description of the network does not fit its numbers")

    def check(self):
        """Every sum and every offset fits the widths of the arithmetic, for any picture."""
        top, worst = 1 << SUM_BITS - 1, 0
        for n in self.own:
            ls, fc = self.weights_of(n)
            for (d, p), o in zip(ls, self.own[n]):
                for w, (b, m, s) in ((d, o[:3]), (p, o[3:])):
                    w = w.astype(np.int64)
                    hi, lo = np.maximum(w, 0).sum(1) * 255, np.minimum(w, 0).sum(1) * 255
                    assert (hi < top).all() and (lo >= -top).all() and (hi + b < top).all() and (lo + b >= -top).all(), (n, "a sum can overflow")
                    assert (m >= 0).all() and (m < 1 << MUL_BITS).all() and (s >= SHIFT_MIN).all() and (s <= SHIFT_MAX).all()
                    worst = max(worst, int(np.abs(np.stack([hi, lo, hi + b, lo + b])).max()))
            px = self.profiles[n].layers()[-1].out_size ** 2
            assert np.abs(fc.astype(np.int64)).sum(1).max() * 255 * px + np.abs(self.bias[n]).max() < 1 << 31
        return worst


# ---------------------------------------------------------------------- reference in NumPy
def words(x):
    """Pictures of bytes [n, r, r, 1 or 3] -> the first map [n, r, r, 8]: grey eight times, or RGBRGBRG."""
    return x[..., [c % x.shape[3] for c in range(8)]]


def depthwise(x, w, stride):
    """Sums of a 3 x 3 depthwise layer with a border of zeros. x [n, h, w, c] bytes, w [c, 9]."""
    n, h, v, c = x.shape
    p = np.zeros((n, h + 2, v + 2, c), np.int32)
    p[:, 1:-1, 1:-1] = x
    oh, ov = (h + stride - 1) // stride, (v + stride - 1) // stride
    a = np.zeros((n, oh, ov, c), np.int32)
    for k in range(9):
        a += p[:, k // 3:k // 3 + h:stride, k % 3:k % 3 + v:stride] * w[:, k].astype(np.int32)
    return a


def run(net, name, x, trace=None):
    """All layers of a profile for pictures x [n, r, r, colours]; returns the sums of the classes [n, classes]. trace: a list for the maps."""
    prof = net.profiles[name]
    assert x.shape[1] == prof.size
    x = words(x)
    ls, fc = net.weights_of(name)
    for i, (l, (d, p), o) in enumerate(zip(prof.layers(), ls, net.own[name])):
        if i == 0:
            x = np.concatenate([x] * (l.inputs // 8), 3)
        t = requantise(depthwise(x, d, l.stride), *o[:3], net.top)
        x = requantise(t.astype(np.int32) @ p.T.astype(np.int32), *o[3:], net.top)
        if trace is not None:
            trace += [t, x]
    return x.astype(np.int32).sum((1, 2)) @ fc.T.astype(np.int32) + net.bias[name]
