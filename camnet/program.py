"""From integer networks to the 64-bit words that the accelerator reads. Everything goes through one stream: tables, pictures, layers.

    p = Program([net_a, net_b], modes={"cifar10": ["w100_r32", "w25_r32"], ...})
    p.tables                     # words that fill the memories of the chip, once
    p.frame("cifar10", "w25_r32", picture)     # words of one picture: pixels, one command per layer, end

Commands (bits 3:0 of the first word):

    1 LOAD   5:4 memory (0 pointwise weights, 1 depthwise weights, 2 pointwise constants, 3 depthwise constants), 31:16 first row, 55:32 words that follow
    2 IMAGE  5:4 format (0 grey, 1 RGB, 2 plain), 31:16 address, 47:32 memory words to write; the pixels follow
    3 RUN    one layer: flags and sizes, three more words
    4 READ   31:16 address, 47:32 memory words to send back
    5 END    answer: clocks 31:0, best class 47:32

The feature memory has 8,192 words of 128 bits: two neighbouring pixels with eight channels each. Word = row * words per row + pair * groups + group.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .integers import SHIFT_MIN, words

PI, PO, FEATURE_WORDS, PW_ROWS, DW_ROWS, CONSTANT_ROWS = 8, 16, 8192, 2048, 1024, 512
LOAD, IMAGE, RUN, READ, END = 1, 2, 3, 4, 5
BEATS = (16, 3, 6, 6)                                               # 64-bit words per row of the four tables
U = np.uint64


def pack(*fields):
    """(value, lowest bit, bits) ... -> one 64-bit word."""
    w = 0
    for v, at, n in fields:
        assert 0 <= v < 1 << n, (v, at, n)
        w |= int(v) << at
    return w


# ---------------------------------------------------------------------- tables
def pw_rows(w, bits):
    """Pointwise weights [outputs, inputs] -> rows [groups out * groups in, 128 bytes]. Byte 16 i + o of a row: input i of the group, output o.

    With four bits a byte holds two groups of inputs: the even one in its lower half.
    """
    o, i = w.shape
    go, gi = -(-o // PO), -(-i // PI)
    full = np.zeros((go * PO, gi * PI), np.int8)
    full[:o, :i] = w
    full = full.reshape(go, PO, gi, PI).transpose(0, 2, 3, 1)         # [go, gi, 8, 16]
    if bits == 4:
        full = np.concatenate([full, np.zeros((go, gi % 2, PI, PO), np.int8)], 1)
        full = ((full[:, 0::2] & 15) | (full[:, 1::2] & 15) << 4).astype(np.uint8).astype(np.int8)
    return full.reshape(go * full.shape[1], 128).view(np.uint8), full.shape[1]


def dw_rows(w):
    """Depthwise weights [inputs, 9] -> one row of 24 bytes per group and kernel row. Byte 8 k + c: column k, channel c."""
    return w.reshape(-1, 8, 3, 3).transpose(0, 2, 3, 1).reshape(-1, 24).view(np.uint8)


def constant_rows(b, m, s):
    """Offset, multiplier and shift of eight channels per row, 48 bits each."""
    v = (b.astype(np.int64) & (1 << 25) - 1) | m.astype(np.int64) << 25 | (s.astype(np.int64) - SHIFT_MIN) << 42
    return _lanes(v)


def class_rows(bias, classes):
    """Offsets of the classes, 32 bits each; places without a class can never win."""
    n = -(-classes // PO) * PO
    v = np.full(n, -(1 << 30), np.int64)
    v[:classes] = bias
    return _lanes(v & 0xFFFFFFFF)


def _lanes(v):
    out = np.zeros((-(-len(v) // 8), 8, 6), np.uint8)
    for k in range(6):
        out.reshape(-1, 6)[:len(v), k] = v >> 8 * k & 255
    return out.reshape(-1, 48)


# ---------------------------------------------------------------------- layers
@dataclass
class Run:
    """One RUN command. Sizes in the units of the hardware: groups of 8 inputs, groups of 16 outputs, pairs of pixels."""
    gi: int
    go: int
    wp: int                  # input pairs per row
    hi: int                  # input rows
    wo: int                  # output pairs per row
    ho: int                  # output rows
    inb: int = 0
    outb: int = 0
    dw: bool = True
    s2: bool = False
    bcast: bool = False
    pool: bool = False
    w4: bool = False
    odd: bool = False
    dwonly: bool = False
    half: bool = False
    pwb: int = 0
    pws: int = 0
    dwb: int = 0
    ppb: int = 0
    dpb: int = 0
    first_class: int = 0
    name: str = ""

    @property
    def stride(self):
        return self.wp * (1 if self.bcast else self.gi)

    @property
    def steps(self):
        return self.wp if not self.dw else 2 * self.wo if self.s2 else self.wp + 1

    @property
    def pairs(self):
        return self.ho * self.wo

    @property
    def out_words(self):
        return self.pairs * (0 if self.pool else self.gi if self.dwonly else 2 * self.go - self.half)

    def encode(self):
        h = pack((RUN, 0, 4), (self.dw, 4, 1), (self.s2, 5, 1), (self.bcast, 6, 1), (self.pool, 7, 1), (self.w4, 8, 1), (self.odd, 9, 1), (self.dwonly, 10, 1),
                 (self.half, 11, 1), (self.gi - 1, 12, 5), (self.go - 1, 17, 4), (self.steps - 1, 21, 8), (self.ho - 1, 29, 8), (self.wp, 37, 8), (self.hi, 45, 8))
        return [h, pack((self.inb, 0, 16), (self.outb, 16, 16), (self.stride, 32, 16), (self.first_class, 48, 16)),
                pack((self.pwb, 0, 16), (self.pws, 16, 16), (self.dwb, 32, 16)), pack((self.ppb, 0, 16), (self.dpb, 16, 16), (self.pairs, 32, 16))]


def place(runs, first):
    """Addresses in the feature memory: the maps stand alternately at the bottom and at the top.

    If two neighbours do not fit side by side, a map may run over the one that it is computed from: it has to start far enough below it that no row is
    overwritten before its last use. With map i at address a[i] every layer asks for one of two things,

        a[i + 1] >= a[i] + size[i]        the result stands above the input, or
        a[i] >= a[i + 1] + distance[i]    it stands below, possibly overlapping

    and the lowest addresses that satisfy a choice for every layer follow from going through the chain. All choices are tried.
    """
    maps = [r for r in runs if not r.pool]
    size = [first] + [r.out_words for r in maps]
    n = len(maps)
    if all(a + b <= FEATURE_WORDS for a, b in zip(size, size[1:])):
        at = [0 if i % 2 == 0 else FEATURE_WORDS - s for i, s in enumerate(size)]
    else:
        distance, best = [_distance(r) for r in maps], None
        for choice in range(1 << n):
            at = [0] * (n + 1)
            for _ in range(n):                                        # longest paths in a chain: at most n rounds
                for i in range(n):
                    if choice >> i & 1:
                        at[i] = max(at[i], at[i + 1] + distance[i])
                    else:
                        at[i + 1] = max(at[i + 1], at[i] + size[i])
            top = max(a + s for a, s in zip(at, size))
            if best is None or top < best[0]:
                best = top, at
        if best[0] > FEATURE_WORDS:
            raise ValueError(f"the maps need {best[0]} words, the feature memory has {FEATURE_WORDS}")
        at = best[1]
    for i, r in enumerate(maps):
        r.inb, r.outb = at[i], at[i + 1]
    for r in runs[n:]:
        r.inb = at[n]
    return runs


def _distance(r):
    """How far the input has to stand above the result: while output row y is written, the input rows from the one above its window on are still needed."""
    per = r.out_words // r.ho
    return max(max(0, (y + 1) * per - max(0, (2 * y if r.s2 else y) - (1 if r.dw else 0)) * r.stride) for y in range(r.ho))


def lower(net, name, where, fused=True):
    """Layers of a profile -> RUN commands. where: first rows of its tables. fused=False: every separable layer as two commands."""
    prof = net.profiles[name]
    runs, dpb, ppb = [], where["dp"], where["pp"]
    for i, l in enumerate(prof.layers()):
        gi, go, half = l.inputs // 8, -(-l.outputs // PO), l.outputs % PO != 0
        wp, wo = -(-l.size // 2), -(-l.out_size // 2)
        row = dict(gi=gi, go=go, half=half, hi=l.size, ho=l.out_size, wp=wp, wo=wo, s2=l.stride == 2, bcast=i == 0 and gi > 1, odd=l.size % 2 == 1, w4=net.bits[i] == 4,
                   pwb=where["pw"][i], pws=where["pws"][i], dwb=where["dw"][i], dpb=dpb, ppb=ppb, name=f"layer {i + 1}")
        if fused:
            runs.append(Run(**row))
        else:
            runs.append(Run(**{**row, "dwonly": True, "go": 1, "half": False, "name": f"layer {i + 1}, depthwise"}))
            runs.append(Run(**{**row, "dw": False, "s2": False, "bcast": False, "hi": l.out_size, "wp": wo, "odd": l.out_size % 2 == 1, "name": f"layer {i + 1}, pointwise"}))
        dpb, ppb = dpb + gi, ppb + l.outputs // 8
    n, c = l.out_size, l.outputs
    for k in range(-(-prof.classes // PO)):
        wp = -(-n // 2)
        runs.append(Run(gi=c // 8, go=1, wp=wp, hi=n, wo=wp, ho=n, dw=False, pool=True, odd=n % 2 == 1, pwb=where["pw"][-1] + k * where["pws"][-1], pws=0, ppb=ppb + 2 * k,
                        first_class=PO * k, name="classes" + (f" {PO * k} to {min(PO * k + PO, prof.classes) - 1}" if prof.classes > PO else "")))
    first = prof.size * -(-prof.size // 2)                           # the picture: one word per pair
    return place(runs, first), ppb + 2 * -(-prof.classes // PO) - where["pp"], dpb - where["dp"]


def choose_guests(sizes):
    """sizes: (pointwise rows, depthwise rows, cost) of the constants of every profile. All constants that fit stay in the chip. The others are guests:
    they share one space behind the residents, as large as the largest of them, and their constants travel with every picture. Returns the positions
    of the guests: as few as possible, and among equal numbers those with the smallest cost.

    A layer has an offset for every output, but the depthwise step needs one for every input, so the first table is always the fuller one and decides
    alone. For each size that the largest guest may have, the guests must take away a certain number of rows; a table of the cheapest choices of k
    guests, filled profile by profile, finds them."""
    assert all(dw <= pw for pw, dw, _ in sizes)
    total, best = sum(pw for pw, _, _ in sizes), None
    if total <= CONSTANT_ROWS:
        return ()
    if max(pw for pw, _, _ in sizes) > CONSTANT_ROWS:
        raise ValueError("the constants of a single profile do not fit")
    for top in sorted({pw for pw, _, _ in sizes}):
        items = sorted((i for i in range(len(sizes)) if sizes[i][0] <= top), key=lambda i: -sizes[i][0])
        rows, need = [sizes[i][0] for i in items], total + top - CONSTANT_ROWS
        k = next((k for k in range(1, len(rows) + 1) if sum(rows[:k]) >= need), None)          # the k largest ones are enough
        if k is None or best and k > best[0]:
            continue
        choices = {(0, 0): (0, ())}                                 # (guests, rows that they take away): the cheapest such choice
        for at, i in enumerate(items):
            for (n, r), (cost, g) in list(choices.items()):
                new = cost + sizes[i][2], tuple(sorted((*g, i)))
                if n < k and r + rows[at] + sum(rows[at + 1:at + k - n]) >= need:
                    key = n + 1, r + rows[at]
                    choices[key] = min(choices.get(key, new), new)
        found = min((k, *c) for (n, r), c in choices.items() if n == k and r >= need)
        best = min(best or found, found)
    return best[2]


class Program:
    """Tables and commands of one or several networks that live in the chip together.

    modes: {task: [profile names]}, default all. Weights are loaded once. The constants of the profiles stay in the chip as far as there is room
    (choose_guests); the others are brought along with every picture, two to five percent more clocks.
    """

    def __init__(self, nets, modes=None, fused=True):
        self.nets = {n.task: n for n in nets}
        self.tables, self.profiles, self.rows = [], {}, dict(pw=0, dw=0, pp=0, dp=0)
        r = self.rows
        wanted = []
        for n in nets:
            pw, pws, dw = [], [], []
            for w, b in [*zip(n.pw, n.bits), (n.fc, 8)]:
                rows, per = pw_rows(w, b)
                pw.append(r["pw"]), pws.append(per)
                self._load(0, r["pw"], rows)
                r["pw"] += len(rows)
            for w in n.dw:
                rows = dw_rows(w)
                dw.append(r["dw"])
                self._load(1, r["dw"], rows)
                r["dw"] += len(rows)
            for name in (modes or {}).get(n.task, list(n.own)):
                ls = n.profiles[name].layers()
                npp, ndp = sum(l.outputs for l in ls) // 8 + 2 * -(-n.profiles[name].classes // PO), sum(l.inputs for l in ls) // 8
                wanted.append((n, name, dict(pw=pw, pws=pws, dw=dw), npp, ndp))
        if r["pw"] > PW_ROWS or r["dw"] > DW_ROWS:
            raise ValueError(f"{r['pw']} of {PW_ROWS} pointwise and {r['dw']} of {DW_ROWS} depthwise rows: the weights do not fit")
        guests = choose_guests([(npp, ndp, Fraction(npp + ndp, n.profiles[name].macs)) for n, name, _, npp, ndp in wanted])
        for i, (n, name, where, npp, ndp) in sorted(enumerate(wanted), key=lambda t: t[0] in guests):     # the residents first
            where.update(pp=r["pp"], dp=r["dp"])
            runs, *_ = lower(n, name, where, fused)
            pp, dp = self._constants(n, name)
            assert (len(pp), len(dp)) == (npp, ndp)
            own = [] if i in guests else None
            self._load(2, r["pp"], pp, own), self._load(3, r["dp"], dp, own)
            self.profiles[n.task, name] = runs, own or []
            if i not in guests:
                r["pp"], r["dp"] = r["pp"] + npp, r["dp"] + ndp
        self.tables = np.concatenate(self.tables)

    def extra_clocks(self, task, name):
        """What a guest pays per picture: one clock for every word of its constants."""
        return sum(len(w) for w in self.profiles[task, name][1])

    @staticmethod
    def _constants(n, name):
        pp = np.concatenate([constant_rows(*o[3:]) for o in n.own[name]] + [class_rows(n.bias[name], n.profiles[name].classes)])
        return pp, np.concatenate([constant_rows(*o[:3]) for o in n.own[name]])

    def _load(self, memory, row, rows, into=None):
        data = np.frombuffer(np.ascontiguousarray(rows).tobytes(), U)
        assert len(data) == len(rows) * BEATS[memory]
        (self.tables if into is None else into).append(np.concatenate([[U(pack((LOAD, 0, 4), (memory, 4, 2), (row, 16, 16), (len(data), 32, 24)))], data]))

    # -------------------------------------------------------------- one picture
    def image_words(self, task, name):
        """64-bit words of the pixels of one picture."""
        s = self.nets[task].profiles[name].size
        return s * s * self.nets[task].colours // 8

    def head(self, task, name):
        s = self.nets[task].profiles[name].size
        return np.array([pack((IMAGE, 0, 4), (self.nets[task].colours == 3, 4, 2), (self.profiles[task, name][0][0].inb, 16, 16), (s * s // 2, 32, 16))], U)

    def tail(self, task, name, read=False):
        """The commands behind the pixels. read=True: after every layer its map is sent back."""
        runs, own = self.profiles[task, name]
        out = [w for a in own for w in a.tolist()]
        for r in runs:
            out += r.encode()
            if read and not r.pool:
                out.append(pack((READ, 0, 4), (r.outb, 16, 16), (r.out_words, 32, 16)))
        return np.array(out + [END], U)

    def frame(self, task, name, picture, read=False):
        assert picture.shape[:2] == (self.nets[task].profiles[name].size,) * 2 and picture.size % 8 == 0
        return np.concatenate([self.head(task, name), np.frombuffer(np.ascontiguousarray(picture).tobytes(), U), self.tail(task, name, read)])

    def batch(self, task, name, pictures):
        """Several pictures and one END: the answer holds the sums of all of them, then one status."""
        parts = [np.concatenate([self.head(task, name), np.frombuffer(np.ascontiguousarray(x).tobytes(), U), self.tail(task, name)[:-1]]) for x in pictures]
        return np.concatenate(parts + [np.array([END], U)])

    def answer_words(self, task):
        """Words that come back: two sums per word, then the status."""
        return -(-self.nets[task].fc.shape[0] // PO) * (PO // 2) + 1

    def decode(self, task, answer):
        """-> sums of the classes, best class, clocks."""
        s = np.asarray(answer[:-1], U).view(np.int32)[: self.nets[task].fc.shape[0]]
        return s, int(answer[-1]) >> 32 & 0xFFFF, int(answer[-1]) & 0xFFFFFFFF


def map_words(x):
    """A map [h, w, c] as the feature memory holds it: 64-bit words, two per memory word. An odd last column is filled with zeros."""
    h, w, c = x.shape
    if w % 2:
        x = np.concatenate([x, np.zeros((h, 1, c), np.uint8)], 1)
    return np.ascontiguousarray(x.reshape(h, -1, 2, c // 8, 8).transpose(0, 1, 3, 2, 4)).reshape(-1, 8).view(U)[:, 0]


def used_words(x):
    """Which of these words belong to the map: beside an odd last column the accelerator leaves values that nobody reads."""
    h, w, c = x.shape
    v = np.ones((h, -(-w // 2), c // 8, 2), bool)
    if w % 2:
        v[:, -1, :, 1] = False
    return v.reshape(-1)


def first_map(picture):
    return words(picture[None])[0]
