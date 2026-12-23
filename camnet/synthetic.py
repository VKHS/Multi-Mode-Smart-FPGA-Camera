"""Pictures that are computed, not photographed: how they were made is known to the last pixel, and with it the truth.

    stimuli(32, 1)                                 {name: picture}: black, white, checks, single pixels ... the edges of what a byte and a map can hold
    dots(7, 32), noise(...)                        pictures for the networks of camnet/known.py
    x, y, how = shapes(1000)                       the dataset "shapes": ten shapes of equal area at any place, size and angle, in noise
    x, y, how = shapes(1000, contrast=20, sigma=24)      the same with some of the factors held at one value
    Observer(32).posterior(x, how)                 the true probability of every class for every picture. No network can be right more often than its answers

Everything is tagged: the dataset is called synthetic in camnet/nets.py, and results that come from it carry data = "synthetic".

The generator uses whole numbers only (random numbers from SplitMix64, noise from a table of the normal distribution, edges from 4 x 4 points per pixel), so
every machine and every version of NumPy produces the same bytes. Background and contrast are chosen so that no pixel ever reaches 0 or 255: the noise stays
normally distributed, and the posterior is exact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from statistics import NormalDist

import numpy as np

KINDS = ["disc", "ring", "half disc", "crescent", "triangle", "square", "frame", "plus", "star", "bar"]
AREAS = (48, 68, 96, 136)                                             # in pixels, the same for all kinds: the amount of light says nothing about the class
TURNS, STEP = 64, 4                                                   # a turn has 64 steps; the dataset uses every fourth, 16 angles
REACH = 4                                                             # pixels to all sides of the middle
SIGMAS = (4, 8, 12, 16, 20, 24)                                       # standard deviation of the noise in grey levels
RATIOS = (8, 11, 16, 23, 32, 45, 64, 91, 128)                         # contrast : noise in sixteenths, 0.5 ... 8 in steps of 3 dB
SIDE, ROOM = 32, 4
U = np.uint64
PARTS = {"train": 1, "test": 2, "study": 3}                           # independent streams of random numbers


# ------------------------------------------------------------------ random numbers
def mixed(x):
    """SplitMix64: neighbouring counters become numbers without any visible connection."""
    x = np.asarray(x, U)
    x = (x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U(27))) * U(0x94D049BB133111EB)
    return x ^ (x >> U(31))


def stream(keys, first, count):
    """Numbers first ... first + count - 1 of every key [n] -> [n, count] of 64 bits."""
    return mixed(np.asarray(keys, U)[:, None] + np.arange(first + 1, first + count + 1, dtype=U)[None] * U(0x9E3779B97F4A7C15))


def below(bits, n):
    """64 random bits -> 0 ... n - 1."""
    return ((bits >> U(32)) * np.asarray(n, U) >> U(32)).astype(np.int64)


@lru_cache()
def normal_table():
    """65,536 equally likely values of the normal distribution, in units of 1 / 4096. The largest is 4.33."""
    half = [round(4096 * NormalDist().inv_cdf((32768 + i + 0.5) / 65536)) for i in range(32768)]
    return np.array([-v for v in reversed(half)] + half, np.int32)


def normal(keys, count, first=100):
    """[n, count] values of the normal distribution, in units of 1 / 4096."""
    w = stream(keys, first, -(-count // 4))
    return normal_table()[np.stack([(w >> U(16 * j)) & U(0xFFFF) for j in range(4)], 2).reshape(len(w), -1)[:, :count].astype(np.int64)]


def keys_of(numbers, part="study"):
    """Every picture has its own random numbers, whatever is computed before or beside it."""
    return mixed(np.asarray(numbers, U) + (U(PARTS[part]) << U(40)))


# ------------------------------------------------------------------ pictures at the edges
def stimuli(size, colours=1):
    y, x = np.mgrid[:size, :size]
    k = keys_of([size])
    edge = (y == 0) | (x == 0) | (y == size - 1) | (x == size - 1)
    grey = {
        "black": 0 * x, "white": 0 * x + 255, "darkest grey": 0 * x + 1, "brightest grey": 0 * x + 254, "middle grey": 0 * x + 128,
        "checks": 255 * ((x + y) % 2), "checks, inverted": 255 * ((x + y + 1) % 2), "checks of two": 255 * ((x // 2 + y // 2) % 2),
        "lines across": 255 * (y % 2), "lines upright": 255 * (x % 2), "border": 255 * edge, "all but the border": 255 * ~edge,
        "first pixel": 255 * ((y == 0) & (x == 0)), "last pixel": 255 * ((y == size - 1) & (x == size - 1)), "last of the first row": 255 * ((y == 0) & (x == size - 1)),
        "first of the last row": 255 * ((y == size - 1) & (x == 0)), "middle pixel": 255 * ((y == size // 2) & (x == size // 2)),
        "every byte": (y * size + x) % 256, "slope": 255 * x // (size - 1),
        "black or white": 255 * below(stream(k, 0, size * size), 2).reshape(size, size), "noise": below(stream(k, size * size, size * size), 256).reshape(size, size),
    }
    out = {n: np.repeat(p.astype(np.uint8)[..., None], colours, 2) for n, p in grey.items()}
    if colours == 3:
        for n, rgb in dict(red=(1, 0, 0), green=(0, 1, 0), blue=(0, 0, 1), yellow=(1, 1, 0)).items():
            out[n] = np.broadcast_to(255 * np.array(rgb, np.uint8), (size, size, 3)).copy()
        out["noise in colour"] = below(stream(k, 2 * size * size, 3 * size * size), 256).reshape(size, size, 3).astype(np.uint8)
    return out


def dots(n, size, colours=1, seed=0):
    """n white pixels on black at random places. In colour: n pixels with full red, some of them yellow, purple or white, among green and blue ones."""
    k = keys_of([(seed << 20) + (size << 12) + n])
    order = np.argsort(stream(k, 0, size * size)[0], kind="stable")
    x = np.zeros((size * size, colours), np.uint8)
    if colours == 3:
        x[:, 1:] = 255 * below(stream(k, size * size, 2 * size * size), 2).reshape(-1, 2)
    x[order[:n], 0] = 255
    return x.reshape(size, size, colours)


# ------------------------------------------------------------------ the dataset "shapes"
def cover(kind, turn, area, side=SIDE + 2 * ROOM):
    """How much of each pixel a shape covers, in sixteenths [side, side]. Its middle is the middle of the picture."""
    at = (2 * np.arange(4 * side, dtype=np.int64) + 1 - 4 * side)                                           # four points per pixel, in eighths of a pixel
    c, s = round(4096 * math.cos(2 * math.pi * turn / TURNS)), round(4096 * math.sin(2 * math.pi * turn / TURNS))
    x, y = at[None], at[:, None]
    u, v = x * c + y * s, y * c - x * s                                                                     # 1 pixel = 32,768
    r = lambda k: int(32768 * math.sqrt(area / k))
    if kind == "disc":
        on = u * u + v * v <= r(3.1416) ** 2
    elif kind == "ring":
        on = (u * u + v * v <= r(2.1913) ** 2) & (u * u + v * v >= int(0.55 * r(2.1913)) ** 2)
    elif kind == "half disc":
        w = v + int(0.4244 * r(1.5708))
        on = (u * u + w * w <= r(1.5708) ** 2) & (w >= 0)
    elif kind == "crescent":
        w = u - int(0.45 * r(1.3082))
        on = (u * u + v * v <= r(1.3082) ** 2) & (w * w + v * v >= int(0.85 * r(1.3082)) ** 2)
    elif kind in ("triangle", "star"):                                # a star is where four of its five lines agree
        n, k, inner, votes = (3, 1.2987, 0.5, 3) if kind == "triangle" else (5, 1.1225, math.cos(2 * math.pi / 5), 4)
        lines = [(round(4096 * math.cos(2 * math.pi * (i / n + 0.75))), round(4096 * math.sin(2 * math.pi * (i / n + 0.75)))) for i in range(n)]
        on = sum((u * a + v * b <= int(4096 * inner * r(k))).astype(int) for a, b in lines) >= votes
    else:
        a, b = np.abs(u), np.abs(v)
        if kind == "square":
            on = np.maximum(a, b) <= r(4)
        elif kind == "frame":
            on = (np.maximum(a, b) <= r(2.56)) & (np.maximum(a, b) >= int(0.6 * r(2.56)))
        elif kind == "plus":
            on = (np.maximum(a, b) <= r(2.04)) & (np.minimum(a, b) <= int(0.3 * r(2.04)))
        else:
            on = (a <= r(1.2)) & (b <= int(0.3 * r(1.2)))
    return np.broadcast_to(on, (4 * side, 4 * side)).reshape(side, 4, side, 4).sum((1, 3)).astype(np.uint8)


@lru_cache(maxsize=4096)
def _cover(kind, turn, area):
    return cover(KINDS[kind], turn, area)


@dataclass
class How:
    """How every picture was made: arrays [n]."""
    kind: np.ndarray
    turn: np.ndarray
    area: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    sigma: np.ndarray
    contrast: np.ndarray
    background: np.ndarray

    def __len__(self):
        return len(self.kind)

    def __getitem__(self, i):
        return How(*(getattr(self, f.name)[i] for f in fields(self)))


def recipe(keys, **fixed):
    """The factors of the pictures, drawn at random; those named in `fixed` have the value given there."""
    r = stream(keys, 0, 8)
    n, pick = len(r), lambda j, values: np.array(values, np.int64)[below(r[:, j], len(values))]
    take = lambda name, drawn: np.broadcast_to(np.asarray(fixed[name], np.int64), n).copy() if fixed.get(name) is not None else drawn
    sigma = take("sigma", pick(5, SIGMAS))
    contrast = take("contrast", (sigma * pick(6, RATIOS) + 8) >> 4)
    margin = (44 * sigma + 9) // 10 + 1                                # 4.4 standard deviations: the table of the noise ends at 4.33
    contrast = np.minimum(contrast, 254 - 2 * margin) if fixed.get("contrast") is None else contrast
    room = 255 - contrast - 2 * margin
    if (room < 1).any():
        raise ValueError("so much contrast and noise do not fit between 0 and 255")
    return How(take("kind", below(r[:, 0], len(KINDS))), take("turn", STEP * below(r[:, 1], TURNS // STEP)), take("area", pick(2, AREAS)),
               take("dx", below(r[:, 3], 2 * REACH + 1) - REACH), take("dy", below(r[:, 4], 2 * REACH + 1) - REACH), sigma, contrast,
               take("background", margin + below(r[:, 7], room)))


def clean(how):
    """The shapes without noise, in sixteenths of the contrast [n, 32, 32]."""
    out = np.empty((len(how), SIDE, SIDE), np.uint8)
    for i, (k, t, a, dx, dy) in enumerate(zip(*(v.tolist() for v in (how.kind, how.turn, how.area, how.dx, how.dy)))):
        if max(abs(dx), abs(dy)) <= ROOM:
            out[i] = _cover(k, t, a)[ROOM - dy:ROOM - dy + SIDE, ROOM - dx:ROOM - dx + SIDE]
        else:                                                         # farther from the middle than the dataset goes: a part of the shape may be cut off
            far = ROOM + 12
            out[i] = np.pad(_cover(k, t, a), 12)[far - dy:far - dy + SIDE, far - dx:far - dx + SIDE]
    return out


def render(how, keys, shape=None):
    """Pictures [n, 32, 32, 1]: background + contrast x shape + noise, rounded once at the end."""
    shape = clean(how) if shape is None else shape
    level = (how.background[:, None, None] * 16 + how.contrast[:, None, None] * shape.astype(np.int64)) << 8               # units of 1 / 4096
    x = level + how.sigma[:, None, None] * normal(keys, SIDE * SIDE).reshape(-1, SIDE, SIDE)
    return np.clip((x + 2048) >> 12, 0, 255).astype(np.uint8)[..., None]


def shapes(n, part="study", first=0, **fixed):
    """Pictures number first ... first + n - 1 of a part: (pictures [n, 32, 32, 1], classes [n], How). Picture k is the same in every call."""
    xs, hows = [], []
    for at in range(first, first + n, 4096):
        keys = keys_of(np.arange(at, min(at + 4096, first + n)), part)
        here = {k: v if v is None or np.ndim(v) == 0 else np.asarray(v)[at - first:at - first + 4096] for k, v in fixed.items()}
        hows.append(recipe(keys, **here))
        xs.append(render(hows[-1], keys))
    how = How(*(np.concatenate([getattr(h, f.name) for h in hows]) for f in fields(How)))
    return np.concatenate(xs), how.kind.copy(), how


def dataset(test_only=False, train=60000, test=10000):
    """The arrays of camnet/data.py: training pictures and classes, test pictures and classes."""
    out = [] if test_only else list(shapes(train, "train")[:2])
    x, y, _ = shapes(test, "test")
    return [a.astype(np.uint8) for a in [*out, x, y]]


# ------------------------------------------------------------------ the best answer that is possible
class Observer:
    """Knows how the pictures are made: all shapes, angles, areas and places, which are equally likely, and of each picture its background, contrast and noise.
    It does not know what is in the picture. Its answer, the class with the largest probability, is right more often than that of any other method, and the
    probability itself is the truth against which the confidence of a network can be held.

    size: 32, or 16 for an observer that sees no more than the fast modes do, averages of 2 x 2 pixels.
    """

    def __init__(self, size=SIDE, areas=AREAS, turns=tuple(range(0, TURNS, STEP)), reach=REACH):
        step, bank, kinds, seen = SIDE // size, [], [], {}
        for k in range(len(KINDS)):
            for a in areas:
                for t in turns:
                    c = _cover(k, t, a)
                    key = k, c.tobytes()
                    if key in seen:                                   # a disc looks the same from all sides
                        kinds[seen[key]][1] += 1
                        continue
                    seen[key] = len(kinds)
                    kinds.append([k, 1])
                    moved = [c[ROOM - dy:ROOM - dy + SIDE, ROOM - dx:ROOM - dx + SIDE] for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]
                    m = np.stack(moved).astype(np.float32).reshape(-1, size, step, size, step).mean((2, 4)) / 16
                    bank.append(m.reshape(len(m), -1))
        places = (2 * reach + 1) ** 2
        self.size, self.step, self.bank = size, step, np.concatenate(bank)
        self.kind = np.repeat([k for k, _ in kinds], places)
        self.prior = np.log(np.repeat([float(n) for _, n in kinds], places) / (len(areas) * len(turns) * places)).astype(np.float32)
        self.square = (self.bank ** 2).sum(1)
        self.first = np.flatnonzero(np.diff(self.kind, prepend=-1))

    def posterior(self, x, how, batch=500):
        """x: pictures [n, size, size, 1] of bytes. Returns the probabilities of the classes [n, 10]."""
        out = []
        for i in range(0, len(x), batch):
            h = how[slice(i, i + batch)]
            # rounding a pixel adds a variance of 1 / 12, and rounding the average of four another one
            variance = (h.sigma ** 2 + 1 / 12) / self.step ** 2 + (1 / 12 if self.step > 1 else 0)
            gain = h.contrast / variance
            seen = (x[i:i + batch, ..., 0].reshape(len(h), -1).astype(np.float32) - h.background[:, None].astype(np.float32))
            score = (seen * gain[:, None].astype(np.float32)) @ self.bank.T
            score -= (0.5 * h.contrast * gain)[:, None].astype(np.float32) * self.square[None]
            score += self.prior[None]
            score -= score.max(1, keepdims=True)
            p = np.add.reduceat(np.exp(score, out=score), self.first, 1).astype(np.float64)
            out.append(p / p.sum(1, keepdims=True))
        return np.concatenate(out)


def with_noise(how, part="study", first=0, **changed):
    """The same shapes in the same places with other values of some factors: (pictures, How)."""
    how = replace(how, **{k: np.broadcast_to(np.asarray(v, np.int64), len(how)).copy() for k, v in changed.items()})
    return render(how, keys_of(np.arange(first, first + len(how)), part)), how
