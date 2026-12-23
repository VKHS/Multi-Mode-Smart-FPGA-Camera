"""Synthetic pictures and networks whose answers are known: every version of the arithmetic against the truth, not only against the others.

    python sim/test_known.py                       # everything, five minutes; no dataset is needed
    python sim/test_known.py --quick               # a few pictures of each kind, one minute
    python sim/test_known.py --only counting lines

counting   networks built by hand say how many white pixels a picture has. All sums of all classes are known from a formula (camnet/known.py)
lines      another one says which way a line runs, wherever it is and however faint
moving     every byte of a picture has to arrive in another place, checked in every map of every layer
extremes   the trained networks and pictures at the edge of the arithmetic: black, white, checks, single pixels; small profiles also by the book, in plain Python
shuffled   the trained networks with their channels in another order: other multipliers, adders and memories, the same sums
driver     the counting network on the simulated board, through PYNQ's side of the interface: registers, DRAM, transfers, names of the classes
planted    errors put into the NumPy reference on purpose, which every other version would then be measured against: who notices them?

Versions: NumPy, C++ in three variants, the HLS source, the Verilog of the three accelerators. Their clocks must not depend on what is in the picture.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT)]
import rtl
from test_hls import compile_hls
from test_stream import circuit
from vectors import random_network

from camnet import engine, integers, known
from camnet.clocks import frame_clocks, serial_clocks
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import TASKS, tagged
from camnet.program import END, Program, map_words, used_words
from camnet.data import resize
from camnet.synthetic import dots, shapes, stimuli

ARITHMETIC = ["NumPy", "C++, plain", "C++, by the compiler", "C++, vectors by hand", "HLS C++", "Verilog, multi-mode"]


class Versions:
    """The same question to every version: ask(version, network, [(profile, pictures)]) -> [sums of the classes], and what was wrong besides them."""

    def __init__(self):
        self.programs = {}
        self.clocks = {}                                              # (version, task, profile) -> all the clock counts that were seen, whatever the picture

    def exe(self, version):
        if version not in self.programs:
            self.programs[version] = {"HLS C++": compile_hls, "Verilog, multi-mode": rtl.compile_core,
                                      "Verilog, one multiplier": lambda: rtl.compile_core(name="serial", top="cam_serial")}[version]()
        return self.programs[version]

    def ask(self, version, net, jobs):
        if version == "NumPy":
            return [run(net, name, x) for name, x in jobs], 0
        if version.startswith("C++"):
            e = engine.Engine(net)
            return [e(name, x, dict(plain=engine.PLAIN, by=engine.COMPILER, vectors=engine.NEON)[version.split()[1]]) for name, x in jobs], 0
        if version == "by the book":
            return [np.stack([known.by_the_book(net, name, p) for p in x]) for name, x in jobs], 0
        exe = circuit(net, f"known_{net.task}", 1089) if version == "Verilog, one circuit per layer" else self.exe(version)
        prog = Program([net], {net.task: list(dict.fromkeys(name for name, _ in jobs))})
        frames = [prog.frame(net.task, name, p) for name, x in jobs for p in x]
        answers, _ = rtl.run(np.concatenate([prog.tables, np.array([END], np.uint64), *frames]), 1 + len(frames), exe)            # the first answer: the tables are in
        out, wrong, answers = [], 0, iter(answers[1:])
        for name, x in jobs:
            sums = []
            for _ in x:
                s, best, clocks = prog.decode(net.task, next(answers))
                sums.append(s)
                wrong += int(best != s.argmax())
                p = net.profiles[name]
                model = {"Verilog, multi-mode": lambda: frame_clocks(p)[0], "Verilog, one multiplier": lambda: serial_clocks(p)}.get(version)
                if model:
                    clocks = int(clocks) - prog.extra_clocks(net.task, name)                                  # constants that came along because the table was full
                    wrong += int(clocks != model())
                    self.clocks.setdefault((version, net.task, name), []).append(clocks)
            out.append(np.stack(sums))
        return out, wrong


class Report:
    def __init__(self):
        self.rows, self.time, self.planted = [], time.time(), None

    def add(self, test, version, what, pictures, numbers, different):
        self.rows.append(dict(test=test, version=version, what=what, pictures=int(pictures), numbers=int(numbers), different=int(different)))
        now = time.time()
        print(f"{test:9s} {version:31s} {what:42s} {pictures:7,d} pictures {numbers:11,d} numbers, {different} wrong   {now - self.time:.1f} s", flush=True)
        self.time = now

    def compare(self, versions, test, version, what, net, jobs, truth):
        """truth: the right sums for every job, or the right class."""
        sums, wrong = versions.ask(version, net, jobs)
        for s, t in zip(sums, truth):
            wrong += int((s != t).sum()) if t.ndim == 2 else int((s.argmax(1) != t).sum())
        self.add(test, version, what, sum(len(x) for _, x in jobs), sum(t.size for t in truth), wrong)


def profiles_of(net, quick, most=None):
    """All profiles, or the smallest of each size; `most`: no more multiplications than that."""
    names = [n for n, p in net.profiles.items() if (not quick or n.startswith("w25")) and (most is None or p.macs <= most)]
    return names


def counting(v, r, quick):
    for task in ("mnist", "cifar10", "tinyimagenet"):
        net, classes, colours = known.counter(task), TASKS[task]["classes"], TASKS[task]["colours"]
        for version in ARITHMETIC + ["Verilog, one multiplier"]:
            names = profiles_of(net, quick, {"NumPy": None, "C++, plain": 2e7, "Verilog, one multiplier": 4e5, "Verilog, multi-mode": None, "HLS C++": 2e7}.get(version))
            if not names or (version == "Verilog, one multiplier" and task == "tinyimagenet"):                        # its tables do not fit into the small engine
                continue
            step = {"NumPy": max(1, classes // 10), "HLS C++": max(1, classes // 4), "Verilog, multi-mode": max(1, classes // 4), "Verilog, one multiplier": 3}.get(version, 1)
            jobs = []
            for i, name in enumerate(names):
                size = net.profiles[name].size
                wanted = sorted({*range(i % step, classes, step), classes - 1})
                jobs.append((name, np.stack([dots(k, size, colours, seed=i) for k in wanted])))
                if version in ("NumPy", "C++, vectors by hand") or size <= 32:                                          # any other picture has a known answer, too
                    jobs.append((name, np.stack([p for k, p in enumerate(stimuli(size, colours).values()) if step == 1 or k % 4 == i % 4])))
            truth = [known.light(net, name, x) for name, x in jobs]
            for (name, x), t in zip(jobs, truth):                                                                      # the formula itself says the number of dots
                count = (x[..., 0] == 255).sum((1, 2))
                plain = np.isin(x[..., 0], (0, 255)).all((1, 2))
                assert (t.argmax(1) == np.minimum(count, classes - 1))[plain].all()
            r.compare(v, "counting", version, f"0 ... {classes - 1} {'red ' if colours == 3 else ''}pixels, {len(names)} profiles", net, jobs, truth)
    net = known.counter("mnist", top=15, limit=7, names=["w25_r32"])                                                   # four bits: a circuit of its own for this network
    x = np.stack([dots(k, 32) for k in range(10)])
    r.compare(v, "counting", "Verilog, one circuit per layer", "0 ... 9 pixels, a circuit made for it", net, [("w25_r32", x)], [known.light(net, "w25_r32", x)])


def lines(v, r, quick):
    net = known.compass("mnist")
    for version in ARITHMETIC + ["Verilog, one multiplier"]:
        slow = version.startswith(("Verilog", "HLS"))
        jobs, truth = [], []
        for name in profiles_of(net, quick, 4e5 if version == "Verilog, one multiplier" else None):
            size = net.profiles[name].size
            offsets = range(3 - size // 2, size // 2 - 3, size // 4 if slow else 1)
            cases = [(k, known.line(size, d, o, a)) for k, d in enumerate(known.DIRECTIONS) for o in offsets for a in ((9, 255) if slow else (9, 17, 60, 128, 255))]
            jobs.append((name, np.stack([p for _, p in cases])))
            truth.append(np.array([k for k, _ in cases]))
        r.compare(v, "lines", version, f"direction of a line, {len(jobs)} profiles", net, jobs, truth)
    net = known.compass("mnist", top=15, limit=7, names=["w25_r32"])
    cases = [(k, known.line(32, d, o, a)) for k, d in enumerate(known.DIRECTIONS) for o in (-9, 0, 9) for a in (150, 255)]
    r.compare(v, "lines", "NumPy", "the same with four bits", net, [("w25_r32", np.stack([p for _, p in cases]))], [np.array([k for k, _ in cases])])


def moving(v, r, quick):
    rng = np.random.default_rng(3)
    total = {}
    for k in range(4 if quick else 24):
        n = int(rng.integers(2, 8))
        layers = [(8 * int(rng.integers(1, 7)), int(rng.choice([1, 2], p=[0.7, 0.3]))) for _ in range(n)]
        colours, size = int(rng.choice([1, 3])), 4 * int(rng.integers(3, 9))
        net, name, plan = known.conveyor(k, layers, size, colours, classes=16)
        x = np.stack([p for i, p in enumerate(stimuli(size, colours).values()) if i % 11 == k % 11][:2])
        maps = [known.moved(p, plan) for p in x]
        sums = np.stack([m[-1].astype(np.int64).sum((0, 1)) @ net.fc.astype(np.int64).T + net.bias[name] for m in maps])
        for version in ARITHMETIC:
            got, bad = v.ask(version, net, [(name, x)])
            numbers, bad = sums.size, bad + int((got[0] != sums).sum())
            if version == "NumPy":
                trace = []
                run(net, name, x, trace)
                pairs = [(t[i], m) for i in range(len(x)) for t, m in zip(trace[1::2], maps[i])]
                numbers, bad = numbers + sum(m.size for _, m in pairs), bad + sum(int((a != b).sum()) for a, b in pairs)
            elif not version.startswith("C++"):                                                                        # the maps are read back from the memory of the engine
                prog = Program([net])
                answers, _ = rtl.run(np.concatenate([prog.tables, *[prog.frame(net.task, name, p, read=True) for p in x]]), len(x), v.exe(version))
                for a, ms in zip(answers, maps):
                    want, used = np.concatenate([map_words(m) for m in ms]), np.concatenate([used_words(m) for m in ms])
                    numbers, bad = numbers + sum(m.size for m in ms), bad + int((a[:len(want)] != want)[used].sum())
            p, m, b = total.get(version, (0, 0, 0))
            total[version] = p + len(x), m + numbers, b + bad
    for version, (p, m, b) in total.items():
        r.add("moving", version, f"bytes that only move, {k + 1} architectures", p, m, b)


def trained(names):
    return [(n, Network.load(n)) for n in names if (WEIGHTS / f"{n}.npz").exists()]


def extremes(v, r, quick):
    for label, net in trained(tagged("real") + tagged("synthetic")):
        limit = {"C++, plain": 2e7, "HLS C++": 8e6, "Verilog, multi-mode": None if quick or label != "tinyimagenet" else 3e7, "Verilog, one multiplier": 4e5, "by the book": 4e5 if quick else 3e6}
        for version in ARITHMETIC[1:] + ["Verilog, one multiplier", "by the book"]:
            names = profiles_of(net, quick, limit.get(version))
            if not names or (version == "Verilog, one multiplier" and label == "tinyimagenet"):
                continue
            every = {"HLS C++": 3, "Verilog, multi-mode": 3 if net.colours == 3 else 1, "by the book": 4}.get(version, 1)
            jobs = [(name, np.stack([p for k, p in enumerate(stimuli(net.profiles[name].size, net.colours).values()) if k % every == i % every])) for i, name in enumerate(names)]
            r.compare(v, "extremes", version, f"{label}, {len(names)} profiles", net, jobs, [run(net, name, x) for name, x in jobs])
    for label, net in trained(["mnist_stream"]):                                                                       # the circuit whose bitstream is in overlay/
        x = np.stack(list(stimuli(32).values()))
        r.compare(v, "extremes", "Verilog, one circuit per layer", f"{label}, 1 profile", net, [("w25_r32", x)], [run(net, "w25_r32", x)])


def reordered(v, r, quick):
    for label, net in trained(tagged("real") + tagged("synthetic")):
        for version in ["C++, vectors by hand", "HLS C++", "Verilog, multi-mode", "Verilog, one multiplier"]:
            limit = {"HLS C++": 8e6, "Verilog, one multiplier": 4e5, "Verilog, multi-mode": 3e7}.get(version)
            if version == "Verilog, one multiplier" and label == "tinyimagenet":
                continue
            pictures = numbers = wrong = 0
            names = profiles_of(net, quick, limit)
            for i, name in enumerate(names):
                x = np.stack([p for n, p in stimuli(net.profiles[name].size, net.colours).items() if "noise" in n or n == "checks of two"])
                before, bad = v.ask(version, net, [(name, x)])
                for seed in range(1 if version.startswith("Verilog") else 3):
                    after, worse = v.ask(version, known.shuffled(net, name, 10 * i + seed), [(name, x)])
                    bad += worse + int((before[0] != after[0]).sum())
                    pictures, numbers = pictures + len(x), numbers + after[0].size
                wrong += bad
            if names:
                r.add("shuffled", version, f"{label}, {len(names)} profiles", pictures, numbers, wrong)


def driver(v, r, quick):
    from board import Board, compile_overlay
    from smartcam import SmartCamera

    board = Board(exe=compile_overlay(name="overlay_multi"))
    nets = {"mnist": known.counter("mnist", names=["w25_r16", "w75_r16", "w50_r32", "w100_r32"]), "fashion": known.compass("fashion", names=["w25_r16", "w75_r16", "w50_r32", "w100_r32"])}
    cam = SmartCamera(board, nets=nets)
    cam.names["fashion"] = [*known.DIRECTIONS, *["nothing"] * 6]
    wrong = pictures = numbers = 0
    for mode, name in cam.modes["mnist"].items():
        cam.select("mnist", mode)
        x = np.stack([dots(k, cam.size, seed=5) for k in range(10)])
        want = known.light(nets["mnist"], name, x)
        for k in range(10):
            sums, best = cam.logic.run("mnist", name, x[k])
            wrong += int((sums != want[k]).sum()) + int(best != k) + int(cam(x[k]).name != str(k))
        wrong += int((cam.logic.run_batch("mnist", name, x) != want).sum())
        cam.select("fashion", mode)
        for k, d in enumerate(known.DIRECTIONS):
            wrong += int(cam(known.line(cam.size, d, 2, 200)).name != d)
        pictures, numbers = pictures + 34, numbers + 224
    wrong += board.counters()["errors"]
    assert board.close() == 0
    r.add("driver", "Verilog, overlay and driver", "dots and lines, 4 modes", pictures, numbers, wrong)


def _padded(x, w, stride, first=0, mode="constant"):
    """camnet.integers.depthwise, open to mistakes: another start of the steps, another border."""
    n, h, s, c = x.shape
    p, out = np.pad(x, ((0, 0), (1, 2), (1, 2), (0, 0)), mode=mode).astype(np.int32), (h + stride - 1) // stride
    a = np.zeros((n, out, out, c), np.int32)
    for k in range(9):
        a += p[:, k // 3 + first:, k % 3 + first:][:, :h:stride, :s:stride][:, :out, :out] * w[:, k].astype(np.int32)
    return a


# what is wrong: function (the right depthwise, requantise, words) -> the parts of camnet/integers.py to replace
WRONG = {
    "kernels mirrored, left and right": lambda d, q, w: dict(depthwise=lambda x, k, s: d(x, k[:, [2, 1, 0, 5, 4, 3, 8, 7, 6]], s)),
    "kernels turned, rows and columns": lambda d, q, w: dict(depthwise=lambda x, k, s: d(x, k[:, [0, 3, 6, 1, 4, 7, 2, 5, 8]], s)),
    "steps of two start one pixel late": lambda d, q, w: dict(depthwise=lambda x, k, s: _padded(x, k, s, first=int(s == 2))),
    "the rim is repeated outside, no zeros": lambda d, q, w: dict(depthwise=lambda x, k, s: _padded(x, k, s, mode="edge")),
    "results cut off, not rounded": lambda d, q, w: dict(requantise=lambda a, b, m, s, top=255: q(a, b - np.rint(2.0 ** (s.astype(float) - 1) / np.maximum(m, 1)).astype(np.int64), m, s, top)),
    "largest result 254": lambda d, q, w: dict(requantise=lambda a, b, m, s, top=255: q(a, b, m, s, top - 1)),
    "negative results become 1": lambda d, q, w: dict(requantise=lambda a, b, m, s, top=255: np.maximum(q(a, b, m, s, top), 1)),
    "multipliers lose their last bit": lambda d, q, w: dict(requantise=lambda a, b, m, s, top=255: q(a, b, m & ~1, s, top)),
    "constants of the neighbouring channel": lambda d, q, w: dict(requantise=lambda a, b, m, s, top=255: q(a, np.roll(b, 1), np.roll(m, 1), np.roll(s, 1), top)),
    "red and blue exchanged": lambda d, q, w: dict(words=lambda x: w(x[..., ::-1])),
}


def planted(v, r, quick):
    """Every error sits in the reference itself, so a comparison of the versions with each other would call the wrong numbers right. The networks with known
    answers do not need the reference. Beside it: what the same error does to the accuracy of the trained network, on 4,000 computed pictures."""
    right = {k: getattr(integers, k) for k in ("depthwise", "requantise", "words")}
    count, colour, compass, (belt, belt_name, plan) = known.counter("mnist"), known.counter("cifar10"), known.compass("mnist"), known.conveyor(1)
    some = np.stack([dots(k, 32, seed=k) for k in range(10)] + list(stimuli(32).values()))
    red = np.stack([dots(k, 16, 3, seed=k) for k in range(10)])
    directions = [(k, known.line(32, d, o)) for k, d in enumerate(known.DIRECTIONS) for o in (-9, 0, 9)]
    ramp = stimuli(32)["every byte"]
    maps = known.moved(ramp, plan)
    free, noise = random_network("mnist", seed=4, names=["w25_r16"]), stimuli(16)["noise"]
    book = known.by_the_book(free, "w25_r16", noise)

    def moving_wrong():
        trace = []
        run(belt, belt_name, ramp[None], trace)
        return sum(int((t[0] != m).sum()) for t, m in zip(trace[1::2], maps))

    checks = {
        "counting": lambda: int((run(count, "w100_r32", some) != known.light(count, "w100_r32", some)).sum()) + int((run(colour, "w25_r16", red) != known.light(colour, "w25_r16", red)).sum()),
        "lines": lambda: int((run(compass, "w25_r32", np.stack([p for _, p in directions])).argmax(1) != [k for k, _ in directions]).sum()),
        "moving": moving_wrong, "by the book": lambda: int((run(free, "w25_r16", noise[None])[0] != book).sum())}
    net = dict(trained(tagged("synthetic"))).get("shapes")
    x, y, _ = shapes(400 if quick else 4000, "test")
    accuracy = lambda: float((run(net, "w25_r16", resize(x, 16)).argmax(1) == y).mean()) if net else float("nan")
    assert not any(f() for f in checks.values())
    before, rows = accuracy(), []
    for name, change in WRONG.items():
        try:
            for k, f in change(*right.values()).items():
                setattr(integers, k, f)
            rows.append(dict(error=name, found={t: f() for t, f in checks.items()}, accuracy=accuracy()))
        finally:
            for k, f in right.items():
                setattr(integers, k, f)
        print(f"          {name:40s} " + ", ".join(f"{t} {n} wrong" for t, n in rows[-1]["found"].items()) + f"; accuracy {100 * rows[-1]['accuracy']:.2f} % instead of {100 * before:.2f} %", flush=True)
    # and the smallest error of all: each weight of the counting network in turn is off by one
    two, tried, noticed = np.stack([dots(9, 16), dots(100, 16)]), 0, 0
    want = known.light(count, "w25_r16", two)
    layers = count.profiles["w25_r16"].layers()
    for w, (n, m) in [*((w, (l.inputs, 9)) for w, l in zip(count.dw, layers)), *((w, (l.outputs, l.inputs)) for w, l in zip(count.pw, layers)), (count.fc, (10, layers[-1].outputs))]:
        for at in np.ndindex(n, m):
            old = w[at]
            w[at] = old + 1 if old < 127 else old - 1
            tried, noticed = tried + 1, noticed + int((run(count, "w25_r16", two) != want).any())
            w[at] = old
    assert (run(count, "w25_r16", two) == want).all()
    print(f"          each of {tried:,} weights off by one: {noticed:,} times noticed by counting", flush=True)
    r.planted = dict(accuracy=before, pictures=len(x), rows=rows, weights=dict(tried=tried, noticed=noticed))
    r.add("planted", "NumPy", f"errors in the reference, {sum(any(q['found'].values()) for q in rows)} of {len(rows)} found", len(rows) * (len(some) + len(red) + len(directions) + 2), len(rows), sum(not any(q["found"].values()) for q in rows) + tried - noticed)


TESTS = dict(counting=counting, lines=lines, moving=moving, extremes=extremes, shuffled=reordered, driver=driver, planted=planted)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=list(TESTS), default=list(TESTS))
    ap.add_argument("--quick", action="store_true", help="the narrowest profiles only")
    a = ap.parse_args()
    v, r, t = Versions(), Report(), time.time()
    for name in a.only:
        TESTS[name](v, r, a.quick)
    wrong = sum(x["different"] for x in r.rows)
    spread = {f"{task} {name}, {version}": [len(c), min(c), max(c)] for (version, task, name), c in v.clocks.items() if task in TASKS and TASKS[task].get("tag")}
    print(f"{sum(x['pictures'] for x in r.rows):,} pictures, {sum(x['numbers'] for x in r.rows):,} numbers compared, {wrong} wrong; clocks of {sum(n for n, _, _ in spread.values()):,} pictures, "
          f"{sum(lo != hi for _, lo, hi in spread.values())} of {len(spread)} profiles with more than one value; {time.time() - t:.0f} s")
    if not a.quick and a.only == list(TESTS):
        (ROOT / "results" / "synthetic_known.json").write_text(json.dumps(dict(data="synthetic", rows=r.rows, planted=r.planted, clocks=spread), indent=1) + "\n")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
