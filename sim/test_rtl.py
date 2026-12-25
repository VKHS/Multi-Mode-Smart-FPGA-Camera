"""Verilog against the NumPy reference: every word of every layer, all profiles, with and without interruptions of the streams; clocks against camnet/clocks.py.

    python sim/test_rtl.py                       # random networks: all tasks, 8 and 4 bits
    python sim/test_rtl.py --trained --images 2  # the networks in weights/ with test pictures
    python sim/test_rtl.py --serial              # the engine with one multiplier, small profiles
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtl
from vectors import ROOT, random_network, random_pictures

from camnet import data
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import TASKS, tagged
from camnet.clocks import Engine, frame_clocks, serial_clocks
from camnet.program import END, Program, map_words, used_words


ODD = {"mnist": (20, 28), "fashion": (12,), "cifar10": (20, 36), "tinyimagenet": (40, 56)}
OVERLAP = {"cifar10": ("w75_r48",), "tinyimagenet": ("w100_r80", "w75_r96")}


def compare(net, prog, name, pictures, exe=None, fused=True, **options):
    """Pictures through the Verilog with the maps read back; returns (words compared, words that differ, clocks of one picture without reading)."""
    task, stream = net.task, [prog.tables, np.array([END], np.uint64)]
    for x in pictures:
        stream.append(prog.frame(task, name, x, read=True))
    for x in pictures:
        stream.append(prog.frame(task, name, x))
    answers, _ = rtl.run(np.concatenate(stream), 1 + 2 * len(pictures), exe, **options)
    words = bad = 0
    clocks = []
    for i, x in enumerate(pictures):
        trace = []
        sums = run(net, name, x[None], trace)[0]
        maps = [m[0] for m in (trace if not fused else trace[1::2])]
        expected, used = np.concatenate([map_words(m) for m in maps]), np.concatenate([used_words(m) for m in maps])
        got = answers[1 + i]
        n = len(expected)
        bad += int((got[:n] != expected)[used].sum())
        for a in (got[n:], answers[1 + len(pictures) + i]):
            s, best, c = prog.decode(task, a)
            bad += int((s != sums).sum()) + int(best != sums.argmax())
        clocks.append(c)
        words += int(used.sum()) + 2 * len(sums)
    return words, bad, clocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--images", type=int, default=1)
    ap.add_argument("--tasks", nargs="+", default=tagged("real"))
    a = ap.parse_args()
    rows, total, wrong = [], 0, 0

    def check(net, name, pictures, text, **options):
        nonlocal total, wrong
        t = time.time()
        fused = options.pop("fused", True)
        n, bad, clocks = compare(net, Program([net], {net.task: [name]}, fused=fused), name, pictures, fused=fused, **options)
        model = serial_clocks(net.profiles[name]) if a.serial else frame_clocks(net.profiles[name], Engine(fused=fused))[0]
        if not set(options) - {"exe"}:                                                # camnet/clocks.py predicts the clocks of an undisturbed picture exactly
            bad += sum(c != model for c in clocks)
        total, wrong = total + n, wrong + bad
        rows.append(dict(test=text, task=net.task, profile=name, words=n, different=bad, clocks=clocks, macs=net.profiles[name].macs))
        print(f"{text:32s} {net.task:13s} {name:9s} {n:8,d} words, {bad} differ, {clocks[0]:9,d} clocks, {net.profiles[name].macs / clocks[0]:5.1f} MAC per clock, {time.time() - t:.1f} s", flush=True)

    for task in a.tasks:
        if a.serial:
            exe = rtl.compile_core(name="serial", top="cam_serial")
            size = min(TASKS[task]["sizes"])
            for bits in (8, 4):
                net = random_network(task, seed=bits, bits=bits, sizes=(size, size - 4), names=[f"w{w}_r{r}" for w, r in ((25, size), (50, size), (25, size - 4))])
                for name, p in net.profiles.items():
                    check(net, name, random_pictures(task, p.size, 1, 3), f"one multiplier, {bits} bits", exe=exe)
        elif a.trained:
            path = WEIGHTS / f"{task}.npz"
            if not path.exists():
                continue
            net, d = Network.load(path), data.load(task, "test")
            for name, p in net.profiles.items():
                check(net, name, data.resize(d.x_test[:a.images], p.size), "trained")
        else:
            for bits in (8, 4):
                net = random_network(task, seed=bits, bits=bits)
                for name, p in net.profiles.items():
                    check(net, name, random_pictures(task, p.size, 1, 3), f"random, {bits} bits")
            name = list(net.profiles)[-3]
            x = random_pictures(task, net.profiles[name].size, 1, 5)
            check(net, name, x, "interrupted streams", gap=0.4, block=0.6)
            check(net, name, x, "two commands per layer", fused=False)
            extreme = random_network(task, seed=9, names=[list(net.profiles)[0]], extreme=True)
            check(extreme, list(net.profiles)[0], random_pictures(task, net.profiles[list(net.profiles)[0]].size, 1, 6), "largest weights")
            for size in ODD[task]:                                     # sizes that are not in the networks: maps with an odd number of columns
                odd = random_network(task, seed=size, names=[f"w50_r{size}"], sizes=(size,))
                check(odd, f"w50_r{size}", random_pictures(task, size, 1, 7), "odd maps")
            for name in OVERLAP.get(task, ()):                         # input and output share a part of the feature memory
                size = int(name.split("_r")[1])
                check(random_network(task, seed=size, names=[name], sizes=(size,)), name, random_pictures(task, size, 1, 7), "maps that overlap")
    print(f"{total:,} words compared, {wrong} differ")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"rtl_{'serial' if a.serial else 'trained' if a.trained else 'random'}.json").write_text(json.dumps(rows, indent=1) + "\n")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
