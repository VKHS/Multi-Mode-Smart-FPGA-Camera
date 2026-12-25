"""The three accelerators in C++ (hls/) in C simulation against the NumPy reference: the same programs and words as for the Verilog.

    python sim/test_hls.py                           # random networks of all tasks, every word of every layer
    python sim/test_hls.py --numbers native checked watched         # without AMD's number types, which are fetched from GitHub
    python sim/test_hls.py --keep build/hls          # writes words for Vitis HLS (hls/run_hls.tcl): <design>.bin and the right answers

Each case runs with native integers; the smaller ones again with integers that check their width and memories that check their ports, with a program that
stops at the first undefined operation, and with AMD's own ap_int.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtl
import test_stream
from hls import DESIGNS, NUMBERS, compile_hls, counts
from test_rtl import ODD, compare
from vectors import ROOT, random_network, random_pictures

from camnet import streaming
from camnet.clocks import frame_clocks, serial_clocks
from camnet.integers import Network
from camnet.nets import TASKS, tagged
from camnet.program import Program


def cases(tasks):
    """(design, network, profile, largest number of products for the slow kinds of numbers)"""
    for task in tasks:
        nets = [random_network(task, seed=bits, bits=bits) for bits in (8, 4)]
        nets += [random_network(task, seed=size, names=[f"w50_r{size}"], sizes=(size,)) for size in ODD[task]]            # maps with an odd number of columns
        for net in nets:
            for name in net.profiles:
                yield "smart", net, name
    for task in tasks:
        size = min(TASKS[task]["sizes"])
        for bits in (8, 4):
            net = random_network(task, seed=bits, bits=bits, sizes=(size, size - 4), names=[f"w{w}_r{r}" for w, r in ((25, size), (50, size), (25, size - 4))])
            for name in net.profiles:
                yield "serial", net, name


def chains():
    """Chains of circuits made for random networks: (network, clocks per picture)"""
    for task, width, size, clocks in (("mnist", .25, 32, 1089), ("mnist", .25, 16, 300), ("fashion", .5, 16, 600), ("cifar10", .25, 16, 1024), ("cifar10", .25, 32, 4096)):
        yield test_stream.random_net(task, width, size, round(100 * width) + size), clocks


def keep(folder):
    """One picture of every trained network: the words for the test bench of Vitis HLS, and the answers as (word, last) pairs from the native program."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pictures = dict(smart=[("mnist", "w25_r16"), ("cifar10", "w50_r16")], serial=[("mnist", "w25_r16")], stream=[("mnist", "w25_r32")] * 2,
                    stream_fashion=[("fashion", "w25_r32")] * 2, stream_cifar10=[("cifar10", "w25_r32")] * 2)
    for design, cases in pictures.items():
        stream, ends, chain = [], 0, {}
        for task, name in cases:
            net = Network.load(task if "stream" not in design else f"{task}_stream")
            p = Program([net], {task: [name]})
            picture = random_pictures(task, net.profiles[name].size, 1, 3 + ends)[0]
            stream += [p.tables, p.frame(task, name, picture)]
            ends += 1
        np.concatenate(stream + [np.array([ends], np.uint64)]).tofile(folder / f"{design}.bin")
        if "stream" in design:
            chain = dict(net=net, clocks=streaming.CLOCKS[task], name=f"stream_{task}")
        answers, _ = rtl.run(np.concatenate(stream), ends, compile_hls(design.split("_")[0], **chain))
        np.concatenate([np.stack([a, np.arange(len(a)) == len(a) - 1], 1).astype(np.uint64) for a in answers]).tofile(folder / f"{design}.expected")
        print(folder / f"{design}.bin", sum(map(len, stream)), "words in,", sum(map(len, answers)), "words out")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", help="only write test words to this folder")
    ap.add_argument("--tasks", nargs="+", default=tagged("real"))
    ap.add_argument("--numbers", nargs="+", default=list(NUMBERS), choices=NUMBERS)
    a = ap.parse_args()
    if a.keep:
        return keep(a.keep)
    rows = []

    def note(design, net, name, numbers, words, bad, **more):
        p = net.profiles[name]
        rows.append(dict(design=design, task=net.task, profile=name, bits=net.bits[-1], numbers=numbers, words=words, different=bad, **more))
        print(f"{DESIGNS[design]:21s} {net.task:13s} {name:9s} {net.bits[-1]} bits  {numbers:8s} {words:9,d} words, {bad} differ"
              + (f", {more['iterations']:9,d} iterations and {more['starts']:6,d} starts per picture, {more['clocks']:9,d} clocks in Verilog" if "iterations" in more else ""), flush=True)
        return p

    for design, net, name in cases(a.tasks):
        p, prog = net.profiles[name], Program([net], {net.task: [name]})
        x = random_pictures(net.task, p.size, 1, 3)
        for numbers in a.numbers:
            if numbers != "native" and p.macs > 1.2e6:
                continue
            exe = compile_hls(design, numbers)
            words, bad, _ = compare(net, prog, name, x, exe)
            more = {}
            if numbers == "native":                                 # one picture: the difference of two runs, so that the tables do not count
                one, two = (counts(np.concatenate([prog.tables] + [prog.frame(net.task, name, x[0])] * n), n, exe) for n in (1, 2))
                more = dict(iterations=two[0] - one[0], starts=two[1] - one[1], clocks=frame_clocks(p)[0] if design == "smart" else serial_clocks(p))
            note(design, net, name, numbers, words, bad, **more)
    for net, clocks in chains():
        if net.task not in a.tasks:
            continue
        (name, p), = net.profiles.items()
        for numbers in a.numbers:
            exe = compile_hls("stream", numbers, net, clocks, f"stream_{net.task}_{name}")
            words, bad, *_ = test_stream.compare(net, exe, random_pictures(net.task, p.size, 6, 3))
            more = {}
            if numbers == "native":
                iterations, starts = counts(Program([net]).frame(net.task, name, random_pictures(net.task, p.size, 1, 3)[0]), 1, exe)
                more = dict(iterations=iterations, starts=starts, clocks=streaming.pace(p, clocks))
            note("stream", net, name, numbers, words, bad, **more)
    total, wrong = sum(r["words"] for r in rows), sum(r["different"] for r in rows)
    print(f"{total:,} words compared, {wrong} differ")
    (ROOT / "results" / "hls.json").write_text(json.dumps(rows, indent=1) + "\n")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
