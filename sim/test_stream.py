"""Simulation of the design with one circuit per layer (rtl/cam_stream.v, rtl/cam_stream_net.v) against the NumPy reference.

    python sim/test_stream.py                        # random networks, circuits generated for each
    python sim/test_stream.py --trained mnist 200    # the circuit in rtl/ with real pictures
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import rtl
from camnet import data, streaming
from camnet.integers import Network, depthwise, fold, requantise, run, words
from camnet.nets import Profile
from camnet.program import Program
from vectors import random_pictures

ROOT = rtl.ROOT


def random_net(task, width, size, seed):
    """Weights and activations of four bits, scales that fit the random sums."""
    rng = np.random.default_rng(seed)
    p = Profile(task, width, size)
    ls = p.layers()
    four = lambda s: np.clip(np.rint(rng.normal(0, 3, s)), -7, 7).astype(np.int8)
    net = Network(task, [four((l.inputs, 9)) for l in ls], [four((l.outputs, l.inputs)) for l in ls],
                  np.clip(np.rint(rng.normal(0, 50, (p.classes, ls[-1].outputs))), -127, 127).astype(np.int8), [4] * len(ls), {}, {}, {}, top=15)
    net.profiles[p.name] = p
    x, own = words(rng.integers(0, 256, (2, size, size, 1), np.uint8)), []
    for l, (d, w) in zip(ls, net.weights_of(p.name)[0]):
        row = ()
        for a in (lambda: depthwise(x, d, l.stride), lambda: x.astype(np.int32) @ w.T.astype(np.int32)):
            a = a()
            f = a.reshape(-1, a.shape[-1]).astype(float)
            k = fold(rng.uniform(3, 9, f.shape[1]) / (f.std(0) + 40), rng.uniform(-.5, 1.5, f.shape[1]) * f.std(0) - f.mean(0))
            x = requantise(a, *k, 15)
            row += k
        own.append(row)
    net.own[p.name], net.bias[p.name], net.logit[p.name] = own, rng.integers(-1 << 16, 1 << 16, p.classes).astype(np.int32), 1e-5
    return net


def circuit(net, name, clocks=None):
    """Generate the circuit of a network and compile it. clocks=None: the files in rtl/ as they are."""
    folder = ROOT / "build" / "rtl" / name
    source = ROOT / "rtl" / "cam_stream_net.v"
    if clocks:
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / "cam_stream_net.v"
        text = streaming.verilog(net, clocks)[0]
        if not source.exists() or source.read_text() != text:
            source.write_text(text)
    return rtl.compile_core([ROOT / "rtl" / "cam_stream.v", ROOT / "rtl" / "cam_lane.v", source], name=name, top="cam_stream")


def compare(net, exe, pictures, **options):
    """All pictures one behind the other, and one alone. Returns (sums compared, sums that differ, clocks per picture, clocks of a single picture)."""
    (name, prof), = net.profiles.items()
    prog, want = Program([net]), run(net, name, pictures)
    a, _ = rtl.run(prog.batch(net.task, name, pictures), 1, exe, **options)
    got = a[0][:-1].reshape(len(pictures), -1).view(np.int32)[:, :prof.classes]
    one, _ = rtl.run(prog.frame(net.task, name, pictures[0]), 1, exe)
    s, best, clocks = prog.decode(net.task, one[0])
    return got.size + s.size, int((got != want).sum() + (s != want[0]).sum() + (best != want[0].argmax())), prog.decode(net.task, a[0])[2] / len(pictures), clocks


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trained", nargs=2, metavar=("TASK", "PICTURES"))
    a = ap.parse_args()
    rows = []
    if a.trained:
        net = Network.load(f"{a.trained[0]}_stream")
        d = data.load(net.task, "test")
        n = int(a.trained[1])
        jobs = [(net, circuit(net, f"stream_{net.task}", 1089), d.x_test[:n], {})]
    else:
        jobs = []
        for width, size, clocks in ((.25, 32, 1089), (.25, 16, 300), (.5, 16, 600)):
            net = random_net("mnist", width, size, round(100 * width) + size)
            exe = circuit(net, f"stream_w{round(100 * width)}_r{size}", clocks)
            x = random_pictures("mnist", size, 12, 3)
            jobs += [(net, exe, x, {}), (net, exe, x, dict(gap=.5, block=.5))]
    for net, exe, x, options in jobs:
        n, bad, steady, single = compare(net, exe, x, **options)
        name = next(iter(net.profiles))
        rows.append(dict(task=net.task, profile=name, pictures=len(x), sums=n, different=bad, clocks_per_picture=steady, clocks_single=single, interrupted=bool(options)))
        print(f"{net.task} {name}: {n} sums, {bad} differ; {steady:.0f} clocks per picture in a row, {single} for one alone" + (" (input and output interrupted at random)" if options else ""), flush=True)
    (ROOT / "results" / ("rtl_stream_trained.json" if a.trained else "rtl_stream_random.json")).write_text(json.dumps(rows, indent=1) + "\n")
    sys.exit(any(r["different"] for r in rows))
