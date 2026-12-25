"""Simulation of the design with one circuit per layer (rtl/cam_stream.v, with rtl/cam_stream_net.v or rtl/nets/*.v) against the NumPy reference.

    python sim/test_stream.py                        # random networks, circuits generated for each
    python sim/test_stream.py --trained mnist 200    # the circuit in rtl/ with real pictures; also fashion, cifar10 (rtl/nets/)
    python sim/test_stream.py --schedule             # when does each part work on which picture? Five pictures in a row, for the figure in chapter 10
"""
import argparse
import json
import subprocess
import sys
import tempfile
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
    x, own = words(rng.integers(0, 256, (2, size, size, net.colours), np.uint8)), []
    x = np.concatenate([x] * (ls[0].inputs // 8), 3)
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
    """All pictures one behind the other, and one alone. Returns (sums compared, sums that differ, clocks from picture to picture, clocks of a single one)."""
    (name, prof), = net.profiles.items()
    prog, want = Program([net]), run(net, name, pictures)
    a, _ = rtl.run(prog.batch(net.task, name, pictures), 1, exe, **options)
    got = a[0][:-1].reshape(len(pictures), -1).view(np.int32)[:, :prof.classes]
    one, _ = rtl.run(prog.frame(net.task, name, pictures[0]), 1, exe)
    s, best, clocks = prog.decode(net.task, one[0])
    pace = (prog.decode(net.task, a[0])[2] - clocks) / max(1, len(pictures) - 1)
    return got.size + s.size, int((got != want).sum() + (s != want[0]).sum() + (best != want[0].argmax())), pace, clocks


def trained(task):
    """The program with the circuit of a dataset as it stands in the repository."""
    return rtl.compile_core([ROOT / "rtl" / "cam_stream.v", ROOT / "rtl" / "cam_lane.v", streaming.files(task)[0]], name=f"stream_{task}", top="cam_stream")


def schedule(task, pictures=5):
    """The first and the last clock in which every part of the chain gives something of every picture, from the simulated Verilog."""
    net, folder = Network.load(f"{task}_stream"), ROOT / "build" / "rtl" / f"schedule_{task}"
    (name, prof), = net.profiles.items()
    ls = prof.layers()
    links = [f"{k}v{i} && {k}r{i}" for i in range(len(ls)) for k in "abc"]                      # window, depthwise, pointwise of every layer
    folder.mkdir(parents=True, exist_ok=True)
    monitor = folder / "chain_monitor.sv"
    monitor.write_text(f"""module chain_monitor (input wire clk, input wire [{len(links) - 1}:0] go);
    integer t = 0, i;
    always @(posedge clk) begin
        t <= t + 1;
        for (i = 0; i < {len(links)}; i = i + 1) if (go[i]) $display("@ %0d %0d", i, t);
    end
endmodule
bind cam_stream_net chain_monitor u_monitor (.clk(clk), .go({{{", ".join(reversed(links))}}}));
""")
    exe = rtl.compile_core([ROOT / "rtl" / "cam_stream.v", ROOT / "rtl" / "cam_lane.v", streaming.files(task)[0], monitor], name=f"schedule_{task}", top="cam_stream")
    x = data.load(task, "test").x_test[:pictures]
    with tempfile.TemporaryDirectory() as d:
        np.concatenate([Program([net]).batch(task, name, x), np.array([1], np.uint64)]).tofile(f"{d}/in")
        out = subprocess.run([str(exe), f"{d}/in", f"{d}/out"], capture_output=True, text=True, check=True).stdout
    seen = [[] for _ in links]
    for line in out.splitlines():
        if line.startswith("@"):
            _, i, t = line.split()
            seen[int(i)].append(int(t))
    start, rows = min(t[0] for t in seen), []
    for i, t in enumerate(seen):
        n = len(t) // pictures                                              # one word per pixel, or, from a folded window, one per part of its channels
        assert len(t) == n * pictures and n % ls[i // 3].out_size ** 2 == 0
        rows.append(dict(layer=i // 3 + 1, part=("window", "depthwise", "pointwise")[i % 3], first=[t[n * k] - start for k in range(pictures)], last=[t[n * k + n - 1] - start for k in range(pictures)]))
    return dict(profile=name, pictures=pictures, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trained", nargs=2, metavar=("TASK", "PICTURES"))
    ap.add_argument("--schedule", action="store_true")
    a = ap.parse_args()
    rows = []
    if a.schedule:
        times = {t: schedule(t) for t in ("mnist", "cifar10") if (ROOT / "weights" / f"{t}_stream.npz").exists()}
        (ROOT / "results" / "rtl_stream_schedule.json").write_text(json.dumps(times) + "\n")
        for t, s in times.items():
            print(t, "one picture behind the other:", [b - a for a, b in zip(s["rows"][-1]["last"], s["rows"][-1]["last"][1:])], "clocks")
        sys.exit(0)
    if a.trained:
        net = Network.load(f"{a.trained[0]}_stream")
        d = data.load(net.task, "test")
        n = int(a.trained[1])
        jobs = [(net, trained(net.task), d.x_test[:n], {})]
    else:
        jobs = []
        for task, width, size, clocks in (("mnist", .25, 32, 1089), ("mnist", .25, 16, 300), ("mnist", .5, 16, 600), ("cifar10", .25, 32, 4096), ("cifar10", .25, 16, 1024)):
            net = random_net(task, width, size, round(100 * width) + size)
            exe = circuit(net, f"stream_{task}_w{round(100 * width)}_r{size}", clocks)
            x = random_pictures(task, size, 12, 3)
            jobs += [(net, exe, x, {}), (net, exe, x, dict(gap=.5, block=.5))]
    for net, exe, x, options in jobs:
        n, bad, steady, single = compare(net, exe, x, **options)
        name = next(iter(net.profiles))
        rows.append(dict(task=net.task, profile=name, pictures=len(x), sums=n, different=bad, clocks_per_picture=steady, clocks_single=single, interrupted=bool(options)))
        print(f"{net.task} {name}: {n} sums, {bad} differ; in a row a picture every {steady:.0f} clocks, {single} for one alone" + (" (input and output interrupted at random)" if options else ""), flush=True)
    path = ROOT / "results" / ("rtl_stream_trained.json" if a.trained else "rtl_stream_random.json")
    if a.trained and path.exists():                                       # one row per dataset
        rows = sorted([r for r in json.loads(path.read_text()) if r["task"] != rows[0]["task"]] + rows, key=lambda r: ("mnist", "fashion", "cifar10").index(r["task"]))
    path.write_text(json.dumps(rows, indent=1) + "\n")
    sys.exit(any(r["different"] for r in rows))
