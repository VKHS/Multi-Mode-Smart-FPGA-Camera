"""How long the networks take on the Cortex-A9 cores of the PYNQ-Z2, without a board.

The ARM program runs in QEMU with the plugin of ps/profile, which counts every executed block and simulates the two data caches of the Zynq-7000.
ps/profile/a9model.py turns the counts into clocks; cache misses are charged with latencies measured on Zynq-7000 boards (low: linear reads, AMD "System
Performance Analysis" guide; high: LMBench on the ZC702). Plain Python and NumPy run in the same emulator with the Python of an ARM system; there the number
of instructions is turned into a range with 0.5 to 1 instructions per clock.

Needs a qemu-arm built with --enable-plugins (QEMU_ARM), the compiled plugin, and for the Python versions a folder with an ARM system (ARM_ROOT), see ps/README.md.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ps" / "profile"), str(ROOT / "sim")]
import numpy as np
from a9model import analyse, read_disassembly
from test_ps import build
from vectors import random_network, random_pictures

from camnet import export_ps

CLK = 650e6
L2_NS = (11.82, 50.8)        # level-1 miss that hits in level 2: linear reads of 64 KiB; LMBench at 48 KiB, stride 128
DDR_NS = (33.88, 136.6)      # level-2 miss: linear reads of 1 MiB; LMBench at 512 KiB, stride 128
THREADS2 = 1.92              # speed-up of 8-bit convolutions on two cores, mean of four networks (PYNQ-Z1, arXiv 2110.00478)
B = ROOT / "build" / "ps"
QEMU = os.environ.get("QEMU_ARM", "qemu-arm")


def disassembly():
    return subprocess.run(["arm-linux-gnueabihf-objdump", "-d", "-C", "--no-show-raw-insn", str(B / "camps_arm")], check=True, capture_output=True, text=True).stdout


def emulate(command, cache=1, extra=()):
    out = B / "profile.txt"
    subprocess.run([QEMU, "-cpu", "cortex-a9", *extra, "-plugin", f"{B}/libtbcount.so,out={out},cache={cache}", *map(str, command)], check=True, capture_output=True)
    return out


def clocks(a):
    """(pipeline, stall low, stall high) in clocks on one core."""
    m = a["cache"]
    hit, miss = m["l1_misses"] - m["l2_misses"], m["l2_misses"]
    return np.array([a["clocks"], (hit * L2_NS[0] + miss * DDR_NS[0]) * CLK * 1e-9, (hit * L2_NS[1] + miss * DDR_NS[1]) * CLK * 1e-9])


def engine(net, name, version):
    """One picture: the difference between three and two pictures, so start-up and cold caches do not count."""
    p = net.profiles[name]
    model = export_ps.write(net, B / f"profile_{net.task}.bin")
    (B / "x.raw").write_bytes(random_pictures(net.task, p.size, 1, 2).tobytes())
    runs = [analyse(emulate([B / "camps_arm", model, name, B / "x.raw", "--version", version, "--repeat", r]), *CODE) for r in (2, 3)]
    c = clocks(runs[1]) - clocks(runs[0])
    n = runs[1]["instructions"] - runs[0]["instructions"]
    f = {k: runs[1]["functions"].get(k, 0) - runs[0]["functions"].get(k, 0) for k in runs[1]["functions"]}
    return dict(macs=p.macs, pipeline=c[0], stall_low=c[1], stall_high=c[2], instructions=n, ms=[1e3 * (c[0] + c[1]) / CLK, 1e3 * (c[0] + c[2]) / CLK],
                functions={k.split("(")[0]: round(v) for k, v in sorted(f.items(), key=lambda t: -t[1])[:6] if v > 0.005 * c[0]})


def instructions(path):
    return sum(int(f[2]) * int(f[3]) for f in map(str.split, open(path)) if f[0] == "T")


def arm_python(*args):
    """Options for QEMU, command."""
    root = Path(os.environ["ARM_ROOT"])
    lib = root / "usr/lib/arm-linux-gnueabihf"
    extra = ["-L", str(root), "-E", f"LD_LIBRARY_PATH={lib}:{lib}/blas:{lib}/lapack", "-E", f"PYTHONHOME={root}/usr", "-E", "PYTHONPATH=", "-E", "OPENBLAS_NUM_THREADS=1"]
    return extra, [root / "usr/bin/python3.12", ROOT / "ps/profile/python_versions.py", *args]


def python_version(*args):
    extra, command = arm_python(*args)
    return instructions(emulate(command, 0, extra))


def frame(size, colours, h=480, w=640):
    """Cutting and scaling a webcam frame, or a square of it, in C++ (ps/frame.h), one core."""
    np.random.default_rng(0).integers(0, 256, (h, w, 3), np.uint8).tofile(B / "frame.raw")
    runs = [analyse(emulate([B / "camps_arm", "prepare", B / "frame.raw", h, w, 3, size, colours, B / "small.raw", r]), *CODE) for r in (2, 3)]
    c = clocks(runs[1]) - clocks(runs[0])
    return dict(pipeline=c[0], stall_low=c[1], stall_high=c[2], instructions=runs[1]["instructions"] - runs[0]["instructions"], ms=[1e3 * (c[0] + c[1]) / CLK, 1e3 * (c[0] + c[2]) / CLK])


def frames():
    out = {f"{s} {c}": frame(s, c) for s, c in ((32, 3), (64, 3), (32, 1), (16, 1))}
    out["square 240, 32 3"] = frame(32, 3, 240, 240)                      # one of the 15 squares of `camera.py --grid 5x3`
    return out


def prepare():
    """The same in NumPy."""
    out = {}
    python_version("prepare", "32", "3", "1")                             # leaves the compiled modules behind
    for size, colours in ((32, 3), (64, 3), (32, 1)):
        a, b = (python_version("prepare", str(size), str(colours), str(n)) for n in (1, 3))
        out[f"prepare {size} {colours}"] = dict(instructions=(b - a) // 2, ms=[1e3 * (b - a) / 2 / CLK / ipc for ipc in (1.0, 0.5)])
        print("prepare", size, colours, out[f"prepare {size} {colours}"], flush=True)
    return out


def live():
    """The steps of pynq/camera.py in front of that: a digit or a garment is cut out, a photo is levelled (a dark one costs more), and the whole frame for the search."""
    extra, command = arm_python("processor")
    name = subprocess.run([QEMU, "-cpu", "cortex-a9", *extra, *map(str, command)], check=True, capture_output=True, text=True).stdout.strip()
    lib = B / name / "libcamps.so"                                         # the C++ part of these steps, where the ARM system looks for it
    lib.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["arm-linux-gnueabihf-g++", "-O3", "-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard", "-std=c++17", "-Wno-psabi", "-shared", "-fPIC", "-pthread",
                    str(ROOT / "ps" / "engine.cpp"), str(ROOT / "ps" / "capi.cpp"), "-o", str(lib)], check=True)
    out = {}
    python_version("live", "digit", "1")                                 # leaves the compiled modules behind
    for kind in ("digit", "garment", "photo", "dark", "wall"):
        a, b = (python_version("live", kind, str(n)) for n in (1, 5))
        out[f"live {kind}"] = dict(instructions=(b - a) // 4, ms=[1e3 * (b - a) / 4 / CLK / ipc for ipc in (1.0, 0.5)])
        print("live", kind, out[f"live {kind}"], flush=True)
    return out


def inner_loop(code, names):
    """The instructions of the innermost pointwise loop, for the schedule in figures/scripts/diagrams_ps.py."""
    pcs = [a for a in sorted(code) if "kernel_pointwise" in names.get(a, "")]
    last = next(a for a in pcs if code[a].startswith("bne"))
    first = int(code[last].split("\t")[1].split()[0], 16)
    return [code[a] for a in pcs if first <= a <= last]


def rounded(o):
    return {k: rounded(v) for k, v in o.items()} if isinstance(o, dict) else [rounded(v) for v in o] if isinstance(o, (list, tuple)) else float(f"{o:.6g}") if isinstance(o, (float, np.floating)) else o


if __name__ == "__main__":
    if sys.argv[1:2] == ["live"]:                                          # only the steps of the live camera
        path = ROOT / "results" / "ps_profile.json"
        res = json.loads(path.read_text())
        res["python"].update(rounded(live()))
        path.write_text(json.dumps(res, indent=1) + "\n")
        sys.exit()
    if sys.argv[1:2] == ["prepare"]:                                       # only this part, into the existing file
        path = ROOT / "results" / "ps_profile.json"
        res = json.loads(path.read_text())
        build(True)
        (B / "dis.txt").write_text(disassembly())
        CODE = read_disassembly(B / "dis.txt")
        res["frame"] = rounded(frames())
        print(json.dumps(res["frame"], indent=1))
        if "ARM_ROOT" in os.environ and "--numpy" in sys.argv:
            res["python"].update(rounded(prepare()))
        path.write_text(json.dumps(res, indent=1) + "\n")
        sys.exit()
    build(True)
    (B / "dis.txt").write_text(disassembly())
    CODE = read_disassembly(B / "dis.txt")
    res = dict(clock_hz=CLK, l2_ns=L2_NS, ddr_ns=DDR_NS, two_core_speedup=THREADS2, inner_loop=inner_loop(*CODE), engine={}, python={})
    show = lambda k, r: print(f"{k:34s} {r['macs'] / 1e6:6.2f} M MAC, one core {r['ms'][0]:8.2f} to {r['ms'][1]:8.2f} ms, {r['macs'] / r['pipeline']:.2f} MAC per clock, {r.get('functions')}", flush=True)
    for task, names in (("cifar10", None), ("tinyimagenet", None), ("mnist", None)):
        net = random_network(task, 1)
        for name in names or net.own:
            for version in ("neon", "compiler", "plain") if task == "cifar10" and name.endswith("r32") else ("neon",):
                r = res["engine"][f"{task} {name} {version}"] = engine(net, name, version)
                show(f"{task} {name} {version}", r)
    res["frame"] = frames()
    if "ARM_ROOT" in os.environ:
        python_version("loops", "32")                                    # leaves the compiled modules behind
        a, b = python_version("loops", "32"), python_version("loops", "1056")
        res["python"]["loops"] = dict(instructions_per_mac=(b - a) / 1024 / 32)
        net = random_network("cifar10", 1)
        net.save(B / "cifar10_random.npz")
        python_version("numpy", str(B / "cifar10_random.npz"), "w25_r32", "1")
        for name in ("w100_r32", "w50_r32", "w25_r32"):
            a, b = (python_version("numpy", str(B / "cifar10_random.npz"), name, str(n)) for n in (1, 2))
            res["python"][f"numpy {name}"] = dict(macs=net.profiles[name].macs, instructions=b - a, ms=[1e3 * (b - a) / CLK / ipc for ipc in (1.0, 0.5)])
            print("numpy", name, res["python"][f"numpy {name}"], flush=True)
        print("loops", res["python"]["loops"])
        res["python"].update(prepare())
        res["python"].update(live())
    (ROOT / "results" / "ps_profile.json").write_text(json.dumps(rounded(res), indent=1) + "\n")
