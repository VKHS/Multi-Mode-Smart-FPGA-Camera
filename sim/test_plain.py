"""The test bench in plain Verilog (tb/tb_smartcam.v) and its memory files: real test pictures, the same words for every simulator.

    python sim/test_plain.py                  # runs it with the simulators that are installed: Icarus and Verilator
    python sim/test_plain.py --write          # writes tb/vectors/ anew from the trained networks and the test pictures
    python sim/test_plain.py --only mnist_stream --simulator iverilog

What stands in the registers and memories before the reset must not matter: Icarus begins with unknown values, Verilator with zeros and twice with random numbers.

| files                      | accelerator               | pictures                                              |
|----------------------------|---------------------------|-------------------------------------------------------|
| `mnist_in.hex`, `_out.hex`   | multi-mode engine         | the first digit of MNIST in all four modes             |
| `fashion_...`                | multi-mode engine         | the first garment of Fashion-MNIST in all four modes   |
| `cifar10_...`                | multi-mode engine         | the first photo of CIFAR-10 in all four modes          |
| `mnist_serial_...`           | one multiplier            | the first digit, mode `eco`                            |
| `mnist_stream_...`           | one circuit per layer     | the first three digits, one behind the other           |
| `fashion_stream_...`         | the same, rtl/nets/fashion.v | the first two garments                              |
| `cifar10_stream_...`         | the same, rtl/nets/cifar10.v | the first two photos                                |
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT)]
import rtl
from test_stream import trained

from camnet import data
from camnet.clocks import frame_clocks, serial_clocks
from camnet.integers import Network, run
from camnet.nets import MODES
from camnet.program import END, Program

VECTORS = ROOT / "tb" / "vectors"
DESIGN = {"mnist": "", "fashion": "", "cifar10": "", "mnist_serial": "SERIAL", "mnist_stream": "STREAM", "fashion_stream": "STREAM", "cifar10_stream": "STREAM"}
ROW = {"mnist_stream": 3, "fashion_stream": 2, "cifar10_stream": 2}         # pictures in one batch


def words(name):
    """(words for the accelerator, words that have to come back with their last flag), the latter from the reference and the clock model alone."""
    task = name.split("_")[0]
    net, x = Network.load(name if name in ROW else task), data.load(task, "test").x_test
    modes = [next(iter(net.profiles))] if name in ROW else list(MODES[task].values())[:1 if name == "mnist_serial" else 4]
    prog, out = Program([net], {task: modes}), []

    def answer(sums, clocks):
        s = np.full((len(sums), 2 * (prog.answer_words(task) - 1)), -(1 << 30), np.int32)         # places without a class
        s[:, :sums.shape[1]] = sums
        out.extend((0, int(w)) for w in s.reshape(-1).view(np.uint64))
        out.append((1, int(sums[-1].argmax()) << 32 | clocks))

    into = []
    if name in ROW:
        into.append(prog.batch(task, modes[0], x[:ROW[name]]))
        answer(run(net, modes[0], x[:ROW[name]]), 0)
    else:
        into += [prog.tables, np.array([END], np.uint64)]
        out.append((1, len(prog.tables) + 1))                            # an END behind the tables: class 0, one clock per word
        for m in modes:
            p = net.profiles[m]
            y = data.resize(x[:1], p.size)
            into.append(prog.frame(task, m, y[0]))
            answer(run(net, m, y), (serial_clocks if name == "mnist_serial" else lambda q: frame_clocks(q)[0])(p))
    return np.concatenate(into), out


def write():
    VECTORS.mkdir(exist_ok=True)
    for name in DESIGN:
        a, b = words(name)
        if name in ROW:                                                  # no model for the clocks of the chain: the number that the Verilog gives
            got, _ = rtl.run(a, 1, trained(name.split("_")[0]))
            b[-1] = (1, int(got[0][-1]))
        (VECTORS / f"{name}_in.hex").write_text(f"{len(a):x}\n" + "\n".join(f"{int(w):016x}" for w in a) + "\n")
        (VECTORS / f"{name}_out.hex").write_text(f"{len(b):x}\n" + "\n".join(f"{last:x}{w:016x}" for last, w in b) + "\n")
        print(f"{name}: {len(a):,} words in, {len(b)} out")


def simulate(name, simulator, gaps=False, seed=0):
    """Returns the last line of the test bench. seed: Verilator begins with random numbers in all registers and memories instead of zeros. In Icarus they are
    unknown at the beginning, in any case."""
    task, define = name.split("_")[0], DESIGN[name]
    circuit = "" if name not in ROW or task == "mnist" else f"_{task}"
    out = ROOT / "build" / "plain" / f"{simulator}_{define or 'ENGINE'}{circuit}"
    sources = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "rtl").glob("*.v")) if not (circuit and p.name == "cam_stream_net.v")] + ["tb/tb_smartcam.v"]
    sources += [f"rtl/nets/{task}.v"] if circuit else []
    out.mkdir(parents=True, exist_ok=True)
    d = [f"-D{define}"] if define else []
    if simulator == "iverilog":
        exe, build = ["vvp", str(out / "sim")], ["iverilog", "-g2005", "-s", "tb_smartcam", *d, "-o", str(out / "sim"), *sources]
    else:
        exe = [str(out / "Vtb_smartcam")]
        build = ["verilator", "--binary", "--timing", "-j", "2", "-O3", "--x-initial", "unique", "--x-assign", "unique", "-Wno-fatal", "-Wno-lint", "-Wno-style", *d, "--Mdir", str(out), "--top-module", "tb_smartcam", *sources]
    newest = max((ROOT / s).stat().st_mtime for s in sources)
    done = out / ("sim" if simulator == "iverilog" else "Vtb_smartcam")
    if not done.exists() or done.stat().st_mtime < newest:
        r = subprocess.run(build, cwd=ROOT, capture_output=True, text=True)
        if r.returncode or (simulator == "iverilog" and r.stderr):           # Icarus fills narrow port expressions with zeros, so its warnings count as errors
            raise RuntimeError((r.stdout + r.stderr)[-3000:])
    r = subprocess.run([*exe, f"+in=tb/vectors/{name}_in.hex", f"+out=tb/vectors/{name}_out.hex", *(["+gaps"] if gaps else []),
                        *([f"+verilator+rand+reset+{2 if seed else 0}", f"+verilator+seed+{seed or 1}"] if simulator == "verilator" else [])], cwd=ROOT, capture_output=True, text=True)
    return [line for line in r.stdout.splitlines() if line.startswith(("PASS", "FAIL"))][-1] if "PASS" in r.stdout or "FAIL" in r.stdout else r.stdout[-500:] + r.stderr[-500:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--only", nargs="+", default=list(DESIGN), choices=list(DESIGN))
    ap.add_argument("--simulator", nargs="+", default=["iverilog", "verilator"])
    ap.add_argument("--no-gaps", action="store_true", help="only without pauses, half the time")
    a = ap.parse_args()
    if a.write:
        return write()
    bad = 0
    for simulator in a.simulator:
        if not shutil.which(simulator):
            print(f"{simulator}: not installed")
            continue
        for name in a.only:
            for gaps, seed in [(g, s) for s in ((0, 1, 2) if simulator == "verilator" else (0,)) for g in (False, True) if not (g and a.no_gaps)]:
                t = time.time()
                line = simulate(name, simulator, gaps, seed)
                bad += not line.startswith("PASS")
                start = "unknown" if simulator == "iverilog" else f"random {seed}" if seed else "zero"
                print(f"{simulator:9s} {name:14s} start: {start:8s} {'pauses at random' if gaps else 'no pauses':16s} {line}   {time.time() - t:.0f} s", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(main())
