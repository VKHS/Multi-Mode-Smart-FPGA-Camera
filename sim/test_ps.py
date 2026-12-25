"""The processor engine against the NumPy reference: all versions, one and two threads, as a program for the PC and as machine code of the
Cortex-A9 in QEMU. And twice more on the PC with a compiler that watches: one program stops at the first undefined operation and at the first access outside of
an array, the other one at the first number that two threads use at the same time.

    python sim/test_ps.py                 # random networks and every trained network in weights/
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectors import ROOT, random_network, random_pictures

from camnet import data, export_ps
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import tagged

ARM = ["arm-linux-gnueabihf-g++", "-O3", "-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard", "-marm", "-static", "-Wno-psabi"]
WATCHED = {"PC, undefined": ["-O1", "-g", "-fsanitize=undefined,address", "-fno-sanitize-recover=all"], "PC, races": ["-O1", "-g", "-fsanitize=thread"]}


def build(arm, watch=None):
    out = ROOT / "build" / "ps" / ("camps_arm" if arm else "camps" if watch is None else "camps_" + watch.split()[-1])
    src = [ROOT / "ps" / f for f in ("engine.cpp", "main.cpp")]
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in (ROOT / "ps").glob("*.*")):
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([*(ARM if arm else ["g++", *(WATCHED[watch] if watch else ["-O3"]), "-march=native"]), "-std=c++17", "-Wall", "-pthread", *map(str, src), "-o", str(out)], check=True)
    return [shutil.which("qemu-arm") or "qemu-arm", "-cpu", "cortex-a9", str(out)] if arm else [str(out)]


def sums(program, model, name, pictures, version, threads):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "x").write_bytes(np.ascontiguousarray(pictures).tobytes())
        subprocess.run([*program, str(model), name, f"{d}/x", "--count", str(len(pictures)), "--threads", str(threads), "--version", version, "--sums", f"{d}/y"], check=True,
                       capture_output=True)
        return np.fromfile(f"{d}/y", np.int32).reshape(len(pictures), -1)


def main():
    total = wrong = 0
    programs = {"PC": build(False)} | {name: build(False, name) for name in WATCHED}
    if shutil.which("qemu-arm") and shutil.which(ARM[0]):
        programs["Cortex-A9"] = build(True)
    nets = [("random", random_network(t, 1)) for t in tagged("real")]
    nets += [("trained", Network.load(WEIGHTS / f"{t}.npz")) for t in tagged("real") if (WEIGHTS / f"{t}.npz").exists()]
    for kind, net in nets:
        model = export_ps.write(net, ROOT / "build" / "ps" / f"{kind}_{net.task}.bin")
        for name, p in net.profiles.items():
            x = random_pictures(net.task, p.size, 2, 4) if kind == "random" else data.resize(data.load(net.task, "test").x_test[:2], p.size)
            expected = run(net, name, x)
            row = []
            for machine, program in programs.items():
                for version, threads in (("plain", 1), ("compiler", 1), ("neon", 1), ("neon", 2)):
                    if machine != "PC" and version == "plain" and p.macs > 8e6 or machine == "PC, races" and threads == 1:
                        continue
                    got = sums(program, model, name, x, version, threads)
                    bad = int((got != expected).sum())
                    total, wrong = total + got.size, wrong + bad
                    row.append(bad)
            print(f"{kind:8s} {net.task:13s} {name:9s} {'equal' if not any(row) else f'DIFFERENT {row}'} ({len(row)} runs)", flush=True)
    print(f"{total:,} sums compared on {' and '.join(programs)}, {wrong} differ")
    pixels = different = 0
    for (h, w, c), size, colours in (((480, 640, 3), 32, 3), ((480, 640, 3), 16, 1), ((240, 320, 1), 32, 1), ((97, 61, 3), 24, 3), ((120, 160, 1), 64, 3)):
        frame = np.random.default_rng(h).integers(0, 256, (h, w, c), np.uint8)
        want = data.prepare(frame, size, colours)
        for program in programs.values():
            with tempfile.TemporaryDirectory() as d:
                frame.tofile(f"{d}/frame")
                subprocess.run([*program, "prepare", f"{d}/frame", *map(str, (h, w, c, size, colours)), f"{d}/out"], check=True)
                got = np.fromfile(f"{d}/out", np.uint8).reshape(want.shape)
            pixels, different = pixels + got.size, different + int((got != want).sum())
    print(f"frames of a camera, cut and scaled: {pixels:,} bytes compared, {different} differ")
    return wrong + different != 0


if __name__ == "__main__":
    sys.exit(main())
