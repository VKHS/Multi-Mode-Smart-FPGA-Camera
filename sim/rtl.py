"""The accelerator's Verilog as a function: 64-bit words in, 64-bit words out (Verilator, tb/tb_core.cpp)."""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ["-O3", "--x-assign", "fast", "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC", "-Wno-DECLFILENAME"]


def compile_core(sources=None, name="core", top="cam_core", bench="tb_core.cpp", params=()):
    """Compile a top level with its C++ test bench; returns the program."""
    out = ROOT / "build" / "rtl" / name
    exe = out / top
    sources = [str(p) for p in sources or sorted((ROOT / "rtl").glob("cam_*.v"))]
    files = [*sources, str(ROOT / "tb" / bench)]
    if not exe.exists() or exe.stat().st_mtime < max(Path(p).stat().st_mtime for p in files):
        out.mkdir(parents=True, exist_ok=True)
        cmd = ["verilator", "--cc", "--exe", "--build", "-j", "2", "-CFLAGS", "-O3 -march=native -std=c++17", "--prefix", "Vtop", *FLAGS, *[f"-G{k}={v}" for k, v in params],
               "--Mdir", str(out), "--top-module", top, *files, "-o", top]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "rtl")
        if r.returncode:
            raise RuntimeError("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l)[:3000])
    return exe


def execute(words, answers, exe, **options):
    """The words through a program. Returns (pairs of word and last flag, what it has printed)."""
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "in"), os.path.join(d, "out")
        np.concatenate([np.asarray(words, np.uint64), np.array([answers], np.uint64)]).tofile(a)
        r = subprocess.run([str(exe), a, b, *[str(x) for k, v in options.items() for x in (f"--{k}", v)]], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
        return np.fromfile(b, np.uint64).reshape(-1, 2), r.stdout


def run(words, answers=1, exe=None, **options):
    """words [n] of uint64, with `answers` END commands among them. Returns (list of answers, clocks)."""
    w, text = execute(words, answers, exe or compile_core(), **options)
    ends = np.flatnonzero(w[:, 1]) + 1
    return [p[:, 0].copy() for p in np.split(w, ends)[:-1]], int(text.split()[0])
