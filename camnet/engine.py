"""The C++ engine of ps/ from Python. On a PC it is the fast reference for whole test sets, on the board the processor-only version."""
import ctypes
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .export_ps import model_bytes

ROOT = Path(__file__).resolve().parents[1]
PLAIN, COMPILER, NEON = 0, 1, 2


def library(folder=ROOT / "build" / "ps"):
    """Compile ps/ as a shared library: NEON code on the Cortex-A9, portable code elsewhere."""
    lib = Path(folder) / "libcamps.so"
    sources = [ROOT / "ps" / f for f in ("engine.cpp", "capi.cpp")]
    if not lib.exists() or lib.stat().st_mtime < max(p.stat().st_mtime for p in (ROOT / "ps").glob("*.*")):
        lib.parent.mkdir(parents=True, exist_ok=True)
        cpu = ["-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard"] if platform.machine().startswith("armv7") else ["-march=native"]
        subprocess.run(["g++", "-O3", *cpu, "-std=c++17", "-Wno-psabi", "-shared", "-fPIC", "-pthread", *map(str, sources), "-o", str(lib)], check=True)
    return lib


class Engine:
    def __init__(self, net, threads=2):
        self.net = net
        self.lib = ctypes.CDLL(str(library()))
        self.lib.cam_open.restype = ctypes.c_void_p
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(model_bytes(net))
        self.e = ctypes.c_void_p(self.lib.cam_open(f.name.encode(), threads))
        os.unlink(f.name)
        if not self.e:
            raise RuntimeError("the engine cannot read its model file")

    def __call__(self, name, pictures, version=NEON):
        """Pictures [n, r, r, colours] of the profile's size -> sums of the classes [n, classes]."""
        x = np.ascontiguousarray(pictures, np.uint8)
        assert x.shape[1] == self.net.profiles[name].size and x.shape[3] == self.net.colours
        out = np.zeros((len(x), self.net.fc.shape[0]), np.int32)
        p = self.lib.cam_find(self.e, name.encode())
        self.lib.cam_run(self.e, p, ctypes.c_void_p(x.ctypes.data), len(x), ctypes.c_void_p(out.ctypes.data), version)
        return out

    def __del__(self):
        if getattr(self, "e", None):
            self.lib.cam_close(self.e)
            self.e = None
