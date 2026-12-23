"""The C++ engine of ps/ from Python. On a PC it is the fast reference for whole test sets, on the board the processor-only version."""
import ctypes
import os
import platform
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

from .export_ps import model_bytes

ROOT = Path(__file__).resolve().parents[1]
PLAIN, COMPILER, NEON = 0, 1, 2


def processor():
    """A name for this kind of processor: its instruction set and a number for the extensions that it has."""
    try:
        features = next(line for line in open("/proc/cpuinfo") if line.startswith(("flags", "Features")))
    except (OSError, StopIteration):
        features = ""
    return f"{platform.machine()}_{zlib.crc32(features.encode()):08x}"


def _compile_and_load():
    """There is one folder per kind of processor, so a copy of the repository may travel between a PC and the board, or lie on a disk that several PCs share. A
    library that does not load, because it was compiled under another version of the system, is compiled again."""
    lib, newest = ROOT / "build" / "ps" / processor() / "libcamps.so", max(p.stat().st_mtime for p in (ROOT / "ps").glob("*.*"))
    fresh = lib.exists() and lib.stat().st_mtime >= newest
    try:
        if fresh:
            return ctypes.CDLL(str(lib))
    except OSError:
        pass
    lib.parent.mkdir(parents=True, exist_ok=True)
    made = lib.with_name(f"libcamps_{os.getpid()}.so")                     # several programs may start at the same time
    cpu = ["-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard"] if platform.machine().startswith("armv7") else ["-march=native"]
    sources = [str(ROOT / "ps" / f) for f in ("engine.cpp", "capi.cpp")]
    subprocess.run(["g++", "-O3", *cpu, "-std=c++17", "-Wno-psabi", "-shared", "-fPIC", "-pthread", *sources, "-o", str(made)], check=True)
    made.replace(lib)
    return ctypes.CDLL(str(lib))


_library = None


def library():
    """ps/ as a shared library: NEON code on the Cortex-A9, portable code elsewhere. Compiled when it is needed for the first time."""
    global _library
    if _library is None:
        _library = _compile_and_load()
    return _library


def _view(frame):
    """A frame of the camera [h, w, 1 or 3] for C++. Views with any step work, so OpenCV's order of colours (frame[:, :, ::-1]) needs no copy."""
    return ctypes.c_void_p(frame.ctypes.data), *frame.shape, *(ctypes.c_long(int(v)) for v in frame.strides)


def prepare(frame, size, colours, gain=256):
    """camnet.data.prepare in C++."""
    out, view = np.empty((size, size, colours), np.uint8), _view(frame)
    library().cam_prepare(*view, size, colours, ctypes.c_void_p(out.ctypes.data), gain)
    return out


def cut_out(frame, digit):
    """camnet.data.cut_out in C++."""
    out, view = np.empty(510 * 510, np.uint8), _view(frame)                 # at most 319 pixels, and half as many again around them
    side = library().cam_cut_out(*view, int(digit), ctypes.c_void_p(out.ctypes.data), out.size)
    return out[:side * side].reshape(side, side)


class Engine:
    def __init__(self, net, threads=2):
        self.net = net
        self.lib = library()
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
