"""A simulated PYNQ-Z2 for the board driver: DRAM, registers and the overlay's Verilog behind the PS7 block.

    board = Board()                          # compiles tb/tb_overlay.cpp with Verilator
    cam = SmartCamera(board)

`allocate` and `mmio` behave like pynq.allocate and pynq.MMIO as far as pynq/smartcam.py uses them. The DRAM is a file that this process and the
simulator map into memory. Between it and the driver stands a data cache: what the driver writes reaches the logic only after flush(), and what the
logic writes reaches the driver only after invalidate(). A real cache may let the data through earlier, by chance; this one never does.

    board.set("bad_read", 100)               # faults on purpose, see SETTINGS: here the hundredth word from now on comes with an error
"""
import mmap
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE, REGISTERS = 0x10000000, 0x40400000
# what tb/tb_overlay.cpp can change while it runs; `duty` in thousandths, `silence` in clocks
SETTINGS = dict(width=1, bad_read=2, bad_write=3, sleep=4, latency=5, duty=6, silence=7)


def compile_overlay(sources=None, name="overlay", defines=(), more=()):
    """Verilator model of the overlay with the PS7 block replaced by tb/ps7_model.v. defines: ["-DSERIAL"] or ["-DSTREAM"] for the other accelerators.
    more: C++ files and options, for an accelerator in C++."""
    out = ROOT / "build" / "rtl" / name
    exe = out / "tb_overlay"
    sources = [str(p) for p in sources or [*sorted((ROOT / "rtl").glob("cam_*.v")), *sorted((ROOT / "overlay" / "rtl").glob("*.v"))]]
    bench = [str(ROOT / "tb" / "ps7_model.v"), str(ROOT / "tb" / "tb_overlay.cpp")]
    own = [p for x in more for p in ([x] if x.endswith((".cpp", ".h")) else [])]
    if not exe.exists() or exe.stat().st_mtime < max(Path(p).stat().st_mtime for p in sources + bench + own):
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "-CFLAGS", "-O3 -march=native -std=c++17", "--prefix", "Vtop", "--x-assign", "fast",
                            "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC", "-Wno-BLKSEQ", "-Wno-DECLFILENAME",
                            "-Wno-SELRANGE", *defines, "--Mdir", str(out), "--top-module", "cam_overlay", *sources, *bench, *[x for x in more if not x.endswith(".h")], "-o", "tb_overlay"],
                           capture_output=True, text=True, cwd=ROOT / "rtl")
        if r.returncode:
            raise RuntimeError("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l)[:3000])
    return exe


class Buffer(np.ndarray):
    """As pynq.buffer.PynqBuffer: an array that knows its physical address, also as a slice. The array is what the processor sees, `dram` what the logic sees."""

    def __array_finalize__(self, whole):
        dram = getattr(whole, "dram", None)
        if dram is not None:
            at = self.__array_interface__["data"][0] - whole.__array_interface__["data"][0]
            if 0 <= at and at + self.nbytes <= whole.nbytes:
                self.dram, self.physical_address = dram[at:at + self.nbytes], whole.physical_address + at

    def flush(self):
        self.dram[:] = np.asarray(self).view(np.uint8).reshape(-1)

    def invalidate(self):
        np.asarray(self).view(np.uint8).reshape(-1)[:] = self.dram


def compile_overlay_hls(design="smart", task="mnist"):
    """The same overlay around an accelerator in C++: hls/<design>_cam.cpp takes the place of the Verilog module (tb/hls_block.sv). task: network of the chain."""
    macro, module = {"smart": ([], "cam_core"), "serial": (["-DSERIAL"], "cam_serial"), "stream": (["-DSTREAM"], "cam_stream")}[design]
    hls = ROOT / "hls"
    sources = [ROOT / "tb" / "hls_block.sv", *sorted((ROOT / "overlay" / "rtl").glob("*.v"))]
    flags, name = f"-I{hls} -I{hls / 'csim'} -DTOP={design}_cam", f"overlay_{design}_hls"
    if task != "mnist":
        flags, name = f"{flags} -DNET_{task.upper()}", f"overlay_{design}_{task}_hls"
    return compile_overlay(sources, name, [*macro, f"-DHLS_BLOCK={module}"],
                           [str(hls / f"{design}_cam.cpp"), str(ROOT / "tb" / "hls_block.cpp"), "-CFLAGS", flags, *map(str, sorted(hls.rglob("*.h")))])


def model_of(bitfile):
    """What stands behind one of the overlays, by the name of its file. *_hls: the accelerator in C++."""
    name = Path(bitfile).stem
    if name in ("smartcam_hls", "smartcam_serial_hls"):
        return compile_overlay_hls("smart" if name == "smartcam_hls" else "serial")
    if name.startswith("smartcam_stream") and name.endswith("_hls"):
        return compile_overlay_hls("stream", name[len("smartcam_stream"):-len("_hls")].strip("_") or "mnist")
    if name == "smartcam_serial":
        return compile_overlay(name="overlay_serial", defines=["-DSERIAL"])
    if name == "smartcam_stream":
        return compile_overlay(name="overlay_stream", defines=["-DSTREAM"])
    if name.startswith("smartcam_stream_"):                              # the circuit of another network
        task = name[len("smartcam_stream_"):]
        files = [p for p in sorted((ROOT / "rtl").glob("cam_*.v")) if p.name != "cam_stream_net.v"]
        return compile_overlay([*files, ROOT / "rtl" / "nets" / f"{task}.v", *sorted((ROOT / "overlay" / "rtl").glob("*.v"))], f"overlay_stream_{task}", ["-DSTREAM"])
    return compile_overlay(name="overlay_multi")


class Board:
    simulated, mhz, patience = True, 100, 600.0                          # the gates of a bitstream need seconds for a picture

    def __init__(self, bitfile="smartcam.bit", megabytes=32, exe=None, **options):
        file = ROOT / "build" / f"dram_{os.getpid()}_{id(self):x}.bin"
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"")
        os.truncate(file, megabytes << 20)
        with open(file, "r+b") as f:
            self.dram = np.frombuffer(mmap.mmap(f.fileno(), 0), np.uint8)
        self.next = self.buffers = 0
        self.width = 64
        args = [str(x) for k, v in options.items() for x in (f"--{k}", v)]
        self.p = subprocess.Popen([str(exe or model_of(bitfile)), str(file), hex(BASE), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT / "rtl")
        self.mmio = self
        try:
            self.counters()                             # the first answer: the simulator has the file open
        finally:
            file.unlink()                               # the name can go, the memory stays until both processes end

    def _ask(self, replies, *words):
        self.p.stdin.write(np.array(words, np.uint64).tobytes())
        self.p.stdin.flush()
        if replies:
            raw = self.p.stdout.read(8 * replies)
            if len(raw) < 8 * replies:
                raise RuntimeError("the simulation stopped")
            return [int(v) for v in np.frombuffer(raw, np.uint64)]

    # as pynq.MMIO
    def write(self, offset, value):
        self._ask(0, 1, REGISTERS + offset, int(value) & 0xFFFFFFFF)

    def read(self, offset):
        return self._ask(1, 2, REGISTERS + offset)[0]

    # as pynq.allocate
    def allocate(self, shape, dtype=np.uint64, **_):
        dtype = np.dtype(dtype)
        n = int(np.prod(shape)) * dtype.itemsize
        if self.next + n > len(self.dram):
            raise MemoryError("simulated DRAM is full; like PYNQ 2.7, it never takes a buffer back")
        b = np.full(n, 0xA5, np.uint8).view(dtype).reshape(shape).view(Buffer)      # neither side finds zeros: nobody may count on them
        b.dram, b.physical_address = self.dram[self.next:self.next + n], BASE + self.next
        b.dram[:] = 0x5A
        self.next += (n + 4095) // 4096 * 4096
        self.buffers += 1
        return b

    def set(self, name, value):
        """Change the memory system from now on: width of the port (64 or 32), errors, pauses."""
        self._ask(0, 5, SETTINGS[name], int(value))
        self.width = int(value) if name == "width" else self.width

    def port_bits(self):
        return self.width

    def run(self, clocks):
        self._ask(0, 3, clocks)

    def counters(self):
        """Clocks since the start, words read, words written, violations of the bus protocol."""
        return dict(zip(("clocks", "read", "written", "errors"), self._ask(4, 4)))

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait()
        return self.p.returncode

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
