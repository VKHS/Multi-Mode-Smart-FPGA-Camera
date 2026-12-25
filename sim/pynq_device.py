"""PYNQ's own Python code on the simulated board (pip install pynq; tests/test_pynq.py runs with the versions 2.7.0, 3.0.1 and 3.1.2).

    SMARTCAM_SIMULATE=pynq python3 pynq/smoke.py           # every program of pynq/, or by hand:

    from pynq_device import plug
    chip = plug()                                          # from now on `import pynq` finds a Zynq-7000
    cam = SmartCamera(Board("overlay/smartcam.bit"))       # the class for the real board, not its replacement

PYNQ reaches the hardware through one class, EmbeddedDevice: FPGA manager, /dev/mem, and XRT for contiguous memory. SimulatedDevice replaces only these
three. Everything above them is what runs on the board: Overlay with its parsers for the .bit and the .hwh file, MMIO, Clocks, allocate, PynqBuffer.

Two details of the real thing matter for the driver. The data port has 32 bits after booting, until somebody changes that. And PYNQ 2.7 never gives a
buffer back, not even when the program asks for it: whoever allocates for every picture runs out of memory.
"""
import ctypes
import os
import platform
import sys
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board import BASE, REGISTERS
from board import Board as Simulation

SLCR, AFI0 = 0xF8000000, 0xF8008000
# control registers after booting: ARM PLL x 26 (1,300 MHz), DDR PLL x 21, IO PLL x 20 (1,000 MHz), processor clock / 2, FCLK0 = 1,000 / 10 / 2 = 50 MHz
BOOT = {0x100: 26 << 12, 0x104: 21 << 12, 0x108: 20 << 12, 0x120: 2 << 8, 0x170: 2 << 20 | 10 << 8, 0x180: 1 << 20 | 10 << 8, 0x190: 1 << 20 | 10 << 8, 0x1A0: 1 << 20 | 10 << 8}
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.restype = ctypes.c_int
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def available():
    """Is the package installed? The folder pynq/ of this repository also answers to `import pynq`, but has no Overlay."""
    try:
        with zynq():
            from pynq import Overlay  # noqa: F401
        return True
    except ImportError:
        return False


def zynq():
    """While PYNQ is imported it asks for the kind of processor, and keeps the answer."""
    u = os.uname()
    fake = os.uname_result((u.sysname, u.nodename, u.release, u.version, "armv7l"))
    both = mock.patch.multiple(os, uname=lambda: fake)
    machine = mock.patch.object(platform, "machine", lambda: "armv7l")

    class Both:
        def __enter__(self):
            both.start(), machine.start()

        def __exit__(self, *a):
            machine.stop(), both.stop()

    return Both()


class Bo:
    """A piece of contiguous memory: what the processor sees (pages of its own), and where it lies in the DRAM of the simulation."""

    def __init__(self, device, size):
        self.device, self.size = device, -(-size // 4096) * 4096
        if device.returned.get(self.size):
            self.offset = device.returned[self.size].pop()
        elif device.used + self.size > device.contiguous:
            raise RuntimeError("Allocate failed: no contiguous memory left")
        else:
            self.offset = device.used
            device.used += self.size
        self.pages = libc.mmap(None, self.size, 3, 0x22, -1, 0)                          # readable and writable, private, anonymous
        device.buffers += 1
        if device.keeps:
            device.kept.append(self)

    def __del__(self):
        if hasattr(self, "offset"):
            self.device.returned.setdefault(self.size, []).append(self.offset)           # PYNQ has already unmapped the pages


_device = None


def plug(contiguous=128 << 20):
    """Install the device, once. contiguous: bytes that `allocate` can hand out; the images for the PYNQ-Z2 reserve 128 MB."""
    global _device
    if _device:
        return _device
    with zynq():
        import pynq
        import pynq.ps
        from pynq.pl_server import embedded_device
        from pynq.pl_server.device import Device

    class SimulatedDevice(embedded_device.EmbeddedDevice):
        def __init__(self):
            Device.__init__(self, "simulated")
            self.capabilities = {"REGISTER_RW": True}
            self.handle, self.arch, self.contiguous, self.used, self.buffers = None, "armv7l", contiguous, 0, 0
            self.keeps, self.kept, self.returned = pynq.__version__ < "3", [], {}
            self.chip, self.port, self.slcr = None, {0x00: 1, 0x14: 1}, dict(BOOT)

        # FPGA manager
        def download(self, bitstream, parser=None):
            if len(parser.bin_data) != 4045564:
                raise RuntimeError("the configuration does not have the size of an XC7Z020")
            old, self.chip = self.chip, Simulation(bitstream.bitfile_name, megabytes=self.contiguous >> 20)
            if old:                                                         # another overlay, but the same memory
                self.chip.dram[:self.used] = old.dram[:self.used]
                old.close()
            self.width()
            Device.post_download(self, bitstream, parser)

        def _xrt_download(self, data):
            pass

        def gen_cache(self, *a, **k):
            pass

        # /dev/mem
        def width(self):
            self.chip.set("width", 32 if self.port[0x00] & 1 or self.port[0x14] & 1 else 64)

        def read_registers(self, address, length):
            assert length == 4 and address % 4 == 0
            if REGISTERS <= address < REGISTERS + 0x10000:
                value = self.chip.read(address - REGISTERS)
            elif SLCR <= address < SLCR + 0x1000:
                value = self.slcr.get(address - SLCR, 0)
            elif AFI0 <= address < AFI0 + 0x1000:
                value = self.port.get(address - AFI0, 0)
            else:
                raise RuntimeError(f"bus error at {address:#x}")
            return int(value).to_bytes(4, "little")

        def write_registers(self, address, data):
            value = int.from_bytes(bytes(data), "little")
            if REGISTERS <= address < REGISTERS + 0x10000:
                self.chip.write(address - REGISTERS, value)
            elif SLCR <= address < SLCR + 0x1000:
                self.slcr[address - SLCR] = value
            elif AFI0 <= address < AFI0 + 0x1000:
                self.port[address - AFI0] = value
                if self.chip:
                    self.width()
            else:
                raise RuntimeError(f"bus error at {address:#x}")

        # XRT
        def allocate_bo(self, size, idx, cacheable):
            return Bo(self, size)

        def map_bo(self, bo):
            return (ctypes.c_char * bo.size).from_address(bo.pages)

        def get_device_address(self, bo):
            return BASE + bo.offset

        def flush(self, bo, offset, ptr, size):
            self.chip.dram[bo.offset + offset:bo.offset + offset + size] = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(ptr))

        def invalidate(self, bo, offset, ptr, size):
            np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(ptr))[:] = self.chip.dram[bo.offset + offset:bo.offset + offset + size]

    # The board image has xclbinutil, a tool of XRT that wraps the list of memories into another file format. PYNQ also carries a finished file.
    embedded_device._create_xclbin = lambda memories: embedded_device.DEFAULT_XCLBIN
    pynq.buffer.libc, pynq.buffer.ctypes = libc, ctypes                                  # 3.1 loads them only on a board
    if hasattr(pynq, "_3rdparty") and hasattr(pynq._3rdparty, "xrt"):
        pynq._3rdparty.xrt.xclFreeBO = lambda handle, bo: None                          # 3.0: the last reference goes right after this call
    _device = SimulatedDevice()
    Device._devices = [_device]
    Device.active_device = _device
    return _device
