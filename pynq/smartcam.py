"""Image classification on the PYNQ-Z2: pictures and commands go to the logic, the sums of the classes come back.

    from smartcam import SmartCamera, open_board

    cam = SmartCamera(open_board())                      # loads overlay/smartcam.bit, PYNQ reads the .hwh next to it
    cam.select("cifar10", "fast")                        # task and mode; takes effect with the next picture
    answer = cam(picture)                                # any array of bytes [h, w, 3] or [h, w]
    print(answer.name, answer.confidence, answer.ms)
    answer = cam.adaptive(picture, limit=0.8)            # the fast mode, and the accurate one where the fast one is not sure

    cam = SmartCamera(None)                              # the same camera without the logic: everything on the two processor cores

From the metal up:

    Board         bitstream, clock, data port, registers, memory. The only class that needs the pynq package; sim/board.py offers the same members
                  for the simulated overlay (SMARTCAM_SIMULATE=1).
    Channel       one direction of the DMA: address, length, wait
    Accelerator   tables and command lists of the networks; one picture is two transfers, one out and one back
    Processor     the same interface, computed by the C++ engine of ps/
    SmartCamera   tasks, modes, preparation of the picture, names of the classes
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from camnet import data, engine
from camnet.data import CLASSES
from camnet.integers import Network
from camnet.nets import MODES
from camnet.program import Program

CORES = ThreadPoolExecutor(2)                                             # C++ called from Python runs on both cores at the same time
KINDS = {1: "one multiplier", 2: "multi-mode engine", 3: "one circuit per layer"}


def open_board(bitfile="overlay/smartcam.bit", **options):
    """The board with one of the overlays, or its simulation when the environment variable SMARTCAM_SIMULATE is set."""
    if os.environ.get("SMARTCAM_SIMULATE"):
        sys.path.insert(0, str(ROOT / "sim"))
        from board import Board as Simulated

        return Simulated(bitfile, **options)
    return Board(bitfile, **options)


class Board:
    """The overlay in the chip. `mhz` is the clock of the logic; the .hwh asks for 100. `patience`: seconds after which a transfer counts as lost."""
    simulated, patience = False, 5.0

    def __init__(self, bitfile="overlay/smartcam.bit", mhz=None):
        try:
            from pynq import MMIO, Clocks, Overlay, allocate
        except ImportError as e:
            raise ImportError("This Python does not have the pynq package. On the board: sudo -i, then source /etc/profile.d/pynq_venv.sh, or use a "
                              "terminal of Jupyter. On a PC: set SMARTCAM_SIMULATE=1.") from e
        self.overlay = Overlay(str(bitfile if Path(bitfile).exists() else ROOT / bitfile))
        if mhz:
            Clocks.fclk0_mhz = mhz
        self.mhz = Clocks.fclk0_mhz
        # The logic uses the high-performance port 0 with 64 bits. Its width is a setting of the processing system that the
        # boot image has made, and loading an overlay does not touch it: bit 0 of two control registers means 32 bits.
        port = MMIO(0xF8008000, 0x1000)
        for control in (0x00, 0x14):                                     # read side, write side
            port.write(control, port.read(control) & ~1)
        self.mmio = self.overlay.dma.mmio                                # registers of the DMA
        self.allocate = allocate                                         # physically contiguous memory


class Channel:
    """One direction of the DMA. Registers of AMD's AXI DMA in direct mode (PG021); overlay/rtl/cam_dma.v has the same ones."""
    CONTROL, STATUS, ADDRESS, LENGTH = 0x00, 0x04, 0x18, 0x28

    def __init__(self, mmio, base, patience=5.0):
        self.mmio, self.base, self.patience = mmio, base, patience

    def run(self):
        self.mmio.write(self.base + self.CONTROL, 1)

    def start(self, buffer, words):
        self.mmio.write(self.base + self.ADDRESS, buffer.physical_address)
        self.mmio.write(self.base + self.LENGTH, 8 * words)                # this write starts the transfer

    def wait(self, seconds=None):
        end = time.monotonic() + (seconds or self.patience)
        while True:
            s = self.mmio.read(self.base + self.STATUS)
            if s & 2:                                                    # idle: complete
                return
            if s & 0x70:
                raise RuntimeError(f"DMA error, status {s:#x}: {'answer longer than the buffer' if s & 0x10 else 'bad address'}")
            if time.monotonic() > end:
                raise TimeoutError(f"the transfer did not end, status {s:#x}; Accelerator.status() tells more")


class Accelerator:
    """The networks in the chip. Every buffer is allocated once; a picture costs two register writes per direction.

    For every profile there is one buffer that holds the complete transfer: header, pixels, commands. The commands never change. Changing the mode means
    starting the DMA at another address.
    """
    STATES = ("ready", "tables", "picture", "command", "command", "command", "layer at work", "reading", "end", "start of a layer", "classes")

    def __init__(self, board, nets, modes=None):
        self.board, self.mmio, self.mhz = board, board.mmio, board.mhz
        ident = self.mmio.read(0x60)
        if ident and ident >> 8 != 0x43414D:
            raise RuntimeError(f"no camera accelerator at the registers (identification {ident:#x})")
        self.kind = KINDS.get(ident & 255, "unknown, behind AMD's DMA")      # AMD's DMA has no such register and answers 0
        self.send, self.receive = (Channel(self.mmio, base, board.patience) for base in (0x00, 0x30))
        self.program = Program(nets, modes)
        self.reset()
        self.answer = self._buffer(max(self.program.answer_words(n.task) for n in nets))
        tables = self._buffer(len(self.program.tables) + 1)
        tables[:-1] = self.program.tables
        tables[-1] = 5                                                  # END: the chip answers when everything has arrived
        tables.flush()
        self.load_clocks = int(self._transfer(tables, 1)[0]) & 0xFFFFFFFF
        self.tables = tables
        self.frames = {}
        for task, name in self.program.profiles:
            parts = self.program.head(task, name), self.program.tail(task, name)
            n = self.program.image_words(task, name)
            b = self._buffer(1 + n + len(parts[1]))
            b[:1], b[1 + n:] = parts
            b.flush()
            self.frames[task, name] = b, np.asarray(b)[1:1 + n].view(np.uint8)
        self.clocks = 0

    def _buffer(self, words):
        return self.board.allocate(shape=(int(words),), dtype=np.uint64)

    def _transfer(self, data, words, answer=None):
        answer = self.answer if answer is None else answer
        self.receive.start(answer, len(answer))
        self.send.start(data, len(data))
        self.receive.wait()
        answer.invalidate()
        return np.array(answer[:words])

    def reset(self):
        """Back to the state after loading, also when a transfer hangs. The tables in the chip survive."""
        self.mmio.write(0x00, 4)
        while self.mmio.read(0x00) & 4:
            pass
        self.send.run()
        self.receive.run()

    def status(self):
        s = self.mmio.read(0x6C)
        return dict(state=self.STATES[s & 15] if s & 15 < len(self.STATES) else s & 15, sending=bool(s & 16), receiving=bool(s & 32),
                    words_to_logic=s >> 8 & 127, words_to_memory=s >> 16 & 127)

    def run(self, task, name, picture):
        """One picture [r, r, colours] of the profile's size -> sums of the classes, best class. self.clocks: clocks in the logic."""
        buffer, pixels = self.frames[task, name]
        pixels[:] = picture.reshape(-1)
        buffer.flush()
        sums, best, self.clocks = self.program.decode(task, self._transfer(buffer, self.program.answer_words(task)))
        return sums, best

    def run_batch(self, task, name, pictures):
        """Many pictures in one transfer, for datasets: no work for the processor between them. Returns sums [n, classes]."""
        words = self.program.batch(task, name, pictures)
        n = self.program.answer_words(task) - 1
        data, answer = self._buffer(len(words)), self._buffer(n * len(pictures) + 1)
        data[:] = words
        data.flush()
        out = self._transfer(data, len(answer), answer)
        self.clocks = int(out[-1]) & 0xFFFFFFFF
        sums = out[:-1].reshape(len(pictures), n).view(np.int32)[:, : self.program.nets[task].fc.shape[0]]
        for b in (data, answer):
            getattr(b, "freebuffer", lambda: None)()
        return sums


    def maps(self, task, name, picture):
        """For checks: one picture, and after every layer its map comes back from the chip. Returns [maps [h, w, channels]], sums."""
        words, layers = self.program.frame(task, name, picture, read=True), self.program.nets[task].profiles[name].layers()
        shapes = [(l.out_size, -(-l.out_size // 2), l.outputs) for l in layers]      # rows, pairs, channels
        sizes = [h * w * c // 4 for h, w, c in shapes]
        data, answer = self._buffer(len(words)), self._buffer(sum(sizes) + self.program.answer_words(task))
        data[:] = words
        data.flush()
        got, out = self._transfer(data, len(answer), answer), []
        for l, (h, w, c), n in zip(layers, shapes, sizes):
            m, got = got[:n].view(np.uint8), got[n:]
            out.append(m.reshape(h, w, c // 8, 2, 8).transpose(0, 1, 3, 2, 4).reshape(h, 2 * w, c)[:, : l.out_size, : l.outputs])
        for b in (data, answer):
            getattr(b, "freebuffer", lambda: None)()
        return out, self.program.decode(task, got)[0]


class Processor:
    """What Accelerator does, on the Cortex-A9: the same integers, so the same sums. version: camnet.engine.PLAIN, COMPILER or NEON."""
    kind, mhz, clocks = "processor", 0, 0

    def __init__(self, nets, threads=2, version=None):
        from camnet.engine import NEON, Engine

        self.engines, self.version = {n.task: Engine(n, threads) for n in nets}, NEON if version is None else version

    def run(self, task, name, picture):
        sums = self.run_batch(task, name, picture[None])[0]
        return sums, int(sums.argmax())

    def run_batch(self, task, name, pictures):
        return self.engines[task](name, pictures, self.version)


class Answer:
    """What the camera says about one picture."""

    def __init__(self, sums, names, scale, mode, ms, clocks):
        z = sums * scale
        p = np.exp(z - z.max())
        self.probabilities = p / p.sum()
        order = np.argsort(-self.probabilities, kind="stable")
        self.index, self.name, self.confidence = int(order[0]), names[order[0]], float(self.probabilities[order[0]])
        self.top = [(names[i], float(self.probabilities[i])) for i in order[:5]]
        self.mode, self.ms, self.clocks = mode, ms, clocks

    def __repr__(self):
        where = f"{self.ms['logic']:.2f} ms in the logic" if self.clocks else f"{self.ms['answer']:.1f} ms on the processor"
        return f"{self.name} ({100 * self.confidence:.0f} %), mode {self.mode}, {where}"


def scale(frame, size, colours):
    """The middle square of a frame [h, w, 1 or 3] -> [size, size, colours]. In C++ (ps/frame.h), because a frame of the webcam has a million bytes."""
    try:
        return engine.prepare(frame, size, colours)
    except (OSError, subprocess.CalledProcessError):                        # no compiler: the same numbers from NumPy, a hundred times slower
        return data.prepare(frame, size, colours)


class SmartCamera:
    """Tasks (datasets) and modes. All networks in `tasks` live in the chip at the same time, as far as they fit.

    board: what open_board() returns, or None for the version on the processor alone.
    nets: other networks than weights/<task>.npz, {task: Network}. A network with a single profile has a single mode, "only".
    """

    def __init__(self, board, tasks=("mnist", "fashion", "cifar10"), modes=None, nets=None):
        self.nets = nets or {t: Network.load(t) for t in tasks}
        tasks = tuple(self.nets)
        self.modes = {t: {"only": next(iter(n.own))} if len(n.own) == 1 else dict((modes or MODES)[t]) for t, n in self.nets.items()}
        self.names = {t: CLASSES.get(t) or (ROOT / "weights" / f"{t}_classes.txt").read_text().splitlines() for t in tasks}
        self.task = self.mode = None
        self.logic = Accelerator(board, list(self.nets.values()), {t: list(dict.fromkeys(m.values())) for t, m in self.modes.items()}) if board else Processor(self.nets.values())
        self.select(tasks[-1], "balanced" if "balanced" in self.modes[tasks[-1]] else next(iter(self.modes[tasks[-1]])))

    def select(self, task=None, mode=None):
        """Nothing happens in the chip: the next picture starts another list of commands."""
        self.task = task or self.task
        self.mode = mode or (self.mode if self.mode in self.modes[self.task] else next(iter(self.modes[self.task])))
        self.profile = self.modes[self.task][self.mode]
        self.size = self.nets[self.task].profiles[self.profile].size
        return self

    def prepare(self, picture):
        """Middle square, area average down to the input size of the mode, grey or colour as the task wants it."""
        x = np.asarray(picture, np.uint8)
        x = x[..., None] if x.ndim == 2 else x
        colours = self.nets[self.task].colours
        return x if x.shape == (self.size, self.size, colours) else scale(x, self.size, colours)

    def __call__(self, picture):
        t = [time.perf_counter()]
        x = self.prepare(picture)
        t.append(time.perf_counter())
        sums, _ = self.logic.run(self.task, self.profile, x)
        t.append(time.perf_counter())
        ms = dict(prepare=1e3 * (t[1] - t[0]), answer=1e3 * (t[2] - t[1]), logic=self.logic.clocks / self.logic.mhz / 1e3 if self.logic.mhz else 0.0)
        return Answer(sums, self.names[self.task], self.nets[self.task].logit[self.profile], self.mode, ms, self.logic.clocks)

    def adaptive(self, picture, limit=0.8, modes=("fast", "accurate")):
        """The first mode, and the next one as long as the confidence stays below `limit`. The times add up; .mode says who had the last word."""
        ms, clocks, chosen = dict(prepare=0.0, answer=0.0, logic=0.0), 0, self.mode
        for mode in modes:
            a = self.select(mode=mode)(picture)
            ms, clocks = {k: ms[k] + v for k, v in a.ms.items()}, clocks + a.clocks
            if a.confidence >= limit:
                break
        a.ms, a.clocks = ms, clocks
        self.select(mode=chosen)
        return a

    def many(self, pictures):
        """Several views of one frame in a single transfer -> probabilities [n, classes]."""
        sums = self.logic.run_batch(self.task, self.profile, np.stack(list(CORES.map(self.prepare, pictures))))
        z = sums * self.nets[self.task].logit[self.profile]
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
