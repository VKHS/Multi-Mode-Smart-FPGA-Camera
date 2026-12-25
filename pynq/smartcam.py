"""Image classification on the PYNQ-Z2: pictures and commands go to the logic, the sums of the classes come back.

    from smartcam import SmartCamera, open_board

    cam = SmartCamera(open_board())                      # loads overlay/smartcam.bit, PYNQ reads the .hwh next to it
    cam.select("cifar10", "fast")                        # task and mode; takes effect with the next picture
    answer = cam(picture)                                # any array of bytes [h, w, 3] or [h, w]
    print(answer.name, answer.confidence, answer.ms)
    answer = cam.adaptive(picture, limit=0.8)            # the fast mode, and the accurate one where the fast one is not sure
    answer, (x, y, side) = cam.find(frame)               # what stands out in a large frame, and where: the fast mode searches, the accurate one decides

    cam = SmartCamera(None)                              # the same camera without the logic: everything on the two processor cores

From the metal up:

    Board         bitstream, clock, data port, registers, memory. The only class that needs the pynq package; sim/board.py offers the same members
                  for the simulated overlay (SMARTCAM_SIMULATE=1).
    Channel       one direction of the DMA: address, length, status
    Accelerator   tables and command lists of the networks; one picture is two transfers, one out and one back. A transfer that goes wrong is repeated
    Processor     the same interface, computed by the C++ engine of ps/
    SmartCamera   tasks, modes, preparation of the picture, names of the classes

Is everything in order on this board? python3 pynq/smoke.py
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
from camnet.integers import Network, run
from camnet.nets import MODES
from camnet.program import END, IMAGE, READ, Program, pack

CORES = ThreadPoolExecutor(2)                                             # C++ called from Python runs on both cores at the same time
KINDS = {1: "one multiplier", 2: "multi-mode engine", 3: "one circuit per layer"}


class TransferError(RuntimeError):
    """A transfer whose answer is worth nothing: the memory has reported an error, the answer did not fit, or no word moved any more."""


def open_board(bitfile="overlay/smartcam.bit", **options):
    """The board with one of the overlays. The environment variable SMARTCAM_SIMULATE replaces the chip by a simulation of its Verilog: "1" with
    sim/board.py in the place of PYNQ, "pynq" with PYNQ's own Python code above it, if that package is installed on the PC."""
    how = os.environ.get("SMARTCAM_SIMULATE")
    if not how:
        return Board(bitfile, **options)
    if str(ROOT / "sim") not in sys.path:
        sys.path.insert(0, str(ROOT / "sim"))
    if how == "pynq":
        from pynq_device import plug

        plug()
        b = Board(bitfile, **options)
        b.simulated, b.patience = True, 600.0
        return b
    from board import Board as Simulated

    return Simulated(bitfile, **options)


class Board:
    """The overlay in the chip. `mhz` is the clock of the logic; the .hwh asks for 100. `patience`: a transfer is lost when no word moves for that many
    seconds. The slowest layer of the slowest accelerator needs 0.1."""
    simulated, patience = False, 1.0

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
        self.port = MMIO(0xF8008000, 0x1000)
        for control in (0x00, 0x14):                                     # read side, write side
            self.port.write(control, self.port.read(control) & ~1)
        self.mmio = self.overlay.dma.mmio                                # registers of the DMA
        self.allocate = allocate                                         # physically contiguous memory

    def port_bits(self):
        return 32 if self.port.read(0x00) & 1 or self.port.read(0x14) & 1 else 64


class Channel:
    """One direction of the DMA. Registers of AMD's AXI DMA in direct mode (PG021); overlay/rtl/cam_dma.v has the same ones."""
    CONTROL, STATUS, ADDRESS, LENGTH = 0x00, 0x04, 0x18, 0x28
    IDLE, ERRORS = 0x02, {0x10: "the answer is longer than its buffer", 0x20: "the memory has answered with an error", 0x40: "there is no memory at this address"}

    def __init__(self, mmio, base):
        self.mmio, self.base = mmio, base

    def run(self):
        self.mmio.write(self.base + self.CONTROL, 1)

    def start(self, buffer):
        self.mmio.write(self.base + self.ADDRESS, buffer.physical_address)
        self.mmio.write(self.base + self.LENGTH, 8 * len(buffer))          # this write starts the transfer

    def status(self):
        return self.mmio.read(self.base + self.STATUS)


class Accelerator:
    """The networks in the chip.

    For every profile there is one buffer that holds the complete transfer: header, pixels, commands. The commands never change. Changing the mode means
    starting the DMA at another address, and a picture costs two register writes per direction.

    clocks: of the last run, counted by the logic. errors: transfers that went wrong so far. Such a transfer is repeated once; `trouble` keeps the reason.
    """
    STATES = ("ready", "tables", "picture", "command", "command", "command", "layer at work", "reading", "end", "start of a layer", "classes")
    MOST = 64                                                             # pictures in one transfer

    def __init__(self, board, nets=(), modes=None):
        """nets: none is enough for echo()."""
        self.board, self.mmio, self.mhz = board, board.mmio, board.mhz
        ident = self.mmio.read(0x60)
        if ident and ident >> 8 != 0x43414D:
            raise RuntimeError(f"no camera accelerator at the registers (identification {ident:#x})")
        self.kind = KINDS.get(ident & 255, "unknown, behind AMD's DMA")      # AMD's DMA has no such register and answers 0
        self.send, self.receive = Channel(self.mmio, 0x00), Channel(self.mmio, 0x30)
        self.clocks, self.errors, self.trouble, self.rooms, self.frames, self.commands = 0, 0, "", {}, {}, {}
        self.reset()
        if not nets:
            return
        self.program = Program(nets, modes)
        self.tables = self._room("tables", len(self.program.tables) + 1)
        self.tables[:-1] = self.program.tables
        self.tables[-1] = END                                           # the chip answers when everything has arrived
        self.tables.flush()
        self.answer = self._room("answer", max(self.program.answer_words(n.task) for n in nets))
        self.load()
        for task, name in self.program.profiles:
            head, tail = self.program.head(task, name), self.program.tail(task, name)
            n = self.program.image_words(task, name)
            b = self._room((task, name), 1 + n + len(tail))
            b[:1], b[1 + n:] = head, tail
            b.flush()
            self.frames[task, name] = b, np.asarray(b)[1:1 + n].view(np.uint8), self.answer[:self.program.answer_words(task)]
            self.commands[task, name] = head, tail[:-1], 1 + n + len(tail) - 1
        if ident & 255 == 3:
            self._same_network()

    def _room(self, name, words):
        """A piece of contiguous memory, kept and used again. PYNQ 2.7 never takes such memory back: allocated per transfer, the 128 MB of the board
        would last for some minutes. A room that is too small is replaced by one of at least twice its size, so the lost ones never add up to more
        than the last one."""
        b = self.rooms.get(name)
        if b is None or len(b) < words:
            b = self.rooms[name] = self.board.allocate(shape=(max(int(words), 2 * len(b) if b is not None else 0),), dtype=np.uint64)
        return b[:int(words)]

    def _once(self, data, answer):
        """Both directions start, and the complete answer ends the transfer. Returns the words of the answer."""
        self.receive.start(answer)
        self.send.start(data)
        end, moved = time.monotonic() + self.board.patience, None
        while True:
            back = self.receive.status()
            out = self.send.status()                                    # read second: behind a complete answer nothing can happen there any more
            for channel, s in (("sending", out), ("receiving", back)):
                for bit, reason in Channel.ERRORS.items():
                    if s & bit:
                        raise TransferError(f"DMA, {channel}: {reason} (status {s:#x})")
            if back & Channel.IDLE:
                answer.invalidate()
                return np.array(answer)
            if time.monotonic() > end:
                before, moved = moved, (self.mmio.read(0x70), self.mmio.read(0x58))          # bytes still to send, bytes received
                if moved == before:
                    raise TransferError(f"no word has moved for {self.board.patience:g} s: {self.status()}")
                end = time.monotonic() + self.board.patience

    def _transfer(self, data, answer):
        """A transfer that may go wrong once. A damaged word can have been anything, also a command that overwrites weights. So the chip is set back and
        gets its tables again before the second attempt."""
        try:
            return self._once(data, answer)
        except TransferError as e:
            self.errors, self.trouble = self.errors + 1, str(e)
        self.load()
        return self._once(data, answer)

    def reset(self):
        """Back to the state after loading, also when a transfer hangs. The tables in the chip survive, except for one that was just being loaded."""
        self.mmio.write(0x00, 4)
        end, looks = time.monotonic() + self.board.patience, 0
        while self.mmio.read(0x00) & 4:                                    # some hundred clocks; time alone says nothing if the system has suspended this program
            looks += 1
            if looks > 1000 and time.monotonic() > end:
                raise TransferError(f"the reset does not end, because the memory still owes an answer; load the overlay again. {self.status()}")
        self.send.run()
        self.receive.run()

    def load(self):
        """Reset, then all tables; once more if a word of them has arrived damaged."""
        for attempt in (1, 2):
            self.reset()
            try:
                self.load_clocks = int(self._once(self.tables, self.answer[:1])[0]) & 0xFFFFFFFF
                return
            except TransferError as e:
                self.errors, self.trouble = self.errors + 1, str(e)
                if attempt == 2:
                    raise

    def status(self):
        s = self.mmio.read(0x6C)
        return dict(state=self.STATES[s & 15] if s & 15 < len(self.STATES) else s & 15, sending=bool(s & 16), receiving=bool(s & 32),
                    words_to_logic=s >> 8 & 127, words_to_memory=s >> 16 & 127)

    def _same_network(self):
        """The design with one circuit per layer has its weights in the logic, not in the tables. One picture tells whether they are the ones of `nets`."""
        for (task, name), (_, pixels, _) in self.frames.items():
            n = self.program.nets[task]
            x = np.random.default_rng(0).integers(0, 256, (n.profiles[name].size,) * 2 + (n.colours,), np.uint8)
            if (self.run(task, name, x)[0] != run(n, name, x[None])[0]).any():
                raise RuntimeError(f"this overlay holds another network than {task}, {name}. Each design with one circuit per layer belongs to one file of weights: "
                                   'nets={"mnist": Network.load("mnist_stream")} to smartcam_stream.bit, {"fashion": Network.load("fashion_stream")} to smartcam_stream_fashion.bit, '
                                   '{"cifar10": Network.load("cifar10_stream")} to smartcam_stream_cifar10.bit')

    def run(self, task, name, picture):
        """One picture [r, r, colours] of the profile's size -> sums of the classes, best class."""
        buffer, pixels, answer = self.frames[task, name]
        pixels[:] = picture.reshape(-1)
        buffer.flush()
        sums, best, self.clocks = self.program.decode(task, self._transfer(buffer, answer))
        return sums, best

    def run_many(self, jobs):
        """Many pictures, for any task and in any mode: [(task, profile, picture)] -> [sums]. Up to 64 of them share a transfer, so the processor has
        nothing to do between two pictures, and a change of the mode costs no clock."""
        jobs, out, clocks = list(jobs), [], 0
        for k in range(0, len(jobs), self.MOST):
            part, at = jobs[k:k + self.MOST], 0
            sizes = [self.program.answer_words(task) - 1 for task, _, _ in part]
            data = self._room("pictures", 1 + sum(self.commands[task, name][2] for task, name, _ in part))
            words = np.asarray(data)
            for task, name, picture in part:
                head, tail, n = self.commands[task, name]
                words[at] = head[0]
                words[at + 1:at + n - len(tail)] = np.ascontiguousarray(picture).reshape(-1).view(np.uint64)
                words[at + n - len(tail):at + n] = tail
                at += n
            words[at] = END
            data.flush()
            got = self._transfer(data, self._room("answers", sum(sizes) + 1))
            clocks += int(got[-1]) & 0xFFFFFFFF
            for (task, _, _), n in zip(part, sizes):
                out.append(got[:n].view(np.int32)[: self.program.nets[task].fc.shape[0]])
                got = got[n:]
        self.clocks = clocks
        return out

    def run_batch(self, task, name, pictures):
        """Many pictures in the same mode, for datasets -> sums [n, classes]."""
        return np.array(self.run_many([(task, name, x) for x in pictures]), np.int32).reshape(len(pictures), self.program.nets[task].fc.shape[0])

    def echo(self, words, address=0):
        """For checks: 64-bit words, an even number of them, go into the feature memory and come back. Both directions of the DMA, the data port and the
        memory take part, but no table and no multiplier."""
        n = len(words) // 2
        data = self._room("pictures", 2 * n + 3)
        data[0], data[1:-2] = pack((IMAGE, 0, 4), (2, 4, 2), (address, 16, 16), (n, 32, 16)), words
        data[-2], data[-1] = pack((READ, 0, 4), (address, 16, 16), (n, 32, 16)), END
        data.flush()
        got = self._once(data, self._room("answers", 2 * n + 1))
        self.clocks = int(got[-1]) & 0xFFFFFFFF
        return got[:-1]

    def maps(self, task, name, picture):
        """For checks: one picture, and after every layer its map comes back from the chip. Returns [maps [h, w, channels]], sums."""
        words, layers = self.program.frame(task, name, picture, read=True), self.program.nets[task].profiles[name].layers()
        shapes = [(l.out_size, -(-l.out_size // 2), l.outputs) for l in layers]      # rows, pairs, channels
        sizes = [h * w * c // 4 for h, w, c in shapes]
        data = self._room("pictures", len(words))
        data[:] = words
        data.flush()
        got, out = self._transfer(data, self._room("answers", sum(sizes) + self.program.answer_words(task))), []
        for l, (h, w, c), n in zip(layers, shapes, sizes):
            m, got = got[:n].view(np.uint8), got[n:]
            out.append(m.reshape(h, w, c // 8, 2, 8).transpose(0, 1, 3, 2, 4).reshape(h, 2 * w, c)[:, : l.out_size, : l.outputs])
        return out, self.program.decode(task, got)[0]


class Processor:
    """What Accelerator does, on the Cortex-A9: the same integers, so the same sums. version: camnet.engine.PLAIN, COMPILER or NEON."""
    kind, mhz, clocks, errors = "processor", 0, 0, 0

    def __init__(self, nets, threads=2, version=None):
        from camnet.engine import NEON, Engine

        self.engines, self.version = {n.task: Engine(n, threads) for n in nets}, NEON if version is None else version

    def run(self, task, name, picture):
        sums = self.run_batch(task, name, picture[None])[0]
        return sums, int(sums.argmax())

    def run_batch(self, task, name, pictures):
        return self.engines[task](name, pictures, self.version)

    def run_many(self, jobs):
        return [self.run(*j)[0] for j in jobs]


class Answer:
    """What the camera says about one picture."""

    def __init__(self, sums, names, scale, mode, ms, clocks, by="processor"):
        z = sums * scale
        p = np.exp(z - z.max())
        self.probabilities = p / p.sum()
        order = np.argsort(-self.probabilities, kind="stable")
        self.index, self.name, self.confidence = int(order[0]), names[order[0]], float(self.probabilities[order[0]])
        self.top = [(names[i], float(self.probabilities[i])) for i in order[:5]]
        self.mode, self.ms, self.clocks, self.by = mode, ms, clocks, by

    def __repr__(self):
        where = f"{self.ms['logic']:.2f} ms in the logic"
        if not self.clocks:                                               # the accelerators in HLS C++ count no clocks
            where = f"{self.ms['answer']:.1f} ms " + ("on the processor" if self.by == "processor" else "with both transfers")
        return f"{self.name} ({100 * self.confidence:.0f} %), mode {self.mode}, {where}"


def as_picture(x):
    """Bytes [h, w, 1 or 3], or an error that says what is wrong. A picture with values from 0 to 1 would otherwise become a black one, and get an answer."""
    x = np.asarray(x)
    if x.dtype.kind in "iu" and x.dtype != np.uint8 and x.size and 0 <= x.min() and x.max() <= 255:
        x = x.astype(np.uint8)
    if x.dtype != np.uint8:
        values = f" from {x.min():g} to {x.max():g}" if x.dtype.kind in "iuf" and x.size else ""
        raise TypeError(f"a picture consists of bytes from 0 to 255, this one of {x.dtype}{values}" + ("; (255 * x).astype(np.uint8) makes bytes" if values and x.dtype.kind == "f" and x.max() <= 1 else ""))
    x = x[..., None] if x.ndim == 2 else x[..., :3] if x.ndim == 3 and x.shape[2] == 4 else x      # grey; a PNG with transparency
    if x.ndim != 3 or x.shape[2] not in (1, 3) or not x.size:
        raise ValueError(f"a picture has the shape [height, width] or [height, width, 3], this one {x.shape}")
    return x


def compiled(name, *arguments):
    """A function of ps/frame.h, because a frame of the webcam has a million bytes. Without a compiler the same numbers come from NumPy, much slower."""
    try:
        return getattr(engine, name)(*arguments)
    except (OSError, subprocess.CalledProcessError):
        return getattr(data, name)(*arguments)


def scale(frame, size, colours, gain=256):
    """The middle square of a frame [h, w, 1 or 3] -> [size, size, colours]. gain: brightness in 1/256."""
    step = -(-min(frame.shape[:2]) // 4096)                                # its sums have 32 bits, enough for 4,096 x 4,096 pixels
    return compiled("prepare", frame[::step, ::step], size, colours, gain)


class Levelled(np.ndarray):
    """A dark frame with the gain that makes it bright. It is applied while the frame is scaled, so not one pixel of the large frame has to be touched for it."""

    def __array_finalize__(self, whole):
        self.gain = getattr(whole, "gain", 256)


def squares(frame, columns, rows):
    """Overlapping squares that cover the frame: [(x, y, side)]."""
    h, w = frame.shape[:2]
    s = int(min(h / (1 + (rows - 1) / 2), w / (1 + (columns - 1) / 2)))
    at = lambda n, full: [round(i * (full - s) / max(1, n - 1)) for i in range(n)] if n > 1 else [(full - s) // 2]
    return [(x, y, s) for y in at(rows, h) for x in at(columns, w)]


class SmartCamera:
    """Tasks (datasets) and modes. All networks in `tasks` live in the chip at the same time, as far as they fit.

    board: what open_board() returns, or None for the version on the processor alone.
    nets: other networks than weights/<task>.npz, {task: Network}, for example one with classes of your own (camnet/teach.py). A network with a single
    profile has a single mode, "only".
    """

    def __init__(self, board, tasks=("mnist", "fashion", "cifar10"), modes=None, nets=None):
        self.simulated = bool(board) and board.simulated                  # then only the clocks mean anything, not the times of the processor
        self.nets = nets or {t: Network.load(t) for t in tasks}
        tasks = tuple(self.nets)
        self.modes = {t: {"only": next(iter(n.own))} if len(n.own) == 1 else dict((modes or MODES)[t]) for t, n in self.nets.items()}
        self.names = {t: (n.about or {}).get("names") or CLASSES.get(t) or (ROOT / "weights" / f"{t}_classes.txt").read_text().splitlines() for t, n in self.nets.items()}
        self.task = self.mode = None
        self.logic = Accelerator(board, list(self.nets.values()), {t: list(dict.fromkeys(m.values())) for t, m in self.modes.items()}) if board else Processor(self.nets.values())
        self.select(tasks[-1], "balanced" if "balanced" in self.modes[tasks[-1]] else next(iter(self.modes[tasks[-1]])))

    def select(self, task=None, mode=None):
        """Nothing happens in the chip: the next picture starts another list of commands."""
        task = task or self.task
        if task not in self.modes:
            raise ValueError(f"no network for {task!r} in the chip, only for {', '.join(self.modes)}")
        mode = mode or (self.mode if self.mode in self.modes[task] else next(iter(self.modes[task])))
        if mode not in self.modes[task]:
            raise ValueError(f"{task} has no mode {mode!r}, only {', '.join(self.modes[task])}")
        self.task, self.mode = task, mode
        self.profile = self.modes[self.task][self.mode]
        self.size = self.nets[self.task].profiles[self.profile].size
        return self

    def prepare(self, picture):
        """Middle square, area average down to the input size of the mode, grey or colour as the task wants it, brighter if the frame is a `Levelled` one."""
        x, gain, colours = as_picture(picture), getattr(picture, "gain", 256), self.nets[self.task].colours
        return x if x.shape == (self.size, self.size, colours) and gain == 256 else scale(x, self.size, colours, gain)

    def __call__(self, picture):
        t = [time.perf_counter()]
        x = self.prepare(picture)
        t.append(time.perf_counter())
        sums, _ = self.logic.run(self.task, self.profile, x)
        t.append(time.perf_counter())
        ms = dict(prepare=1e3 * (t[1] - t[0]), answer=1e3 * (t[2] - t[1]), logic=self.logic.clocks / self.logic.mhz / 1e3 if self.logic.mhz else 0.0)
        return Answer(sums, self.names[self.task], self.nets[self.task].logit[self.profile], self.mode, ms, self.logic.clocks, self.logic.kind)

    def adaptive(self, picture, limit=0.8, modes=("fast", "accurate")):
        """The first mode, and the next one as long as the confidence stays below `limit`. The times add up; .mode says who had the last word."""
        ms, clocks, chosen = dict(prepare=0.0, answer=0.0, logic=0.0), 0, self.mode
        try:
            for mode in modes:
                a = self.select(mode=mode)(picture)
                ms, clocks = {k: ms[k] + v for k, v in a.ms.items()}, clocks + a.clocks
                if a.confidence >= limit:
                    break
        finally:
            self.select(mode=chosen)
        a.ms, a.clocks = ms, clocks
        return a

    def find(self, frame, grid=(5, 3), modes=("fast", "accurate")):
        """What stands out in a frame, and where? Returns (Answer, (x, y, side)).

        The first mode looks at overlapping squares that cover the frame. A network knows its classes and nothing else, so an empty wall gets an answer
        too, often a confident one, and the most confident square is seldom the right one. What counts is the difference to the frame as a whole: from
        the answers of every square their median is taken away, class by class. The wall is in most squares and cancels. The last mode then looks at
        five squares around the find, and at the four farthest ones for the median.

        This presumes that the object is smaller than about half of the frame. One that fills the frame needs no search.
        """
        chosen, t = self.mode, [time.perf_counter()]
        h, w = as_picture(frame).shape[:2]
        places, place, clocks, spent = squares(frame, *grid), None, 0, 0.0
        try:
            for mode in dict.fromkeys((modes[0], modes[-1])):
                self.select(mode=mode)
                look, others = places, places
                if place:                                                  # the second look
                    x, y, s = place
                    d, far = s // 6, sorted(places, key=lambda p: -np.hypot(p[0] - x, p[1] - y))[:4]
                    near = [(min(max(0, x + i * d), w - s), min(max(0, y + j * d), h - s), s) for i, j in ((0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))]
                    look, others = near + far, far
                pictures = np.stack(list(CORES.map(lambda p: self.prepare(frame[p[1]:p[1] + p[2], p[0]:p[0] + p[2]]), look)))
                t.append(time.perf_counter())
                z = self.logic.run_batch(self.task, self.profile, pictures) * self.nets[self.task].logit[self.profile]
                t.append(time.perf_counter())
                clocks, spent = clocks + self.logic.clocks, spent + t[-1] - t[-2]
                if len(places) >= 5:
                    z = z - np.median(z[-len(others):], 0)
                    k = int(z[: len(look) - len(others) or None].max(1).argmax())
                else:                                                      # too few squares to know what they have in common
                    k = int((z.max(1) - np.log(np.exp(z - z.max()).sum(1))).argmax())
                place = look[k]
        finally:
            self.select(mode=chosen)
        ms = dict(prepare=1e3 * (t[-1] - t[0] - spent), answer=1e3 * spent, logic=clocks / self.logic.mhz / 1e3 if self.logic.mhz else 0.0)
        return Answer(z[k], self.names[self.task], 1.0, mode, ms, clocks, self.logic.kind), place

    def mixed(self, jobs):
        """Pictures for different tasks and modes, one transfer: [(task, mode, picture)] -> [Answer]. The times and clocks in the answers are averages."""
        chosen, ready, t = (self.task, self.mode), [], [time.perf_counter()]
        try:
            for task, mode, picture in jobs:
                x = self.select(task, mode).prepare(picture)
                ready.append((task, self.profile, x))
        finally:
            self.select(*chosen)
        t.append(time.perf_counter())
        sums = self.logic.run_many(ready)
        t.append(time.perf_counter())
        n = max(1, len(ready))
        ms = dict(prepare=1e3 * (t[1] - t[0]) / n, answer=1e3 * (t[2] - t[1]) / n, logic=self.logic.clocks / n / self.logic.mhz / 1e3 if self.logic.mhz else 0.0)
        return [Answer(s, self.names[task], self.nets[task].logit[name], mode, ms, self.logic.clocks / n, self.logic.kind) for s, (task, name, _), (_, mode, _) in zip(sums, ready, jobs)]

    def many(self, pictures):
        """Several views of one frame in a single transfer -> probabilities [n, classes]."""
        sums = self.logic.run_batch(self.task, self.profile, np.stack(list(CORES.map(self.prepare, pictures))))
        z = sums * self.nets[self.task].logit[self.profile]
        p = np.exp(z - z.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
