"""Smoke test: does everything work, from the files to the web page? One command, nothing to download.

    python3 pynq/smoke.py                      # on the PYNQ-Z2, in a terminal of its Jupyter page, or as root with PYNQ's environment
    python3 pynq/smoke.py --simulate           # on a PC: the same steps on the simulated chip
    python3 pynq/smoke.py --processor          # only what works without the logic
    python3 pynq/smoke.py --all                # also Tiny ImageNet and the three other overlays
    python3 pynq/smoke.py --soak 10            # afterwards ten minutes of mixed pictures, every sum compared

Each step uses one more part of the system than the step before it, so the first one that fails names the culprit, and those that depend on it are not
tried. The name of a step is printed before it begins: if a board stands still, the last line tells where.

pynq/smoke.npz holds one test picture per class of MNIST, Fashion-MNIST and CIFAR-10 with the right sums of every mode (scripts/smoke_pictures.py).
"""
import argparse
import faulthandler
import hashlib
import json
import os
import platform
import shutil
import struct
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
CHIP, CONFIGURATION = "7z020clg400", 4045564                            # part number and bytes of configuration in the header of a .bit file
SIMPLE = ("mnist", "fashion", "cifar10")
OTHERS = {"smartcam_serial": ("mnist", "mnist", "one multiplier"), "smartcam_stream": ("mnist", "mnist_stream", "one circuit per layer"),
          "smartcam_stream_fashion": ("fashion", "fashion_stream", "one circuit per layer"),
          "smartcam_stream_cifar10": ("cifar10", "cifar10_stream", "one circuit per layer")}


class Skip(Exception):
    """This step makes no sense here."""


class Wrong(Exception):
    """What was found, and what it probably means."""

    def __init__(self, what, hint=""):
        super().__init__(what)
        self.hint = hint


def header(path):
    """Part number and length of the configuration in a .bit file."""
    b, fields, at = path.read_bytes(), {}, 13
    while at < len(b):
        key = chr(b[at])
        n = struct.unpack(">I" if key == "e" else ">H", b[at + 1:at + (5 if key == "e" else 3)])[0]
        at += 5 if key == "e" else 3
        if key == "e":
            return fields["b"], n, len(b) - at
        fields[key] = b[at:at + n].rstrip(b"\0").decode()
        at += n
    raise ValueError


def temperature():
    """Degrees Celsius inside the chip, from its own sensor, or None."""
    for raw in Path("/sys/bus/iio/devices").glob("*/in_temp0_raw"):
        value = lambda name: float((raw.parent / f"in_temp0_{name}").read_text())
        return (value("raw") + value("offset")) * value("scale") / 1000


def describe(want, got):
    """What two arrays of 64-bit words say about the way between them."""
    bits = want ^ got
    lanes = int(np.bitwise_or.reduce(bits))
    if not lanes & 0xFFFFFFFF and (bits != 0).mean() > 0.9:
        return "the upper half of the words is wrong, the lower one right: somewhere on the way there are 32 lines instead of 64"
    if (got == got[0]).all():
        return f"every word is {int(got[0]):#018x}: the logic saw memory that nobody has written, or its answer never got there"
    return f"{int((bits != 0).sum()):,} of {len(want):,} words differ, in {bin(lanes).count('1')} of 64 bit positions, first at word {int(np.flatnonzero(bits)[0]):,}"


class Watchdog:
    """Five minutes in one step: print where the program is. Needs a real error stream, so there is none in a notebook."""

    def __enter__(self):
        try:
            faulthandler.dump_traceback_later(300)
        except (OSError, ValueError, AttributeError):                      # io.UnsupportedOperation is an OSError
            pass

    def __exit__(self, *a):
        faulthandler.cancel_dump_traceback_later()


class Smoke:
    def __init__(self, how="board", everything=False, mhz=None, say=print):
        self.how, self.everything, self.mhz, self.say = how, everything, mhz, say
        self.data = self.board = self.cam = self.alone = None
        self.report = dict(how=how, steps=[])
        self.simulated = how.startswith("simulat")

    # ------------------------------------------------------------------ steps; each returns one line for the reader
    def files(self):
        "files"
        need = ["pynq/smoke.npz", *(f"weights/{w}.npz" for w in (*SIMPLE, "tinyimagenet", "mnist_stream", "fashion_stream", "cifar10_stream"))]
        missing = [f for f in need if not (ROOT / f).exists()]
        if missing:
            raise Wrong(f"missing: {', '.join(missing)}", "the copy of the repository is not complete: git clone it again, or git checkout -- pynq weights overlay")
        with np.load(HERE / "smoke.npz") as z:
            self.data = {k: z[k] for k in z.files}
        for line in (ROOT / "overlay" / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            f = ROOT / "overlay" / name
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                raise Wrong(f"overlay/{name} is not the file of the repository", "a binary file changes when it is copied as text; git checkout -- overlay brings it back. If you have built it "
                            "yourself: (cd overlay && sha256sum *.bit *.hwh > SHA256SUMS)")
            if f.suffix == ".bit":
                part, length, there = header(f)
                if part != CHIP or length != CONFIGURATION or there != length:
                    raise Wrong(f"overlay/{name} is for the chip {part} with {length:,} bytes, of which {there:,} are there")
        return f"weights of 7 networks, {len(OTHERS) + 1} overlays for the xc{CHIP}"

    def system(self):
        "Python and its packages"
        info = dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine())
        if self.how in ("board", "simulated, pynq"):
            if self.how == "board" and os.geteuid():
                raise Wrong("this program is not running as root", "registers and contiguous memory need it: sudo -i, then source /etc/profile.d/pynq_venv.sh; or use a terminal of Jupyter")
            if self.simulated:
                from smartcam import open_board  # noqa: F401 - finds sim/

                sys.path.insert(0, str(ROOT / "sim"))
                import pynq_device

                pynq_device.plug()
            import pynq

            if not hasattr(pynq, "Overlay"):
                raise Wrong("this Python has no pynq package", "on the board: source /etc/profile.d/pynq_venv.sh. On a PC: python3 pynq/smoke.py --simulate")
            info["pynq"] = pynq.__version__
        if self.how == "simulated" and not shutil.which("verilator") and not (ROOT / "build" / "rtl" / "overlay_multi" / "tb_overlay").exists():
            raise Wrong("Verilator is not installed", "sudo apt-get install verilator, version 5; or python3 pynq/smoke.py --processor")
        t = temperature()
        info.update({"temperature": round(t, 1)} if t else {})
        self.report["system"] = info
        return ", ".join(f"{k.capitalize() if k != 'numpy' else 'NumPy'} {v}" + (" °C" if k == "temperature" else "") for k, v in info.items())

    def engine(self):
        "the engine of the processor, in C++"
        from camnet.engine import library
        from smartcam import SmartCamera

        t = time.time()
        try:
            library()
        except Exception as e:
            raise Wrong(f"the C++ sources do not compile: {e}", "is g++ installed? sudo apt-get install g++") from e
        took = time.time() - t
        self.alone = SmartCamera(None, tasks=SIMPLE)
        n, ms = self._all_modes(self.alone, SIMPLE)
        return f"{n} pictures in all modes, the right sums" + (f"; compiled in {took:.0f} s" if took > 1 else "") + ("" if self.simulated else f"; {ms:.1f} ms per picture")

    def overlay(self):
        "the overlay"
        from smartcam import Accelerator, open_board

        t = time.time()
        self.board = open_board(**({"mhz": self.mhz} if self.mhz else {}))
        took = time.time() - t
        self.bare = Accelerator(self.board)
        if not self.bare.kind.startswith("multi-mode"):
            raise Wrong(f"the registers belong to another design: {self.bare.kind}")
        return f"{self.bare.kind}, {self.board.mhz:g} MHz" + ("" if self.simulated else f", loaded in {took:.1f} s")

    def clock(self):
        "the clock of the logic"
        if self.simulated:
            a = self.board.mmio.read(0x64)
            if self.board.mmio.read(0x64) == a:
                raise Wrong("the clock counter in the logic stands still")
            return "runs (its speed means nothing in the simulation)"
        read = lambda: (self.board.mmio.read(0x64), time.perf_counter())
        (a, s), _ = read(), time.sleep(0.5)
        b, e = read()
        mhz = (b - a & 0xFFFFFFFF) / (e - s) / 1e6
        self.report["mhz"] = mhz
        if abs(mhz / self.board.mhz - 1) > 0.01:
            raise Wrong(f"{mhz:.2f} MHz measured, {self.board.mhz:g} expected", "another program has changed the clock; the bitstreams are made for 100 MHz")
        return f"{mhz:.2f} MHz"

    def port(self):
        "DMA, data port and feature memory"
        if self.board.port_bits() != 64:
            raise Wrong(f"port HP0 of the processing system moves {self.board.port_bits()} bits per clock instead of 64", "bit 0 of the registers 0xF8008000 and 0xF8008014 says so; Board in "
                        "pynq/smartcam.py clears both, another program must have set them again")
        pattern, clocks = np.frombuffer(np.random.default_rng(1).bytes(8192 * 16), np.uint64), 0
        for sent in (pattern, ~pattern):                                   # every bit of the memory holds a one and a zero
            got = self._try(lambda: self.bare.echo(sent))
            clocks += self.bare.clocks
            if (got != sent).any():
                raise Wrong(describe(sent, got), "nothing but the way through the memory has been used so far: buffers and caches, port HP0, the overlay")
        return f"{4 * pattern.nbytes / 1e6:.1f} MB there and back, every bit once as 1 and once as 0, {clocks:,} clocks"

    def counts(self):
        "a network that counts dots"
        from camnet import known
        from camnet.synthetic import dots
        from smartcam import MODES, SmartCamera

        net = known.counter("mnist", names=list(MODES["mnist"].values()))
        cam = self._try(lambda: SmartCamera(self.board, nets={"mnist": net}))
        for mode, name in cam.modes["mnist"].items():
            cam.select("mnist", mode)
            x = np.stack([dots(k, cam.size) for k in range(10)])
            want = known.light(net, name, x)                               # a formula, not a stored answer
            for k in range(10):
                sums, best = self._try(lambda: cam.logic.run("mnist", name, x[k]))
                if (sums != want[k]).any() or best != k:
                    raise Wrong(f"{mode}: the chip counts {best} dots where {k} are, {int((sums != want[k]).sum())} of 10 sums are wrong", "neither a trained network nor a stored answer "
                                "takes part here: the arithmetic or the tables of the logic are at fault")
        return "0 to 9 dots, right in all four modes; answers from a formula, no training involved"

    def tables(self):
        "the tables of three networks"
        from smartcam import SmartCamera

        self.cam = self._try(lambda: SmartCamera(self.board, tasks=SIMPLE))
        return f"{len(self.cam.logic.program.tables) * 8 / 1000:,.0f} KB in {self.cam.logic.load_clocks:,} clocks"

    def modes(self):
        "every mode of every network"
        n, _ = self._try(lambda: self._all_modes(self.cam, SIMPLE, clocks=True))
        return f"{n} pictures, the right sums in the expected clocks"

    def change(self):
        "changing the mode with every picture"
        from smartcam import MODES

        every = [(task, MODES[task][mode]) for task in SIMPLE for mode in MODES[task]]
        jobs = [(task, name, self.cam.select(task, mode).prepare(self.data[f"{task}/pictures"][k])) for k in range(4) for task in SIMPLE for mode, name in MODES[task].items()]
        clocks = []
        for order in (sorted(range(len(jobs)), key=lambda i: every.index(jobs[i][:2])), np.random.default_rng(0).permutation(len(jobs))):
            sums = self._try(lambda: self.cam.logic.run_many([jobs[i] for i in order]))
            clocks.append(self.cam.logic.clocks)
            for i, s in zip(order, sums):
                self._same(s, self.data["/".join(jobs[i][:2])][i // len(every)], f"{jobs[i][0]}, {jobs[i][1]}")
        changes = sum(jobs[a][:2] != jobs[b][:2] for a, b in zip(order, order[1:]))
        self.report["change"] = dict(pictures=len(jobs), changes=changes, clocks=clocks)
        if self.simulated and clocks[0] != clocks[1]:
            raise Wrong(f"sorted {clocks[0]:,} clocks, shuffled {clocks[1]:,}")
        return f"{len(jobs)} pictures: {clocks[0]:,} clocks sorted by mode, {clocks[1]:,} with {changes} changes"

    def adaptive(self):
        "the adaptive mode"
        cam, out = self.cam or self.alone, []
        for task in SIMPLE:
            cam.select(task)
            a = [cam.adaptive(x) for x in self.data[f"{task}/pictures"]]
            right, asked = sum(b.index == k for k, b in enumerate(a)), sum(b.mode == "accurate" for b in a)
            if right != 10 or not 0 < asked < 10:
                raise Wrong(f"{task}: {right} of 10 right, {asked} times the accurate network")
            out.append(asked)
        return f"30 of 30 right; the accurate network was asked {sum(out)} times"

    def accidents(self):
        "an accident, and the reset"
        from smartcam import TransferError

        logic, task = self.cam.logic, "mnist"
        name = self.cam.select(task, "eco").profile
        buffer, pixels, answer = logic.frames[task, name]
        x = self.cam.prepare(self.data["mnist/pictures"][3])
        pixels[:] = x.reshape(-1)
        buffer.flush()
        try:
            logic._once(buffer, answer[:2])                                # room for two words, but six arrive
            raise Wrong("an answer that is longer than its buffer went unnoticed")
        except TransferError:
            pass
        t = time.perf_counter()
        logic.reset()
        took = time.perf_counter() - t
        self._same(self._try(lambda: logic.run(task, name, x))[0], self.data[f"{task}/{name}"][3], "after the reset")
        if logic.errors:
            raise Wrong(f"{logic.errors} transfers of the steps before had to be repeated: {logic.trouble}", "the supply? A board on a weak USB port has such accidents")
        return "noticed; after the reset the sums are right again" + ("" if self.simulated else f" ({1000 * took:.1f} ms)")

    def page(self):
        "the camera program and its web page"
        import camera

        pictures = [np.repeat(x, 3, 2) if x.shape[2] == 1 else x for x in self.data["cifar10/pictures"]]

        class Pictures:
            label, k = None, -1

            def read(self):
                time.sleep(0.02)
                self.k += 1
                return pictures[self.k % 10]

        loop = camera.Loop(self.cam or self.alone, Pictures(), "cifar10", "auto")
        server = camera.serve(loop, 0, "127.0.0.1")
        thread = threading.Thread(target=loop.run, daemon=True)
        thread.start()
        address = f"http://127.0.0.1:{server.server_address[1]}"
        ask = lambda path, **k: urllib.request.urlopen(urllib.request.Request(address + path, **k), timeout=20)
        try:
            page = ask("/").read()
            with ask("/frame?after=0") as r:
                body, shown = r.read(), json.loads(r.headers["X-State"])
            ask("/set?task=mnist&mode=eco", method="POST").read()
            end = time.time() + 20
            while (state := json.loads(ask("/state").read())).get("mode") != "eco" and time.time() < end:
                time.sleep(0.05)
        finally:
            loop.newest.ended = True
            thread.join(20)
            server.shutdown()
        if b"Smart camera" not in page or body[:2] != b"\xff\xd8" or not shown["top"] or state.get("task") != "mnist":
            raise Wrong("the page, a picture or a button does not answer as it should")
        return f"page, pictures and buttons answer; {loop.frames} frames"

    def webcam(self):
        "a webcam"
        if self.simulated or not Path("/dev/video0").exists():
            raise Skip("none is connected" if not self.simulated else "the simulation has none")
        from camera import Webcam

        w, t = Webcam(0), time.time()
        frames = [w.read() for _ in range(10)]
        if any(f is None for f in frames):
            raise Wrong("it delivers no pictures", "another program may be using it")
        if frames[-1].std() < 2:
            raise Wrong("it delivers pictures of a single colour", "is the lens covered?")
        a = (self.cam or self.alone).select("cifar10", "accurate")(frames[-1])
        return f"{frames[-1].shape[1]} x {frames[-1].shape[0]}, {10 / (time.time() - t):.0f} frames/s; it sees: {a.name} ({100 * a.confidence:.0f} %)"

    def speed(self):
        "pictures per second"
        if self.simulated:
            raise Skip("the simulation says nothing about it")
        cam, out = self.cam, []
        for mode in ("fast", "accurate"):
            x = [cam.select("cifar10", mode).prepare(p) for p in self.data["cifar10/pictures"]]
            t = time.perf_counter()
            for k in range(100):
                cam.logic.run("cifar10", cam.profile, x[k % 10])
            single = 100 / (time.perf_counter() - t)
            t = time.perf_counter()
            cam.logic.run_batch("cifar10", cam.profile, np.stack(x * 30))
            out.append((mode, single, 300 / (time.perf_counter() - t), 300e6 * cam.logic.mhz / cam.logic.clocks))
        self.report["speed"] = [dict(mode=m, single=s, batch=b, logic=l) for m, s, b, l in out]
        return "CIFAR-10, " + "; ".join(f"{m}: {s:,.0f}/s one by one, {b:,.0f}/s in batches (the logic alone {l:,.0f})" for m, s, b, l in out)

    def tiny(self):
        "Tiny ImageNet, 200 classes"
        if not self.everything:
            raise Skip("only with --all")
        from smartcam import SmartCamera

        cam = self._try(lambda: SmartCamera(self.board, tasks=("tinyimagenet",)))
        n, _ = self._try(lambda: self._all_modes(cam, ("tinyimagenet",), clocks=True))
        return f"{n} pictures, the right sums in the expected clocks"

    def others(self):
        "the three other overlays"
        if not self.everything:
            raise Skip("only with --all")
        from camnet.integers import Network
        from smartcam import SmartCamera, open_board

        out = []
        for overlay, (task, weights, kind) in OTHERS.items():
            cam = self._try(lambda: SmartCamera(open_board(f"overlay/{overlay}.bit"), nets={task: Network.load(weights)}, modes={task: {"eco": "w25_r16"}} if "serial" in overlay else None))
            if cam.logic.kind != kind:
                raise Wrong(f"{overlay}: {cam.logic.kind}")
            x = [cam.prepare(p) for p in self.data[f"{task}/pictures"][: 2 if "serial" in overlay else 10]]
            key = f"{weights if 'stream' in weights else task}/{cam.profile}"
            for k, s in enumerate(self._try(lambda: cam.logic.run_batch(task, cam.profile, np.stack(x)))):
                self._same(s, self.data[key][k], overlay)
            out.append(f"{overlay[9:]} {len(x)}")
        self.board = self.cam = None                                       # the chip now holds another design
        return "the right sums for " + ", ".join(out) + " pictures"

    # ------------------------------------------------------------------ what the steps share
    def _try(self, work):
        from smartcam import TransferError

        try:
            return work()
        except TransferError as e:
            raise Wrong(str(e), "the steps before this one tell which parts work") from e

    def _same(self, got, want, where):
        if (np.asarray(got) != want).any():
            raise Wrong(f"{where}: {int((np.asarray(got) != want).sum())} of {len(want)} sums are wrong", "the way through the memory works, so look at tables and arithmetic: is the overlay the one of "
                        "this repository, and does the logic run at 100 MHz?")

    def _all_modes(self, cam, tasks, clocks=False):
        from camnet.clocks import frame_clocks

        n, t = 0, 0.0
        for task in tasks:
            pictures = self.data[f"{task}/pictures"] if task in SIMPLE else self.data["cifar10/pictures"].repeat(2, 1).repeat(2, 2)
            for mode, name in cam.modes[task].items():
                cam.select(task, mode)
                for k, p in enumerate(pictures):
                    x, s = cam.prepare(p), time.perf_counter()
                    sums, best = cam.logic.run(task, name, x)
                    t += time.perf_counter() - s
                    self._same(sums, self.data[f"{task}/{name}"][k], f"{task}, {mode}, picture {k}")
                    if best != self.data[f"{task}/{name}"][k].argmax():
                        raise Wrong(f"{task}, {mode}: the sums are right, but the class {best} is not the one with the largest sum")
                    n += 1
                if clocks:
                    want, got = frame_clocks(cam.nets[task].profiles[name])[0] + cam.logic.program.extra_clocks(task, name), cam.logic.clocks
                    if got < want or got > want * (1 if self.simulated else 1.05):
                        raise Wrong(f"{task}, {mode}: {got:,} clocks, expected {want:,}", "right sums that come late: something else keeps the memory busy")
        return n, 1000 * t / n

    def soak(self, minutes):
        """Mixed pictures until the time is over; every sum is compared."""
        from smartcam import MODES, SmartCamera, open_board

        cam = self.cam or SmartCamera(self.board or open_board(), tasks=SIMPLE)
        jobs = [(task, name, cam.select(task, mode).prepare(p), self.data[f"{task}/{name}"][k]) for task in SIMPLE for mode, name in MODES[task].items() for k, p in enumerate(self.data[f"{task}/pictures"])]
        rng, start, n, wrong, shown = np.random.default_rng(int(time.time())), time.time(), 0, 0, 0.0
        while (now := time.time() - start) < 60 * minutes:
            pick = rng.integers(0, len(jobs), 64)
            sums = self._try(lambda: cam.logic.run_many([jobs[i][:3] for i in pick]))
            wrong += sum((s != jobs[i][3]).any() for i, s in zip(pick, sums))
            n += 64
            if now >= shown:
                heat = temperature()
                self.say(f"    {now / 60:5.1f} min  {n:10,d} pictures, {wrong} wrong, {cam.logic.errors} transfers repeated" + (f", {heat:.0f} °C" if heat else ""))
                shown = now + max(10, 6 * minutes)
        self.report["soak"] = dict(minutes=minutes, pictures=n, wrong=int(wrong), repeated=cam.logic.errors)
        self.say(f"    {n:,} pictures in {minutes:g} minutes: {wrong} wrong, {cam.logic.errors} transfers repeated")
        return wrong == 0

    # ------------------------------------------------------------------ all steps
    ORDER = [("files", ()), ("system", ()), ("engine", ("files",)), ("overlay", ("files", "system")), ("clock", ("overlay",)), ("port", ("overlay",)), ("counts", ("port",)),
             ("tables", ("port",)), ("modes", ("tables",)), ("change", ("modes",)), ("adaptive", ("engine",)), ("accidents", ("modes",)), ("page", ("adaptive",)),
             ("webcam", ("adaptive",)), ("speed", ("modes",)), ("tiny", ("modes",)), ("others", ("modes",))]
    LOGIC = {"overlay", "clock", "port", "counts", "tables", "modes", "change", "accidents", "speed", "tiny", "others"}

    def run(self):
        """All steps in order. Returns the number of failures."""
        state, begin = {}, time.time()
        for number, (name, needs) in enumerate((s for s in self.ORDER if self.how != "processor" or s[0] not in self.LOGIC), 1):
            work = getattr(self, name)
            title, t = work.__doc__ or name, time.time()
            before = [n for n in needs if state.get(n) == "failed" or state.get(n) == "not tried"]
            self.say(f"{number:3d}  {title:38s}", end="", flush=True)
            hint = ""
            if before:
                result, text = "not tried", f"needs: {getattr(self, before[0]).__doc__}"
            else:
                try:
                    with Watchdog():
                        result, text = "ok", work()
                except Skip as e:
                    result, text = "skipped", str(e)
                except Wrong as e:
                    result, text, hint = "failed", str(e), e.hint
                except Exception as e:
                    result, text = "failed", f"{type(e).__name__}: {e}"
            state[name] = result
            self.report["steps"].append(dict(step=name, title=title, result=result, text=text, seconds=round(time.time() - t, 2), **({"hint": hint} if hint else {})))
            took = time.time() - t
            self.say({"ok": "ok", "failed": "FAILED"}.get(result, result) + f"  {text}" + (f" ({took:.0f} s)" if took >= 2 else ""))
            if hint:
                self.say(textwrap.fill(hint, 112, initial_indent="     -> ", subsequent_indent="        "))
        count = {r: sum(v == r for v in state.values()) for r in ("ok", "skipped", "failed", "not tried")}
        self.report.update(seconds=round(time.time() - begin, 1), **{k.replace(" ", "_"): v for k, v in count.items()})
        return count["failed"]


def main(arguments=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", nargs="?", const="1", choices=["1", "pynq"], help="on a PC; with the word pynq: through PYNQ's own Python code, if the package is installed")
    ap.add_argument("--processor", action="store_true", help="without the logic")
    ap.add_argument("--all", action="store_true", help="also Tiny ImageNet and the other overlays")
    ap.add_argument("--mhz", type=float, help="another clock for the logic than 100 MHz")
    ap.add_argument("--soak", type=float, default=0, metavar="MINUTES", help="mixed pictures afterwards")
    a = ap.parse_args(arguments)
    if a.simulate:
        os.environ["SMARTCAM_SIMULATE"] = a.simulate
    how = "processor" if a.processor else {"1": "simulated", "pynq": "simulated, pynq"}.get(os.environ.get("SMARTCAM_SIMULATE"), "board")
    print("Smoke test of the smart camera: " + {"processor": "the processor alone", "board": "PYNQ-Z2", "simulated": "the simulated chip", "simulated, pynq": "PYNQ's own code on the simulated chip"}[how])
    s = Smoke(how, a.all, a.mhz)
    failed = s.run()
    if a.soak and not failed:
        print(f"     {a.soak:g} minutes of mixed pictures")
        failed += not s.soak(a.soak)
    out = ROOT / "build" / "smoke.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(s.report, indent=1) + "\n")
    r = s.report
    print(f"{r['ok']} ok, {r['skipped']} skipped, {r['failed']} failed, {r['not_tried']} not tried, {r['seconds']:.0f} s. Report: build/smoke.json")
    if not failed:
        print("Everything works. Next: " + ("python3 pynq/camera.py --source demo:digits" + (" --simulate" if s.simulated else " --processor" if how == "processor" else "")))
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
