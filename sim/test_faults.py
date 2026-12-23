"""Accidents on purpose: does the driver notice them, and does the camera go on with the right sums?

    python sim/test_faults.py                    # all three accelerators, two minutes
    python sim/test_faults.py --quick            # a tenth of it, for every push

Every accident happens on the simulated board (tb/tb_overlay.cpp can damage a word, refuse a burst or fall asleep) in the middle of a picture's transfer.
Behind each of them three things are looked at. Were the sums that the driver returned the right ones? How many transfers has it repeated? Is the next
picture right, in every sum and in the number of its clocks, although it is one for another mode? "silent" counts the worst case, a wrong answer that looks
like an answer, and has to stay zero.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT)]
from board import Board, Buffer, compile_overlay
from camnet.integers import Network, run
from smartcam import Accelerator, TransferError
from vectors import random_network, random_pictures

CORES = {"multi": [], "serial": ["-DSERIAL"], "stream": ["-DSTREAM"]}


class Bench:
    """One accelerator with a small network, the multi-mode engine with a narrow and a wide mode of it, and pictures whose sums and clocks are known."""

    def __init__(self, core):
        self.board = Board(exe=compile_overlay(name=f"overlay_{core}", defines=CORES[core]))
        self.board.patience = 0.05
        self.board.set("silence", 1 << 18 if core == "serial" else 1 << 14)            # clocks without traffic after which the simulated processor stops waiting
        self.net = Network.load("mnist_stream") if core == "stream" else random_network("mnist", seed=1)
        self.names = [next(iter(self.net.own))] if core == "stream" else ["w25_r16", "w75_r16"] if core == "multi" else ["w25_r16"]
        self.logic = Accelerator(self.board, [self.net], {"mnist": self.names})
        self.x, self.want, self.words, self.clocks = {}, {}, {}, {}
        for name in self.names:
            self.x[name] = random_pictures("mnist", self.net.profiles[name].size, 8, 3)
            self.want[name] = run(self.net, name, self.x[name])
            self.words[name] = len(self.logic.frames["mnist", name][0])
            self.logic.run("mnist", name, self.x[name][0])
            self.clocks[name] = self.logic.clocks

    def mode(self, k):
        return self.names[k % len(self.names)]

    def picture(self, k):
        """The k-th picture, in the k-th mode: is every sum right?"""
        return (self.logic.run("mnist", self.mode(k), self.x[self.mode(k)][k // 2 % 8])[0] == self.want[self.mode(k)][k // 2 % 8]).all()

    def begin(self, k=0):
        """The transfer of a picture starts, and nobody waits for it."""
        buffer, pixels, answer = self.logic.frames["mnist", self.mode(k)]
        pixels[:] = self.x[self.mode(k)][k // 2 % 8].reshape(-1)
        buffer.flush()
        self.logic.receive.start(answer), self.logic.send.start(buffer)


def campaign(bench, what, accidents):
    """accidents: functions that cause one and return whether the answer given in spite of it was right (None: no answer was asked for)."""
    row = dict(accident=what, cases=0, repeated=0, silent=0, refused=0, next_wrong=0)
    for k, accident in enumerate(accidents):
        before = bench.logic.errors
        row["cases"] += 1
        try:
            good = accident()
            row["silent"] += good is False or good is np.False_
        except TransferError:
            row["refused"] += 1                                          # the driver gives up with a message
            bench.logic.load()
        row["repeated"] += bench.logic.errors - before
        row["next_wrong"] += not bench.picture(k + 1) or bench.logic.clocks != bench.clocks[bench.mode(k + 1)]          # in the other mode
    return row


def accidents(b, core, rng, share):
    """(name, list of accidents) for one accelerator. share: 1 for all of them, 0.1 for a tenth."""
    L, some = b.logic, lambda n: max(2, round(n * share))
    pick = lambda n, most: sorted(rng.choice(n, min(n, some(most)), replace=False).tolist())

    def damaged(k, n):
        b.board.set("bad_read", k + 1)
        return b.picture(n)

    def tables(k):
        b.board.set("bad_read", k + 1)
        L.load()

    def refused():
        b.board.set("bad_write", 1)
        return b.picture(0)

    def asleep(n):
        b.board.set("sleep", n)
        try:
            return b.picture(1)
        finally:
            b.board.run(n)                                               # it wakes up

    def reset_after(part, k):
        """The transfer is interrupted somewhere. The tables stay, so the next picture must be right without loading them again."""
        b.begin(k)
        b.board.run(int(part * b.clocks[b.mode(k)]))
        L.reset()

    def unfetched(part):
        """A picture is sent, but nobody has opened the channel for its answer."""
        L.send.start(L.frames["mnist", b.names[0]][0])
        b.board.run(int(part * b.clocks[b.names[0]]))
        L.reset()

    def half_loaded(n):
        """A reset in the middle of the tables; what has been loaded so far is worth nothing."""
        L.receive.start(L.answer[:1]), L.send.start(L.tables)
        b.board.run(n)
        L.load()

    def garbage(seed):
        """Random words in place of commands: whatever they mean, after the driver's recovery the chip works."""
        g = np.random.default_rng(seed)
        junk = L._room("junk", 256)
        junk[:] = g.integers(0, 1 << 63, 256, np.uint64)
        junk[:] = np.asarray(junk) & ~np.uint64(15) | g.integers(0, 6, 256, np.uint64)      # the lower four bits name a command that exists
        junk.flush()
        try:
            L._once(junk, L.answer[:8])
        except TransferError:
            pass
        L.load()

    def astray():
        """An answer buffer outside the memory."""
        class Nowhere:
            physical_address = 0x3FFF0000
            __len__ = lambda self: 9
            invalidate = lambda self: None
        try:
            L._once(L.frames["mnist", b.names[0]][0], Nowhere())
            return False
        except TransferError as e:
            L.load()
            return "no memory" in str(e) or None

    def every_word():
        """Each word of a transfer once, in every mode: k-th word, number of a picture in the mode."""
        for i, name in enumerate(b.names):
            yield from ((k, k // len(b.names) * len(b.names) + i) for k in pick(b.words[name], 400))

    yield "a word of the picture or of the commands arrives damaged", [lambda k=k, n=n: damaged(k, n) for k, n in every_word()]
    yield "a word of the tables arrives damaged", [lambda k=k: tables(k) for k in pick(len(L.tables), 60)]
    yield "the memory refuses the answer", [refused] * some(10)
    yield "the memory sleeps for longer than the driver waits", [lambda n=n: asleep(n) for n in ([1 << 16, 1 << 18, 1 << 19] * 3)[:some(9)]]
    yield "a reset in the middle of a transfer", [lambda n=n, k=k: reset_after(n, k) for k, n in enumerate(rng.uniform(0, 1.1, some(20 if core == "serial" else 400)))]
    yield "a reset while the tables are being loaded", [lambda n=n: half_loaded(n) for n in rng.integers(1, len(L.tables) + 60, some(100)).tolist()]
    yield "an answer that nobody fetches, then a reset", [lambda n=n: unfetched(n) for n in rng.uniform(0.5, 2, some(5 if core == "serial" else 40))]
    yield "random words in place of commands", [lambda s=s: garbage(s) for s in range(some(10 if core == "serial" else 200))]
    yield "an address without memory", [astray] * 2


def forgetful(bench):
    """The other direction: does the simulated board notice a driver that forgets to copy between its cache and the memory?"""
    found = {}
    for name in ("flush", "invalidate"):
        right = getattr(Buffer, name)
        setattr(Buffer, name, lambda self: None)
        try:
            found[name] = not all(bench.picture(k) for k in range(3))
        except TransferError:
            found[name] = True
        finally:
            setattr(Buffer, name, right)
        bench.logic.load()
        assert bench.picture(0)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--core", nargs="+", default=list(CORES), choices=list(CORES))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out, wrong = {}, 0
    for core in a.core:
        t, b, rng = time.time(), Bench(core), np.random.default_rng(0)
        rows = [campaign(b, what, cases) for what, cases in accidents(b, core, rng, 0.1 if a.quick else 1)]
        found = forgetful(b)
        errors = b.board.counters()["errors"] - 2                          # the two addresses without memory are violations on purpose
        wrong += sum(r["silent"] + r["next_wrong"] for r in rows) + errors + (not all(found.values()))
        out[core] = dict(kind=b.logic.kind, rows=rows, forgotten_copies_noticed=found, protocol_errors=errors)
        print(f"{core}: {b.logic.kind}, {b.words[b.names[0]]} words and {b.clocks[b.names[0]]:,} clocks per picture, {time.time() - t:.0f} s; protocol errors {errors}; "
              f"a driver without flush or invalidate is noticed: {found}", flush=True)
        for r in rows:
            print(f"    {r['accident']:56s} {r['cases']:4d} cases, {r['repeated']:4d} transfers repeated, {r['refused']:3d} given up, {r['silent']} silent, next picture wrong {r['next_wrong']}", flush=True)
        b.board.close()
    if not a.quick:
        (ROOT / "results" / "faults.json").write_text(json.dumps(out, indent=1) + "\n")
    print("every accident was noticed or did no harm" if not wrong else f"{wrong} PROBLEMS")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
