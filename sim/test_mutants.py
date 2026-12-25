"""Would the tests notice a wrong circuit? One small change at a random place of the Verilog at a time, then the tests: how many changes survive?

    python sim/test_mutants.py                   # 120 changed designs, an hour on two cores
    python sim/test_mutants.py --count 6 --seed 5
    python sim/test_mutants.py --again           # only the survivors of the last complete run, after the tests have been improved
    python sim/test_mutants.py --check 12        # twelve that the last complete run has noticed: does the battery still see them?

A change exchanges an operator, moves a constant by one, turns a 0 into a 1 or takes a register away. The tests are the ones of this folder in a short form,
all through the driver on the simulated board: echo through the memory, all maps and sums of random networks with eight and four bits, the clocks, a slow
bus, mixed transfers, damaged words, a refused answer, resets at random moments, also while tables are loaded or an answer waits, the rules of the bus. A
survivor is either a change that makes no difference (a counter that may run on, a limit that is never reached), or a gap in the tests; results/mutants.json
lists them, and docs/15-tests.md explains them.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT)]
FILES = ["rtl/cam_control.v", "rtl/cam_front.v", "rtl/cam_back.v", "rtl/cam_lane.v", "rtl/cam_chain.v", "overlay/rtl/cam_dma.v"]
CHANGES = [
    (r"(?<![<>=!])==(?!=)", "!="), (r"!=", "=="), (r"&&", "||"), (r"\|\|", "&&"), (r"(?<![<>=]) < (?!=)", " <= "), (r" >= ", " > "), (r" > ", " >= "),
    (r"(?<=[\w\)\]\}]) \+ (?=[\w\{\(])", " - "), (r"(?<=[\w\)\]\}]) - (?=[\w\{\(])", " + "), (r"1'b0", "1'b1"), (r"1'b1", "1'b0"),
    (r"\b(\d+)'d(\d+)\b", lambda m: f"{m[1]}'d{(int(m[2]) + 1) % (1 << int(m[1]))}"),
    (r"(\w+(?:\[[^\]]+\])?) +<= ([^;?]+);", lambda m: f"{m[1]} <= {m[1]};"),                    # a register that keeps its value
]


def places(text):
    """All (start, end, replacement) in the code, without comments, parameters and declarations."""
    code = re.sub(r"//[^\n]*", lambda m: " " * len(m[0]), text)
    code = re.sub(r"\([\*].*?[\*]\)", lambda m: " " * len(m[0]), code, flags=re.S)
    out = []
    for pattern, new in CHANGES:
        for m in re.finditer(pattern, code):
            line = code[code.rfind("\n", 0, m.start()) + 1:m.start()]
            if re.match(r"\s*(module|input|output|parameter|localparam|for|integer|genvar)\b", line) or "for (" in line:
                continue
            r = new(m) if callable(new) else new
            if r != m[0]:
                out.append((m.start(), m.end(), r))
    return out


def draw(rng, count):
    """`count` different changes, spread over the files by the number of places in them."""
    every = [(f, *p) for f in FILES for p in places((ROOT / f).read_text())]
    return len(every), [every[i] for i in rng.permutation(len(every))[:count]]


ECHO = 57347                                                              # clocks of an echo of 16,384 words through a memory that is never late


def battery(exe):
    """The tests in a short form. Returns the name of the first one that notices something, or None."""
    from board import Board
    from camnet.clocks import frame_clocks
    from camnet.integers import run
    from camnet.nets import NETS, TASKS
    from camnet.program import END, IMAGE, READ, pack
    from smartcam import Accelerator, TransferError
    from vectors import random_network, random_pictures

    nets = {8: random_network("mnist", 1, 8, ["w25_r16", "w75_r16", "w50_r32"]), 4: random_network("cifar10", 2, 4, ["w50_r16", "w25_r24"], sizes=(16, 24)),
            1: random_network("fashion", 5, 8, ["w50_r20", "w100_r12"], extreme=True, sizes=(20, 12))}
    NETS["few"], TASKS["few"] = [(16, 1), (24, 2)], dict(net="few", colours=1, classes=1, sizes=(12,))                                 # a single class: an answer of one word
    nets[2] = random_network("few", 7, [8, 4], ["w100_r12"])
    boards, step = [], "start"
    try:
        for options in ({}, dict(latency=90, duty=0.4, seed=3)):
            board = Board(exe=exe, **options)
            boards.append(board)
            board.patience = 0.3
            board.set("silence", 1 << 14)
            step = "echo"
            logic, rng = Accelerator(board), np.random.default_rng(0)
            words = np.frombuffer(rng.bytes(8192 * 16), np.uint64)
            if any((logic.echo(w) != w).any() for w in (words, ~words)):
                return step
            if not options and logic.clocks != ECHO:
                return "speed of the echo"
            step = "tables"
            logic = Accelerator(board, list(nets.values()))
            for net in nets.values():
                for name, p in net.profiles.items():
                    step, x, trace = "maps", random_pictures(net.task, p.size, 2, 4), []
                    want = run(net, name, x, trace)
                    maps, sums = logic.maps(net.task, name, x[0])
                    if (sums != want[0]).any() or any((m != t[0]).any() for m, t in zip(maps, trace[1::2])):
                        return step
                    step = "sums"
                    s, best = logic.run(net.task, name, x[1])
                    if (s != want[1]).any() or best != want[1].argmax():
                        return step
                    step = "clocks"
                    if not options and logic.clocks != frame_clocks(p)[0] + logic.program.extra_clocks(net.task, name):
                        return step
                    if logic.errors:
                        return "repeated transfers"
            step = "mixed transfer"
            jobs = [(n.task, m, random_pictures(n.task, p.size, 1, k)[0]) for k in range(3) for n in nets.values() for m, p in n.profiles.items()]
            if any((s != run(nets_of(nets, t), m, x[None])[0]).any() for s, (t, m, x) in zip(logic.run_many(jobs), jobs)):
                return step
        step, logic, task, name = "damaged word", Accelerator(boards[0], [nets[8]]), "mnist", "w25_r16"
        x = random_pictures(task, 16, 1, 9)[0]
        want = run(nets[8], name, x[None])[0]
        for k in (1, 7, 40, 62):
            boards[0].set("bad_read", k)
            before = logic.errors
            if (logic.run(task, name, x)[0] != want).any() or logic.errors != before + 1:
                return step
        step, before = "refused answer", logic.errors
        boards[0].set("bad_write", 1)
        if (logic.run(task, name, x)[0] != want).any() or logic.errors != before + 1:
            return step
        step = "answer too long"
        for arriving, room in ((9, 2), (65, 20)):                          # too long in the first burst, and in the second one
            data, answer, n = logic._room("pictures", arriving + 2), logic._room("answers", 128), arriving - 1
            data[0], data[1:-2] = pack((IMAGE, 0, 4), (2, 4, 2), (n // 2, 32, 16)), np.arange(n, dtype=np.uint64) + 7
            data[-2], data[-1] = pack((READ, 0, 4), (n // 2, 32, 16)), END
            data.flush()
            answer[:] = 0x1234
            answer.flush()
            try:
                logic._once(data, answer[:room])
                return step
            except TransferError as e:
                logic.reset()
                answer.invalidate()
                if "longer than its buffer" not in str(e) or (np.asarray(answer)[room:] != 0x1234).any():
                    return step
        # A reset at any moment of any picture, then a picture for another network or in another mode: nothing may be left of the first one, not even in the clocks.
        step, logic, jobs, alone = "reset", Accelerator(boards[0], list(nets.values())), jobs[:len(jobs) // 3], {}
        for t, m, x in jobs:
            alone[t, m] = logic.run(t, m, x)[0], logic.clocks
        rng = np.random.default_rng(1)
        for when, k, other in zip(rng.uniform(0, 1.1, 200), rng.integers(0, len(jobs), 200), rng.integers(1, len(jobs), 200)):
            t, m, x = jobs[k]
            buffer, pixels, answer = logic.frames[t, m]
            pixels[:] = x.reshape(-1)
            buffer.flush()
            logic.receive.start(answer), logic.send.start(buffer)
            boards[0].run(int(when * alone[t, m][1]))
            logic.reset()
            t, m, x = jobs[(k + other) % len(jobs)]
            if (logic.run(t, m, x)[0] != alone[t, m][0]).any() or logic.clocks != alone[t, m][1] or logic.errors:
                return step
        logic = Accelerator(boards[0], [nets[8]])
        before, x = logic.errors, random_pictures(task, 16, 1, 9)[0]
        step = "nobody fetches the answer"
        for n in (1300, 4000):
            logic.send.start(logic.frames[task, name][0])
            boards[0].run(n)
            logic.reset()
            if (logic.run(task, name, x)[0] != want).any() or logic.errors != before:
                return step
        step = "reset while the tables are loaded"
        for n in np.random.default_rng(2).integers(1, len(logic.tables), 6).tolist():
            logic.receive.start(logic.answer[:1]), logic.send.start(logic.tables)
            boards[0].run(n)
            logic.load()
            if (logic.run(task, name, x)[0] != want).any() or logic.errors != before:
                return step
        step = "registers"                                                 # what the driver reads while it waits, and what a person looks at who searches an error
        look = lambda: (logic.send.status(), logic.receive.status(), logic.mmio.read(0x58))
        boards[0].set("silence", 0)                                         # otherwise a look at the status waits until something has happened
        logic.receive.start(answer), logic.send.start(logic.frames[task, name][0])
        early = look()
        boards[0].run(10000)
        if early != (0, 0, 0) or look() != (2, 2, 8 * len(answer)) or logic.mmio.read(0x70):
            return step
        boards[0].set("silence", 1 << 14)
        step = "status"
        if logic.status() != dict(state="ready", sending=False, receiving=False, words_to_logic=0, words_to_memory=0) or logic.mmio.read(0x74) != want.argmax():
            return step
        step = "bus"
        if any(b.counters()["errors"] for b in boards):
            return step
        return None
    except Exception:
        return step
    finally:
        for b in boards:
            b.p.kill()


def nets_of(nets, task):
    return next(n for n in nets.values() if n.task == task)


def trial(args):
    """One changed design: compile, test. Returns a row for the report."""
    from board import compile_overlay

    number, (file, start, end, new) = args
    text = (ROOT / file).read_text()
    line, folder = text.count("\n", 0, start) + 1, ROOT / "build" / "mutants" / str(number)
    folder.mkdir(parents=True, exist_ok=True)
    sources = []
    for p in [*sorted((ROOT / "rtl").glob("cam_*.v")), *sorted((ROOT / "overlay" / "rtl").glob("*.v"))]:
        sources.append(folder / p.name)
        sources[-1].write_text(text[:start] + new + text[end:] if p == ROOT / file else p.read_text())
    row = dict(file=Path(file).name, line=line, before=" ".join(text.splitlines()[line - 1].split())[:160], change=f"{text[start:end]} -> {new}"[:120])
    try:
        exe = compile_overlay(sources, f"mutant_{number}")
    except RuntimeError:
        return dict(row, result="does not compile")
    found = battery(exe)
    shutil.rmtree(folder)
    shutil.rmtree(ROOT / "build" / "rtl" / f"mutant_{number}")
    return dict(row, result="survived" if found is None else "noticed", by=found)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--check", type=int, metavar="N")
    a = ap.parse_args()
    from board import compile_overlay

    first = battery(compile_overlay(name="overlay_multi"))
    if first:
        print(f"the unchanged design fails already: {first}")
        return 1
    file, least = ROOT / "results" / "mutants.json", 0.0
    total, picked = draw(np.random.default_rng(a.seed), a.check or a.count)
    if a.again or a.check:
        stored = json.loads(file.read_text())
        old, seed, least = stored["rows"], stored["seed"], 1.0 if a.check else 0.0
        if total == stored["possible"]:
            picked = [p for p, r in zip(draw(np.random.default_rng(seed), len(old))[1], old) if r["result"] == ("noticed" if a.check else "survived")]
            picked = [picked[i] for i in np.random.default_rng(a.seed).permutation(len(picked))[:a.check]] if a.check else picked
        elif a.check:
            print("the Verilog has changed since the last complete run, so other places are drawn")
            least = 0.75
        else:
            print("the Verilog has changed since the last complete run: python sim/test_mutants.py makes a new one")
            return 1
    print(f"{total:,} possible changes in {len(FILES)} files, {len(picked)} drawn", flush=True)
    rows, t = [], time.time()
    with ProcessPoolExecutor(max(2, (os.cpu_count() or 2) // 2)) as pool:
        for r in pool.map(trial, enumerate(picked)):
            rows.append(r)
            if r["result"] == "survived":
                print(f"  survived: {r['file']}:{r['line']}  {r['change']}      in: {r['before']}", flush=True)
            if len(rows) % 10 == 0:
                print(f"  {len(rows)} done, {sum(r['result'] == 'noticed' for r in rows)} noticed, {time.time() - t:.0f} s", flush=True)
    if a.again:
        new = iter(rows)
        rows = [next(new) if r["result"] == "survived" else r for r in old]
    valid = [r for r in rows if r["result"] != "does not compile"]
    noticed = [r for r in valid if r["result"] == "noticed"]
    print(f"{len(noticed)} of {len(valid)} changes noticed; first by " + ", ".join(f"{k} {sum(r['by'] == k for r in noticed)}" for k in dict.fromkeys(r["by"] for r in noticed)))
    if a.again or a.count >= 100 and not a.check:
        file.write_text(json.dumps(dict(possible=total, seed=seed if a.again else a.seed, rows=rows), indent=1) + "\n")
    return len(noticed) < least * len(valid)


if __name__ == "__main__":
    sys.exit(main())
