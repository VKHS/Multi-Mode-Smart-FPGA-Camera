#!/usr/bin/env python3
"""One dataset through every implementation of this project, and a comparison with the results in results/<dataset>/.

    python reproduce.py mnist                                    all parts, one after the other
    python reproduce.py cifar-10 --parts rtl --modes accurate    one part, one mode
    python reproduce.py mnist --pictures 200                     a quick look: only the first 200 test pictures
    python reproduce.py cifar-10 --collect parts/                puts the parts together that have run on other machines

Datasets: mnist, fashion-mnist, cifar-10, tiny-imagenet. The parts:

    reference   PS   Python: NumPy, the definition of the arithmetic
    ps          PS   C++: plain loops, vectors by the compiler, vectors by hand; on this PC, and as machine code of the board's Cortex-A9 in QEMU
    rtl         PL   Verilog: the multi-mode engine
    serial      PL   Verilog: one multiplier. A picture takes up to 24 million clocks, so by default the first 1,000 (--serial 10000 for all)
    stream      PL   Verilog: one circuit per layer
    hls         PL   C++ for Vitis HLS: all three designs
    system      both the board's driver, the DMA and the accelerators on a simulated PYNQ-Z2, designs in Verilog and in C++; the first 1,000 pictures

All implementations see the same test pictures and have to give the same integers, the sums of all classes. The complete set of sums of a mode has a
SHA-256, which stands in results/<dataset>/summary.json. Everything else, accuracy, answers, confusion matrices, follows from the sums. Whatever a part
finds goes to build/reproduce/<dataset>/; with --write (for maintainers) the files in results/<dataset>/ are written anew.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / d) for d in ("sim", "pynq", ".")]
import rtl
from camnet import data, export_ps
from camnet.clocks import frame_clocks, serial_clocks
from camnet.engine import COMPILER, NEON, PLAIN, Engine
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import MODES
from camnet.program import END, Program
from camnet.streaming import CLOCKS

TAGS = {"mnist": "mnist", "fashion": "fashion-mnist", "cifar10": "cifar-10", "tinyimagenet": "tiny-imagenet"}
PARTS = ("reference", "ps", "rtl", "serial", "stream", "hls", "system")
LIMIT = 0.8                                                                    # confidence below which the adaptive mode asks "accurate" after "fast"
COLUMNS = ("part", "side", "implementation", "mode", "profile", "pictures", "sums", "different", "right", "clocks")


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else np.ascontiguousarray(x).tobytes()).hexdigest()


def digest_of_sums(x):
    """SHA-256 of sums in the form in which the accelerators write them: picture after picture, 32 bits each, the lowest byte first."""
    return digest(np.asarray(x).astype("<i4"))


class Case:
    """The networks of a dataset, its test pictures, and the sums that every implementation has to give."""

    def __init__(self, task, pictures=None, workers=None):
        self.task, self.tag, self.workers = task, TAGS[task], workers or os.cpu_count() or 1
        self.nets = {"weights": WEIGHTS / f"{task}.npz"}
        if (WEIGHTS / f"{task}_stream.npz").exists():
            self.nets["chain"] = WEIGHTS / f"{task}_stream.npz"
        self.files = self.nets
        self.nets = {k: Network.load(p) for k, p in self.nets.items()}
        self.modes = dict(MODES[task])
        if "chain" in self.nets:
            self.modes["stream"] = next(iter(self.nets["chain"].profiles))
        d = data.load(task, "test")
        self.x, self.y, self.classes = d.x_test[:pictures], d.y_test[:pictures], d.classes
        self.n, self.complete = len(self.x), len(self.x) == len(d.x_test)
        self.known, self.sums, self.small = {}, {}, {}
        summary = ROOT / "results" / self.tag / "summary.json"
        if summary.exists():
            self.known = json.loads(summary.read_text())

    def net(self, mode):
        return self.nets["chain" if mode == "stream" else "weights"]

    def pictures(self, mode):
        size = self.net(mode).profiles[self.modes[mode]].size
        if size not in self.small:
            self.small[size] = data.resize(self.x, size)
        return self.small[size]

    def split(self, n, function, chunk, first=0):
        """function(first, last) for pieces of the pictures from first to n, several at the same time -> the arrays put together."""
        pieces = [(a, min(a + chunk, n)) for a in range(first, n, chunk)]
        with ThreadPoolExecutor(self.workers) as pool:
            return np.concatenate(list(pool.map(lambda p: function(*p), pieces)))

    def numpy(self, mode):
        net, name, x = self.net(mode), self.modes[mode], self.pictures(mode)
        return self.split(self.n, lambda a, b: run(net, name, x[a:b]), 100)

    def expected(self, mode):
        """The right sums [pictures, classes]. The fast C++ engine gives them (the chain has four bits: NumPy); for the whole test set their SHA-256 has
        to be the known one, so no part compares with something that is itself wrong."""
        if mode not in self.sums:
            self.sums[mode] = self.numpy(mode) if mode == "stream" else Engine(self.net(mode), self.workers)(self.modes[mode], self.pictures(mode))
            want = self.known.get("modes", {}).get(mode, {}).get("sums_sha256")
            if self.complete and want and digest_of_sums(self.sums[mode]) != want:
                raise SystemExit(f"{self.tag}, {mode}: the sums of the C++ engine are not the ones of results/{self.tag}/summary.json")
        return self.sums[mode]


class Notebook:
    """The rows of one part, on the screen and in a file."""

    def __init__(self, case, part, name):
        self.case, self.part, self.rows, self.t = case, part, [], time.time()
        self.path = ROOT / "build" / "reproduce" / case.tag / f"{name}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, side, implementation, mode, sums, clocks=None, first=0):
        c, n = self.case, len(sums)
        different = int((sums != c.expected(mode)[first:first + n]).sum())
        right = int((sums.argmax(1) == c.y[first:first + n]).sum())
        row = dict(part=self.part, side=side, implementation=implementation, mode=mode, profile=c.modes[mode], pictures=n, sums=int(sums.size), different=different, right=right, clocks=clocks)
        now = time.time()
        self.rows.append(dict(row, seconds=round(now - self.t, 1), **({"first": first} if first else {})))
        if n == c.n and c.complete:
            self.rows[-1]["sums_sha256"] = digest_of_sums(sums)
        print(f"{c.tag:13s} {side:7s} {implementation:52s} {mode:9s} {n:6,d} pictures, {sums.size:9,d} sums, {different} differ, {100 * right / n:6.2f} % right"
              + (f", {clocks:,} clocks per picture" if clocks else "") + (f", from picture {first:,} on" if first else "") + f"   {now - self.t:.0f} s", flush=True)
        self.t = now
        self.path.write_text(json.dumps(self.rows, indent=1) + "\n")

    def skip(self, why):
        print(f"{self.case.tag:13s} {self.part}: left out, {why}", flush=True)


# ---------------------------------------------------------------------- the parts
def reference(case, note, modes, a):
    for mode in modes:
        note.add("PS", "Python, NumPy", mode, case.numpy(mode))


def ps(case, note, modes, a):
    from test_ps import ARM, build, sums

    versions = (("plain", PLAIN, "plain loops"), ("compiler", COMPILER, "vectors by the compiler"), ("neon", NEON, "vectors by hand"))
    modes = [m for m in modes if m != "stream"]                               # the four-bit chain belongs to the logic; NumPy stands for it
    for mode in modes:
        engine = Engine(case.net(mode), case.workers)
        for _, version, text in versions:
            note.add("PS", f"C++, {text}, this PC", mode, engine(case.modes[mode], case.pictures(mode), version))
    if not (shutil.which("qemu-arm") and shutil.which(ARM[0])):
        return note.skip("the Cortex-A9 needs qemu-user and g++-arm-linux-gnueabihf")
    program, model = build(True), export_ps.write(case.net("eco"), ROOT / "build" / "ps" / f"reproduce_{case.task}.bin")
    for mode in modes:
        x = case.pictures(mode)
        for version, _, text in versions:
            note.add("PS", f"C++, {text}, Cortex-A9 in QEMU", mode, case.split(case.n, lambda a, b: sums(program, model, case.modes[mode], x[a:b], version, 1), 250))


def through(case, mode, exe, pictures, chunk, first=0):
    """Pictures through a simulated accelerator, Verilog or C++. Returns the sums, and the clocks of the first picture alone and of the first chunk."""
    net, name, x = case.net(mode), case.modes[mode], case.pictures(mode)
    prog, clocks = Program([net], {case.task: [name]}), {}

    def piece(a, b):
        words = [prog.tables, np.array([END], np.uint64), prog.frame(case.task, name, x[a]), prog.batch(case.task, name, x[a:b])]
        answers, _ = rtl.run(np.concatenate(words), 3, exe)                    # the first answer: the tables are in
        one, best, single = prog.decode(case.task, answers[1])
        got = answers[2][:-1].reshape(b - a, -1).view(np.int32)[:, :net.fc.shape[0]]
        if (one != got[0]).any() or best != one.argmax() or answers[2][-1] >> np.uint64(32) != got[-1].argmax():
            raise RuntimeError(f"picture {a}: the same picture alone, or the best class of the logic, differs")
        clocks[a] = single, int(answers[2][-1]) & 0xFFFFFFFF, b - a
        return got

    sums = case.split(min(pictures, case.n), piece, chunk, first)
    return sums, clocks[first]


def the_same(measured, model, what):
    if measured != model:
        raise RuntimeError(f"{what}: {measured} clocks, the model says {model}")
    return measured


def rtl_engine(case, note, modes, a):
    exe = rtl.compile_core()
    for mode in modes:
        if mode != "stream":
            sums, (clocks, *_) = through(case, mode, exe, case.n, 250)
            note.add("PL", "Verilog, multi-mode engine", mode, sums, the_same(clocks, frame_clocks(case.net(mode).profiles[case.modes[mode]])[0], mode))


def rtl_serial(case, note, modes, a):
    exe = rtl.compile_core(name="serial", top="cam_serial")
    share, shares = a.share
    n = min(a.serial, case.n)
    first, last = (share - 1) * n // shares, share * n // shares
    for mode in modes:
        if mode != "stream":
            sums, (clocks, *_) = through(case, mode, exe, last, 25, first)
            note.add("PL", "Verilog, one multiplier", mode, sums, the_same(clocks, serial_clocks(case.net(mode).profiles[case.modes[mode]]), mode), first)


def rtl_stream(case, note, modes, a):
    if "stream" not in modes:
        return
    import test_stream

    exe = test_stream.trained(case.task)
    sums, _ = through(case, "stream", exe, case.n, 500)
    # several pictures are under way at the same time: what counts is the distance between two of them
    pace = test_stream.compare(case.net("stream"), exe, case.pictures("stream")[:200])[2] if case.n >= 200 else None
    note.add("PL", "Verilog, one circuit per layer", "stream", sums, pace and round(pace))


def hls_designs(case, note, modes, a):
    import hls

    for design, text in hls.DESIGNS.items():
        for mode in modes:
            if (design == "stream") != (mode == "stream"):
                continue
            chain = dict(net=case.net("stream"), clocks=CLOCKS[case.task], name=f"stream_{case.task}") if design == "stream" else {}
            sums, _ = through(case, mode, hls.compile_hls(design, **chain), case.n, 250)
            note.add("PL", f"HLS C++, {text}", mode, sums)
            if a.amd:
                n = min(case.n, 200 if design != "serial" else 50)
                sums, _ = through(case, mode, hls.compile_hls(design, "amd", **chain), n, 25)
                note.add("PL", f"HLS C++ with AMD's ap_int, {text}", mode, sums)


def system(case, note, modes, a):
    from board import Board, model_of
    from smartcam import SmartCamera

    chain = "smartcam_stream" + ("" if case.task == "mnist" else f"_{case.task}")
    overlays = [("smartcam", "Verilog, multi-mode engine", 1000, "weights"), ("smartcam_serial", "Verilog, one multiplier", 20, "weights"), (chain, "Verilog, one circuit per layer", 1000, "chain"),
                ("smartcam_hls", "HLS C++, multi-mode engine", 1000, "weights"), ("smartcam_serial_hls", "HLS C++, one multiplier", 1000, "weights"),
                (f"{chain}_hls", "HLS C++, one circuit per layer", 1000, "chain")]
    for bit, text, most, which in overlays:
        wanted = [m for m in modes if (m == "stream") == (which == "chain")]
        if which not in case.nets or not wanted:
            continue
        exe, n = model_of(bit), min(most, case.n)
        for mode in wanted:
            net, name, x = case.net(mode), case.modes[mode], case.pictures(mode)

            def piece(first, last):
                cam = SmartCamera(Board(exe=exe), tasks=[case.task], nets={case.task: net}, modes={case.task: {mode: name}} if which == "weights" else None)
                sums = cam.logic.run_batch(case.task, name, x[first:last])
                if cam.logic.errors:
                    raise RuntimeError(cam.logic.trouble)
                return sums

            note.add("PS + PL", f"driver, DMA, {text}", mode, case.split(n, piece, max(10, -(-n // case.workers))))


RUN = dict(reference=reference, ps=ps, rtl=rtl_engine, serial=rtl_serial, stream=rtl_stream, hls=hls_designs, system=system)


# ---------------------------------------------------------------------- what follows from the sums
def text_of(head, rows):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return f.getvalue()


def follows(case):
    """The files of results/<dataset>/ that depend on nothing but the weights and the test pictures: {name: text}."""
    from camnet.program import map_words

    known, answers = dict(dataset=data.TITLES[case.task], tag=case.tag, pictures=case.n, classes=len(case.classes), test_pictures_sha256=data.TEST_DIGEST[case.task],
                          weights={p.name: digest(p.read_bytes()) for p in case.files.values()}, modes={}), {}
    for mode, name in case.modes.items():
        net, sums = case.net(mode), case.expected(mode)
        z = sums * net.logit[name]
        z = np.exp(z - z.max(1, keepdims=True))
        order, p = np.argsort(-sums, 1, kind="stable"), net.profiles[name]
        answers[mode] = order[:, 0], (z / z.sum(1, keepdims=True)).max(1)
        clocks = dict(engine=frame_clocks(p)[0], one_multiplier=serial_clocks(p)) if mode != "stream" else {}
        known["modes"][mode] = dict(profile=name, input=p.size, width=p.width, bits_of_weights=[int(b) for b in net.bits], bits_of_activations=int(net.top).bit_length(), weights=p.parameters, macs=p.macs,
                                    clocks=clocks, right=int((order[:, 0] == case.y).sum()), right_in_top5=int((order[:, :5] == case.y[:, None]).any(1).sum()), sums_sha256=digest_of_sums(sums))
    fast, accurate = answers["fast"], answers["accurate"]
    second = fast[1] < LIMIT
    answers["auto"] = np.where(second, accurate[0], fast[0]), np.where(second, accurate[1], fast[1])
    c = known["modes"]
    known["auto"] = dict(rule=f"fast; accurate as well when the confidence of fast is below {LIMIT}", asked_twice=int(second.sum()), right=int((answers["auto"][0] == case.y).sum()),
                         clocks=round(c["fast"]["clocks"]["engine"] + float(second.mean()) * c["accurate"]["clocks"]["engine"]))
    modes = [m for m in ("eco", "fast", "balanced", "accurate", "auto", "stream") if m in answers]
    columns = [v for m in modes for v in (answers[m][0].tolist(), [f"{q:.3f}" for q in answers[m][1]])]
    files = {"predictions.csv": text_of(["picture", "label", *[f"{m}{e}" for m in modes for e in ("", "_confidence")]], zip(range(case.n), case.y.tolist(), *columns))}
    rows = []
    for k, title in enumerate(case.classes):
        mine = case.y == k
        rows.append([k, title, int(mine.sum())] + [v for m in modes for v in (int((answers[m][0][mine] == k).sum()), int((answers[m][0] == k).sum()))])
    files["classes.csv"] = text_of(["class", "name", "pictures", *[f"{m}_{e}" for m in modes for e in ("right", "answered")]], rows)
    if len(case.classes) <= 10:
        files["confusion.csv"] = text_of(["mode", "label", *case.classes], [[m, title, *np.bincount(answers[m][0][case.y == k], minlength=len(case.classes)).tolist()] for m in modes for k, title in enumerate(case.classes)])
    # layer by layer: sizes, clocks, and what the first test picture has to look like behind each of them
    rows = []
    for mode, name in case.modes.items():
        net, trace = case.net(mode), []
        p = net.profiles[name]
        run(net, name, case.pictures(mode)[:1], trace)
        clocks = {r["name"]: r["clocks"] for r in frame_clocks(p)[1]} if mode != "stream" else {}
        for i, (l, m) in enumerate(zip(p.layers(), trace[1::2]), 1):
            rows.append([mode, name, i, l.size, l.inputs, l.stride, l.out_size, l.outputs, int(net.bits[i - 1]), 9 * l.inputs + l.inputs * l.outputs, sum(l.macs), clocks.get(f"layer {i}", ""), int(m.sum()), digest(map_words(m[0]))])
    files["layers.csv"] = text_of(["mode", "profile", "layer", "input_side", "input_channels", "stride", "output_side", "output_channels", "bits_of_weights", "weights", "products", "clocks_in_engine",
                                   "sum_of_map_of_picture_0", "sha256_of_map_of_picture_0"], rows)
    files["summary.json"] = json.dumps(known, indent=1) + "\n"
    return files


def joined(rows):
    """Shares of the same pictures that were computed on several machines (--share) become one row, if together they begin with the first picture and
    leave no gap. Otherwise the longest piece without a gap from the first picture on counts."""
    out = {}
    for r in sorted(rows, key=lambda r: (r.get("first", 0), -r["pictures"])):
        k = r["implementation"], r["mode"]
        if k not in out:
            if r.get("first", 0) == 0:
                out[k] = dict(r)
        elif r.get("first", 0) == out[k]["pictures"]:
            assert r["clocks"] == out[k]["clocks"]
            out[k].update({f: out[k][f] + r[f] for f in ("pictures", "sums", "different", "right")})
    return list(out.values())


def collect(case, folders, write):
    """Puts the parts together, compares, says what is reproduced. Returns the number of problems."""
    out, home = ROOT / "build" / "reproduce" / case.tag, ROOT / "results" / case.tag
    rows = [r for f in folders for p in sorted(Path(f).rglob("*.json")) if p.name != "summary.json" for r in json.loads(p.read_text())]
    rows = joined(rows)                                                       # the run with the most pictures counts
    order = list(case.modes)
    rows.sort(key=lambda r: (PARTS.index(r["part"]), r["implementation"].endswith("QEMU"), "one circuit" in r["implementation"], r["implementation"], order.index(r["mode"])))
    problems = [f"{r['implementation']}, {r['mode']}: {r['different']} sums differ" for r in rows if r["different"]]
    problems += [f"{r['implementation']}, {r['mode']}: another SHA-256" for r in rows if "sums_sha256" in r and r["sums_sha256"] != digest_of_sums(case.expected(r["mode"]))]
    files = follows(case)
    files["implementations.csv"] = text_of(COLUMNS, [["" if r[c] is None else r[c] for c in COLUMNS] for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
    print(f"\n{data.TITLES[case.task]}")
    if case.complete and not write:
        for name, text in files.items():
            if name == "implementations.csv":
                continue
            same = (home / name).exists() and (home / name).read_text() == text
            print(f"  results/{case.tag}/{name:20s} {'equal, byte for byte' if same else 'DIFFERENT'}")
            problems += [] if same else [f"{name} differs"]
        old = {(r["implementation"], r["mode"]): r for r in csv.DictReader((home / "implementations.csv").open())} if (home / "implementations.csv").exists() else {}
        for r in rows:
            before = old.pop((r["implementation"], r["mode"]), None)
            if before and str(r["clocks"] or "") != before["clocks"]:
                problems.append(f"{r['implementation']}, {r['mode']}: {r['clocks']} clocks, {before['clocks']} in results/")
        if old:
            print(f"  not run this time: {len(old)} of the {len(old) + len(rows)} combinations in implementations.csv")
    if write:
        home.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (home / name).write_text(text)
        print(f"  written: results/{case.tag}/")
    total, places = sum(r["sums"] for r in rows), len({r["implementation"] for r in rows})
    for mode in case.modes:
        m = json.loads(files["summary.json"])["modes"][mode]
        print(f"  {mode:9s} {m['right']:6,d} of {case.n:,} right, {100 * m['right'] / case.n:.2f} %")
    print(f"  {places} implementations, {total:,} sums compared, {sum(r['different'] for r in rows)} differ")
    for p in problems:
        print("  PROBLEM:", p)
    print("  " + ("NOT reproduced" if problems else "no implementation has run" if not rows else "reproduced" if case.complete else "equal, as far as compared (not the complete test set)"))
    return len(problems)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = {**{t: k for k, t in TAGS.items()}, **{k: k for k in TAGS}}
    ap.add_argument("dataset", choices=list(names), metavar="dataset")
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    ap.add_argument("--modes", nargs="+", choices=["eco", "fast", "balanced", "accurate", "stream"])
    ap.add_argument("--pictures", type=int, help="only the first pictures of the test set")
    ap.add_argument("--serial", type=int, default=1000, help="pictures for the Verilog with one multiplier")
    ap.add_argument("--share", type=lambda s: tuple(map(int, s.split("/"))), default=(1, 1), metavar="I/N", help="only the I-th of N equal shares of them, for several machines")
    ap.add_argument("--no-amd", dest="amd", action="store_false", help="without the C++ compiled with AMD's number types, which are fetched from GitHub")
    ap.add_argument("--workers", type=int, help="programs at the same time (default: one per processor core)")
    ap.add_argument("--collect", nargs="+", metavar="FOLDER", help="run nothing, put together what is in these folders")
    ap.add_argument("--no-collect", action="store_true", help="only run the parts")
    ap.add_argument("--write", action="store_true", help="write results/<dataset>/ anew")
    a = ap.parse_args()
    case = Case(names[a.dataset], a.pictures, a.workers)
    if a.write:
        case.known = {}                                              # they are written anew: new weights may have new sums
    modes = [m for m in case.modes if not a.modes or m in a.modes]
    if a.collect:
        return collect(case, a.collect, a.write) != 0
    wrong = 0
    for part in a.parts:
        note = Notebook(case, part, part + ("" if len(modes) == len(case.modes) else "_" + "_".join(modes)))
        if part in ("rtl", "serial", "stream", "system") and not shutil.which("verilator"):
            note.skip("it needs Verilator")
            continue
        RUN[part](case, note, modes, a)
        wrong += sum(r["different"] for r in note.rows)
    if a.no_collect:
        return wrong != 0
    return collect(case, [ROOT / "build" / "reproduce" / case.tag], a.write) != 0


if __name__ == "__main__":
    sys.exit(main())
