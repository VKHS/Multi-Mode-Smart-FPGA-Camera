"""Write the generated tables and numbers of the documents from the files in results/.

    python scripts/tables.py             # rewrites the documents in place
    python scripts/tables.py --check     # writes nothing; the exit status says whether a document is out of date

A block between <!-- table:name --> and <!-- end --> is replaced as a whole, a value between <!-- v:name --> and <!-- /v --> in place.
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet.clocks import frame_clocks, serial_clocks
from camnet.nets import MODES, TASKS, Profile

R = ROOT / "results"
NAMES = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10", "tinyimagenet": "Tiny ImageNet"}
MHZ = 100


class Missing(Exception):
    pass


def load(name):
    p = R / f"{name}.json"
    if not p.exists():
        raise Missing(name)
    return json.loads(p.read_text())


def table(head, rows, align=None):
    align = align or ["---"] * len(head)
    line = lambda c: "| " + " | ".join(str(v) for v in c) + " |"
    return "\n".join([line(head), "|" + "|".join(align) + "|", *map(line, rows)])


def profile(task, name):
    w, r = re.fullmatch(r"w(\d+)_r(\d+)", name).groups()
    return Profile(task, int(w) / 100, int(r))


pc = lambda v, n=2: f"{100 * v:.{n}f}"
signed = lambda v, n=2: (f"{v:+.{n}f}" if round(v, n) else f"{0:.{n}f}").replace("-", "−")
width = lambda p: f"{p.width:g}"
clocks = lambda task, name: frame_clocks(profile(task, name))[0]
ms = lambda c, n=None: f"{c / MHZ / 1e3:.{n if n is not None else 2 if c < 1e6 else 1}f}"
done = lambda: [t for t in NAMES if (R / f"accuracy_{t}.json").exists()]


def rng(a, b, f=None):
    """A range, or one number where both ends look the same."""
    f = f or ("{:.2f}" if b < 1 else "{:.1f}" if b < 100 else "{:.0f}")
    return f"{f.format(a)} to {f.format(b)}" if f.format(a) != f.format(b) else f.format(a)




def processor_ms(task, name, version="neon", cores=2):
    """(low, high) estimate in milliseconds. The networks of MNIST and Fashion-MNIST have the same layers."""
    d = load("ps_profile")
    v = d["engine"].get(f"{'mnist' if task == 'fashion' else task} {name} {version}")
    if v is None:
        raise Missing(f"ps_profile {task} {name}")
    return [m / (d["two_core_speedup"] if cores == 2 else 1) for m in v["ms"]]


# ------------------------------------------------------------------ chapters 3 and 4
def profiles():
    rows = []
    for t in NAMES:
        for mode, n in MODES[t].items():
            p = profile(t, n)
            rows.append([NAMES[t] if mode == "eco" else "", f"`{mode}`", width(p), f"{p.size} × {p.size}", f"{p.parameters:,}", f"{p.macs / 1e6:.2f}", f"{clocks(t, n):,}"])
    return table(["dataset", "mode", "width", "input", "weights used", "million products", "clocks in the engine"], rows, ["---", "---", "---:", "---:", "---:", "---:", "---:"])


def training():
    rows = []
    for t in done():
        a, log = load(f"accuracy_{t}"), load(f"training_{t}")
        big, small = (f(a["profiles"], key=lambda n: a["profiles"][n]["macs"]) for f in (max, min))
        epochs = {k: sum(1 for r in log["log"] if r["phase"] == k) for k in ("float", "integers")}
        rows.append([NAMES[t], len(a["profiles"]), f"{epochs['float']} + {epochs['integers']}", *[v for n in (big, small) for v in (pc(a["in_training"][n]), pc(a["profiles"][n]["top1"]))]])
    return table(["dataset", "profiles", "epochs, float + integers", "largest, in training", "largest, in the chip", "smallest, in training", "smallest, in the chip"], rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:"])


def sharing():
    rows = []
    for variant, task, text in (("mnist_stream", "mnist", "4 bits everywhere"), ("fashion_stream", "fashion", "4 bits everywhere"), ("cifar10_w25_r32", "cifar10", "8 bits")):
        try:
            alone, log = load(f"accuracy_{variant}")["profiles"]["w25_r32"]["top1"], load(f"training_{variant}")["log"]
        except Missing:
            continue
        shared = load(f"accuracy_{task}")["profiles"]["w25_r32"]["top1"]
        smooth = next(r["w25_r32"] for r in log if r["phase"] == "float, statistics settled")
        rows.append([NAMES[task], pc(shared), pc(smooth), f"{pc(alone)}, {text}", signed(100 * (shared - alone))])
    return table(["width 0.25, 32 × 32 pixels", "in the supernet, 8 bits", "alone, floating point", "alone, integers", "price of sharing"], rows, ["---", "---:", "---:", "---:", "---:"])


# ------------------------------------------------------------------ chapters 5 and 6
def bits():
    a, b, c = load("accuracy_cifar10")["profiles"], load("accuracy_cifar10_w4")["profiles"], load("bits_cifar10")
    rows = []
    for mode, n in MODES["cifar10"].items():
        rows.append([f"`{mode}`: width {width(profile('cifar10', n))}, {profile('cifar10', n).size} × {profile('cifar10', n).size}", pc(a[n]["top1"]), pc(c["modes"]["4"][n]), pc(b[n]["top1"]), signed(100 * (b[n]["top1"] - a[n]["top1"]))])
    return table(["CIFAR-10", "8 bits", "4 bits, only rounded", "4 bits, trained", "cost"], rows, ["---", "---:", "---:", "---:", "---:"])


def processor():
    d, rows = load("ps_profile"), []
    e, p = d["engine"], d["python"]
    show = lambda r, n=1: f"{r[0]:.{n}f} to {r[1]:.{n}f} ms" if r[1] < 1000 else f"{r[0] / 1e3:.0f} to {r[1] / 1e3:.0f} s"
    names = ("w100_r32", "w50_r32", "w25_r32")
    macs = [profile("cifar10", n).macs for n in names]
    ipm, hz = p["loops"]["instructions_per_mac"], d["clock_hz"]
    rows.append(["Python loops"] + [show([1e3 * m * ipm / hz, 2e3 * m * ipm / hz]) for m in macs])
    rows.append(["NumPy"] + [show(p[f"numpy {n}"]["ms"], 0) for n in names])
    for v, text in (("plain", "C++, no vectors"), ("compiler", "C++, vectorised by the compiler"), ("neon", "NEON by hand, one core")):
        rows.append([text] + [show(e[f"cifar10 {n} {v}"]["ms"]) for n in names])
    rows.append(["**NEON by hand, two cores**"] + [f"**{show(processor_ms('cifar10', n))}**" for n in names])
    return table(["CIFAR-10, 32 × 32 pixels", "width 1", "width 0.5", "width 0.25"], rows, ["---", "---:", "---:", "---:"])


# ------------------------------------------------------------------ chapters 7 and 8
def chain(task):
    """What the Verilog of a chain has given: clocks from picture to picture, clocks of one alone, and the numbers of products and of requantisers."""
    from camnet.integers import Network
    from camnet.streaming import CLOCKS, folding

    row = next((r for r in load("rtl_stream_trained") if r["task"] == task), None)
    if row is None:
        raise Missing(f"rtl_stream_trained.json, {task}")
    f = folding(next(iter(Network.load(f"{task}_stream").profiles.values())), CLOCKS[task])
    return dict(row, products=sum(9 * d + p * i for d, p, i in f), lanes=sum(d + p for d, p, _ in f))


def designs():
    b, st = load("overlay_build"), chain("mnist")["clocks_per_picture"]
    if not {"serial", "multi", "stream"} <= set(b):
        raise Missing("overlay_build.json, all three designs")
    use = lambda k: [b[d][k] for d in ("serial", "multi", "stream")]
    c25 = [serial_clocks(profile("mnist", "w25_r32")), clocks("mnist", "w25_r32"), st]
    small = [serial_clocks(profile("cifar10", "w25_r32")), clocks("cifar10", "w25_r32"), chain("cifar10")["clocks_per_picture"]]
    c10 = [serial_clocks(profile("cifar10", "w100_r32")), clocks("cifar10", "w100_r32")]
    share = lambda v, n: f"{v:,.0f} ({100 * v / n:.0f} %)"
    rows = [["bitstream", "`smartcam_serial.bit`", "`smartcam.bit`", "`smartcam_stream.bit` (MNIST)"], ["products per clock", "1", "304", "368"], ["bits of weights, activations", "8 or 4, 8", "8 or 4, 8", "4, 4"],
            ["look-up tables, of 53,200", *[share(v, 53200) for v in use("lut")]], ["flip-flops, of 106,400", *[share(v, 106400) for v in use("ff")]], ["DSP slices, of 220", *[share(v, 220) for v in use("dsp")]],
            ["block memories, of 140", *[share(v, 140) for v in use("bram36")]], ["highest clock after routing", *[f"{v:.0f} MHz" for v in use("mhz")]],
            ["MNIST, width 0.25, per second at 100 MHz", *[f"{1e8 / c:,.0f}" for c in c25]], ["CIFAR-10, width 0.25, per second at 100 MHz", *[f"{1e8 / c:,.0f}" for c in small]], ["CIFAR-10, width 1, per second at 100 MHz", *[f"{1e8 / c:,.1f}" if c > 1e7 else f"{1e8 / c:,.0f}" for c in c10], "does not fit"],
            ["another mode", "next command", "next command", "another bitstream"], ["another network", "new tables", "new tables", "another bitstream"]]
    return table(["", "one multiplier", "multi-mode engine", "one circuit per layer"], rows, ["---", "---:", "---:", "---:"])


def timing():
    b = load("overlay_build")["multi"]
    rows = [[n, f"{p['lut_places']:,}", f"{p['ff']:,}", p["dsp"] or "", f"{p['bram36']:g}" if p["bram36"] else ""] for n, p in b["parts"].items()]
    return table([f"engine after routing, {b['mhz']:.0f} MHz", "table outputs used", "flip-flops", "DSP slices", "block memories"], rows, ["---", "---:", "---:", "---:", "---:"])


def overlays():
    b = load("overlay_build")
    names = {"multi": "smartcam.bit", "serial": "smartcam_serial.bit", "stream": "smartcam_stream.bit", "stream_fashion": "smartcam_stream_fashion.bit",
             "stream_cifar10": "smartcam_stream_cifar10.bit"}
    rows = [[f"`{f}`", f"{b[n]['lut']:,} ({100 * b[n]['lut'] / 53200:.0f} %)", f"{b[n]['ff']:,} ({100 * b[n]['ff'] / 106400:.0f} %)", f"{b[n]['dsp']} ({100 * b[n]['dsp'] / 220:.0f} %)", f"{b[n]['bram36']:g} ({100 * b[n]['bram36'] / 140:.0f} %)",
             f"{b[n]['mhz']:.0f} MHz", "100 MHz"] for n, f in names.items() if n in b]
    return table(["file", "look-up tables", "flip-flops", "DSP slices", "block memories", "possible clock", "clock used"], rows, ["---"] + ["---:"] * 6)


def seeds():
    """How much of the clock is luck: results/overlay_seeds.json holds the runs of overlay/build.sh with other seeds, on GitHub's processors."""
    names = {"multi": "multi-mode engine", "serial": "one multiplier", "stream_cifar10": "one circuit per layer, CIFAR-10"}
    d, b = load("overlay_seeds"), load("overlay_build")
    rows = []
    for n, name in names.items():
        v = d[n]
        best = max(v, key=v.get)
        assert abs(b[n]["mhz"] - v[best]) < 0.01, f"{n}: the file in overlay/ is not the one of the best seed"
        rows.append([name, len(v), f"{min(v.values()):.0f} MHz", f"{statistics.median(v.values()):.0f} MHz", f"{v[best]:.0f} MHz (seed {best})"])
    return table(["design", "seeds tried", "slowest", "median", "fastest, the one in the file"], rows, ["---"] + ["---:"] * 4)


# ------------------------------------------------------------------ chapters 9 and 10
def switching():
    d = load("reconfiguration")
    rows = [["another **mode** of any task in the chip", "nothing: the next picture has other commands", "**0**"],
            ["constants of a guest mode", "776 to 1,520 words with every picture", f"{776 / MHZ:.0f} to {1520 / MHZ:.0f} µs per picture"],
            ["another **task**", f"all tables, {d['tables_words']:,} words of 8 bytes", f"{d['tables_clocks'] / MHZ / 1e3:.2f} ms"],
            ["another circuit, only the frames that differ", f"{d['partial_bytes'] / 1e6:.2f} MB", f"{d['partial_ms_best']:.0f} to {d['partial_ms_driver']:.0f} ms"],
            ["another circuit, the whole chip", f"{d['full_bytes'] / 1e6:.2f} MB", f"{d['full_ms_best']:.0f} to {d['full_ms_driver']:.0f} ms"]]
    return table(["change to", "what has to be loaded", "time"], rows, ["---", "---", "---:"])


def cascade():
    rows = []
    for t in done():
        d = load(f"cascade_{t}")
        f, a = d["modes"]["fast"], d["modes"]["accurate"]
        c = next(x for x in d["chains"][f"{f} > {a}"] if x["limit"] == 0.8)
        s = d["single"]
        rows.append([NAMES[t], *[f"{pc(s[n]['accuracy'])} %, {ms(s[n]['clocks'], 3)} ms" for n in (f, a)], f"**{pc(c['accuracy'])} %, {ms(c['clocks'], 3)} ms**", f"{100 * c['seen'][1]:.0f} %"])
    return table(["dataset", "`fast`", "`accurate`", "adaptive, limit 0.8", "pictures with a second look"], rows, ["---", "---:", "---:", "---:", "---:"])


def fourbit():
    rows = []
    for t in ("mnist", "fashion", "cifar10"):
        a, b = load(f"accuracy_{t}")["profiles"]["w25_r32"]["top1"], load(f"accuracy_{t}_stream")["profiles"]["w25_r32"]["top1"]
        smooth = next(r["w25_r32"] for r in load(f"training_{t}_stream")["log"] if r["phase"] == "float, statistics settled")
        rows.append([f"{NAMES[t]}, width 0.25, 32 × 32", f"{pc(a)} %", f"{pc(smooth)} %", f"**{pc(b)} %**"])
    return table(["", "profile of the engine: 8 bits, shared weights", "the same network alone, floating point", "circuit of this chapter: alone, 4 bits"], rows, ["---", "---:", "---:", "---:"])


# ------------------------------------------------------------------ chapter 12
def checks():
    def words(name, key="words"):
        d = load(name)
        assert all(r["different"] == 0 for r in d)
        return sum(r[key] for r in d)

    ov = load("overlay")
    over = sum(r["sums"] for d in ov.values() for r in d["rows"])
    assert all(r["different"] == 0 for d in ov.values() for r in d["rows"])
    shapes, faults = load("rtl_shapes")["networks"], [r for c in load("faults").values() for r in c["rows"]]
    assert not any(r["different"] or r["clocks"] != r["predicted"] for r in shapes) and not any(r["silent"] or r["next_wrong"] for r in faults)
    rows = [["PyTorch in training → integers", "accuracy on 10,000 pictures", "[`experiments/accuracy.py`](../experiments/accuracy.py)", "see [Section 4.4](04-training.md#44-rounding-in-the-loop)"],
            ["integers → processor engine, PC and ARM code", "every sum of the classes", "[`sim/test_ps.py`](../sim/test_ps.py)", "equal"],
            ["integers → multi-mode engine", "every word of every map", "[`sim/test_rtl.py`](../sim/test_rtl.py)", f"{words('rtl_random'):,} words equal"],
            ["the same with trained networks and test pictures", "every word of every map", "`sim/test_rtl.py --trained`", f"{words('rtl_trained'):,} words equal"],
            ["the same with 400 architectures drawn by lot", "every word of every map, clocks", "[`sim/test_shapes.py`](../sim/test_shapes.py)", f"{sum(r['words'] for r in shapes):,} words equal"],
            ["a formula → integers and every version of them", "sums of networks made by hand, bytes that only move", "[`sim/test_known.py`](../sim/test_known.py), [Chapter 16](16-synthetic.md)", f"{value('known numbers')} numbers right"],
            ["integers → one multiplier", "every word of every map", "`sim/test_rtl.py --serial`", f"{words('rtl_serial'):,} words equal"],
            ["integers → one circuit per layer", "every sum", "[`sim/test_stream.py`](../sim/test_stream.py)", f"{words('rtl_stream_random', 'sums') + words('rtl_stream_trained', 'sums'):,} sums equal"],
            ["integers → HLS C++, three designs", "every word of every map", "[`sim/test_hls.py`](../sim/test_hls.py)", f"{words('hls'):,} words equal"],
            ["everything above with all test pictures of four datasets", "every sum", "[`reproduce.py`](../reproduce.py), [Chapter 19](19-reproduce.md)", f"{value('reproduced sums')} sums equal"],
            ["driver + DMA + accelerator, three designs, fast and slow memory", "sums, clocks, registers", "[`sim/test_overlay.py`](../sim/test_overlay.py)", f"{over:,} sums equal"],
            ["the same with damaged words, a memory that sleeps, resets at any time", "sums, clocks", "[`sim/test_faults.py`](../sim/test_faults.py)", f"{sum(r['cases'] for r in faults):,} accidents, not one wrong answer"],
            ["the bits of the `.bit` files, read back into gates", "sums, clocks, registers", "[`sim/test_bitstream.py`](../sim/test_bitstream.py)", f"{sum(r['sums'] for d in load('bitstream').values() for r in d['rows']):,} sums equal"]]
    return table(["from → to", "compared", "script", "result"], rows)


def negative():
    d = load("negative")
    return table(["change in the tables of the chip", f"words that differ, of {d[0]['words']:,}"], [[r["change"], f"{r['different']:,}"] for r in d], ["---", "---:"])


def bitstream():
    d, rows = load("bitstream"), []
    for n in ("smartcam", "smartcam_serial", "smartcam_stream", "smartcam_stream_fashion", "smartcam_stream_cifar10"):
        if n not in d:
            raise Missing(f"bitstream.json, {n}")
        v, c = d[n], d[n]["cells"]
        rows.append([f"`{n}.bit`", f"{v['switches']:,}", f"{c['LUT']:,}", f"{c['flip-flop']:,}", c.get("DSP48E1", 0), f"{c.get('RAMB18', 0) / 2:g}", f"{sum(r['sums'] for r in v['rows']):,}", v["errors"]])
    return table(["read back from", "closed switches", "look-up tables", "flip-flops", "DSP slices", "BRAMs", "sums", "errors"], rows, ["---"] + ["---:"] * 7)


# ------------------------------------------------------------------ chapters 13 and 14
def accuracy():
    out = []
    for t in done():
        a = load(f"accuracy_{t}")["profiles"]
        sizes = TASKS[t]["sizes"]
        mode = {n: m for m, n in MODES[t].items()}
        rows = []
        for s in sizes:
            row = [f"{s} × {s}"]
            for w in (25, 50, 75, 100):
                n = f"w{w}_r{s}"
                row.append(f"{pc(a[n]['top1'])} %, {ms(clocks(t, n), 3)} ms" + (f" `{mode[n]}`" if n in mode else ""))
            rows.append(row)
        out.append(f"**{NAMES[t]}**\n\n" + table(["input", "width 0.25", "width 0.5", "width 0.75", "width 1"], rows, ["---"] + ["---:"] * 4))
    return "\n\n".join(out)


def speed():
    rows = []
    for t in done():
        a = load(f"accuracy_{t}")["profiles"]
        for mode, n in MODES[t].items():
            c, p = clocks(t, n), processor_ms(t, n)
            rows.append([NAMES[t] if mode == "eco" else "", f"`{mode}`", pc(a[n]["top1"]), rng(*p), f"{c:,}", ms(c, 3), f"{1e8 / c:,.0f}", rng(*[v / (c / MHZ / 1e3) for v in p], "{:.0f}")])
    return table(["dataset", "mode", "accuracy, %", "two cores, ms", "clocks in the logic", "logic, ms", "pictures per second", "times faster"], rows, ["---", "---"] + ["---:"] * 6)


def resources():
    d = load("synthesis")
    rows = [[v["what"], f"[`{n.replace('_cifar10', '')}`]({'../overlay/rtl' if n in ('cam_dma', 'cam_regs') else '../rtl'})", f"{v['lut']:,}", f"{v['ff']:,}", v["dsp"], f"{v['bram36']:g}"]
            for n, v in d["blocks"].items() if not n.endswith("_whole")]                   # the chains with whole windows are for Section 10.6
    rows.append(["**the chip**", "XC7Z020", "**53,200**", "**106,400**", "**220**", "**140**"])
    return table(["block", "module", "look-up tables", "flip-flops", "DSP slices", "block memories"], rows, ["---", "---", "---:", "---:", "---:", "---:"])


def expected():
    rows = []
    for t in done():
        a = load(f"accuracy_{t}")["profiles"]
        for mode, n in MODES[t].items():
            rows.append([NAMES[t] if mode == "eco" else "", f"`{mode}`", f"{round(a[n]['top1'] * 10000):,}", f"{pc(a[n]['top1'])} %", f"{clocks(t, n):,}", f"{ms(clocks(t, n), 3)} ms"])
    return table(["dataset", "mode", "right, of 10,000", "accuracy", "clocks", "in the logic, 100 MHz"], rows, ["---", "---", "---:", "---:", "---:", "---:"])


def glance():
    """The table of the front page: the two ends of every dataset."""
    rows = []
    for t in done():
        a = load(f"accuracy_{t}")["profiles"]
        for mode in ("fast", "accurate"):
            n = MODES[t][mode]
            p, c = processor_ms(t, n), clocks(t, n)
            rows.append([f"{NAMES[t]}, {TASKS[t]['classes']} classes" if mode == "fast" else "", f"`{mode}`", f"{pc(a[n]['top1'], 1)} %", f"{rng(*p)} ms", f"**{ms(c)} ms**", f"{1e8 / c:,.0f}"])
    return table(["dataset", "mode", "accuracy", "two ARM cores, NEON", "logic, 100 MHz", "pictures per second"], rows, ["---", "---", "---:", "---:", "---:", "---:"])


TABLES = [profiles, training, sharing, bits, processor, designs, timing, overlays, seeds, switching, cascade, fourbit, checks, negative, bitstream, accuracy, speed, resources, expected, glance]


# ------------------------------------------------------------------ chapter 15
def demos():
    d, rows = load("demos"), []
    what = dict(digits=("MNIST", "digits on paper, large and small, high and low"), belt=("Fashion-MNIST", "clothes on a moving belt, the same film in all modes"),
                cameras=("all three", "three cameras on one chip, another mode in every frame"), search=("CIFAR-10", "a photo somewhere on a wall: what is it, and where?"),
                dusk=("CIFAR-10", "the light goes out and comes back"), slides=("Tiny ImageNet", "200 classes, the first five answers"))
    for k, (name, text) in what.items():
        r = d[k]
        assert r["result"] == "ok"
        rows.append([f"`{k}`", name, text, r["text"].replace(" of the network in", " of the network, in")])
    return table(["demonstration", "dataset", "what it shows", "result on the simulated chip"], rows)


def accidents():
    d, rows = load("faults"), []
    for same in zip(*(c["rows"] for c in d.values())):
        t = lambda k: f"{sum(r[k] for r in same):,}"
        rows.append([same[0]["accident"], t("cases"), t("repeated"), t("refused"), t("silent"), t("next_wrong")])
    return table(["accident", "cases", "transfers repeated", "given up with a message", "wrong sums without a word", "next picture wrong"], rows, ["---"] + ["---:"] * 5)


def changes():
    rows = [r for r in load("mutants")["rows"] if r["result"] != "does not compile"]
    files = dict.fromkeys(r["file"] for r in sorted(rows, key=lambda r: r["file"]))
    out = [[f"`{f}`", len(g := [r for r in rows if r["file"] == f]), sum(r["result"] == "noticed" for r in g), sum(r["result"] == "survived" for r in g)] for f in files]
    return table(["file", "changed designs", "noticed", "survived"], out + [["**all**", *(f"**{sum(o[k] for o in out)}**" for k in (1, 2, 3))]], ["---"] + ["---:"] * 3)


def live_cost():
    p, rows = load("ps_profile"), []
    ms_ = lambda v: f"{v[0]:.0f} to {v[1]:.0f} ms" if v[1] >= 10 else f"{v[0]:.1f} to {v[1]:.1f} ms"
    for name, first, second in (("digit on paper: cut out, scale", "live digit", "32 1"), ("garment: cut out, scale", "live garment", "32 1"), ("photo, bright or dark: measure, scale", "live dark", "32 3")):
        a, b = p["python"][first]["ms"], p["frame"][second]["ms"]
        if first != "live dark":
            b = [v * (200 / 480) ** 2 for v in b]                          # the object that has been cut out is a small picture, about 200 x 200
        rows.append([name, f"{p['python'][first]['instructions'] / 1e6:.1f} million", ms_([a[0] + b[0], a[1] + b[1]])])
    return table(["a frame of 640 × 480 pixels", "instructions before the scaling", "one Cortex-A9 core, with the scaling"], rows, ["---", "---:", "---:"])


TABLES += [demos, accidents, changes, live_cost]


# ------------------------------------------------------------------ chapter 16
MODE_ROWS = ("eco", "fast", "balanced", "accurate", "auto")


def known():
    """What was asked, where the right answer comes from, and how often it was missed."""
    d, rows = load("synthetic_known")["rows"], []
    text = dict(counting=("networks that count pixels", "a formula"), lines=("a network that finds the direction of a line", "how the line was drawn"),
                moving=("networks that only move bytes", "where every byte has to arrive, in every map"), extremes=("the trained networks, pictures at the edges", "the reference, and plain Python for small profiles"),
                shuffled=("the trained networks, channels in another order", "the same network in the usual order"), driver=("counting and lines through registers, DRAM and driver", "a formula"))
    for test, (what, truth) in text.items():
        r = [q for q in d if q["test"] == test]
        rows.append([what, truth, len({q["version"] for q in r} - {"by the book"}), f"{sum(q['pictures'] for q in r):,}", f"{sum(q['numbers'] for q in r):,}", sum(q["different"] for q in r)])
    return table(["what runs", "where the right answer comes from", "versions", "pictures", "numbers compared", "wrong"], rows, ["---", "---", "---:", "---:", "---:", "---:"])


def planted():
    d = load("synthetic_known")["planted"]
    names = list(d["rows"][0]["found"])
    rows = [[r["error"], *("found" if r["found"][n] else "–" for n in names), f"{pc(r['accuracy'], 1)} %"] for r in d["rows"]]
    return table(["error in the reference", *names, "accuracy"], [["*none*", *["–"] * len(names), f"{pc(d['accuracy'], 1)} %"], *rows], ["---"] + [":---:"] * len(names) + ["---:"])


def observed():
    d = load("synthetic_shapes")
    s, c, rows = d["standard"], d["contrast"], []
    for name, text in (("best, 32 pixels", "**best possible, 32 pixels**"), ("best, 16 pixels", "best possible, 16 pixels")):
        b = s["best"][name]
        rows.append([text, f"{pc(b['accuracy'], 1)} %", "", f"{pc(b['promised'], 1)} %", f"{signed(c[name]['threshold'], 1)} dB", "" if "32" in name else f"{c[name]['behind']:.1f} dB", ""])
    for m in MODE_ROWS:
        v = s["modes"][m]
        rows.append([f"`{m}`", f"{pc(v['counted'], 1)} %", f"{pc(v['true'], 1)} %", f"{pc(v['confidence'], 1)} %", f"{signed(c[m]['threshold'], 1)} dB", f"{c[m]['behind']:.1f} dB", f"{v['clocks']:,.0f}"])
    return table(["", "right, counted", "right, by the truth", "claimed", "75 % right at", "behind the best", "clocks"], rows, ["---"] + ["---:"] * 6)


def sturdy():
    """MNIST trained with clean pictures and with some disturbed ones, at the fifth level of every disturbance."""
    d = {(r["network"], r["disturbance"], r["level"], r["mode"]): r["accuracy"] for r in load("synthetic_disturbed")["rows"]}
    names = list(dict.fromkeys(k[1] for k in d))
    levels = {n: list(dict.fromkeys(k[2] for k in d if k[1] == n)) for n in names}
    at = lambda network, name, level, mode: f"{pc(d[network, name, level, mode], 1)} %"
    rows = [["not disturbed", *(at(w, "noise", 0, m) for m in ("fast", "accurate") for w in ("mnist", "mnist_sturdy"))]]
    unit = {"less light": "brightness {} %", "less contrast": "contrast {} %", "noise": "{} grey levels", "out of focus": "blur {} pixels", "off the middle": "{} pixels", "turned": "{}°", "farther away": "size {} %",
            "partly covered": "square of {} %", "half in shadow": "{} %"}
    rows += [[f"{n}: {unit[n].format(levels[n][4])}", *(at(w, n, levels[n][4], m) for m in ("fast", "accurate") for w in ("mnist", "mnist_sturdy"))] for n in names]
    return table(["MNIST", "`fast`", "`fast`, sturdy", "`accurate`", "`accurate`, sturdy"], rows, ["---"] + ["---:"] * 4)


TABLES += [known, planted, observed, sturdy]


# ---------------------------------------------------------------------- docs/17-your-classes.md
def lessons(each, key, mode, together=True):
    """Mean over the lessons with `each` photos per class; None: all photos. together: the photos of the exam follow one another."""
    r = [r[key][mode] if mode else r[key] for r in load("own_classes")["rows"] if r["each"] == each and r["together"] == together]
    return sum(r) / len(r)


def own():
    d, rows = load("own_classes"), []
    for each in dict.fromkeys(r["each"] for r in d["rows"]):
        rows.append((each or "all", *(pc(lessons(each, "right", m), 0) for m in ("eco", "fast", "balanced", "accurate", "auto")), pc(lessons(each, "asked", None), 0), pc(lessons(each, "own_exam", "accurate"), 0)))
    return table(["photos of each class", "`eco`", "`fast`", "`balanced`", "`accurate`", "`auto`", "second look in `auto`", "what `accurate` expects of itself"], rows, ["---:"] * 8)


def layers():
    rows = [(each if i == 0 else "", what, *(pc(r[key][m], 0) for m in MODES["tinyimagenet"])) for each, r in load("own_layers").items() for i, (what, key) in enumerate((("the classifier", "classifier"), ("**all layers**", "layers")))]
    return table(["photos of each class", "what learns", *(f"`{m}`" for m in MODES["tinyimagenet"])], rows, ["---:", "---"] + ["---:"] * 4)


TABLES += [own, layers]


# ---------------------------------------------------------------------- docs/18-hls.md, docs/19-reproduce.md, README.md
SETS = {"mnist": "mnist", "fashion-mnist": "fashion", "cifar-10": "cifar10", "tiny-imagenet": "tinyimagenet"}          # tag -> name in the code
URL = "https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera"


def hls_counts():
    return {(r["design"], r["task"], r["profile"], r["bits"]): r for r in load("hls") if "iterations" in r}


def hls_clocks():
    """Iterations of the pipelined loops for one picture and starts of a pipeline, beside the clocks of the Verilog."""
    d, rows = hls_counts(), []
    for design, text, cases in (("serial", "one multiplier", [("mnist", "w25_r16", 8), ("cifar10", "w50_r16", 8)]), ("smart", "multi-mode engine", [("mnist", "w25_r16", 8), ("mnist", "w100_r32", 8), ("cifar10", "w100_r32", 8), ("tinyimagenet", "w100_r64", 8)]),
                                ("stream", "one circuit per layer", [("mnist", "w25_r32", 4), ("cifar10", "w25_r32", 4)])):
        for i, (t, n, b) in enumerate(cases):
            r, q = d[design, t, n, b], profile(t, n)
            rows.append([text if i == 0 else "", f"{NAMES[t]}, width {width(q)}, {q.size} × {q.size}", f"{r['iterations']:,}", f"{r['starts']:,}", f"{r['clocks']:,}"])
    return table(["design", "picture", "iterations in C++", "starts of a pipeline", "clocks in Verilog"], rows, ["---", "---", "---:", "---:", "---:"])


def summary(tag):
    p = R / tag / "summary.json"
    if not p.exists():
        raise Missing(f"{tag}/summary.json")
    return json.loads(p.read_text())


def runs(tag):
    with (R / tag / "implementations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert not any(int(r["different"]) for r in rows)
    return rows


def datasets(folder="../"):
    """Tag, badge, accuracy of the modes, and how much has been compared."""
    rows = []
    for tag, t in SETS.items():
        s, r = summary(tag), runs(tag)
        m, n = s["modes"], s["pictures"]
        right = lambda a: f"{100 * a['right'] / n:.2f}"
        rows.append([f"**[{NAMES[t]}]({folder}results/{tag}/README.md)**<br>[![{tag}]({URL}/actions/workflows/{tag}.yml/badge.svg?branch=main)]({URL}/actions/workflows/{tag}.yml?query=branch%3Amain)",
                     *(right(m[k]) for k in ("eco", "fast", "balanced", "accurate")), right(m["stream"]) if "stream" in m else "", f"{sum(int(q['sums']) for q in r):,}"])
    return table(["dataset,&nbsp;tag,&nbsp;last&nbsp;run", "`eco` %", "`fast` %", "`balanced` %", "`accurate` %", "`stream` %", "sums compared, all equal"], rows, ["---"] + ["---:"] * 6)


def datasets_front():
    return datasets("")


TABLES += [hls_clocks, datasets, datasets_front]


# ------------------------------------------------------------------ single numbers
def value(name):
    """v:accuracy cifar10 accurate, v:clocks mnist fast, v:ms ..., v:fps ..., v:build multi mhz, v:words rtl_random, v:sweep 8 16 2 3 all ..."""
    f = name.split()
    if f[0] in ("accuracy", "accuracy1"):
        n = MODES[f[1]].get(f[2], f[2])
        return pc(load(f"accuracy_{f[1]}")["profiles"][n]["top1"], 2 if f[0] == "accuracy" else 1)
    if f[0] in ("clocks", "ms", "fps"):
        c = clocks(f[1], MODES[f[1]].get(f[2], f[2]))
        return {"clocks": f"{c:,}", "ms": ms(c), "fps": f"{1e8 / c:,.0f}"}[f[0]]
    if f[0] == "build":
        v = load("overlay_build")[f[1]][f[2]]
        return f"{v:,.0f}" if f[2] != "seconds" else f"{v / 60:.0f}"
    if f[0] == "synth":                                                    # a block after synthesis: look-up tables, flip-flops, DSP slices
        v = load("synthesis")["blocks"].get(f[1])
        if not v:
            raise Missing(f"synthesis.json, {f[1]}")
        return f"{v['lut']:,}, {v['ff']:,}, {v['dsp']}"
    if f[0] == "sweep":                                                    # inputs, outputs, pixels, kernel rows, all modes or the narrowest one: percent faster than the design
        q = {(q["pi"], q["po"], q["px"], q["dr"]): q for q in load("design_space")["sweep"]}
        new, own = q[tuple(map(int, f[1:5]))], q[8, 16, 2, 1]
        return f"{100 * (new['speed'] if f[5] == 'all' else own['clocks']['mnist w25_r16'] / new['clocks']['mnist w25_r16']) - 100:.0f}"
    if f[0] == "live":                                                     # section, dataset, step, mode, position
        return f"{100 * load('live')[f[1]][f[2]][f[3].replace('_', ' ')][f[4]][int(f[5])]:.0f}"
    if f[0] == "search":                                                   # number of the rule; place, class or both; mean of all walls
        walls = list(load("live")["search"]["rules"].values())[int(f[1])]["walls"].values()
        return f"{100 * sum(w[('place', 'class', 'both').index(f[2])] for w in walls) / len(walls):.0f}"
    if f[0] == "accidents":
        return f"{sum(r['cases'] for c in load('faults').values() for r in c['rows']):,}"
    if f[0] == "shapes":
        n = load("rtl_shapes")["networks"]
        assert not any(r["different"] or r["clocks"] != r["predicted"] for r in n)
        return f"{len(n):,}" if f[1] == "networks" else f"{sum(r['words'] for r in n):,}"
    if f[0] == "changes":
        r = [r["result"] for r in load("mutants")["rows"] if r["result"] != "does not compile"]
        return str(len(r) if f[1] == "all" else r.count(f[1]))
    if f[0] == "known" and f[1] in ("tried", "noticed"):                   # weights of the counting network that were off by one
        return f"{load('synthetic_known')['planted']['weights'][f[1]]:,}"
    if f[0] == "known":                                                    # clocks: pictures whose clocks were counted, each profile has one value; numbers: compared with the truth
        d = load("synthetic_known")
        assert not any(r["different"] for r in d["rows"]) and all(lo == hi for _, lo, hi in d["clocks"].values())
        return f"{sum(n for n, _, _ in d['clocks'].values()):,}" if f[1] == "clocks" else f"{sum(r['numbers'] for r in d['rows']):,}"
    if f[0] == "observer":                                                 # best, promised; behind or factor and a mode: decibels, and the same as a ratio of contrasts
        d = load("synthetic_shapes")
        if f[1] in ("best", "promised"):
            return pc(d["standard"]["best"]["best, 32 pixels"]["accuracy" if f[1] == "best" else "promised"], 1)
        behind = d["contrast"][f[2] if f[2] != "16" else "best, 16 pixels"]["behind"]
        return f"{behind:.1f}" if f[1] == "behind" else f"{10 ** (behind / 20):.1f}"
    if f[0] == "stands":                                                   # network, mode, level, disturbance: right answers in percent. Rules of the adaptive mode as last, surer, both
        mode = {"last": "auto", "surer": "auto, the surer one", "both": "auto, both together"}.get(f[2], f[2])
        r = next(r for r in load("synthetic_disturbed")["rows"] if (r["network"], r["mode"], f"{r['level']:g}", r["disturbance"]) == (f[1], mode, f[3], " ".join(f[4:])))
        return pc(r["accuracy"], 0 if f[2] in MODES["mnist"] else 1)
    if f[0] == "empty":                                                    # network, mode, picture: what it says and how sure it claims to be
        name, sure = load("synthetic_disturbed")["nothing"][f[1]][" ".join(f[3:])][f[2]]
        return f"{name}, {100 * sure:.0f} %"
    if f[0] == "looks":                                                    # share of the pictures in percent; per look: share of the second looks
        d = load("synthetic_shapes")["standard"]["second looks"]
        k = " ".join(f[2:])
        share = 100 * d[k] / (d["asked"] if f[1] == "of" else 1)
        return f"{share:.0f}" if share >= 1 else f"{share:.1f}"
    if f[0] == "own":                                                      # photos per class, all, or lot (all, with an exam drawn by lot); mode: right answers in percent
        if f[1] == "expects":                                              # what the mode expects of itself, with all photos
            return pc(lessons(None, "own_exam", f[2]), 0)
        return pc(lessons(int(f[1]) if f[1].isdigit() else None, "right", f[2], together=f[1] != "lot"), 0)
    if f[0] == "layers":                                                   # photos per class, classifier or layers, mode: right answers in percent
        return pc(load("own_layers")[f[1]][f[2]][f[3]], 0)
    if f[0] == "gain":                                                     # photos per class, mode: points that all layers bring over the classifier alone
        r = load("own_layers")[f[1]]
        return pc(r["layers"][f[2]] - r["classifier"][f[2]], 0)
    if f[0] == "reproduced":                                               # sums, pictures or implementations of all datasets together
        r = [q for tag in SETS for q in (summary(tag), runs(tag))[1]]
        return f"{len({q['implementation'] for q in r}) if f[1] == 'implementations' else sum(int(q[f[1]]) for q in r):,}"
    if f[0] == "chain":                                                    # dataset; pace, alone, fps, products, lanes, accuracy, or how many times faster than the engine on the same profile
        if f[2] == "accuracy":
            return pc(load(f"accuracy_{f[1]}_stream")["profiles"]["w25_r32"]["top1"])
        c = chain(f[1])
        pace = c["clocks_per_picture"]
        return {"pace": f"{pace:,.0f}", "alone": f"{c['clocks_single']:,}", "fps": f"{round(1e8 / pace, -3):,.0f}", "products": str(c["products"]), "lanes": str(c["lanes"]),
                "times": f"{clocks(f[1], 'w25_r32') / pace:.1f}"}[f[2]]
    if f[0] == "hls":                                                      # the C++ engine and a CIFAR-10 picture in the mode accurate: iterations, starts, or the starts of its first version
        p = profile("cifar10", "w100_r32")
        if f[1:] == ["starts", "before"]:                                  # one per step of the window; one per pair of pixels and group of outputs; two per pair of the classifier
            wide = [(l.out_size, (l.size + 1) // 2 + 1 if l.stride == 1 else 2 * ((l.out_size + 1) // 2), (l.out_size + 1) // 2, -(-l.outputs // 16)) for l in p.layers()]
            return f"{2 + sum(rows * (steps + pairs * outputs) for rows, steps, pairs, outputs in wide) + 2 * wide[-1][0] * wide[-1][2]:,}"
        return f"{hls_counts()['smart', 'cifar10', 'w100_r32', 8][f[1]]:,}"
    if f[0] == "words":
        return f"{sum(r['words'] for r in load(f[1])):,}"
    raise KeyError(name)


def render(text, where, missing):
    for f in TABLES:
        start = f"<!-- table:{f.__name__} -->"
        if start in text:
            try:
                new = f()
            except Missing as e:
                missing.append(f"{where}: table {f.__name__} needs results/{e}")
                continue
            text = re.sub(re.escape(start) + r".*?<!-- end -->", lambda m: f"{start}\n{new}\n<!-- end -->", text, flags=re.S)

    def number(m):
        try:
            return f"<!-- v:{m[1]} -->{value(m[1])}<!-- /v -->"
        except Missing as e:
            missing.append(f"{where}: value {m[1]} needs results/{e}")
            return m[0]

    return re.sub(r"<!-- v:([^>]*?) -->.*?<!-- /v -->", number, text, flags=re.S)


def main():
    check, old, missing = "--check" in sys.argv, [], []
    for p in sorted([*ROOT.glob("*.md"), *ROOT.glob("*/*.md")]):
        if "build" in p.parts:
            continue
        text = p.read_text()
        new = render(text, p.relative_to(ROOT), missing)
        if new != text:
            old.append(str(p.relative_to(ROOT)))
            if not check:
                p.write_text(new)
    for m in missing:
        print(m)
    print(("out of date: " if check else "written: ") + (", ".join(old) or "none"))
    return check and bool(old or missing)


if __name__ == "__main__":
    sys.exit(main())
