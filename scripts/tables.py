"""Write the generated tables and numbers of the documents from the files in results/.

    python scripts/tables.py             # rewrites the documents in place
    python scripts/tables.py --check     # writes nothing; the exit status says whether a document is out of date

A block between <!-- table:name --> and <!-- end --> is replaced as a whole, a value between <!-- v:name --> and <!-- /v --> in place.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet.clocks import frame_clocks, serial_clocks
from camnet.nets import MODES, TASKS, Profile, profiles as all_profiles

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
        cut = c["pointwise"]["4"].get(n) if "pointwise" in c else None
        rows.append([f"`{mode}`: width {width(profile('cifar10', n))}, {profile('cifar10', n).size} × {profile('cifar10', n).size}", pc(a[n]["top1"]), "" if cut is None else pc(cut), pc(b[n]["top1"]), signed(100 * (b[n]["top1"] - a[n]["top1"]))])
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
def designs():
    b, st = load("overlay_build"), load("rtl_stream_trained")[0]["clocks_per_picture"]
    if not {"serial", "multi", "stream"} <= set(b):
        raise Missing("overlay_build.json, all three designs")
    use = lambda k: [b[d][k] for d in ("serial", "multi", "stream")]
    c25 = [serial_clocks(profile("mnist", "w25_r32")), clocks("mnist", "w25_r32"), st]
    c10 = [serial_clocks(profile("cifar10", "w100_r32")), clocks("cifar10", "w100_r32")]
    share = lambda v, n: f"{v:,.0f} ({100 * v / n:.0f} %)"
    rows = [["bitstream", "`smartcam_serial.bit`", "`smartcam.bit`", "`smartcam_stream.bit`"], ["products per clock", "1", "304", "368"], ["bits of weights, activations", "8 or 4, 8", "8 or 4, 8", "4, 4"],
            ["look-up tables, of 53,200", *[share(v, 53200) for v in use("lut")]], ["flip-flops, of 106,400", *[share(v, 106400) for v in use("ff")]], ["DSP slices, of 220", *[share(v, 220) for v in use("dsp")]],
            ["block memories, of 140", *[share(v, 140) for v in use("bram36")]], ["highest clock after routing", *[f"{v:.0f} MHz" for v in use("mhz")]],
            ["MNIST, width 0.25, per second at 100 MHz", *[f"{1e8 / c:,.0f}" for c in c25]], ["CIFAR-10, width 1, per second at 100 MHz", *[f"{1e8 / c:,.1f}" if c > 1e7 else f"{1e8 / c:,.0f}" for c in c10], "does not fit"],
            ["another mode", "next command", "next command", "another bitstream"], ["another network", "new tables", "new tables", "another bitstream"]]
    return table(["", "one multiplier", "multi-mode engine", "one circuit per layer"], rows, ["---", "---:", "---:", "---:"])


def timing():
    b = load("overlay_build")["multi"]
    rows = [[n, f"{p['lut_places']:,}", f"{p['ff']:,}", p["dsp"] or "", f"{p['bram36']:g}" if p["bram36"] else ""] for n, p in b["parts"].items()]
    return table([f"engine after routing, {b['mhz']:.0f} MHz", "table outputs used", "flip-flops", "DSP slices", "block memories"], rows, ["---", "---:", "---:", "---:", "---:"])


def overlays():
    b = load("overlay_build")
    names = {"multi": "smartcam.bit", "serial": "smartcam_serial.bit", "stream": "smartcam_stream.bit", "stream_fashion": "smartcam_stream_fashion.bit"}
    rows = [[f"`{f}`", f"{b[n]['lut']:,} ({100 * b[n]['lut'] / 53200:.0f} %)", f"{b[n]['ff']:,} ({100 * b[n]['ff'] / 106400:.0f} %)", f"{b[n]['dsp']} ({100 * b[n]['dsp'] / 220:.0f} %)", f"{b[n]['bram36']:g} ({100 * b[n]['bram36'] / 140:.0f} %)",
             f"{b[n]['mhz']:.0f} MHz", "100 MHz"] for n, f in names.items() if n in b]
    return table(["file", "look-up tables", "flip-flops", "DSP slices", "block memories", "possible clock", "clock used"], rows, ["---"] + ["---:"] * 6)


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
    for t in ("mnist", "fashion"):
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
    rows = [["PyTorch in training → integers", "accuracy on 10,000 pictures", "[`experiments/accuracy.py`](../experiments/accuracy.py)", "see [Section 4.4](04-training.md#44-rounding-in-the-loop)"],
            ["integers → processor engine, PC and ARM code", "every sum of the classes", "[`sim/test_ps.py`](../sim/test_ps.py)", "equal"],
            ["integers → multi-mode engine", "every word of every map", "[`sim/test_rtl.py`](../sim/test_rtl.py)", f"{words('rtl_random'):,} words equal"],
            ["the same with trained networks and test pictures", "every word of every map", "`sim/test_rtl.py --trained`", f"{words('rtl_trained'):,} words equal"],
            ["integers → one multiplier", "every word of every map", "`sim/test_rtl.py --serial`", f"{words('rtl_serial'):,} words equal"],
            ["integers → one circuit per layer", "every sum", "[`sim/test_stream.py`](../sim/test_stream.py)", f"{words('rtl_stream_random', 'sums') + words('rtl_stream_trained', 'sums'):,} sums equal"],
            ["integers → HLS C++", "every word of every map", "[`sim/test_hls.py`](../sim/test_hls.py)", f"{words('hls'):,} words equal"],
            ["driver + DMA + accelerator, three designs, fast and slow memory", "sums, clocks, registers", "[`sim/test_overlay.py`](../sim/test_overlay.py)", f"{over:,} sums equal"],
            ["the bits of the `.bit` files, read back into gates", "sums, clocks, registers", "[`sim/test_bitstream.py`](../sim/test_bitstream.py)", f"{sum(r['sums'] for d in load('bitstream').values() for r in d['rows']):,} sums equal"]]
    return table(["from → to", "compared", "script", "result"], rows)


def negative():
    d = load("negative")
    return table(["change in the tables of the chip", f"words that differ, of {d[0]['words']:,}"], [[r["change"], f"{r['different']:,}"] for r in d], ["---", "---:"])


def bitstream():
    d, rows = load("bitstream"), []
    for n in ("smartcam", "smartcam_serial", "smartcam_stream", "smartcam_stream_fashion"):
        if n not in d:
            raise Missing(f"bitstream.json, {n}")
        v, c = d[n], d[n]["cells"]
        rows.append([f"`{n}.bit`", f"{v['switches']:,}", f"{c['LUT']:,}", f"{c['flip-flop']:,}", c.get("DSP48E1", 0), f"{c.get('RAMB18', 0) / 2:g}", f"{sum(r['sums'] for r in v['rows']):,}", v["errors"]])
    return table(["file, read back", "switches that are closed", "look-up tables", "flip-flops", "DSP slices", "block memories", "sums compared", "errors in sums, clocks, bits"], rows, ["---"] + ["---:"] * 7)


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
    rows = [[v["what"], f"[`{n}`](../rtl)" if n not in ("cam_dma", "cam_regs") else f"[`{n}`](../overlay/rtl)", f"{v['lut']:,}", f"{v['ff']:,}", v["dsp"], f"{v['bram36']:g}"] for n, v in d["blocks"].items()]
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


TABLES = [profiles, training, sharing, bits, processor, designs, timing, overlays, switching, cascade, fourbit, checks, negative, bitstream, accuracy, speed, resources, expected, glance]


# ------------------------------------------------------------------ single numbers
def value(name):
    """v:accuracy cifar10 accurate, v:clocks mnist fast, v:ms ..., v:fps ..., v:build multi mhz, v:words rtl_random ..."""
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
