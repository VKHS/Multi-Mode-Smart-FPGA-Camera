"""Writes the pages of the datasets, results/<dataset>/README.md, and their overview, results/README.md, from the files beside them (reproduce.py makes those).

    python scripts/pages.py             # rewrites the pages
    python scripts/pages.py --check     # writes nothing; the exit status says whether a page is out of date
    python scripts/pages.py --absolute mnist        # prints a page with links that work anywhere, for a release or the page of a run
"""
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tables import table

R = ROOT / "results"
URL = "https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera"
MODES = ("eco", "fast", "balanced", "accurate", "stream")
TASKS = {"mnist": "mnist", "fashion-mnist": "fashion", "cifar-10": "cifar10", "tiny-imagenet": "tinyimagenet"}
ABOUT = {
    "mnist": "Handwritten digits, 28 × 28 grey pixels with a black border of two. The simplest of the four: a good place to start.",
    "fashion-mnist": "Clothes, 28 × 28 grey pixels with a black border of two. The same size as MNIST, but shirts look like coats.",
    "cifar-10": "Animals and vehicles, 32 × 32 pixels in colour: the first dataset with real photographs.",
    "tiny-imagenet": "Two hundred classes of ImageNet, 64 × 64 pixels in colour. The hardest of the four for networks of this size.",
}
CODE = [                                                                    # beginning of the name -> file
    ("Python, NumPy", "camnet/integers.py"), ("C++, ", "ps/engine.cpp"), ("Verilog, multi-mode engine", "rtl/cam_core.v"), ("Verilog, one multiplier", "rtl/cam_serial.v"),
    ("Verilog, one circuit per layer", "rtl/cam_stream.v"), ("HLS C++, multi-mode engine", "hls/smart_cam.cpp"), ("HLS C++, one multiplier", "hls/serial_cam.cpp"),
    ("HLS C++, one circuit per layer", "hls/stream_cam.cpp"), ("HLS C++ with AMD's ap_int, multi-mode engine", "hls/smart_cam.cpp"), ("HLS C++ with AMD's ap_int, one multiplier", "hls/serial_cam.cpp"),
    ("HLS C++ with AMD's ap_int, one circuit per layer", "hls/stream_cam.cpp"), ("driver, DMA, Verilog", "overlay/rtl/cam_pl.v"), ("driver, DMA, HLS C++", "tb/hls_block.sv"),
]


def interval(right, n, z=1.959964):
    """Wilson's 95 % interval of a proportion, in per cent."""
    p = right / n
    middle, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * (middle - half):.2f} to {100 * (middle + half):.2f}"


def badge(tag):
    return f"[![{tag}]({URL}/actions/workflows/{tag}.yml/badge.svg?branch=main)]({URL}/actions/workflows/{tag}.yml?query=branch%3Amain)"


def of(tag):
    folder = R / tag
    with (folder / "implementations.csv").open() as f:
        s, rows = json.loads((folder / "summary.json").read_text()), list(csv.DictReader(f))
    for r in rows:                                                          # the chain has no clock model: the number that the Verilog has given
        if r["implementation"] == "Verilog, one circuit per layer" and r["clocks"]:
            s["modes"]["stream"]["clocks"]["chain"] = int(r["clocks"])
    return s, rows


def accuracy(s):
    n, rows = s["pictures"], []
    top5 = s["classes"] > 10
    for mode in ("eco", "fast", "balanced", "accurate", "auto", "stream"):
        if mode == "auto":
            a, c = s["auto"], s["auto"]["clocks"]
            about, products = f"`fast`, and `accurate` for {100 * a['asked_twice'] / n:.0f} % of the pictures", ""
        elif mode in s["modes"]:
            a = s["modes"][mode]
            c = a["clocks"].get("engine") or a["clocks"].get("chain")
            bits = f", {a['bits_of_activations']} bits" if a["bits_of_activations"] != 8 else ""
            about, products = f"width {a['width']:g}, {a['input']}&nbsp;×&nbsp;{a['input']}{bits}", f"{a['macs'] / 1e6:.2f} M"
        else:
            continue
        row = [f"`{mode}`", about, products, f"{a['right']:,}", f"**{100 * a['right'] / n:.2f}**", interval(a["right"], n)]
        rows.append(row + ([f"{100 * a['right_in_top5'] / n:.2f}" if "right_in_top5" in a else ""] if top5 else []) + [f"{c:,}" if c else "", f"{1e8 / c:,.0f}" if c else ""])
    return table(["mode", "network", "products", f"right, of {n:,}", "right, %", "95 % interval"] + (["in the first five, %"] if top5 else []) + ["clocks per picture", "per second at 100 MHz"], rows,
                 ["---", "---"] + ["---:"] * (6 + top5))


def matrix(rows, side, modes, up="../../"):
    out = {}
    for r in rows:
        if r["side"] == side:
            out.setdefault(r["implementation"], {})[r["mode"]] = r
    lines = []
    for name, cells in out.items():
        file = next(f for start, f in CODE if name.startswith(start))
        lines.append([name.replace("QEMU", "[QEMU](https://www.qemu.org)"), f"[`{file}`]({up}{file})",
                      *("" if m not in cells else f"{int(cells[m]['pictures']):,}" if cells[m]["different"] == "0" else f"**{cells[m]['different']} sums differ**" for m in modes)])
    return table(["implementation", "code", *(f"`{m}`" for m in modes)], lines, ["---", "---"] + ["---:"] * len(modes))


def clocks(s, modes):
    rows = []
    for key, text, file in (("engine", "multi-mode engine", "rtl/cam_core.v"), ("one_multiplier", "one multiplier", "rtl/cam_serial.v"), ("chain", "one circuit per layer", "rtl/cam_stream.v")):
        cells = [s["modes"][m]["clocks"].get(key) for m in modes]
        if any(cells):
            rows.append([f"[{text}](../../{file})", *(f"{c:,}<br>{1e8 / c:,.0f} per second" if c else "" for c in cells)])
    return table(["design", *(f"`{m}`" for m in modes)], rows, ["---"] + ["---:"] * len(modes))


def gates(task):
    rows = []
    for name, d in json.loads((R / "bitstream.json").read_text()).items():
        mine = [r for r in d["rows"] if r["task"] == task]
        if mine:
            rows.append([f"[`{name}.bit`](../../overlay)", d["kind"], ", ".join(f"`{r['mode'] if r['mode'] != 'only' else 'stream'}`" for r in mine), f"{sum(r['sums'] for r in mine):,}", sum(r["different"] for r in mine)])
    return table(["file", "design", "modes", "sums compared", "differ"], rows, ["---", "---", "---", "---:", "---:"]) if rows else ""


def lessons(task):
    rows = []
    for name in (task, f"{task}_stream"):
        p = R / f"training_{name}.json"
        if p.exists():
            t = json.loads(p.read_text())
            a, epochs = t["settings"], {k: sum(1 for r in t["log"] if r["phase"] == k) for k in ("float", "integers")}
            command = f"train/train.py {task}" + "".join(f" --{k} {v}" for k, v in (("only", " ".join(a["only"]) if a.get("only") else None), ("bits", a["bits"] if a["bits"] != 8 else None)) if v)
            command += (" --everything" if a.get("everything") else "") + f" --epochs {epochs['float']} --quantised {epochs['integers']}" + (f" --lr-quantised {a['lr_quantised']}" if a["lr_quantised"] != 0.01 else "")
            command += f" --others {a['others']}" if a["others"] != 2 else ""
            command += f" --tag {a['tag']}" if a.get("tag") else ""
            rows.append([f"[`weights/{name}.npz`](../../weights)", f"{epochs['float']} epochs in floating point, {epochs['integers']} with rounding", f"`{command}`", f"[`training_{name}.json`](../training_{name}.json)"])
    return table(["network", "training", "command", "course"], rows)


def page(tag):
    s, rows = of(tag)
    task = TASKS[tag]
    modes = [m for m in MODES if m in s["modes"]]
    total, places = sum(int(r["sums"]) for r in rows), len({r["implementation"] for r in rows})
    assert not any(int(r["different"]) for r in rows)
    chain = "stream" in modes
    sides = {k: matrix(rows, k, modes) for k in ("PS", "PL", "PS + PL")}
    small = [r for r in rows if int(r["pictures"]) < s["pictures"]]
    files = [["[`predictions.csv`](predictions.csv)", f"all {s['pictures']:,} test pictures: label, answer and confidence of every mode"],
             ["[`classes.csv`](classes.csv)", "every class: right answers, and how often the class was the answer"],
             *([["[`confusion.csv`](confusion.csv)", "which class was taken for which, for every mode"]] if (R / tag / "confusion.csv").exists() else []),
             ["[`layers.csv`](layers.csv)", "every layer: sizes, products, clocks, and the SHA-256 of its map for the first test picture. Whoever writes another version can find the first layer that differs"],
             ["[`implementations.csv`](implementations.csv)", "the tables above, with the number of right answers and the clocks of each run"],
             ["[`summary.json`](summary.json)", "SHA-256 of the test pictures, of the weights, and of all sums of each mode"]]
    text = f"""<!-- Written by scripts/pages.py. Do not edit. -->
# {s['dataset']}: every implementation, all test pictures

{badge(tag)} &nbsp; tag `{tag}` &nbsp;·&nbsp; [all datasets](../README.md) &nbsp;·&nbsp; [how to repeat it](../../docs/19-reproduce.md)

{ABOUT[tag]} The numbers on this page belong to the {s['pictures']:,} test pictures, which no training has seen.

```bash
python reproduce.py {tag}        # runs all of this again and compares, byte for byte
```

![{s['dataset']}: pictures and answers, confusions, accuracy against speed](../../figures/results/dataset_{task}.png)

## Accuracy

{accuracy(s)}

{'`auto` asks `fast` first, and `accurate` as well when the confidence stays below 0.8. ' if 'auto' in s else ''}{'`stream` is the design with one circuit per layer; its network has four bits everywhere and was trained on its own.' if chain else 'There is no `stream` here: the design with one circuit per layer has room for small networks only, and two hundred classes need a large one.'}

## The same integers everywhere

The tables say how many test pictures an implementation has worked on. For every one of them the sums of all {s['classes']} classes are equal to the reference, so the answers are, too:
**{places} implementations, {total:,} sums compared, 0 differ.**

### On the processor (PS)

{sides['PS']}

### In the logic (PL)

{sides['PL']}

The Verilog is simulated with Verilator, clock by clock. The C++ for Vitis HLS runs as C simulation, once with plain integers and once with AMD's own `ap_int`; no synthesis report of it exists yet ([`hls/`](../../hls/README.md)).

### Both together (PS + PL)

The [program of the board](../../pynq/smartcam.py) sends the pictures through registers, DRAM and DMA of a simulated PYNQ-Z2, with each of the accelerators behind it:

{sides['PS + PL']}
{f'''
{'Fewer pictures than ' + format(s['pictures'], ',') + ' in a cell mean that a slower simulation stopped there on purpose; they are the first ones of the test set.' if small else ''}
''' if small else ''}
### The bits in the files

The switches in the bitstreams, read back into gates and simulated with the same driver ([Section 12.4](../../docs/12-verification.md#124-the-bits-themselves)):

{gates(task) or 'The bitstreams were tried with the other datasets; the circuit is the same, only the tables change.'}

## Clocks per picture

{clocks(s, modes)}

At 100 MHz, the clock of all overlays in [`overlay/`](../../overlay/README.md).

## Files

{table(['file', 'content'], files)}

The [artifacts of the last run]({URL}/actions/workflows/{tag}.yml?query=branch%3Amain) hold the same files, made anew on GitHub's processors, with everything that belongs to {s['dataset']} in one folder: networks, sources, test bench, bitstreams, and the sums of all pictures.

## Training

{lessons(task)}

A training gives slightly different weights on another machine, because floating-point sums depend on their order. Everything behind the weights is made of integers and gives the same bits everywhere.
"""
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def overview():
    done = [t for t in TASKS if (R / t / "summary.json").exists()]
    rows, more = [], []
    for tag in done:
        s, r = of(tag)
        n, m = s["pictures"], s["modes"]
        pc = lambda a: f"{100 * a['right'] / n:.2f}"
        rows.append([f"**[{s['dataset']}]({tag}/README.md)**<br>{badge(tag)}", *(pc(m[k]) for k in ("eco", "fast", "balanced", "accurate")), pc(s["auto"]), pc(m["stream"]) if "stream" in m else ""])
        more.append([f"[{s['dataset']}]({tag}/README.md)", len({q["implementation"] for q in r}), f"{sum(int(q['pictures']) for q in r):,}", f"{sum(int(q['sums']) for q in r):,}", sum(int(q["different"]) for q in r)])
    return f"""<!-- Written by scripts/pages.py. Do not edit. -->
# Results

## By dataset

Every dataset has a folder with a page of its own: accuracy, every single answer, confusions, clocks, and how many pictures each implementation has computed.

{table(['dataset,&nbsp;tag,&nbsp;last&nbsp;run', '`eco` %', '`fast` %', '`balanced` %', '`accurate` %', '`auto` %', '`stream` %'], rows, ['---'] + ['---:'] * 6)}

Right answers in per cent, of {of(done[0])[0]['pictures']:,} test pictures each, with the integers that the logic computes. The same integers come out of all implementations, in Python, C++, Verilog and HLS C++:

{table(['dataset', 'implementations', 'pictures computed', 'sums compared', 'differ'], more, ['---'] + ['---:'] * 4)}

`python reproduce.py <dataset>` repeats a page: [Chapter 19](../docs/19-reproduce.md).

## The other files

| files | from | shown in |
|---|---|---|
| `accuracy_*.json`, `training_*.json` | [`experiments/accuracy.py`](../experiments/accuracy.py), [`train/`](../train/README.md) | Chapters 4, 5, 13 |
| `cascade_*.json`, `bits_*.json`, `pruning_*.json`, `design_space.json`, `reconfiguration.json` | [`experiments/`](../experiments/README.md) | Chapters 3, 5, 8, 9 |
| `ps_profile.json` | [`experiments/ps_profile.py`](../experiments/ps_profile.py) | Chapter 6 |
| `rtl_*.json`, `hls.json`, `overlay.json`, `faults.json`, `negative.json`, `mutants.json` | [`sim/`](../sim/README.md) | Chapters 12, 15 |
| `synthesis.json`, `overlay_build.json`, `overlay_seeds.json`, `overlay_cells_*.npz`, `bitstream.json` | [`syn/`](../syn), [`overlay/`](../overlay/README.md) | Chapters 8, 10, 12 |
| `synthetic_*`, `accuracy_shapes.json` | [`experiments/synthetic.py`](../experiments/synthetic.py), [`sim/test_known.py`](../sim/test_known.py) | Chapter 16 |
| `demos.json`, `live.json`, `own_*.json` | [`demo/`](../demo/README.md), [`experiments/`](../experiments/README.md) | Chapters 15, 17 |
| `amd/` | [`scripts/amd.sh`](../scripts/amd.sh), reports of Vitis HLS and Vivado | nobody has run it yet |
"""


def absolute(tag, text):
    """The page with complete addresses. Pictures come from the raw files."""
    def full(m):
        path = os.path.normpath(f"results/{tag}/{m[2]}")
        return f"{m[1]}{URL}/{'raw' if m[1].startswith('!') else 'blob'}/main/{path}"

    return re.sub(r"(!?\[[^\]]*\]\()(?!https?:|#)([^)\s]+)", full, text.split("\n", 1)[1])


def main():
    if "--absolute" in sys.argv:
        tag = sys.argv[sys.argv.index("--absolute") + 1]
        print(absolute(tag, page(tag)))
        return 0
    old, check = [], "--check" in sys.argv
    pages = {R / t / "README.md": page(t) for t in TASKS if (R / t / "summary.json").exists()}
    if pages:
        pages[R / "README.md"] = overview()
    for path, text in pages.items():
        if not path.exists() or path.read_text() != text:
            old.append(str(path.relative_to(ROOT)))
            if not check:
                path.write_text(text)
    print("out of date:" if check and old else "written:" if old else "all pages are current", " ".join(old))
    return bool(check and old)


if __name__ == "__main__":
    sys.exit(main())
