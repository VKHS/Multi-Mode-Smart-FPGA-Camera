"""Diagrams of the version on the processor: the engine and its inner loop.

    python figures/scripts/diagrams_ps.py [name ...]
"""
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "ps" / "profile")]
from style import *


def ps_engine():
    c = Canvas(11, 5.3)
    c.text(0.3, 5.07, "The engine for the two cores: a layer is computed row by row, and the row between its two steps never leaves the cache", size=BASE + 1, ha="left")
    # input map
    g = 0.205

    def grid(x0, y0, n, title, sub, tint, hot=()):
        for r in range(n + 2):
            for q in range(n + 2):
                edge = r in (0, n + 1) or q in (0, n + 1)
                c.rect(x0 + q * g, y0 + (n + 1 - r) * g, g - 0.025, g - 0.025, "#dedede" if edge else hot[r] if r in hot else tint)
        c.text(x0 + (n + 2) * g / 2, y0 + (n + 2) * g + 0.32, title, bold=True)
        c.text(x0 + (n + 2) * g / 2, y0 + (n + 2) * g + 0.12, sub, color=SOFT)

    y0 = 2.15
    grid(0.4, y0, 8, "Input map", "with a border of zeros", "#f0edfc", {1: "#b9aaf2", 2: "#b9aaf2", 3: "#b9aaf2", 5: "#d9d2f8", 6: "#d9d2f8", 7: "#d9d2f8"})
    for i, (yy, name) in enumerate(((3.24, "core 1: rows 1 to 4"), (2.12, "core 2: rows 5 to 8"))):
        c.arrow([(2.5, yy + 0.4), (3.05, yy + 0.4)], color=PS, lw=1.8)
        c.frame(3.05, yy - 0.02, 4.95, 0.98, name, kind="ps", fill="#f8f6fe", size=TICK, dx=0.1, dy=0.07)
        c.block(3.2, yy + 0.1, 1.3, 0.6, "Depthwise", "8 channels", kind="dw", size=TICK, gap=0.165)
        c.block(4.9, yy + 0.1, 1.15, 0.6, "One row", "in the L1 cache", kind="mem", size=TICK, gap=0.165)
        c.block(6.45, yy + 0.1, 1.4, 0.6, "Pointwise", "2 pixels × 4 outputs", kind="pw", size=TICK, gap=0.165)
        c.arrow([(4.5, yy + 0.4), (4.9, yy + 0.4)], color=DW, lw=1.8)
        c.arrow([(6.05, yy + 0.4), (6.45, yy + 0.4)], color=DW, lw=1.8)
        c.arrow([(8.0, yy + 0.4), (8.55, yy + 0.4)], color=PW, lw=1.8)
    grid(8.65, y0, 8, "Output map", "input of the next layer", "#e4effc", {2: "#8fbdf2", 6: "#bcd7f7"})
    c.text(0.3, 1.45, "Five decisions", bold=True, ha="left")
    rows = ["A border of one pixel stands around every map, so no loop asks whether a window leaves the picture.",
            "Both steps of a layer follow each other row by row. The intermediate map is never stored, only one row of it per core.",
            "Two pixels and four outputs are computed together: a loaded weight is used twice, a loaded pixel four times.",
            "Activations are stored as x − 128, because the Cortex-A9 cannot multiply a signed by an unsigned byte. The offsets b contain the difference.",
            "Multiplier and shift of a channel become one number, so a single instruction (vqdmulh) does multiplication, shift and rounding."]
    for i, t in enumerate(rows):
        c.text(1.55, 1.45 - 0.24 * i, f"{i + 1}   {t}", ha="left")
    return c.save("ps_engine")


def neon():
    """The schedule of the pointwise loop: from the disassembly of the engine and the pipeline model (needs build/ps/dis.txt, made by experiments/ps_profile.py)."""
    import a9model

    code, names = a9model.read_disassembly(ROOT / "build" / "ps" / "dis.txt")
    pcs = [a for a in sorted(code) if "kernel_pointwise" in names.get(a, "")]
    last = next(a for a in pcs if code[a].startswith("bne"))
    first = int(code[last].split("\t")[1].split()[0], 16)
    trace = []
    clocks = a9model.schedule([code[a] for a in pcs if first <= a <= last], trace=trace)
    ops = [t for t in trace if t[0] == 5 and t[2] in ("neon", "nmem")]
    t0 = min(t[3] for t in ops)
    c = Canvas(11, 4.3)
    c.text(0.3, 4.07, f"The inner loop: 16 inputs, 2 pixels, 4 outputs. 128 products in {clocks:.0f} clocks, and no clock is empty", size=BASE + 1, ha="left")
    x0, u, rows = 1.95, 0.272, {"load": 3.1, "multiply": 2.62, "multiply, add": 2.14, "fold into 32 bit": 1.66}
    for name, y in rows.items():
        c.text(x0 - 0.12, y + 0.17, name, ha="right")
        c.rect(x0, y, 32 * u, 0.34, "#f4f4f4", zorder=1)
    shade = ["#0f4a96", "#2f77cf", "#74abe9", "#c3dbf7"]
    regs, loads = {}, 0
    order = []
    for _, text, unit, t, n in ops:
        op, args = text.split("\t")[0], text.split("\t")[1]
        x = x0 + (t - t0) * u
        if unit == "nmem":
            what = "x0" if "[r0]" in args else "x1" if "[r1]" in args else f"w{loads + 1}"
            if what[0] == "w":
                loads += 1
            c.rect(x, rows["load"], n * u - 0.02, 0.34, "#bdbdbd" if what[0] == "x" else shade[loads - 1])
            c.text(x + n * u / 2 - 0.01, rows["load"] + 0.17, what, color=INK if what[0] == "x" or loads > 2 else PAPER)
        else:
            acc = re.findall(r"q\d+", args)
            if op.startswith("vpadal"):
                f = regs.get(acc[1], 3)
                y = rows["fold into 32 bit"]
            else:
                if op.startswith("vmull"):
                    regs[acc[0]] = loads - 1
                f = regs[acc[0]]
                y = rows["multiply" if op.startswith("vmull") else "multiply, add"]
            c.rect(x, y, u - 0.02, 0.34, shade[f])
            order.append(f)
    for t in range(0, 33, 4):
        c.text(x0 + t * u, 1.5, str(t), color=FAINT)
    c.text(x0 - 0.12, 1.5, "clock", ha="right", color=FAINT)
    for f in range(4):
        c.rect(1.95 + 1.4 * f, 1.02, 0.24, 0.2, shade[f])
        c.text(2.28 + 1.4 * f, 1.12, f"output {f + 1}", ha="left")
    c.lines(0.3, 0.68, ["A result of the multiplier is ready after six clocks. Instead of waiting, the loop starts the next output; the last fold of a pass happens in the next pass (output 4 at clocks 9 and 10).",
                        "The NEON unit of the Cortex-A9 issues one instruction per clock. With 24 of 32 clocks for arithmetic and 8 for loads, four products per clock are the limit of this loop on one core."], ha="left", color=SOFT, gap=0.2)
    return c.save("neon")


FIGURES = [ps_engine, neon]

if __name__ == "__main__":
    names = sys.argv[1:]
    sys.exit(not all([f() for f in FIGURES if not names or f.__name__ in names]))
