"""Diagrams of the method: shared weights, the three designs side by side, the words of the stream, the adaptive mode, the chain of checks.

    python figures/scripts/diagrams_flow.py [name ...]
"""
import sys
from fractions import Fraction
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from style import *

from camnet.clocks import frame_clocks, serial_clocks
from camnet.nets import MODES, Profile

SHADE = ["#0f4a96", "#2f77cf", "#74abe9", "#c3dbf7"]                           # width 0.25 to 1


def supernet():
    c = Canvas(11, 5.1)
    c.text(0.3, 4.87, "One set of weights, many networks: what the profiles share and what each keeps for itself", size=BASE + 1, ha="left")
    c.text(0.3, 4.45, "a   Pointwise weights of one layer", bold=True, ha="left", size=NOTE)
    x0, y0, S = 0.75, 1.75, 2.2
    for k, w in enumerate((1, 0.75, 0.5, 0.25)):
        c.rect(x0, y0 + S * (1 - w), S * w, S * w, SHADE[3 - k], zorder=2 + k)
        c.text(x0 + S * w - 0.08, y0 + S * (1 - w) + 0.12, {1: "1", 0.75: "0.75", 0.5: "0.5", 0.25: "0.25"}[w], ha="right", color=INK if k < 2 else PAPER, zorder=9)
    c.text(x0 + S / 2, y0 + S + 0.15, "inputs", color=SOFT)
    c.text(x0 - 0.15, y0 + S / 2, "outputs", color=SOFT, rotation=90)
    c.lines(0.3, 1.45, ["A narrow profile reads the upper left part", "of every matrix. Four widths cost no more", "memory than the widest one."], ha="left", color=SOFT, gap=0.19)
    # b
    c.text(3.75, 4.45, "b   Constants of one layer", bold=True, ha="left", size=NOTE)
    for k, (w, n) in enumerate((("1", 16), ("0.75", 12), ("0.5", 8), ("0.25", 4))):
        y = 3.6 - 0.48 * k
        for j in range(n):
            c.rect(3.85 + j * 0.155, y, 0.135, 0.3, SHADE[3 - k])
        c.text(3.85 + n * 0.155 + 0.08, y + 0.15, f"width {w}", ha="left")
    c.lines(3.75, 1.45, ["Offset, multiplier and shift of every channel", "exist once per profile. A wide network sums more", "inputs, so its values lie elsewhere."], ha="left", color=SOFT, gap=0.19)
    # c
    c.text(7.45, 4.45, "c   One training step", bold=True, ha="left", size=NOTE)
    c.block(7.5, 3.72, 1.35, 0.5, "Pictures", kind="mem", size=TICK, bold=False)
    c.block(7.5, 2.75, 1.35, 0.6, "Largest", "width 1, full size", kind="pw", size=TICK, gap=0.165)
    c.block(9.35, 2.75, 1.35, 0.6, "Smallest", "width 0.25", kind="pw", size=TICK, gap=0.165)
    c.block(9.35, 1.95, 1.35, 0.6, "Two others", "at random", kind="pw", size=TICK, gap=0.165)
    c.block(7.5, 1.95, 1.35, 0.5, "Labels", kind="mem", size=TICK, bold=False)
    c.arrow([(8.17, 3.72), (8.17, 3.35)])
    c.arrow([(8.85, 3.97), (10.02, 3.97), (10.02, 3.35)])
    c.arrow([(8.17, 2.45), (8.17, 2.75)])
    c.arrow([(8.85, 3.05), (9.35, 3.05)], color=PW, lw=1.8)
    c.arrow([(9.1, 3.05), (9.1, 2.25), (9.35, 2.25)], color=PW, lw=1.8)
    c.text(9.1, 3.42, "its answers")
    c.lines(7.45, 1.45, ["The largest network learns from the labels, the", "others imitate it. All gradients meet in the same", "weights, and one step of the optimiser follows."], ha="left", color=SOFT, gap=0.19)
    wide, small = Profile("cifar10", 1.0, 32), Profile("cifar10", 0.25, 32)
    n = [sum(l.inputs + l.outputs for l in p.layers()) for p in (wide, small)]
    c.text(0.3, 0.45, f"CIFAR-10: the chip stores {wide.parameters:,} weights of 8 bit once, and for every mode 48 bit per channel: {n[0]:,} channels at width 1, {n[1]:,} at width 0.25.", ha="left")
    return c.save("supernet")


def strategies():
    c = Canvas(11, 6.0)
    c.text(0.3, 5.77, "Three ways into the logic, on the same chip and with the same driver", size=BASE + 1, ha="left")
    p = Profile("mnist", 0.25, 32)
    W, X = 3.35, (0.3, 3.82, 7.34)
    heads = (("a   One multiplier", "the loop nest of a program, in logic"), ("b   One large engine", "layer after layer on the same array"), ("c   One circuit per layer", "all layers at the same time"))
    for x, (a, b) in zip(X, heads):
        c.frame(x, 0.35, W, 5.1, "", kind="pl", fill="#f7fcfa")
        c.text(x + 0.15, 5.22, a, bold=True, ha="left", size=NOTE)
        c.text(x + 0.15, 4.98, b, ha="left", color=SOFT)
    # a
    x = X[0]
    c.block(x + 0.2, 4.1, 1.3, 0.55, "Maps", kind="mem", size=TICK)
    c.block(x + 1.85, 4.1, 1.3, 0.55, "Weights", kind="mem", size=TICK)
    c.block(x + 1.35, 3.2, 0.65, 0.5, "×", kind="hot", size=BASE + 1)
    c.block(x + 1.35, 2.5, 0.65, 0.42, "+", kind="pl", size=BASE + 1)
    c.arrow([(x + 0.85, 4.1), (x + 0.85, 3.45), (x + 1.35, 3.45)])
    c.arrow([(x + 2.5, 4.1), (x + 2.5, 3.45), (x + 2.0, 3.45)])
    c.arrow([(x + 1.67, 3.2), (x + 1.67, 2.92)])
    c.arrow([(x + 1.35, 2.71), (x + 0.4, 2.71), (x + 0.4, 4.1)])
    # b
    x = X[1]
    c.block(x + 0.2, 4.1, 1.3, 0.55, "Maps", kind="mem", size=TICK)
    c.block(x + 1.85, 4.1, 1.3, 0.55, "Weights", kind="mem", size=TICK)
    for i in range(16):
        for j in range(8):
            c.rect(x + 1.27 + i * 0.115, 2.62 + j * 0.115, 0.1, 0.1, PW)
    for i in range(3):
        for j in range(8):
            c.rect(x + 0.45 + i * 0.115, 2.62 + j * 0.115, 0.1, 0.1, DW)
    c.arrow([(x + 0.62, 4.1), (x + 0.62, 3.58)], color=DW, lw=2)
    c.arrow([(x + 2.5, 4.1), (x + 2.5, 3.58)], color=PW, lw=2)
    c.arrow([(x + 0.82, 3.07), (x + 1.25, 3.07)], color=DW, lw=2)
    c.arrow([(x + 2.2, 2.6), (x + 2.2, 2.45), (x + 0.1, 2.45), (x + 0.1, 4.37), (x + 0.2, 4.37)], color=PW, lw=1.6)
    # c
    x = X[2]
    from camnet.streaming import folding

    n = 6
    for i, (dw, pe, si) in enumerate(folding(p, 1089)):
        xx = x + 0.2 + i * 0.505
        for k in range(max(1, 9 * dw // 6)):
            c.rect(xx + (k % 4) * 0.095, 4.45 - (k // 4) * 0.095, 0.08, 0.08, DW)
        m = pe * si // 4
        for k in range(m):
            c.rect(xx + (k % 4) * 0.095, 3.55 - (k // 4) * 0.095, 0.08, 0.08, PW)
        c.text(xx + 0.19, 2.75, str(i + 1), color=SOFT)
        if i < n - 1:
            c.arrow([(xx + 0.385, 3.98), (xx + 0.5, 3.98)], color=PL, lw=1.6)
    c.text(x + W / 2, 2.5, "layer", color=SOFT)
    # numbers
    clocks = [serial_clocks(p), frame_clocks(p)[0], load("rtl_stream_trained")[0]["clocks_per_picture"]]
    rows = [("products per clock", ["1", "304", "368"]), ("bits of weights, activations", ["8 or 4, 8", "8 or 4, 8", "4, 4"]), ("clocks, MNIST, width 0.25", [f"{v:,.0f}" for v in clocks]), ("pictures per second", [f"{1e8 / v:,.0f}" for v in clocks]),
            ("another mode", ["next command", "next command", "another bitstream"]), ("another network", ["tables, 0.4 ms", "tables, 0.4 ms", "another bitstream"])]
    for i, (name, v) in enumerate(rows):
        y = 2.1 - i * 0.28
        for k, xx in enumerate(X):
            c.text(xx + 0.15, y, name, ha="left", color=SOFT)
            c.text(xx + W - 0.15, y, v[k], ha="right", bold=i in (2, 3))
    return c.save("strategies")


def words():
    """The fields of the commands."""
    c = Canvas(11, 5.9)
    c.text(0.3, 5.67, "Everything the engine needs to know about a layer fits four words", size=BASE + 1, ha="left")
    x0, W = 1.35, 9.35
    u = W / 64
    kinds = {"op": "#191919", "flag": "#fbd9c6", "size": "#c3dbf7", "addr": "#dcf5ef", "free": "#f4f4f4"}

    def word(y, name, fields, sub=""):
        c.text(0.3, y + 0.17, name, ha="left", bold=True)
        c.rect(x0, y, W, 0.34, kinds["free"])
        for hi, lo, t, k in fields:
            x = x0 + (63 - hi) * u
            w = (hi - lo + 1) * u
            c.rect(x, y, w - 0.015, 0.34, kinds[k])
            if t:
                c.text(x + w / 2, y + 0.17, t, color=PAPER if k == "op" else INK)
        for b in sorted({f[0] for f in fields}):
            c.text(x0 + (63 - b) * u + 0.01, y + 0.43, str(b), color=FAINT, ha="left") if b not in (3, 11) or name == "" else None

    word(4.85, "RUN", [(52, 45, "rows in", "size"), (44, 37, "pairs in", "size"), (36, 29, "rows out", "size"), (28, 21, "steps", "size"), (20, 17, "go", "size"), (16, 12, "gi", "size"), (11, 4, "8 flags", "flag"), (3, 0, "3", "op")])
    word(4.12, "word 2", [(63, 48, "first class", "size"), (47, 32, "words per input row", "addr"), (31, 16, "address of the result", "addr"), (15, 0, "address of the input", "addr")])
    word(3.39, "word 3", [(47, 32, "depthwise weights", "addr"), (31, 16, "rows per output group", "addr"), (15, 0, "pointwise weights", "addr")])
    word(2.66, "word 4", [(47, 32, "pairs of pixels out", "size"), (31, 16, "depthwise constants", "addr"), (15, 0, "pointwise constants", "addr")])
    word(1.93, "LOAD", [(55, 32, "words that follow", "size"), (31, 16, "first row of the table", "addr"), (5, 4, "", "flag"), (3, 0, "1", "op")])
    word(1.2, "IMAGE", [(47, 32, "memory words of the picture", "size"), (31, 16, "address in the feature memory", "addr"), (5, 4, "", "flag"), (3, 0, "2", "op")])
    c.text(0.3, 0.78, "Flags of RUN, from bit 4: depthwise step, stride 2, first layer (all groups read the same eight channels), sum for the classes, four-bit weights, odd width, depthwise only, half a group of outputs.", ha="left")
    c.lines(0.3, 0.5, ["gi, go: groups of 8 inputs and of 16 outputs, minus one. READ (4) sends a map back, for tests. END (5) returns the best class and the number of clocks.",
                       "Width, resolution, bits and number of layers are nothing but numbers in these fields: that is the whole reconfiguration."], ha="left", color=SOFT, gap=0.2)
    return c.save("words")


def adaptive():
    c = Canvas(11, 3.1)
    c.text(0.3, 2.87, "The adaptive mode: the fast network answers, the accurate one is asked when the fast one is not sure", size=BASE + 1, ha="left")
    y, h = 1.15, 0.9
    c.block(0.3, y, 1.25, h, "Frame", "cut, scale", kind="ps")
    c.block(2.15, y, 1.6, h, "fast", "a small profile", kind="mode", lw=1.6)
    c.ax.add_patch(plt.Polygon([(4.55, y + h / 2), (5.45, y + h + 0.12), (6.35, y + h / 2), (5.45, y - 0.12)], closed=True, fc=PAPER, ec="#a5a5a5", lw=1.2, zorder=3))
    c.lines(5.45, y + h / 2 + 0.09, ["confidence", "≥ limit?"], gap=0.18)
    c.block(7.15, y, 1.6, h, "accurate", "the largest profile", kind="mode", lw=1.6, fill="#eed3e0")
    c.block(9.6, y, 1.1, h, "Class", kind="ps")
    for a, b in ((1.55, 2.15), (3.75, 4.55), (6.35, 7.15), (8.75, 9.6)):
        c.arrow([(a, y + h / 2), (b, y + h / 2)], color=PL if a not in (1.55,) else PS, lw=1.8)
    c.text(6.72, y + h / 2 + 0.14, "no")
    c.arrow([(5.45, y + h + 0.12), (5.45, 2.48), (10.15, 2.48), (10.15, y + h)], color=PL, lw=1.8)
    c.text(5.62, 2.3, "yes", ha="left")
    c.lines(0.3, 0.62, ["Confidence: the largest value of the softmax over the sums that the chip returns. The processor computes it and starts the second transfer at once.",
                        "Nothing is reloaded between the two stages, so the mean cost of a picture is: clocks of fast + share of doubtful pictures × clocks of accurate."], ha="left", color=SOFT, gap=0.2)
    return c.save("adaptive")


def checks():
    """Who is compared with whom."""
    c = Canvas(11, 4.95)
    c.text(0.3, 4.72, "From the trained network to the bits in the chip: every step is compared with the one before, number by number", size=BASE + 1, ha="left")
    y, h = 2.85, 1.0
    chain = [(0.3, 1.55, "PyTorch", "training with\nrounding in\nthe loop", "mem"), (2.35, 1.75, "NumPy reference", "camnet/integers.py:\nthe definition of\nevery number", "mem"), (4.65, 1.7, "Verilog", "three designs;\nevery word of\nevery layer", "pl"),
             (6.9, 1.7, "Overlay", "Verilog + DMA +\nregisters, with the\nPython driver", "pl"), (9.15, 1.55, "Bitstream", "read back into\ngates, the same\ndriver", "pl")]
    for x, w, a, b, k in chain:
        c.block(x, y, w, h, a, b, kind=k)
    labels = ["accuracy on the\ntest set", "all sums,\nall maps", "all sums,\nbus protocol", "all sums,\nsame clocks"]
    for (x, w, *_), (x2, *_), t in zip(chain, chain[1:], labels):
        c.arrow([(x + w, y + h / 2), (x2, y + h / 2)], color=PL, lw=1.8, both=True)
        c.lines((x + w + x2) / 2, y + h + 0.38, t.split("\n"), color=SOFT, gap=0.18)
    side = [(1.3, "Processor engine", "C++ and NEON, on the PC\nand as ARM code in QEMU", "ps"), (3.9, "HLS C++", "native, and with numbers\nthat check their width", "pl"), (6.5, "Clock model", "camnet/clocks.py: the same\nclocks as the Verilog", "mem"), (9.1, "PYNQ", "its parsers read the .hwh:\naddresses, registers, clock", "mem")]
    for i, (x, a, b, k) in enumerate(side):
        c.block(x - 0.95, 1.05, 2.3, 0.85, a, b, kind=k)
    c.arrow([(1.5, 1.9), (1.5, 2.37), (3.0, 2.37), (3.0, y)], color=PS, lw=1.6, both=True)
    c.arrow([(4.1, 1.9), (4.1, 2.37), (3.45, 2.37), (3.45, y)], color=PL, lw=1.6, both=True)
    c.arrow([(6.5, 1.9), (6.5, 2.37), (5.5, 2.37), (5.5, y)], color=SOFT, lw=1.6, both=True)
    c.arrow([(9.9, 1.9), (9.9, y)], color=SOFT, lw=1.6)
    c.lines(0.3, 0.62, ["Equal means equal: the comparison is of integers, without a tolerance. What no simulation here can show is the board itself: voltage, temperature, the DDR3 controller,",
                        "the caches of the processor. The first notebook repeats the comparison there."], ha="left", color=SOFT, gap=0.2)
    return c.save("checks")


def tables():
    """What the four tables of the engine hold when three networks with twelve modes live in the chip."""
    from camnet.nets import MODES, Profile
    from camnet.program import CONSTANT_ROWS, DW_ROWS, PI, PO, PW_ROWS, choose_guests

    tasks = ["mnist", "fashion", "cifar10"]
    up = lambda a, b: -(-a // b)
    biggest = {t: Profile(t, 1.0, 32).layers() for t in tasks}
    pw = {t: sum(up(l.outputs, PO) * up(l.inputs, PI) for l in ls) + up(10, PO) * up(ls[-1].outputs, PI) for t, ls in biggest.items()}
    dw = {t: sum(3 * up(l.inputs, PI) for l in ls) for t, ls in biggest.items()}
    wanted = []
    for t in tasks:
        for m, n in MODES[t].items():
            w, r = n[1:].split("_r")
            p = Profile(t, int(w) / 100, int(r))
            ls = p.layers()
            wanted.append((t, m, sum(l.outputs for l in ls) // 8 + 2, sum(l.inputs for l in ls) // 8, p.macs))
    guests = choose_guests([(a, b, Fraction(a + b, macs)) for _, _, a, b, macs in wanted])
    c = Canvas(11, 5.1)
    c.text(0.3, 4.85, "The tables of the chip with three networks and twelve modes: weights once per network, constants once per mode", size=BASE + 1, ha="left")
    left, width = 2.75, 7.95
    shade = {"mnist": "#c5dbf7", "fashion": "#75abea", "cifar10": PW}
    ink = {"mnist": INK, "fashion": INK, "cifar10": PAPER}

    def bar(y, name, sub, rows, parts):
        c.text(0.3, y + 0.3, name, size=NOTE, bold=True, ha="left")
        c.text(0.3, y + 0.1, sub, color=SOFT, ha="left")
        c.rect(left, y, width, 0.4, "#efefef")
        x = left
        for n, color, text, tcolor in parts:
            w = width * n / rows
            c.rect(x + 0.01, y, w - 0.02, 0.4, color)
            if text:
                c.text(x + w / 2, y + 0.2, text, color=tcolor)
            x += w
        used = sum(p[0] for p in parts)
        c.text(left + width, y + 0.53, f"{used:,} of {rows:,} rows", color=SOFT, ha="right")

    bar(3.75, "Pointwise weights", "128 × 8 bit per row", PW_ROWS, [(pw[t], shade[t], TITLES[t] if t == "cifar10" else {"mnist": "M", "fashion": "F"}[t], ink[t]) for t in tasks])
    bar(2.85, "Depthwise weights", "24 × 8 bit per row", DW_ROWS, [(dw[t], shade[t], {"mnist": "M", "fashion": "F", "cifar10": "C"}[t], ink[t]) for t in tasks])
    for k, (y, name) in enumerate(((1.95, "Pointwise constants"), (1.05, "Depthwise constants"))):
        parts = [(row[2 + k], MODE[row[1]], "", PAPER) for i, row in enumerate(wanted) if i not in guests]
        parts.append((max(wanted[i][2 + k] for i in guests), "#ffffff", "guest", INK))
        bar(y, name, "8 × 48 bit per row", CONSTANT_ROWS, parts)
        x = left + width * sum(p[0] for p in parts[:-1]) / CONSTANT_ROWS
        c.rect(x + 0.01, y, width * parts[-1][0] / CONSTANT_ROWS - 0.02, 0.4, "none", ec=SOFT, lw=1, ls=(0, (3, 2)))
    for i, m in enumerate(("eco", "fast", "balanced", "accurate")):
        c.rect(left + 1.2 * i, 0.55, 0.14, 0.14, MODE[m])
        c.text(left + 1.2 * i + 0.22, 0.62, m, ha="left")
    c.text(left + 4.9, 0.62, "M, F, C: MNIST, Fashion-MNIST, CIFAR-10", ha="left", color=SOFT)
    by = {}
    for i in guests:
        by.setdefault(TITLES[wanted[i][0]], []).append(wanted[i][1])
    who = " and ".join(f"{t} {', '.join(m[:-1]) + ' and ' if len(m) > 1 else ''}{m[-1]}" for t, m in by.items())
    c.text(0.3, 0.22, f"Guests: the constants of {who} have no room of their own. They share one space and travel with every picture.", ha="left", color=SOFT)
    return c.save("tables")


FIGURES = [supernet, strategies, words, tables, adaptive, checks]

if __name__ == "__main__":
    names = sys.argv[1:]
    sys.exit(not all([f() for f in FIGURES if not names or f.__name__ in names]))
