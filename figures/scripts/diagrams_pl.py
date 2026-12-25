"""Diagrams of the logic: arithmetic, DSP packing, the engine and its parts, the design with one circuit per layer.

    python figures/scripts/diagrams_pl.py [name ...]
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from style import *

from camnet.integers import WEIGHTS, Network
from camnet.nets import Profile
from camnet.program import Program


def arithmetic():
    c = Canvas(11, 3.75)
    c.text(0.3, 3.52, "From a sum to the next activation: one addition, one multiplication, one shift", size=BASE + 1, ha="left")
    y, h = 1.6, 1.15
    steps = [(0.3, 1.5, "Products", "x · w\n8 bit × 8 bit,\nunsigned × signed", "mem"), (2.2, 1.4, "Sum a", "9 or up to 256\nproducts,\n25 bit", "mem"), (4.0, 1.5, "+ b", "offset and half\nof the rounding,\n25 bit, per channel", "pl"),
             (5.9, 1.5, "× m", "scale,\n17 bit,\nper channel", "pl"), (7.8, 1.35, ">> s", "17 to 31 places,\nper channel", "pl"), (9.5, 1.2, "Limit", "0 to 255:\nthis is also\nthe ReLU", "pl")]
    for i, (x, w, a, b, k) in enumerate(steps):
        c.block(x, y, w, h, a, b, kind=k)
        if i:
            px, pw = steps[i - 1][0], steps[i - 1][1]
            c.arrow([(px + pw, y + h / 2), (x, y + h / 2)], color=PL if k == "pl" else SOFT, lw=2)
    c.frame(3.9, 1.42, 3.6, 1.68, "one DSP48E1: pre-adder and multiplier", kind="pl", size=TICK, fill="none", dashed=True, zorder=2, dy=0.1)
    c.text(0.3, 1.06, "y  =  clamp( ( (a + b) · m ) >> s,  0,  255 )", size=BASE + 1, ha="left", bold=True)
    c.lines(0.3, 0.72, ["Normalisation, activation scale and rounding of the trained network are folded into three integers per channel. Every profile has its own set, because narrow",
                        "networks have other statistics than wide ones; the weights are shared. The same formula runs in NumPy, C++, Verilog and HLS C++, so all of them give the same bits."], ha="left", color=SOFT, gap=0.19)
    return c.save("arithmetic")


def dsp_packing():
    for seed in range(100):                                                # an example in which the lower sum needs a correction of −2
        rng = np.random.default_rng(seed)
        w, x0, x1 = rng.integers(-127, 128, 8), rng.integers(0, 256, 8), rng.integers(0, 256, 8)
        S0, S1 = int((w * x0).sum()), int((w * x1).sum())
        if S0 >> 16 == -2 and S1 > 0:
            break
    P = S1 * 65536 + S0
    upper, low, c8 = P >> 16, P & 0xFFFF, S1 % 8
    k = (upper - c8) % 8
    k = k - 8 if k > 3 else k
    assert upper - k == S1 and k * 65536 + low == S0
    c = Canvas(11, 6.5)
    c.text(0.3, 6.27, "Two products in one DSP slice, and a three-bit detour that separates the sums again", size=BASE + 1, ha="left")
    u, x = 0.2, 0.45

    def word(y, fields, n, unit=u):
        for hi, lo, t, f, tc in fields:
            a, b = x + (n - 1 - hi) * unit, (hi - lo + 1) * unit
            c.rect(a, y, b - 0.02, 0.34, f)
            if t:
                c.text(a + b / 2 - 0.01, y + 0.17, t, color=tc)
            c.text(a + 0.03, y + 0.44, str(hi), color=FAINT, ha="left")
            if b > 0.5:
                c.text(a + b - 0.05, y + 0.44, str(lo), color=FAINT, ha="right")

    c.text(0.3, 5.85, "a   One slice", bold=True, ha="left", size=NOTE)
    word(5.1, [(24, 24, "0", "#ededed", FAINT), (23, 16, "x1", "#0f4a96", PAPER), (15, 8, "0", "#ededed", FAINT), (7, 0, "x0", "#74abe9", INK)], 25)
    c.text(x + 25 * u + 0.15, 5.27, "port A, 25 bit: the same input channel of two neighbouring pixels", ha="left")
    word(4.35, [(7, 0, "w", INK, PAPER)], 25)
    c.text(x + 25 * u + 0.15, 4.52, "port B, 18 bit: the weight they share", ha="left")
    c.text(x + 25 * u + 0.15, 4.85, "×", size=BASE + 2, ha="left")
    c.text(0.3, 3.95, "b   After eight slices in a cascade", bold=True, ha="left", size=NOTE)
    word(3.2, [(34, 16, "S1 + k", "#0f4a96", PAPER), (15, 0, "lower 16 bit of S0", "#74abe9", INK)], 35, unit=u * 25 / 35)
    c.text(x + 25 * u + 0.15, 3.47, "P = S1 · 2¹⁶ + S0", ha="left", bold=True)
    c.text(x + 25 * u + 0.15, 3.25, "S0 needs 19 bit and runs into the field of S1 by k = −4 … 3", ha="left")
    c.text(0.3, 2.8, "c   Beside the cascade, the same sum modulo 8", bold=True, ha="left", size=NOTE)
    for i in range(8):
        a = 0.45 + i * 0.62
        c.block(a, 2.02, 0.5, 0.36, "DSP", kind="pl", size=TICK, bold=False)
        c.block(a, 1.46, 0.5, 0.36, "6 LUT", kind="mem", size=TICK, bold=False)
        if i:
            c.arrow([(a - 0.12, 2.2), (a, 2.2)], color=PL, lw=1.6)
            c.arrow([(a - 0.12, 1.64), (a, 1.64)], color=SOFT)
    e = 0.45 + 7 * 0.62 + 0.5
    c.arrow([(e, 2.2), (e + 0.42, 2.2)], color=PL, lw=1.6)
    c.arrow([(e, 1.64), (e + 0.42, 1.64)], color=SOFT)
    c.text(e + 0.5, 2.2, "P: 48 bit", ha="left")
    c.text(e + 0.5, 1.64, "S1 mod 8: 3 bit", ha="left")
    c.block(7.3, 1.46, 3.4, 0.92, "k = (P >> 16) − S1   (mod 8)", "S1 = (P >> 16) − k\nS0 = k · 2¹⁶ + lower half of P", kind="pl")
    c.arrow([(6.8, 1.92), (7.3, 1.92)], color=PL, lw=1.6)
    c.text(0.3, 1.02, "Example", bold=True, ha="left")
    c.lines(1.15, 1.02, [f"weights {', '.join(map(str, w))};  x0 {', '.join(map(str, x0))};  x1 {', '.join(map(str, x1))}".replace("-", "−"),
                         f"P = {P:,};  P >> 16 = {upper:,};  S1 mod 8 = {c8}, so k = {k};  S1 = {upper:,} − ({k}) = {S1:,},  S0 = {k} · 65,536 + {low:,} = {S0:,}".replace("-", "−")], ha="left", gap=0.2)
    c.text(0.3, 0.42, "128 slices give 256 products per clock. Without the detour the cascade would have to be cut after every slice, with 224 adders in look-up tables; a slice per product would not fit the chip.", ha="left", color=SOFT)
    return c.save("dsp_packing")


def engine():
    c = Canvas(11, 7.0)
    c.text(0.3, 6.77, "The multi-mode engine: two halves that work on neighbouring pairs of pixels at the same time", size=BASE + 1, ha="left")
    c.frame(0.85, 0.95, 9.85, 5.5, "", kind="pl", fill="#f7fcfa")
    c.block(1.05, 5.5, 9.45, 0.72, "Control", "takes one 64-bit word per clock: fills tables, unpacks pictures, holds the sizes and addresses of one layer, collects the answers", kind="none")
    # memory on the left
    c.block(1.05, 2.0, 1.35, 2.75, "Feature\nmemory", "8,192 words\nof 128 bit:\ntwo pixels,\neight channels\n\n32 BRAM36", kind="mem")
    # front
    c.frame(2.75, 3.3, 7.75, 1.95, "Front end: depthwise, 48 products per clock", kind="dw", fill=PAPER)
    y, h = 3.48, 1.2
    c.block(2.95, y, 1.35, h, "Window", "two windows,\none kernel row;\n3 old pixels per\nrow in LUT-RAM", kind="dw")
    c.block(4.6, y, 1.5, h, "Products", "8 channels\n× 3 columns\n× 2 pixels\n24 DSP", kind="dw", lw=2)
    c.block(6.4, y, 1.15, h, "Sums", "three kernel\nrows in three\nclocks", kind="dw")
    c.block(7.85, y, 1.15, h, "8 lanes", "+ b, × m, >> s\n8 DSP", kind="dw")
    c.block(9.3, y, 1.02, h, "Ring", "64 words\nof 128 bit,\nLUT-RAM", kind="mem")
    for a, b in ((4.3, 4.6), (6.1, 6.4), (7.55, 7.85), (9.0, 9.3)):
        c.arrow([(a, y + h / 2), (b, y + h / 2)], color=DW, lw=2)
    c.arrow([(2.4, y + h / 2), (2.95, y + h / 2)], color=DW, lw=2)
    # back
    c.frame(2.75, 1.15, 7.75, 1.95, "Back end: pointwise, 256 products per clock", kind="pw", fill=PAPER)
    y2 = 1.33
    c.block(8.05, y2, 2.27, h, "16 chains of 8 slices", "8 inputs × 16 outputs\n× 2 pixels\n128 DSP, cascaded", kind="pw", lw=2)
    c.block(6.2, y2, 1.5, h, "32 sums", "32 bit, one clock\nper group of\neight inputs", kind="pw")
    c.block(4.45, y2, 1.4, h, "16 lanes", "outputs 0 to 7,\nthen 8 to 15\n16 DSP", kind="pw")
    c.block(2.95, y2, 1.15, h, "Classes", "32-bit sums,\nlargest one", kind="none")
    c.arrow([(9.81, y), (9.81, y2 + h)], color=DW, lw=2)
    c.arrow([(8.05, y2 + h / 2), (7.7, y2 + h / 2)], color=PW, lw=2)
    c.arrow([(6.2, y2 + h / 2), (5.85, y2 + h / 2)], color=PW, lw=2)
    c.arrow([(5.15, y2 + h), (5.15, 2.78), (2.62, 2.78), (2.4, 2.78)], color=PW, lw=2)
    c.arrow([(6.95, y2), (6.95, 1.04), (3.52, 1.04), (3.52, y2)], color=SOFT)
    # in and out
    c.arrow([(0.2, 5.86), (1.05, 5.86)], color=PL, lw=2.6)
    c.lines(0.5, 6.27, ["64 bit", "in"], gap=0.17)
    c.arrow([(1.72, 5.5), (1.72, 4.75)], color=PL, lw=2)
    c.text(1.8, 5.12, "pictures", ha="left", color=SOFT)
    c.arrow([(2.95, 1.9), (2.6, 1.9), (2.6, 1.5), (0.2, 1.5)], color=PL, lw=2.6)
    c.lines(0.5, 1.9, ["sums", "out"], gap=0.17)
    # tables
    c.text(0.3, 0.6, "Tables", bold=True, ha="left")
    c.text(1.05, 0.6, "pointwise weights 2,048 × 1,024 bit (64 BRAM36);  depthwise weights 1,024 × 192 bit (6);  constants 512 × 384 bit for each half (6 + 6)", ha="left")
    c.text(0.3, 0.32, "Totals", bold=True, ha="left")
    c.text(1.05, 0.32, "304 products per clock, 176 DSP slices, 114 block memories; nothing in this picture depends on the profile", ha="left")
    return c.save("engine")


def skew():
    c = Canvas(11, 4.9)
    c.text(0.3, 4.67, "A cascade needs its inputs one clock later per slice. The engine delays the addresses, not the data", size=BASE + 1, ha="left")
    ramp = ["#0f4a96", "#2f77cf", "#74abe9", "#c3dbf7"]
    g = 0.36
    for k, (x0, head, sub) in enumerate(((1.15, "a   Which group of inputs each slice sees", ""), (6.9, "b   What has to be stored for it", ""))):
        c.text(x0 - 0.85, 4.25, head, bold=True, ha="left", size=NOTE)
    x0, y0 = 1.15, 3.72
    for t in range(11):
        c.text(x0 + t * g + g / 2, y0 + 0.14, str(t), color=FAINT)
        for i in range(8):
            n = t - i
            if 0 <= n < 4:
                c.rect(x0 + t * g, y0 - (i + 1) * g, g - 0.03, g - 0.03, ramp[n])
                c.text(x0 + t * g + g / 2 - 0.015, y0 - (i + 0.5) * g - 0.015, str(n), color=PAPER if n < 2 else INK)
    for i in range(8):
        c.text(x0 - 0.08, y0 - (i + 0.5) * g, f"slice {i}", ha="right", color=SOFT)
    c.text(x0 + 5.5 * g, y0 - 8 * g - 0.16, "clock →     number: group of eight inputs", color=SOFT)
    # b
    x1 = 6.05
    w = [("Delay registers behind the memories", 28 * 8 * 16 + 28 * 16, "weights 28 × 8 bit × 16 chains, inputs 28 × 16 bit"), ("Delayed addresses in front of them", 7 * (11 + 6 + 1), "7 × (11 + 6 + 1) bit; every bank has its own address")]
    for k, (name, n, how) in enumerate(w):
        yy = 3.35 - 0.95 * k
        c.text(x1, yy + 0.42, name, ha="left")
        c.rect(x1, yy, 3.2 * n / w[0][1], 0.24, ["#bdbdbd", PL][k])
        c.text(x1 + 3.2 * n / w[0][1] + 0.1, yy + 0.12, f"{n:,} flip-flops", ha="left", bold=True)
        c.text(x1, yy - 0.16, how, ha="left", color=SOFT)
    c.lines(x1, 1.35, ["The weights of one input channel lie in eight memories of 2,048 × 16 bit,", "the pixels of one channel in sixteen look-up tables of 64 bit. Both exist once", "per slice position anyway, so a separate read address costs nothing but wires."], ha="left", color=SOFT, gap=0.19)
    c.text(0.3, 0.3, "Slice i adds its product to the sum that slice i − 1 finished one clock before: the cascade wires of the DSP column carry it, no look-up table is used for an adder tree.", ha="left", color=SOFT)
    return c.save("skew")


def front():
    c = Canvas(11, 5.3)
    c.text(0.3, 5.07, "Windows without a line buffer: the map is on the chip, so its rows can be read again", size=BASE + 1, ha="left")
    g = 0.34

    def grid(x0, y0, stride, step, title, sub):
        c.text(x0, 4.62, title, bold=True, ha="left", size=NOTE)
        c.text(x0, 4.38, sub, ha="left", color=SOFT)
        for r in range(5):
            for q in range(10):
                pair = q // 2
                new, old = 1 <= r <= 3 and pair == step, 1 <= r <= 3 and (pair == step - 1 or q == 2 * step - 3)
                c.rect(x0 + q * g, y0 + (4 - r) * g, g - 0.03, g - 0.03, DW if new else "#fbd9c6" if old else "#ededed")
        for q in range(0, 11, 2):
            c.ax.plot([x0 + q * g - 0.015] * 2, [y0 - 0.02, y0 + 5 * g], color=FAINT, lw=0.6, zorder=2)
        for i, r in enumerate((1, 2, 3)):
            c.text(x0 + (2 * step + 1) * g - 0.015, y0 + (4 - r) * g + g / 2 - 0.015, f"{i + 1}", color=INK, bold=True, zorder=9)
        for n in range(5):
            c.text(x0 + (2 * n + 1) * g, y0 - 0.14, f"pair {n}", color=SOFT)
        # the two windows: centres
        cs = [2 * step - 2, 2 * step - 1] if stride == 1 else [2 * step - 2, 2 * step]
        for j, q in enumerate(cs):
            d = 0.035 * (1 if j else -1)
            c.ax.add_patch(Rectangle((x0 + (q - 1) * g - 0.015 + d, y0 + g - 0.015 + d), 3 * g, 3 * g, fc="none", ec=INK if j == 0 else PW, lw=1.9, zorder=7, ls="-" if j == 0 else (0, (4, 2))))

    grid(0.45, 2.1, 1, 3, "a   Stride 1, step 3", "reads pair 3, completes the windows around pair 2")
    grid(5.75, 2.1, 2, 3, "b   Stride 2, step 3", "every second step completes two windows")
    c.rect(0.45, 1.5, 0.24, 0.2, DW)
    c.text(0.78, 1.6, "read now: clock 1, 2, 3 for the three rows", ha="left")
    c.rect(4.3, 1.5, 0.24, 0.2, "#fbd9c6")
    c.text(4.63, 1.6, "kept from earlier steps: three pixels per row and group, 128 × 192 bit of LUT-RAM", ha="left")
    c.lines(0.45, 1.16, ["One group of eight channels takes three clocks: 3 columns × 8 channels × 2 windows = 48 products per clock. Every pixel is read once per output row, three times in all.",
                         "A line buffer would bring all three kernel rows in one clock. The products for them would raise the engine from 176 to 224 DSP slices, four more than the chip has. The read port",
                         "that this design uses three times is free anyway: the results take the write port."], ha="left", color=SOFT, gap=0.2)
    c.text(0.45, 0.42, "solid: first window of the pair;  dashed: second window", ha="left", color=SOFT)
    return c.save("front")


def program_of(task, width, size):
    """Commands of one profile with random weights: only the sizes matter."""
    sys.path.insert(0, str(ROOT / "sim"))
    from vectors import random_network

    name = f"w{round(100 * width)}_r{size}"
    return Program([random_network(task, 1, names=[name], sizes=(size,))], {task: [name]}).profiles[task, name][0]


def memory():
    """Where the maps of every layer stand in the feature memory."""
    c = Canvas(11, 5.0)
    c.text(0.3, 4.77, "128 KB hold every map: input and output of a layer stand at opposite ends, or the output follows the reading", size=BASE + 1, ha="left")
    cases = (("cifar10", 32, "a   CIFAR-10, 32 × 32"), ("tinyimagenet", 64, "b   Tiny ImageNet, 64 × 64"), ("tinyimagenet", 80, "c   the same network, 80 × 80"))
    for k, (task, size, text) in enumerate(cases):
        runs = [r for r in program_of(task, 1.0, size) if not r.pool]
        x0, y0, H, W = 0.85 + 3.5 * k, 0.95, 3.0, 0.385
        c.text(x0 - 0.55 * (k == 0), 4.32, text, bold=True, ha="left", size=NOTE)
        c.rect(x0, y0, W * len(runs), H, "#f4f4f4", zorder=1)
        for i, r in enumerate(runs):
            x = x0 + i * W
            size_in, size_out = r.hi * r.stride, r.out_words
            c.rect(x + 0.02, y0 + H * r.inb / 8192, 0.165, H * size_in / 8192, "#bdbdbd")
            c.rect(x + 0.2, y0 + H * r.outb / 8192, 0.165, H * size_out / 8192, PL)
            c.text(x + W / 2, y0 - 0.14, str(i + 1), color=INK)
        c.text(x0 + W * len(runs) / 2, y0 - 0.36, "layer", color=SOFT)
        for v in (0, 2048, 4096, 6144, 8192) if k == 0 else ():
            c.text(x0 - 0.08, y0 + H * v / 8192, f"{v:,}", ha="right", color=FAINT)
    c.rect(0.3, 0.2, 0.22, 0.18, "#bdbdbd")
    c.text(0.6, 0.29, "input map", ha="left")
    c.rect(1.75, 0.2, 0.22, 0.18, PL)
    c.text(2.05, 0.29, "output map", ha="left")
    c.text(3.3, 0.29, "words of 128 bit. Layers 2 and 3 of c overlap: the output is written over rows of the input that no window needs any more.", ha="left", color=SOFT)
    return c.save("feature_memory")


def timeline():
    """Front and back end at the start of one layer, for a wide and a narrow profile: from the schedule of camnet/clocks.py."""
    from camnet.clocks import FRONT

    c = Canvas(11, 5.0)
    c.text(0.3, 4.77, "The same layer, wide and narrow: who waits for whom", size=BASE + 1, ha="left")
    layer = 3                                                              # 128 -> 128 channels, 16 x 16
    for k, (w, text) in enumerate(((1.0, "a   Width 1"), (0.25, "b   Width 0.25"))):
        l = Profile("cifar10", w, 32).layers()[layer]
        gi, go = l.inputs // 8, -(-l.outputs // 16)
        front, back, room = 3 * gi, max(2, gi * go), 64 // gi
        pairs = l.out_size // 2
        y0, span, X0, W = 3.2 - 2.05 * k, [900, 110][k], 1.95, 8.75
        c.text(0.3, y0 + 1.1, f"{text}: {l.inputs} → {l.outputs} channels.  Depthwise {front} clocks per pair of pixels, pointwise {back}", bold=True, ha="left", size=NOTE)
        c.text(X0 - 0.1, y0 + 0.62, "depthwise", ha="right")
        c.text(X0 - 0.1, y0 + 0.2, "pointwise", ha="right")
        X = lambda t: X0 + W * t / span
        now, at, ends, n = 0, -1, [], 0
        for row in range(4):
            for s in range(pairs + 1):
                make = s != 0
                if make and len(ends) >= room:
                    now = max(now, ends[-room] + 1)
                if X(now) < X0 + W:
                    e = min(X(now + front), X0 + W)
                    c.rect(X(now), y0 + 0.45, max(0.01, e - X(now) - 0.02), 0.34, DW if make else "#fbd9c6")
                    if make and e - X(now) > 0.2:
                        c.text((X(now) + e) / 2 - 0.01, y0 + 0.62, str(n + 1), color=PAPER)
                now += front
                if make:
                    ready = now - 1 + FRONT + 2
                    at = at if ready <= at else max(at + 1, ready)
                    if X(at) < X0 + W:
                        e = min(X(at + back), X0 + W)
                        c.rect(X(at), y0 + 0.03, max(0.01, e - X(at) - 0.02), 0.34, PW)
                        if e - X(at) > 0.2:
                            c.text((X(at) + e) / 2 - 0.01, y0 + 0.2, str(n + 1), color=PAPER)
                    at += back
                    ends.append(at)
                    n += 1
        step = [100, 10][k]
        for t in range(0, span + 1, step):
            c.ax.plot([X(t)] * 2, [y0 - 0.05, y0 + 0.01], color=FAINT, lw=0.8)
            c.text(X(t), y0 - 0.15, str(t), color=FAINT)
        c.text(X0 - 0.1, y0 - 0.15, "clock", ha="right", color=FAINT)
    c.lines(0.3, 0.62, ["Wide: the pointwise array is always busy, the depthwise unit runs ahead until the ring is full and then rests. Narrow: the depthwise unit sets the pace and the large array",
                        "waits for pixels. Pale: the first step of a row, which completes no window. Numbers: pairs of pixels, the same pair in both rows."], ha="left", color=SOFT, gap=0.2)
    return c.save("timeline")


def stream():
    """The design with one circuit per layer, with its folding."""
    from camnet.streaming import folded, folding

    net = Network.load(WEIGHTS / "mnist_stream.npz")
    (name, p), = net.profiles.items()
    f = folding(p, 1089)
    c = Canvas(11, 5.6)
    c.text(0.3, 5.37, "One circuit per layer: all layers work at once, each just fast enough for one pixel per clock at the input", size=BASE + 1, ha="left")
    n = len(f)
    W, gap, x0 = 1.36, 0.2, 0.95
    c.arrow([(0.2, 3.3), (x0, 3.3)], color=PL, lw=2.4)
    c.text(0.5, 3.5, "8 bit", color=SOFT)
    for i, (l, (dw, pe, si)) in enumerate(zip(p.layers(), f)):
        x = x0 + i * (W + gap)
        c.frame(x, 1.75, W, 3.1, f"Layer {i + 1}", kind="pl", fill="#f7fcfa", size=NOTE, dx=0.1, dy=0.1)
        c.text(x + W / 2, 4.42, f"{l.inputs} → {l.outputs}, {l.out_size} × {l.out_size}", color=SOFT)
        parts = folded(i, l, dw)
        c.block(x + 0.1, 3.72, W - 0.2, 0.52, "Window in parts" if parts else "Window", f"2 lines of {l.size}", kind="mem", size=TICK, gap=0.165)
        c.block(x + 0.1, 2.98, W - 0.2, 0.52, f"{9 * dw} products", "depthwise", kind="dw", size=TICK, gap=0.165)
        c.block(x + 0.1, 2.24, W - 0.2, 0.52, f"{pe * si} products", f"pointwise {pe} × {si}", kind="pw", size=TICK, gap=0.165)
        for a, b in ((3.72, 3.5), (2.98, 2.76)):
            c.arrow([(x + W / 2, a), (x + W / 2, b)], color=SOFT, lw=1.2)
        c.text(x + W / 2, 2.0, f"{l.out_size ** 2 * (l.outputs // pe) * (l.inputs // si):,} clocks", color=INK)
        if i + 1 < n:
            c.arrow([(x + W, 3.3), (x + W + gap, 3.3)], color=PL, lw=2.4)
    c.text(0.3, 1.38, "Folding", bold=True, ha="left")
    c.text(1.15, 1.38, "Layer 1 has 1,024 output pixels and gets a whole pixel per clock. Layer 6 has 64 pixels, so each may take 16 clocks: one sixteenth of its 1,024 products is enough.", ha="left")
    total, alone = sum(9 * d + a * b for d, a, b in f), next(r for r in load("rtl_stream_trained") if r["task"] == "mnist")["clocks_single"]
    c.text(0.3, 1.1, "Size", bold=True, ha="left")
    c.text(1.15, 1.1, f"{total} products per clock with 4 × 4 bit (8 × 4 in layer 1), made of look-up tables; {sum(d + a for d, a, _ in f)} requantisers in DSP slices; no block memory: the weights are part of the logic.", ha="left")
    c.text(0.3, 0.82, "Pace", bold=True, ha="left")
    c.text(1.15, 0.82, f"The window walks over 33 × 33 positions per picture. That is the limit, and the chain reaches it: 1,089 clocks per picture. One picture alone takes {alone:,}, because it passes all layers.", ha="left")
    c.text(0.3, 0.42, "The price: another network needs another circuit, that is, another bitstream.", ha="left", color=SOFT)
    return c.save("stream")


def window_parts():
    """A window of a late layer as a whole and channel by channel, with what the synthesis says about both."""
    b = load("synthesis")["blocks"]
    c = Canvas(11, 6.7)
    c.text(0.3, 6.45, "The window of a late layer: 64 channels at once, or one channel per clock", size=BASE + 1, ha="left")
    for x0, name, module in ((0.3, "All channels at once", "st_window"), (5.65, "In parts, one channel per clock", "st_fold")):
        c.frame(x0, 1.95, 5.05, 4.2, name, kind="pl", fill="#f7fcfa")
        c.text(x0 + 4.93, 6.0, module, ha="right", va="top", color=SOFT)

    def shelf(x, y, w, h, n, fc, ec, text="", sub=""):                              # n sheets behind each other: the channels
        for i in range(n - 1, 0, -1):
            c.rect(x + 0.035 * i, y + 0.035 * i, w, h, fc, ec, lw=0.7, zorder=3)
        c.block(x, y, w, h, text, sub, kind="none", fill=fc, edge=ec, radius=0.0, lw=0.9, zorder=4)

    # left: nine registers with all channels, then multiplexers
    x0 = 0.3
    c.block(x0 + 0.15, 4.05, 0.98, 0.95, "2 lines", "in look-up\ntables", kind="mem")
    c.arrow([(x0 + 0.64, 5.45), (x0 + 0.64, 5.0)], color=PL, lw=2.4)
    c.text(x0 + 0.15, 5.58, "new pixel, 256 bits", ha="left", color=SOFT)
    for i in range(3):
        for j in range(3):
            shelf(x0 + 1.62 + 0.62 * j, 3.55 + 0.66 * (2 - i), 0.46, 0.46, 5, TINT["hot"], EDGE["hot"])
    c.arrow([(x0 + 1.13, 4.52), (x0 + 1.58, 4.52)], color=PL, lw=2.4)
    c.text(x0 + 2.55, 5.66, "9 pixels with 64 channels", color=SOFT)
    c.text(x0 + 2.55, 3.33, "2,304 flip-flops", bold=True)
    c.block(x0 + 3.95, 4.05, 0.95, 0.95, "choose", "36 times\n64 : 1", kind="none")
    c.arrow([(x0 + 3.5, 4.52), (x0 + 3.95, 4.52)], color=ALERT, lw=4.5)
    c.text(x0 + 3.72, 4.95, "2,304", color="#a32324")
    c.block(x0 + 3.95, 2.62, 0.95, 0.68, "9 products", "depthwise", kind="dw", size=TICK)
    c.arrow([(x0 + 4.42, 4.05), (x0 + 4.42, 3.3)], color=SOFT)
    c.text(x0 + 4.35, 3.68, "36", color=SOFT, ha="right")
    c.lines(x0 + 0.15, 2.62, ["The window stands still for 64 clocks,", "and the multipliers go through its channels.", "All 2,304 bits need a wire to them."], ha="left", color=SOFT, gap=0.19)

    # right: the part is chosen before the registers
    x0 = 5.65
    c.block(x0 + 0.15, 4.05, 0.98, 0.95, "2 lines", "in look-up\ntables", kind="mem")
    c.arrow([(x0 + 0.64, 5.45), (x0 + 0.64, 5.0)], color=PL, lw=2.4)
    c.text(x0 + 0.15, 5.58, "new pixel, 256 bits", ha="left", color=SOFT)
    c.block(x0 + 1.5, 4.05, 0.95, 0.95, "choose", "12 times\n64 : 1", kind="none")
    c.arrow([(x0 + 1.13, 4.52), (x0 + 1.5, 4.52)], color=PL, lw=3.2)
    c.text(x0 + 1.32, 4.95, "768", color=SOFT)
    for i in range(3):
        for j in range(3):
            new = j == 2
            shelf(x0 + 3.05 + 0.62 * j, 3.72 + 0.6 * (2 - i), 0.42, 0.42, 1, TINT["dw"] if new else TINT["mem"], EDGE["dw"] if new else EDGE["mem"])
    c.arrow([(x0 + 2.45, 4.83), (x0 + 4.27, 4.83)], color=DW, zorder=6)                # between two rows of registers, to the new column
    c.text(x0 + 2.72, 4.97, "12", color=SOFT)
    c.text(x0 + 3.88, 5.73, "one channel of the window", color=SOFT)
    c.text(x0 + 3.88, 5.51, "36 flip-flops", bold=True)
    c.block(x0 + 1.5, 2.62, 1.6, 0.68, "Delay line", "64 places of 24 bits", kind="mem", size=TICK)
    c.arrow([(x0 + 2.3, 4.05), (x0 + 2.3, 3.3)], color=SOFT)
    c.arrow([(x0 + 3.1, 2.96), (x0 + 3.55, 2.96), (x0 + 3.55, 3.66)], color=SOFT)
    c.text(x0 + 3.18, 3.45, "24", color=SOFT, ha="right")
    c.block(x0 + 3.95, 2.62, 0.95, 0.68, "9 products", "depthwise", kind="dw", size=TICK)
    c.arrow([(x0 + 4.42, 3.66), (x0 + 4.42, 3.3)], color=SOFT)
    c.text(x0 + 4.5, 3.48, "36", color=SOFT, ha="left")
    c.lines(x0 + 0.15, 2.43, ["In clock k only channel k of the three new values is chosen. The two columns to the left",
                              "come back from the delay line 64 clocks later, when channel k has its turn again."], ha="left", color=SOFT, gap=0.19)

    # what it saves
    c.text(0.3, 1.66, "After synthesis", bold=True, ha="left")
    heads = ["look-up tables", "flip-flops"]
    for k, (task, block) in enumerate((("chain for MNIST", "cam_stream"), ("chain for CIFAR-10", "cam_stream_cifar10"))):
        for j, key in enumerate(("lut", "ff")):
            x, y = 2.5 + 4.35 * j, 1.34 - 0.52 * k
            if j == 0:
                c.text(0.3, y - 0.06, task, ha="left")
            if k == 0:
                c.text(x, 1.66, heads[j], color=SOFT, ha="left")
            for n, (kind, fc, ec) in enumerate(((f"{block}_whole", TINT["hot"], EDGE["hot"]), (block, TINT["pl"], EDGE["pl"]))):
                v = b[kind][key]
                c.rect(x, y - 0.18 * n - 0.02, 3.2 * v / 30000, 0.15, fc, ec, lw=0.9)
                c.text(x + 3.2 * v / 30000 + 0.07, y - 0.18 * n + 0.055, f"{v:,}", ha="left")
    c.rect(0.3, 0.2, 0.15, 0.15, TINT["hot"], EDGE["hot"], lw=0.9)
    c.text(0.53, 0.275, "all channels at once", ha="left", color=SOFT)
    c.rect(2.1, 0.2, 0.15, 0.15, TINT["pl"], EDGE["pl"], lw=0.9)
    c.text(2.33, 0.275, "in parts, wherever the depthwise step takes only some of the channels per clock and the stride is one", ha="left", color=SOFT)
    return c.save("window_parts")


FIGURES = [arithmetic, dsp_packing, engine, skew, front, memory, timeline, stream, window_parts]

if __name__ == "__main__":
    names = sys.argv[1:]
    sys.exit(not all([f() for f in FIGURES if not names or f.__name__ in names]))
