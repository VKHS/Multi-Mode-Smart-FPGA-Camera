"""Diagrams of the system: the chip, the networks, the overlay, the driver.

    python figures/scripts/diagrams_system.py [name ...]
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from style import *

from camnet.nets import NETS, TASKS, Profile, profiles


def zynq():
    c = Canvas(11, 5.35)
    c.text(0.3, 5.12, "The PYNQ-Z2: two processor cores, 512 MB of memory and programmable logic in one system", size=BASE + 1, ha="left")
    c.frame(1.75, 0.95, 8.95, 3.85, "Zynq-7000 XC7Z020", kind="none", fill="#fafafa")
    # outside
    c.block(0.3, 3.35, 1.15, 0.62, "Webcam", "USB 2.0", kind="none")
    c.block(0.3, 2.35, 1.15, 0.62, "Network", "web page", kind="none")
    c.block(0.3, 1.35, 1.15, 0.62, "SD card", "Linux, PYNQ", kind="none")
    c.block(2.0, 0.2, 3.9, 0.5, "DDR3 memory, 512 MB, 16 bit at 1,050 MT/s", kind="mem", size=TICK, bold=False)
    # PS
    c.frame(2.0, 1.2, 3.9, 3.25, "Processing system (PS)", kind="ps", fill="#f8f6fe")
    for i in (0, 1):
        c.block(2.2 + 1.85 * i, 3.0, 1.65, 0.95, "Cortex-A9", "650 MHz, NEON\n32 KB data cache", kind="ps")
    c.block(2.2, 2.22, 3.5, 0.5, "Level-2 cache, 512 KB", kind="ps", size=TICK, bold=False)
    c.block(2.2, 1.4, 3.5, 0.5, "Memory controller", kind="ps", size=TICK, bold=False)
    for x in (3.02, 4.87):
        c.arrow([(x, 3.0), (x, 2.72)], color=PS, both=True)
    c.arrow([(3.95, 2.22), (3.95, 1.9)], color=PS, both=True)
    c.arrow([(3.95, 1.4), (3.95, 0.7)], color=SOFT, both=True, lw=2)
    for y in (3.66, 2.66, 1.66):
        c.arrow([(1.45, y), (2.0, y)], color=SOFT, both=True)
    # PL
    c.frame(7.2, 1.2, 3.25, 3.25, "Programmable logic (PL)", kind="pl", fill="#f5fcfa")
    rows = [("53,200 look-up tables", "any function of six bits"), ("106,400 flip-flops", "one bit each"), ("220 DSP slices", "25 × 18 bit multiply-add, one per clock"), ("140 block memories", "36 Kb each, 630 KB, two ports")]
    for i, (a, b) in enumerate(rows):
        c.block(7.4, 3.42 - 0.68 * i, 2.85, 0.58, a, b, kind="pl")
    # ports
    c.arrow([(5.9, 3.45), (7.2, 3.45)], color=SOFT, both=True, lw=1.4)
    c.lines(6.55, 3.83, ["GP0", "registers, 32 bit"], gap=0.19)
    c.arrow([(5.9, 1.66), (7.2, 1.66)], color=PL, both=True, lw=3)
    c.lines(6.55, 2.06, ["HP0", "data, 64 bit"], gap=0.19)
    c.text(6.55, 1.38, "800 MB/s each way", color=SOFT)
    c.text(7.2, 0.45, "The processor prepares pictures and decides; the logic computes.", color=SOFT, ha="left")
    return c.save("zynq")


def network():
    """The three networks as chains of separable layers, with the widths of the four profiles."""
    c = Canvas(11, 6.15)
    c.text(0.3, 5.92, "Three networks, each with four widths: a narrow profile uses the first channels of every layer", size=BASE + 1, ha="left")
    shade = ["#0f4a96", "#2f77cf", "#74abe9", "#c3dbf7"]                     # width 0.25 (innermost) to 1
    y = 4.2
    for net, task, text in (("S", "mnist", "MNIST, Fashion-MNIST\n32 × 32, grey"), ("M", "cifar10", "CIFAR-10\n32 × 32, colour"), ("L", "tinyimagenet", "Tiny ImageNet\n64 × 64, colour")):
        size = TASKS[task]["sizes"][0]
        full = Profile(task, 1.0, size).layers()
        ps = profiles(task)
        c.text(0.3, y + 1.02, f"Network {net}", bold=True, ha="left", size=NOTE)
        c.lines(0.3, y + 0.78, text.split("\n") + [f"{ps[-1].macs / 1e6:.1f} to {ps[0].macs / 1e6:.1f} M products", f"{ps[0].parameters / 1e3:.0f} k weights"], ha="left", color=SOFT, gap=0.19)
        x = 2.35
        c.block(x, y + 0.28, 0.62, 0.62, f"{size}²", kind="none", size=TICK, bold=False)
        c.text(x + 0.31, y + 0.1, f"{8 * TASKS[task]['colours']} filters" if TASKS[task]["colours"] == 1 else "24 filters", color=SOFT)
        x += 0.62
        for i, (l, (co, s)) in enumerate(zip(full, NETS[net])):
            c.arrow([(x, y + 0.59), (x + 0.28, y + 0.59)], color=SOFT, lw=1.1)
            x += 0.28
            h = 0.22 + 1.0 * co / 256
            for k, w in enumerate((1.0, 0.75, 0.5, 0.25)):
                n = Profile(task, w, size).layers()[i].outputs
                c.rect(x, y + 0.59 - h / 2, 0.62, h * n / co, shade[3 - k], zorder=3 + k)
            c.text(x + 0.31, y + 0.59 + h / 2 + 0.12, f"{co}", bold=True)
            c.text(x + 0.31, y + 0.59 - h / 2 - 0.12, f"{l.out_size} × {l.out_size}" + ("  ↓2" if s == 2 else ""), color=SOFT)
            x += 0.62
        c.arrow([(x, y + 0.59), (x + 0.28, y + 0.59)], color=SOFT, lw=1.1)
        x += 0.28
        c.block(x, y + 0.3, 0.82, 0.58, f"{ps[0].classes}", "classes", kind="none", size=NOTE)
        c.text(x + 0.41, y + 0.13, "mean, linear", color=SOFT)
        y -= 1.65
    y = 0.42
    for k, w in enumerate(("0.25", "0.5", "0.75", "1")):
        c.rect(0.3 + 1.3 * k, y - 0.09, 0.22, 0.18, shade[k])
        c.text(0.6 + 1.3 * k, y, f"width {w}", ha="left")
    c.text(5.6, y, "number above: channels at width 1;  below: size of the map;  ↓2: stride 2", ha="left", color=SOFT)
    return c.save("network")


def separable():
    """One layer: standard convolution against depthwise + pointwise."""
    c = Canvas(11, 4.5)
    c.text(0.3, 4.28, "A separable layer asks two small questions instead of one large one", size=BASE + 1, ha="left")

    def stack(x, y, n, s=0.62, color="#c3dbf7", edge="#6fa5e2", step=0.07):
        for i in range(n):
            c.rect(x + step * (n - 1 - i), y + step * (n - 1 - i), s, s, color, ec=edge, zorder=2 + i * 0.1)
        return x + step * (n - 1) + s

    def square(x, y, color):
        c.rect(x, y, 0.24, 0.24, color, zorder=6)

    # a: standard
    c.text(0.3, 3.82, "a   Standard convolution, 3 × 3", bold=True, ha="left", size=NOTE)
    r = stack(0.45, 2.25, 6)
    square(0.62, 2.42, ALERT)
    c.arrow([(r + 0.1, 2.72), (r + 1.25, 2.72)])
    c.lines(r + 0.67, 3.1, ["9 × C products", "per output value"], gap=0.18)
    stack(r + 1.4, 2.25, 6)
    c.text(0.45, 2.02, "C channels", ha="left", color=SOFT)
    c.text(r + 1.4, 2.02, "D channels", ha="left", color=SOFT)
    # b: separable
    x0 = 5.0
    c.text(x0, 3.82, "b   Depthwise, then pointwise", bold=True, ha="left", size=NOTE)
    r = stack(x0 + 0.1, 2.25, 6)
    square(x0 + 0.27, 2.42, DW)
    c.arrow([(r + 0.08, 2.72), (r + 0.98, 2.72)], color=DW, lw=2)
    c.text(r + 0.53, 3.42, "what shape is here?")
    c.text(r + 0.53, 2.9, "9 products")
    m = stack(r + 1.12, 2.25, 6, color="#fbd9c6", edge="#e7a27c")
    c.rect(r + 1.12 + 0.3, 2.25 + 0.3, 0.11, 0.11, PW, zorder=6)
    c.arrow([(m + 0.08, 2.72), (m + 0.98, 2.72)], color=PW, lw=2)
    c.text(m + 0.53, 3.42, "which shapes meet?")
    c.text(m + 0.53, 2.9, "C products")
    stack(m + 1.12, 2.25, 6)
    c.text(x0 + 0.1, 2.02, "C channels", ha="left", color=SOFT)
    c.text(r + 1.12, 2.02, "C channels", ha="left", color=SOFT)
    c.text(m + 1.12, 2.02, "D channels", ha="left", color=SOFT)
    # c: numbers for one layer
    l = Profile("cifar10", 1.0, 32).layers()[4]
    std = l.out_size ** 2 * 9 * l.inputs * l.outputs
    d, p = l.macs
    c.text(0.3, 1.52, f"c   Products of one layer of network M: {l.inputs} → {l.outputs} channels, map of {l.out_size} × {l.out_size}", bold=True, ha="left", size=NOTE)
    W = 8.2
    c.rect(0.3, 1.05, W, 0.24, "#bdbdbd")
    c.text(0.3 + W + 0.1, 1.17, f"{std / 1e6:.1f} million", ha="left")
    c.text(0.4, 1.17, "standard", ha="left")
    c.rect(0.3, 0.68, W * p / std, 0.24, PW)
    c.rect(0.3 + W * p / std + 0.02, 0.68, max(0.05, W * d / std), 0.24, DW)
    c.text(0.3 + W * (p + d) / std + 0.18, 0.8, f"{(p + d) / 1e6:.2f} million: pointwise {100 * p / (p + d):.0f} %, depthwise {100 * d / (p + d):.0f} %; {std / (p + d):.1f} times fewer", ha="left")
    c.text(0.3, 0.32, "The array for the pointwise step has to be large, the one for the depthwise step small, and both must be busy at the same time.", ha="left", color=SOFT)
    return c.save("separable")


def system():
    """The overlay: processor, memory, DMA, engine."""
    c = Canvas(11, 5.6)
    c.text(0.3, 5.37, "The overlay: one clock, one DMA, one engine", size=BASE + 1, ha="left")
    c.frame(0.3, 0.75, 2.75, 4.25, "Processing system", kind="ps", fill="#f8f6fe")
    c.block(0.5, 3.6, 2.35, 0.85, "Python", "camera.py, smartcam.py:\nframe → square → commands", kind="ps")
    c.block(0.5, 2.45, 2.35, 0.75, "ARM cores", "NEON engine for comparison", kind="ps")
    c.block(0.5, 1.0, 2.35, 1.05, "DDR3 memory", "tables; per mode one buffer:\nheader, pixels, commands;\nanswers", kind="mem")
    c.arrow([(1.67, 3.6), (1.67, 3.2)], color=PS, both=True)
    c.arrow([(1.67, 2.45), (1.67, 2.05)], color=PS, both=True)
    c.frame(4.35, 0.75, 6.35, 4.25, "Programmable logic, one clock of 100 MHz", kind="pl", fill="#f5fcfa")
    c.block(4.55, 3.62, 1.55, 0.83, "Registers", "0x4040 0000\n4 KB", kind="none")
    c.block(4.55, 1.0, 1.55, 2.1, "DMA", "bursts of 16 words,\n4 under way;\nFIFO 64 words\nin each direction", kind="none")
    c.arrow([(5.32, 3.62), (5.32, 3.1)])
    # core
    c.frame(6.75, 1.0, 3.75, 3.45, "Multi-mode engine", kind="pl", fill=PAPER)
    c.block(6.95, 3.3, 3.35, 0.72, "Control", "reads commands: tables, picture, layer, end", kind="none")
    c.block(6.95, 2.42, 1.55, 0.66, "Feature memory", "128 KB", kind="mem", size=TICK)
    c.block(8.75, 2.42, 1.55, 0.66, "Weights", "256 KB + 24 KB", kind="mem", size=TICK)
    c.block(6.95, 1.3, 1.55, 0.86, "Depthwise", "48 products\nper clock", kind="dw")
    c.block(8.75, 1.3, 1.55, 0.86, "Pointwise", "256 products\nper clock", kind="pw")
    c.arrow([(7.72, 2.42), (7.72, 2.16)], color=DW, lw=2)
    c.arrow([(9.52, 2.42), (9.52, 2.16)], color=PW, lw=2)
    c.arrow([(8.5, 1.73), (8.75, 1.73)], color=DW, lw=2)
    c.arrow([(9.1, 2.16), (9.1, 2.28), (8.62, 2.28), (8.62, 2.75), (8.5, 2.75)], color=PW, lw=1.6)
    # buses
    c.arrow([(3.05, 4.03), (4.55, 4.03)], color=SOFT, both=True)
    c.lines(3.7, 4.4, ["GP0", "AXI3, 32 bit"], gap=0.18)
    c.arrow([(3.05, 2.4), (4.55, 2.4)], color=PL, lw=3)
    c.lines(3.7, 2.8, ["HP0, reads", "64 bit"], gap=0.18)
    c.arrow([(4.55, 1.45), (3.05, 1.45)], color=PL, lw=3)
    c.lines(3.7, 1.85, ["HP0, writes", "64 bit"], gap=0.18)
    c.arrow([(6.1, 2.6), (6.75, 2.6)], color=PL, lw=3)
    c.text(6.42, 2.78, "words", color=SOFT)
    c.arrow([(6.75, 1.45), (6.1, 1.45)], color=PL, lw=3)
    c.text(6.42, 1.63, "sums", color=SOFT)
    c.text(0.3, 0.42, "LD0 to LD3 show the class in binary, LD4 is green while a picture is in work and red after a failed transfer, LD5 blinks with the clock of the logic.", ha="left", color=SOFT)
    return c.save("system")


def modes():
    """What a mode change means in the memory of the processor: another start address."""
    c = Canvas(11, 5.0)
    c.text(0.3, 4.77, "A mode is a list of commands. Changing it means sending another list", size=BASE + 1, ha="left")
    c.text(0.3, 4.36, "a   One buffer per mode in the DDR3 memory, written once", bold=True, ha="left", size=NOTE)
    from camnet.nets import MODES

    y, widths = 3.72, {}
    for k, m in enumerate(("eco", "fast", "balanced", "accurate")):
        name = MODES["cifar10"][m]
        w, r = name[1:].split("_r")
        p = Profile("cifar10", int(w) / 100, int(r))
        n = int(r) ** 2 * 3 // 8
        run = 4 * (len(p.layers()) + 1) + 1
        yy = y - 0.48 * k
        c.text(0.3, yy + 0.15, m, ha="left", bold=True)
        c.text(1.12, yy + 0.15, f"width {w} %, {r} × {r}", ha="left", color=SOFT)
        x, s = 2.75, 0.0125
        c.rect(x, yy, 0.12, 0.3, SOFT)
        c.rect(x + 0.14, yy, n * s, 0.3, "#d9d2f8")
        c.text(x + 0.14 + n * s / 2, yy + 0.15, f"{n} words of pixels")
        c.rect(x + 0.16 + n * s, yy, run * s * 1.6, 0.3, MODE[m])
        c.text(x + 0.16 + n * s + run * s * 1.6 + 0.08, yy + 0.15, f"{len(p.layers()) + 1} layer commands, end", ha="left")
        widths[m] = p
    c.text(2.81, 4.14, "header", color=SOFT, ha="left")
    # b: time
    c.text(0.3, 1.82, "b   On the wire: the layers of the new mode follow the last word of the old one", bold=True, ha="left", size=NOTE)
    from camnet.clocks import frame_clocks

    x, scale = 0.75, 9.6 / sum(frame_clocks(widths[m])[0] for m in ("fast", "fast", "accurate", "eco", "balanced"))
    c.text(0.3, 1.22, "PL", ha="left", color=SOFT)
    for m in ("fast", "fast", "accurate", "eco", "balanced"):
        t = frame_clocks(widths[m])[0]
        w = t * scale
        c.rect(x, 1.02, w - 0.03, 0.4, MODE[m])
        if w > 0.6:
            c.text(x + w / 2, 1.22, f"{m}, {t / 1e5:.2f} ms", color=PAPER)
        else:
            c.text(x + w / 2, 0.88, f"{t / 1e5:.2f}", color=SOFT)
        x += w
    c.text(0.3, 0.45, "The weights and the constants of all modes stay in the block memory. No clock is lost between two modes, and nothing is loaded.", ha="left", color=SOFT)
    return c.save("modes")


FIGURES = [zynq, network, separable, system, modes]

if __name__ == "__main__":
    names = sys.argv[1:]
    sys.exit(not all([f() for f in FIGURES if not names or f.__name__ in names]))
