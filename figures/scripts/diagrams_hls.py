"""Block diagrams of the C++ accelerators and of the reproduction (chapters 18 and 19).

    python figures/scripts/diagrams_hls.py [name ...]
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from style import *


def hls():
    """The three designs as programs: loops, copies of loops, memories."""
    c = Canvas(11, 7.1)
    c.text(0.3, 6.87, "The three accelerators as C++ programs: which loops run, what is copied, which memories are split", size=BASE + 1, ha="left")
    c.text(2.05, 6.52, "C++ for Vitis HLS", size=NOTE, color="#00725c", ha="left", bold=True)
    c.text(9.0, 6.52, "the same in Verilog", size=NOTE, color="#00725c", ha="left", bold=True)

    def row(y, h, name, lines, verilog, note):
        c.text(0.3, y + h - 0.3, name, size=NOTE + 0.5, ha="left", bold=True)
        c.lines(0.3, y + h - 0.6, lines, color=SOFT, ha="left", gap=0.19)
        c.frame(2.05, y, 6.75, h, kind="pl", fill="#f7fcfa")
        c.lines(9.0, y + h - 0.3, verilog, ha="left", gap=0.19, bold_first=True)
        c.lines(9.0, y + h - 0.3 - 0.19 * len(verilog) - 0.08, note, color=SOFT, ha="left", gap=0.19)

    y, h = 4.55, 1.72
    row(y, h, "One multiplier", ["serial_cam.cpp", "1 product per clock"], ["cam_serial.v"], ["a state machine that", "walks through the", "same loops"])
    c.block(2.2, y + 0.98, 1.55, 0.56, "feature", "16 bytes per word", kind="mem", size=TICK, gap=0.165)
    c.block(2.2, y + 0.2, 1.55, 0.56, "pw, dw, constants", "64 bits per word", kind="mem", size=TICK, gap=0.165)
    c.frame(4.0, y + 0.14, 4.65, 1.44, "for every pixel of the result", kind="none", size=TICK, dy=0.09, dashed=True, fill="none")
    c.block(4.15, y + 0.3, 1.95, 0.88, "loop DEPTH", "9 × inputs iterations\none product each", kind="dw", size=TICK, gap=0.175)
    c.block(6.55, y + 0.3, 1.95, 0.88, "loop POINT", "inputs × outputs iterations\none product each", kind="pw", size=TICK, gap=0.175)
    c.arrow([(6.1, y + 0.74), (6.55, y + 0.74)], color=SOFT)
    for yy in (1.26, 0.48):
        c.arrow([(3.75, y + yy), (4.0, y + yy)], color=SOFT)

    y = 2.55
    row(y, h, "Multi-mode engine", ["smart_cam.cpp", "304 products per clock"], ["cam_core.v, cam_front.v", "cam_back.v, cam_chain.v"], ["both halves work at the", "same time on neighbouring", "pairs of pixels"])
    c.block(2.2, y + 0.98, 1.55, 0.56, "feature", "2 pixels × 8 channels", kind="mem", size=TICK, gap=0.165)
    c.block(2.2, y + 0.2, 1.55, 0.56, "pw, split in 16", "128 weights per clock", kind="mem", size=TICK, gap=0.165)
    c.frame(4.0, y + 0.14, 4.65, 1.44, "for every row of the result", kind="none", size=TICK, dy=0.09, dashed=True, fill="none")
    c.block(4.15, y + 0.3, 1.72, 0.88, "loop DEPTH", "the whole row, each clock\n8 × 3 × 2 = 48 products", kind="dw", size=TICK, gap=0.175)
    c.block(6.05, y + 0.43, 0.42, 0.62, "line", "", kind="mem", size=TICK)
    c.block(6.65, y + 0.3, 1.88, 0.88, "loop POINT", "the whole row, each clock\n16 × 8 × 2 = 256 products", kind="pw", size=TICK, gap=0.175)
    c.arrow([(5.87, y + 0.74), (6.05, y + 0.74)], color=SOFT)
    c.arrow([(6.47, y + 0.74), (6.65, y + 0.74)], color=SOFT)
    for yy in (1.26, 0.48):
        c.arrow([(3.75, y + yy), (4.0, y + yy)], color=SOFT)

    y = 0.55
    row(y, h, "One circuit per layer", ["stream_cam.cpp", "stream_parts.h", "368 products per clock", "(MNIST)"], ["cam_stream.v"], ["the same parts as", "modules, the same", "folding from one", "generator"])
    c.text(2.17, y + 1.56, "DATAFLOW: every box is a function, all run at the same time", color=SOFT, ha="left")
    xs, w = [2.17, 2.97, 3.86, 4.85], [0.62, 0.71, 0.81, 0.81]
    for x, wd, (t, s, k) in zip(xs, w, (("source", "bytes", "mem"), ("window", "2 lines", "mem"), ("depthwise", "P channels", "dw"), ("pointwise", "P × I", "pw"))):
        c.block(x, y + 0.5, wd, 0.72, t, s, kind=k, size=TICK - 0.3, subsize=TICK - 0.5, gap=0.165)
    c.block(5.98, y + 0.5, 0.92, 0.72, "5 layers", "3 boxes each", kind="none", size=TICK - 0.3, subsize=TICK - 0.5, dashed=True, gap=0.165)
    c.block(7.13, y + 0.5, 0.62, 0.72, "total", "sums", kind="pl", size=TICK - 0.3, subsize=TICK - 0.5, gap=0.165)
    c.block(7.98, y + 0.5, 0.69, 0.72, "classes", "1 product", kind="pl", size=TICK - 0.3, subsize=TICK - 0.5, gap=0.165)
    ends = [(2.79, 2.97), (3.68, 3.86), (4.67, 4.85), (5.66, 5.98), (6.9, 7.13), (7.75, 7.98)]
    for a, b in ends:
        c.arrow([(a, y + 0.92), (b, y + 0.92)], color=PL, lw=1.8)
    c.text(5.42, y + 0.22, "queues between the boxes; a second stream carries one flag per picture", color=SOFT)
    c.text(0.3, 0.25, "All loops are pipelines that start one iteration per clock. Where a loop ends, its pipeline runs empty first, so a design with few and long loops is fast.", color=SOFT, ha="left")
    return c.save("hls")


def hls_chain():
    """Processes, data streams, flags, and three calls that follow each other."""
    c = Canvas(11, 5.35)
    c.text(0.3, 5.12, "stream_cam(): one call per picture, processes that overlap, and a flag that says whether a picture comes", size=BASE + 1, ha="left")
    boxes = [("source", "words to bytes", "mem"), ("window", "walks over\n33 × 33 positions", "mem"), ("depthwise", "72 products", "dw"), ("pointwise", "64 products", "pw"), ("window", "stride 2", "mem"), ("…", "", "none"), ("total", "sums per channel", "pl"), ("classes", "16 sums,\nstatus word", "pl")]
    x, w, gap = 0.3, 1.08, 0.254
    y = 3.78
    for i, (t, s, k) in enumerate(boxes):
        a = x + i * (w + gap)
        c.block(a, y, w, 1.0, t, s, kind=k, size=NOTE, gap=0.18, dashed=t == "…")
        if i + 1 < len(boxes):
            c.arrow([(a + w, y + 0.68), (a + w + gap, y + 0.68)], color=PL, lw=2.6)
            c.arrow([(a + w, y + 0.3), (a + w + gap, y + 0.3)], color=EDGE["mode"], lw=1.3)
    c.arrow([(0.3, 3.42), (0.72, 3.42)], color=PL, lw=2.6)
    c.text(0.82, 3.42, "data: pixels, windows, sums, in queues of 2 to 64 values", ha="left")
    c.arrow([(5.6, 3.42), (6.02, 3.42)], color=EDGE["mode"], lw=1.3)
    c.text(6.12, 3.42, "flags: one per call, true: a picture follows, false: the batch ends here", ha="left")
    # three calls
    c.text(0.3, 3.02, "Three calls: two pictures and the end of the batch", bold=True, ha="left", size=NOTE)
    c.text(4.35, 3.02, "(MNIST, with the clocks of the Verilog chain)", ha="left", color=SOFT)
    names = ["source", "window 1", "depthwise 1", "pointwise 1", "classes"]
    tone = [("#bfe9de", "picture 1"), ("#5cc9ae", "picture 2"), (TINT["mode"], "end")]
    x0, unit, top, step = 1.55, 0.0021, 2.62, 0.34
    offs = [0, 34, 47, 60, 1764]                                         # clocks after the first pixel, from results/rtl_stream_schedule.json (MNIST)
    length = [1024, 1089, 1054, 1054, 555]
    for r, (n, o, d) in enumerate(zip(names, offs, length)):
        yy = top - r * step
        c.text(1.45, yy, n, ha="right")
        c.ax.plot([x0, x0 + 4400 * unit], [yy - step / 2, yy - step / 2], color=GRID, lw=0.7, zorder=1)
        for k in range(2):
            a = x0 + (o + 1089 * k) * unit
            c.rect(a, yy - 0.115, d * unit - 0.02, 0.23, tone[k][0], ec=PAPER)
            if d > 600 or r == 4:
                c.text(a + d * unit / 2, yy, tone[k][1])
        a = x0 + (o + 1089 * 2) * unit
        c.rect(a, yy - 0.115, 0.5, 0.23, tone[2][0], ec=EDGE["mode"])
        c.text(a + 0.25, yy, "end")
    yy = top - 5 * step + 0.06
    for t in range(0, 4401, 1089):
        c.ax.plot([x0 + t * unit] * 2, [yy, yy + 0.06], color=SOFT, lw=0.8)
        c.text(x0 + t * unit, yy - 0.11, f"{t:,}", color=SOFT)
    c.text(1.45, yy - 0.11, "clocks", color=SOFT, ha="right")
    c.text(0.3, 0.42, "A process starts its next call when it has finished the last one. So a picture enters every 1,089 clocks, the time of the slowest process, long before the one before it has left.", ha="left")
    c.text(0.3, 0.18, "The end of a batch passes through the same queues, so the status word cannot overtake a picture.", ha="left", color=SOFT)
    return c.save("hls_chain")


def reproduce():
    """Pictures and weights with check sums, every implementation, sums that are compared, and what follows from them."""
    c = Canvas(11, 5.7)
    c.text(0.3, 5.47, "reproduce.py: the same pictures through every implementation, and every sum compared", size=BASE + 1, ha="left")
    c.block(0.3, 3.75, 1.75, 0.95, "Test pictures", "10,000, never seen\nin training\nSHA-256 checked", kind="mem", size=NOTE, gap=0.175)
    c.block(0.3, 2.3, 1.75, 0.95, "Weights", "integers, trained\nonce for all\nSHA-256 checked", kind="mem", size=NOTE, gap=0.175)
    x, w = 2.5, 4.45
    c.frame(x, 3.72, w, 1.42, "Processor (PS)", kind="ps", fill="#f8f6fe")
    for i, (t, s) in enumerate((("Python", "NumPy, the\ndefinition"), ("C++ on the PC", "plain, compiler,\nby hand"), ("Cortex-A9 code", "the same three,\nin QEMU"))):
        c.block(x + 0.12 + 1.42 * i, 3.84, 1.34, 0.88, t, s, kind="ps", size=TICK, gap=0.175)
    c.frame(x, 1.72, w, 1.8, "Logic (PL)", kind="pl", fill="#f7fcfa")
    for i, n in enumerate(("one\nmultiplier", "multi-mode\nengine", "one circuit\nper layer")):
        c.text(x + 0.12 + 1.42 * i + 0.67, 2.98 + 0.03, n.replace("\n", " "), color=SOFT)
        c.block(x + 0.12 + 1.42 * i, 2.44, 1.34, 0.42, "Verilog", "", kind="pl", size=TICK)
        c.block(x + 0.12 + 1.42 * i, 1.86, 1.34, 0.46, "HLS C++", "int and ap_int", kind="pl", size=TICK, gap=0.165)
    c.frame(x, 0.62, w, 0.92, "", kind="none", fill="#fbfbfb")
    c.text(x + 0.12, 1.36, "Both together (PS + PL)", size=NOTE, bold=True, ha="left")
    c.text(x + 0.12, 1.1, "driver of the board, registers, DRAM, DMA, on a simulated PYNQ-Z2,", ha="left")
    c.text(x + 0.12, 0.88, "with each accelerator, in Verilog and in C++", ha="left")
    for y0, ys in ((4.22, 4.42), (2.77, 2.6)):
        c.arrow([(2.05, y0), (2.27, y0), (2.27, ys), (2.5, ys)], color=SOFT)
    c.arrow([(2.27, 4.3), (2.27, 1.08), (2.5, 1.08)], color=SOFT)
    c.block(7.4, 2.55, 1.45, 1.35, "Sums", "of all classes, for\nevery picture and\nmode: equal, or it is\nnot reproduced", kind="hot", size=NOTE, gap=0.175)
    for ys in (4.42, 2.6, 1.08):
        c.arrow([(6.95, ys), (7.17, ys), (7.17, 3.22), (7.4, 3.22)], color=SOFT)
    c.arrow([(8.85, 3.22), (9.15, 3.22)], color=SOFT)
    c.frame(9.15, 1.3, 1.6, 3.84, "Follows from them", kind="none", size=TICK + 0.3, fill="#fbfbfb")
    for i, (t, s) in enumerate((("Answers", "10,000 per mode"), ("Accuracy", "confusions, classes"), ("results/<dataset>/", "equal byte for byte"), ("Page, badge", "one per dataset"), ("Artifact", "everything, in one\nfolder that runs"))):
        c.block(9.27, 4.16 - 0.68 * i, 1.36, 0.6, t, s, kind="none", size=TICK, subsize=TICK - 0.3, gap=0.155)
    c.text(0.3, 0.3, "Behind the weights everything is made of integers: the same bits on every machine. The clocks of the Verilog have to equal the clock model as well.", ha="left", color=SOFT)
    return c.save("reproduce")


FIGURES = [hls, hls_chain, reproduce]

if __name__ == "__main__":
    names = sys.argv[1:]
    sys.exit(not all([f() for f in FIGURES if not names or f.__name__ in names]))
