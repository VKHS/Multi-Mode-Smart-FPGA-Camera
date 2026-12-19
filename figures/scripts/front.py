"""The picture of the front page: the way of a frame through the camera, and the four shapes that the same engine computes.

    python figures/scripts/front.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from style import *

from camnet import data
from camnet.clocks import frame_clocks
from camnet.integers import Network, run
from camnet.nets import MODES

TASK = "cifar10" if (RESULTS / "accuracy_cifar10.json").exists() else "fashion"
PICTURE = {"cifar10": 4, "fashion": 1}[TASK]
ORDER = ["eco", "fast", "balanced", "accurate"]


def overview():
    d, net = data.load(TASK, "test"), Network.load(TASK)
    acc = load(f"accuracy_{TASK}")["profiles"]
    frame = d.x_test[PICTURE]
    c = Canvas(11, 7.15)
    c.text(0.3, 6.88, "A smart camera with four modes: one engine in the logic, one set of weights, four networks", size=BASE + 1, ha="left")

    def picture(x, y, size, img):
        ax = c.fig.add_axes([x / c.w, y / c.h, size / c.w, size / c.h], zorder=5)
        ax.imshow(img if img.shape[2] == 3 else img[..., 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(FAINT)

    # ---------------------------------------------------------------- the way of one frame
    picture(0.3, 4.55, 1.6, frame)
    c.text(1.1, 4.33, "a frame of the webcam", color=SOFT)
    c.frame(2.45, 3.9, 2.55, 2.65, "Processor, Python", kind="ps", fill="#faf9ff")
    c.block(2.65, 5.45, 2.15, 0.62, "Prepare", "middle square, area average", kind="ps")
    c.text(2.65, 5.2, "Mode, chosen per picture", size=NOTE, bold=True, ha="left")
    for i, m in enumerate(ORDER):
        x, y = 2.65 + 1.1 * (i % 2), 4.68 - 0.4 * (i // 2)
        c.block(x, y, 1.05, 0.34, m, kind="mode", fill=MODE[m], edge=MODE[m], color=INK if m == "eco" else PAPER)
    c.text(2.65, 4.1, "by hand, or by the confidence", color=SOFT, ha="left", size=TICK)
    c.arrow([(1.95, 5.76), (2.62, 5.76)], color=SOFT, lw=1.8)
    c.arrow([(5.05, 5.35), (5.75, 5.35)], color=PS, lw=2.2)
    c.lines(5.4, 5.75, ["pixels", "commands"], color=SOFT)

    c.frame(5.8, 3.9, 3.3, 2.65, "Programmable logic", kind="pl", fill="#f7fcfa")
    c.block(5.95, 5.6, 1.1, 0.5, "Maps", "128 KB", kind="mem")
    c.block(7.75, 5.6, 1.2, 0.5, "Weights", "256 KB", kind="mem")
    s = 0.085
    for i in range(3):
        for j in range(8):
            c.rect(6.3 + i * (s + 0.015), 4.42 + j * (s + 0.015), s, s, DW)
    for i in range(16):
        for j in range(8):
            c.rect(7.25 + i * (s + 0.015), 4.42 + j * (s + 0.015), s, s, PW)
    c.arrow([(6.45, 5.6), (6.45, 5.25)], color=DW, lw=2)
    c.arrow([(6.64, 4.82), (7.2, 4.82)], color=DW, lw=2)
    c.arrow([(8.35, 5.6), (8.35, 5.25)], color=PW, lw=2)
    c.arrow([(8.05, 5.22), (7.35, 5.85), (7.08, 5.85)], color=PW, lw=2)
    c.text(6.45, 4.24, "depthwise", color="#b8460f")
    c.text(8.05, 4.24, "pointwise", color="#1757ac")
    c.text(7.45, 4.05, "304 products per clock, 100 MHz", color=SOFT)
    c.arrow([(9.12, 5.35), (9.6, 5.35)], color=PL, lw=2.2)

    best = MODES[TASK]["accurate"]
    x = data.resize(frame[None], net.profiles[best].size)
    z = run(net, best, x)[0] * net.logit[best]
    p = np.exp(z - z.max())
    p /= p.sum()
    c.text(9.7, 6.4, "Answer", size=NOTE, bold=True, ha="left")
    for k, i in enumerate(np.argsort(-p)[:3]):
        y = 5.82 - 0.62 * k
        c.text(9.7, y + 0.24, d.classes[i], ha="left", bold=k == 0)
        c.text(10.75, y + 0.24, f"{100 * p[i]:.0f} %", ha="right", bold=k == 0)
        c.rect(9.7, y, 1.05, 0.11, "#e9e9e9")
        c.rect(9.7, y, 1.05 * p[i], 0.11, PL if k == 0 else FAINT)
    ms = frame_clocks(net.profiles[best])[0] / 1e5
    c.text(9.7, 4.22, f"after {ms:.2f} ms", color=SOFT, ha="left")

    # ---------------------------------------------------------------- the four modes
    c.text(0.3, 3.5, f"What a mode changes, here for {TITLES[TASK]}: the size of the picture and the width of every layer", size=NOTE, bold=True, ha="left")
    for k, m in enumerate(ORDER):
        x0, prof = 0.3 + 2.66 * k, net.profiles[MODES[TASK][m]]
        c.frame(x0, 0.2, 2.5, 3.1, kind="mode", fill=PAPER, lw=1)
        c.block(x0 + 0.12, 2.86, 0.95, 0.32, m, fill=MODE[m], edge=MODE[m], color=INK if m == "eco" else PAPER)
        c.text(x0 + 2.38, 3.02, f"width {prof.width:g}, {prof.size} × {prof.size}", color=SOFT, ha="right")
        size = 0.56 * prof.size / 32
        picture(x0 + 0.12, 2.05 - size / 2, size, data.resize(frame[None], prof.size)[0])
        ls = prof.layers()
        biggest = max(l.outputs for l in net.profiles[MODES[TASK]["accurate"]].layers())
        x1 = x0 + 0.8
        for l in ls:                                                    # height: channels, width: side of the map
            h, w = 1.35 * l.outputs / biggest, 0.06 + 0.24 * l.out_size / 32
            c.rect(x1, 2.05 - h / 2, w, h, MODE[m])
            x1 += w + 0.045
        n = frame_clocks(prof)[0]
        for j, (a, b) in enumerate((("products", f"{prof.macs / 1e6:.2f} M"), ("time per picture", f"{n / 1e5:.2f} ms"), ("pictures per second", f"{1e8 / n:,.0f}"), ("correct answers", f"{100 * acc[prof.name]['top1']:.1f} %"))):
            c.text(x0 + 0.14, 1.12 - 0.22 * j, a, color=SOFT, ha="left")
            c.text(x0 + 2.36, 1.12 - 0.22 * j, b, ha="right", bold=j in (1, 3))
    return c.save("overview")


if __name__ == "__main__":
    sys.exit(not overview())
