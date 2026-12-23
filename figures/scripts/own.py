"""Own classes: what learns and what stays, and how many photos it takes (docs/17-your-classes.md).

    python figures/scripts/own.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from style import *

from camnet.nets import MODES

MODE_NAMES = ["eco", "fast", "balanced", "accurate"]


def table_bytes(classes=6):
    """(all tables, the part that belongs to the classes) in bytes, for a network with the layers of Tiny ImageNet in its four modes."""
    from camnet.integers import Network
    from camnet.program import Program

    base = Network.load("tinyimagenet")
    names = list(MODES["tinyimagenet"].values())
    about = dict(net="L", colours=3, sizes=[64, 48, 32], modes=MODES["tinyimagenet"], names=[str(k) for k in range(classes)])
    net = Network("mine", base.dw, base.pw, base.fc[:classes], base.bits, {n: base.own[n] for n in names}, {n: base.bias[n][:classes] for n in names}, {n: base.logit[n] for n in names}, about=about)
    groups = -(-classes // 16)
    return 8 * len(Program([net], {"mine": names}).tables), 128 * groups * net.fc.shape[1] // 8 + 48 * 2 * groups * len(names)


def lesson():
    from camnet import teach
    from camnet.integers import Network

    cup = teach.photo(ROOT / "web" / "coffee.jpg")
    seen = teach.Eyes(Network.load("tinyimagenet"))([cup])["accurate"][0]
    c = Canvas(11, 3.6)
    c.text(0.3, 3.35, "A lesson: the layers stay as they are, only the classifier learns", size=BASE + 1, ha="left")
    y, h = 1.6, 1.35
    for i, shade in enumerate(("#c9c9c9", "#b4b4b4", "#9e9e9e")):
        c.rect(0.3 + 0.12 * i, y + 0.42 - 0.12 * i, 0.95, 0.95, shade, ec=PAPER, lw=1.2, zorder=3 + i)
    c.ax.imshow(cup, extent=(0.54, 1.49, y + 0.18, y + 1.13), zorder=7, interpolation="bilinear")
    c.ax.set_xlim(0, c.w), c.ax.set_ylim(0, c.h), c.ax.set_aspect("auto")
    c.text(0.9, y - 0.2, "photos", color=SOFT)
    c.block(2.15, y, 2.35, h, "Seven layers", "of the Tiny ImageNet network,\nin all four modes;\nthey have seen 200 things", kind="mem")
    c.text(3.32, y - 0.2, "stay", color=SOFT, bold=True)
    x0, w = 5.15, 1.5
    c.ax.add_patch(Rectangle((x0, y + 0.12), w, h - 0.24, fc=PAPER, ec=EDGE["mem"], lw=1.0, zorder=2))
    v = seen[:30] / seen[:30].max()                                                       # thirty of the 256 sums for this photo
    for i, a in enumerate(v):
        c.rect(x0 + 0.06 + i * (w - 0.12) / 30, y + 0.16, (w - 0.12) / 30 - 0.012, max(0.01, a) * (h - 0.36), PW, zorder=3)
    c.text(x0 + w / 2, y - 0.2, "256 sums per photo", color=SOFT)
    c.block(7.3, y, 1.75, h, "Classifier", "one row of 256 weights\nper class, one offset\nper class and mode", kind="mode", lw=1.8)
    c.text(8.17, y - 0.2, "learns", color="#8a1f5c", bold=True)
    c.block(9.75, y + 0.2, 0.95, h - 0.4, "Class", "and how\nsure", kind="none")
    for a, b in ((1.5, 2.15), (4.5, x0), (x0 + w, 7.3), (9.05, 9.75)):
        c.arrow([(a, y + h / 2), (b, y + h / 2)], color=SOFT, lw=1.8)
    whole, own = table_bytes()
    left, width = 2.15, 8.55
    c.text(0.3, 0.86, "Tables in the chip", ha="left", bold=True)
    c.rect(left, 0.75, width * (1 - own / whole), 0.24, "#d9d9d9")
    c.rect(left + width * (1 - own / whole), 0.75, width * own / whole, 0.24, MODE["balanced"])
    c.text(left, 0.55, f"{(whole - own) / 1000:.0f} KB of the layers, as before", ha="left", color=SOFT)
    c.text(left + width, 0.55, f"{own / 1000:.1f} KB are new, for up to 16 classes", ha="right", color="#8a1f5c")
    c.text(0.3, 0.22, "The bitstream does not change, and neither does the driver. A new network is loaded in less than a millisecond.", ha="left", color=SOFT)
    return c.save("lesson")


def classes():
    d = load("own_classes")
    d["rows"] = [r for r in d["rows"] if r["together"]]
    sizes = [5, 10, 20, 50, 100, None]
    mean = {m: [np.mean([r["right"][m] for r in d["rows"] if r["each"] == n]) * 100 for n in sizes] for m in (*MODE_NAMES, "auto")}
    sd = {m: [np.std([r["right"][m] for r in d["rows"] if r["each"] == n], ddof=1) * 100 for n in sizes] for m in mean}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw=dict(left=0.07, right=0.985, top=0.86, bottom=0.15, wspace=0.28, width_ratios=[1.35, 1]))
    x = np.array([5, 10, 20, 50, 100, 270])
    for m in MODE_NAMES:
        a.fill_between(x, np.subtract(mean[m], sd[m]), np.add(mean[m], sd[m]), color=MODE[m], alpha=0.10, lw=0)
        a.plot(x, mean[m], color=MODE[m], lw=1.8, zorder=3)
        ring(a, x, mean[m], MODE[m], MARK[m], 7, zorder=4, label=m)
    most = 100 * max(d["count"]) / sum(d["count"])
    a.axhline(most, color=FAINT, lw=1, ls=(0, (2, 2)))
    a.text(5, most + 1.2, "always the most frequent class", fontsize=TICK, color=SOFT, va="bottom")
    a.set_xscale("log")
    a.set_xticks(x, ["5", "10", "20", "50", "100", "all"])
    a.minorticks_off()
    a.set_xlim(4.3, 320)
    a.set_ylim(15, 85)
    a.set_xlabel("photos of each class in the lesson")
    a.set_ylabel("right answers, %")
    title(a, "Six kinds of waste, photos that were not in the lesson")
    letter(a, "a", dx=-0.05)
    if (RESULTS / "own_layers.json").exists():
        for each, q in load("own_layers").items():
            for m in MODE_NAMES:
                a.plot([x[-1] if each == "all" else int(each)], [100 * q["layers"][m]], MARK[m], ms=8, mfc=PAPER, mec=MODE[m], mew=1.8, zorder=6, clip_on=False)
        a.plot([], [], "o", ms=8, mfc=PAPER, mec=SOFT, mew=1.8, label="all layers have learned")
    a.legend(loc="upper left", ncol=1)
    marks = {5: "v", 10: "D", 20: "s", 50: "o", 100: "^", None: "P"}
    for n, shade in zip(sizes, ["#c9c9c9", "#a9a9a9", "#8a8a8a", "#6b6b6b", "#454545", "#000000"]):
        rows = [r for r in d["rows"] if r["each"] == n]
        ring(b, [100 * r["own_exam"]["accurate"] for r in rows], [100 * r["right"]["accurate"] for r in rows], shade, marks[n], 7, label=f"{n or 'all'} photos", zorder=3)
    b.plot([20, 85], [20, 85], color=FAINT, lw=1, ls=(0, (2, 2)), zorder=1)
    b.text(79, 81.5, "equal", fontsize=TICK, color=SOFT, ha="right")
    b.set_xlim(20, 85)
    b.set_ylim(20, 85)
    b.set_xlabel("what the network expects of itself, %")
    b.set_ylabel("right answers, %")
    title(b, "Is the exam honest? Every mark is one lesson")
    letter(b, "b", dx=-0.07)
    b.legend(loc="upper left")
    return save_plot(fig, "own_classes")


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["lesson", "classes"]
    sys.exit(not all([globals()[w]() for w in wanted]))
