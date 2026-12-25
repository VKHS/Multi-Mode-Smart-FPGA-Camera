"""One figure per dataset for the pages in results/, and the schedule of the chain of circuits for chapter 10.

    python figures/scripts/datasets.py [mnist fashion cifar10 tinyimagenet schedule]
"""
import csv
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "scripts")]
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from style import *
from tables import processor_ms

from camnet import data

TAGS = {"mnist": "mnist", "fashion": "fashion-mnist", "cifar10": "cifar-10", "tinyimagenet": "tiny-imagenet"}
ORDER = ["eco", "fast", "balanced", "accurate"]
SERIAL, CHAIN = "#7ccfb8", "#00614c"                                       # lighter and darker than the engine: all three are logic
BLUES = LinearSegmentedColormap.from_list("share", ["#ffffff", "#d6e6fa", "#7fb2ee", "#257de0", "#0f3f7a"])
SHORT = {"automobile": "auto", "ankle boot": "boot", "airplane": "plane", "trousers": "trousers", "pullover": "pullover"}


def answers(tag):
    with (RESULTS / tag / "predictions.csv").open() as f:
        rows = list(csv.reader(f))
    return {h: np.array([r[i] for r in rows[1:]], float) for i, h in enumerate(rows[0])}


def cut(text, n):
    return text if len(text) <= n else text[:n - 1] + "…"


def dataset(task):
    tag = TAGS[task]
    s, a, d = json.loads((RESULTS / tag / "summary.json").read_text()), answers(tag), data.load(task, "test")
    y, z, sure = a["label"].astype(int), a["accurate"].astype(int), a["accurate_confidence"]
    many = len(d.classes) > 10
    fig = plt.figure(figsize=(11, 7.3))
    W, H = 11, 7.3
    at = lambda x, yy, w, h: fig.add_axes([x / W, yy / H, w / W, h / H])
    fig.text(0.3 / W, 7.07 / H, f"{TITLES[task]}: 10,000 test pictures, with the integers that the logic computes", fontsize=BASE + 1, va="center")

    # a, b: pictures. The surest right answer of ten classes, the surest wrong answers
    if many:                                                               # ten of the two hundred classes, evenly from the best to the worst
        share = np.array([(z[y == k] == k).mean() for k in range(len(d.classes))])
        chosen = np.argsort(-share, kind="stable")[np.linspace(0, len(share) * 0.9, 10).astype(int)]
    else:
        chosen = range(10)
    right = [max(np.flatnonzero((y == k) & (z == k)), key=lambda i: sure[i]) for k in chosen]
    wrong = sorted(np.flatnonzero(y != z), key=lambda i: -sure[i])[:10]
    for row, (which, letter_, text) in enumerate(((right, "a", "The surest right answer of " + ("ten classes" if many else "every class")), (wrong, "b", "The ten surest mistakes, label → answer"))):
        top = 6.72 - 1.36 * row
        fig.text(0.3 / W, top / H, letter_, fontsize=BASE + 1, fontweight="bold", va="center")
        fig.text(0.52 / W, top / H, text, fontsize=BASE, va="center")
        for j, i in enumerate(which):
            ax = at(0.35 + 1.045 * j, top - 0.98, 0.84, 0.84)
            img = d.x_test[i]
            ax.imshow(img if img.shape[2] == 3 else img[..., 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.axis("off")
            name = lambda k: cut(SHORT.get(d.classes[k], d.classes[k]), 14 if row == 0 else 9 if many else 8)
            if row == 0 or not many:
                t = name(y[i]) if row == 0 else f"{name(y[i])} → {name(z[i])}"
                fig.text((0.35 + 1.045 * j + 0.42) / W, (top - 1.11) / H, t, fontsize=TICK - (0.5 if len(t) > 13 else 0), ha="center", va="center", color=INK if row == 0 else ALERT)
            else:
                fig.text((0.35 + 1.045 * j + 0.42) / W, (top - 1.11) / H, cut(d.classes[y[i]], 14), fontsize=TICK - 0.5, ha="center", va="center", color=INK)
                fig.text((0.35 + 1.045 * j + 0.42) / W, (top - 1.27) / H, "→ " + cut(d.classes[z[i]], 13), fontsize=TICK - 0.5, ha="center", va="center", color=ALERT)

    # c: confusions, or the accuracy of every class
    low = 0.62
    if many:
        ax = at(0.95, low, 3.9, 2.75)
        for m in ORDER:
            share = np.sort([(a[m].astype(int)[y == k] == k).mean() for k in range(len(d.classes))])[::-1]
            ax.plot(np.arange(1, len(share) + 1), 100 * share, color=MODE[m], lw=1.8, label=m)
        ax.set(xlabel="classes, each mode sorted from its best to its worst", ylabel="right answers in a class, %", xlim=(0, 201), ylim=(0, 100))
        ax.legend(loc="upper right", title=None, handlelength=1.4)
        title(ax, "Some classes are easy, some hopeless")
    else:
        ax = at(1.05, low, 3.05, 2.75)
        m = np.zeros((10, 10), int)
        np.add.at(m, (y, z), 1)
        ax.imshow(np.sqrt(m / m.sum(1, keepdims=True)), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(10):
            for j in range(10):
                if m[i, j]:
                    ax.text(j, i, m[i, j], ha="center", va="center", fontsize=6.9 if m[i, j] > 99 else 7.2, color="white" if m[i, j] > 380 else INK if m[i, j] > 4 else FAINT)
        names = [SHORT.get(n, n) for n in d.classes]
        ax.set_xticks(range(10), names, rotation=0 if task == "mnist" else 45, ha="center" if task == "mnist" else "right", rotation_mode="anchor", fontsize=TICK - 0.5)
        ax.set_yticks(range(10), names, fontsize=TICK - 0.5)
        ax.tick_params(length=0)
        ax.grid(False)
        for e in ax.spines.values():
            e.set_visible(False)
        if task == "mnist":
            ax.set_xlabel("answer")
        ax.set_ylabel("label", labelpad=2)
        title(ax, "Mode accurate: which class is taken for which")
    letter(ax, "c", dx=-0.06 if many else -0.2, dy=1.025)

    # d: accuracy against speed, every design and every mode
    ax = at(5.75, low, 5.0, 2.75)
    acc = lambda k: 100 * s["modes"][k]["right"] / s["pictures"]
    clocks = lambda k, design: s["modes"][k]["clocks"][design]
    series = [("one multiplier", SERIAL, [1e8 / clocks(k, "one_multiplier") for k in ORDER]), ("two ARM cores", PS, [1e3 / np.mean(processor_ms(task, s["modes"][k]["profile"])) for k in ORDER]),
              ("multi-mode engine", PL, [1e8 / clocks(k, "engine") for k in ORDER])]
    ys = [acc(k) for k in ORDER]
    for text, color, xs in series:
        ax.plot(xs, ys, color=color, lw=1.6, zorder=2)
        for k, x, v in zip(ORDER, xs, ys):
            ring(ax, x, v, color, MARK[k], 8, zorder=3)
    span = max(ys) - min(ys)
    if "stream" in s["modes"]:
        with (RESULTS / tag / "implementations.csv").open() as f:
            pace = next((int(r["clocks"]) for r in csv.DictReader(f) if r["implementation"] == "Verilog, one circuit per layer" and r["clocks"]), None)
        if pace:
            ring(ax, 1e8 / pace, acc("stream"), CHAIN, "P", 10, zorder=4)
            place = dict(xytext=(10, 0), ha="left", va="center") if task == "cifar10" else dict(xytext=(0, 9), ha="center", va="bottom")        # where no other word stands
            ax.annotate("one circuit\nper layer", (1e8 / pace, acc("stream")), textcoords="offset points", fontsize=TICK, color=CHAIN, linespacing=1.1, **place)
            ys = ys + [acc("stream")]
    for (text, color, xs), dark in zip((("one\nmultiplier", *series[0][1:]), ("two ARM\ncores, model", *series[1][1:]), ("multi-mode\nengine", *series[2][1:])), ("#2c8a71", PS, "#00806a")):
        ax.annotate(text, (xs[0], acc("eco")), textcoords="offset points", xytext=(0, -8), ha="center", va="top", fontsize=TICK, color=dark, linespacing=1.1)
    for k, v in zip(ORDER, [acc(k) for k in ORDER]):
        ax.annotate(k, (series[2][2][ORDER.index(k)], v), textcoords="offset points", xytext=(8, 0), ha="left", va="center", fontsize=TICK, color=SOFT) if k != "eco" else None
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    every = [x for _, _, xs in series for x in xs] + [1e8 / 1089]
    ax.set_xlim(min(every) / 2, max(every) * 3)
    ax.set_ylim(min(ys) - 0.27 * span, max(ys) + 0.16 * span)
    ax.set(xlabel="pictures per second (logic at 100 MHz)", ylabel="right answers, %")
    title(ax, "The same modes on the processor and in the logic")
    letter(ax, "d", dx=-0.085, dy=1.025)
    return save_plot(fig, f"dataset_{task}")


def schedule():
    """When does every part of the chain work on which picture? Counted in the simulated Verilog."""
    d = json.loads((RESULTS / "rtl_stream_schedule.json").read_text())["mnist"]
    rows, tones = d["rows"], ["#bfe9de", "#5cc9ae", "#00977a", "#00614c"]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.88, bottom=0.135)
    names, ys, y = [], [], 0.0
    for r in rows:
        color = {"window": "mem", "depthwise": "dw", "pointwise": "pw"}[r["part"]]
        for k in range(4):
            ax.barh(y, r["last"][k] - r["first"][k], left=r["first"][k], height=0.74, color=tones[k], ec=PAPER, lw=0.5)
        ax.barh(y, 60, left=-85, height=0.74, color=EDGE[color], ec=PAPER)
        ys.append(y)
        names.append(r["part"])
        y += 1.0 if r["part"] != "pointwise" else 1.5
    for i in range(6):
        ax.text(-520, ys[3 * i + 1], f"layer {i + 1}", ha="right", va="center", fontsize=TICK, fontweight="bold")
    ax.set_yticks(ys, names, fontsize=TICK - 0.5)
    ax.set_ylim(ys[-1] + 0.9, -0.9)
    ax.set_xlim(-110, 5150)
    ax.set_xticks(range(0, 5150, 1089), [f"{v:,}" for v in range(0, 5150, 1089)])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("clocks since the first window; a new picture enters every 1,089")
    for k in range(4):
        r = rows[0]
        ax.text((r["first"][k] + r["last"][k]) / 2, -1.02, f"picture {k + 1}", ha="center", va="bottom", fontsize=TICK, color=SOFT)
    fig.text(0.012, 0.955, "Who works on which picture? Four digits on their way through the chain, counted in the simulated Verilog", fontsize=BASE + 0.5, va="center")
    return save_plot(fig, "chain_schedule")


if __name__ == "__main__":
    names = sys.argv[1:] or [t for t in TAGS if (RESULTS / TAGS[t] / "summary.json").exists()] + ["schedule"]
    sys.exit(not all([schedule() if n == "schedule" else dataset(n) for n in names]))
