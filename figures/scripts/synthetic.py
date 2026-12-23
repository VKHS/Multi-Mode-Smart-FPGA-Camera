"""Figures of docs/16-synthetic.md. Everything in them comes from computed pictures and says so.

    python figures/scripts/synthetic.py [known stimuli shapes planted limit truth factors disturbances robust choice]
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from matplotlib.colors import LinearSegmentedColormap
from style import *

from camnet import data, known, synthetic
from camnet.integers import run
from camnet.synthetic import KINDS, dots, shapes, with_noise

ORDER = ["eco", "fast", "balanced", "accurate"]
BLUES = LinearSegmentedColormap.from_list("map", ["#ffffff", "#c7ddf8", PW, "#0c2f63"])
BEST, BEST16 = INK, FAINT


def tag(fig, text="synthetic data", x=0.988, y=0.985):
    """The label that every figure of this chapter carries."""
    fig.text(x, y, text, fontsize=TICK, color="#7a4a00", ha="right", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="#fff3d6", ec="#e0b34c", lw=0.8), zorder=20)


def picture(fig, x, y, s, img, cmap="gray", vmin=0, vmax=255, frame="#a5a5a5"):
    """An image of s x s inches with its lower left corner at (x, y) inches."""
    w, h = fig.get_size_inches()
    ax = fig.add_axes([x / w, y / h, s / w, s / h])
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(True), side.set_color(frame), side.set_linewidth(0.8)
    return ax


# ------------------------------------------------------------------ networks whose answers are known
def known_networks():
    """Two hand-made networks at work, with the maps that the chip computes."""
    c = Canvas(11, 5.95)
    fig = c.fig
    c.text(0.25, 5.72, "Two networks made by hand: what they have to answer is known before they run", size=BASE + 1, ha="left")
    # ---- counting
    net, name, n = known.counter("mnist"), "w100_r32", 7
    x = dots(n, 32, seed=11)
    trace = []
    sums = run(net, name, x[None], trace)[0]
    maps = [trace[2 * i + 1][0][..., 0] for i in (0, 1, 3)]
    y, s = 3.42, 1.55
    c.text(0.25, 5.36, "Counting:", bold=True, ha="left")
    c.text(1.0, 5.36, "every white pixel is worth 15. Steps of two add 2 × 2 pixels, so the sum over a map never changes", ha="left")
    at = [0.25, 2.3, 4.35, 6.4]
    heads = ["the picture, 7 white pixels", "after layer 1, 32 × 32", "after layer 2, 16 × 16", "after layer 4, 8 × 8"]
    for i, (px, m) in enumerate(zip(at, [x[..., 0], *maps])):
        picture(fig, px, y, s, m, "gray" if i == 0 else BLUES, 0, 255 if i == 0 else 30)
        c.text(px + s / 2, y + s + 0.13, heads[i])
        c.text(px + s / 2, y - 0.13, f"sum {int(m.sum()) if i else f'{n} × 255'}" + (f" = {n} × 15" if i else ""), color=SOFT)
        if i:
            c.arrow([(px - 0.42, y + s / 2), (px - 0.08, y + s / 2)])
    ax = fig.add_axes([8.55 / 11, (y + 0.02) / 5.95, 2.2 / 11, (s - 0.05) / 5.95])
    ax.bar(range(10), (sums - sums.min()) / 1e6, color=[PW if k == sums.argmax() else "#bcd6f5" for k in range(10)], width=0.72)
    ax.set_xticks(range(10)), ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    c.text(9.65, y + s + 0.13, "score of the classes 0 to 9")
    c.text(9.65, y - 0.32, "largest for 7, by a formula", color=SOFT)
    c.arrow([(8.05, y + s / 2), (8.45, y + s / 2)])
    # ---- lines
    net = known.compass("mnist")
    x = known.line(32, "/", 4, 200)
    trace = []
    sums = run(net, name, x[None], trace)[0][:4]
    first, last = trace[0][0], trace[-1][0]
    y0, s2 = 0.42, 0.98
    c.text(0.25, 2.86, "Finding a direction:", bold=True, ha="left")
    c.text(1.72, 2.86, "four filters, one for each direction. A pixel on a line gives 6 with its own filter and at most 2 beside it or with another one", ha="left")
    picture(fig, at[0], 0.62, s, x[..., 0])
    c.text(at[0] + s / 2, 0.62 + s + 0.13, "the picture")
    c.arrow([(1.86, 0.62 + s / 2), (2.2, 0.62 + s / 2)])
    names = ["across  —", "slash  /", "upright  |", "backslash  \\"]
    for k in range(4):
        px = 2.3 + 1.52 * k
        kernel = picture(fig, px, 2.02, 0.42, known.LINES[k].reshape(3, 3), LinearSegmentedColormap.from_list("k", ["#f8c9b4", "#ffffff", DW]), -2, 2)
        for i, v in enumerate(known.LINES[k]):
            kernel.text(i % 3, i // 3, f"{v}".replace("-", "−"), ha="center", va="center", fontsize=6.5)
        c.text(px + 0.5, 2.23, names[k], ha="left")
        picture(fig, px, y0 + 0.42, s2, first[..., k], BLUES, 0, 15)
        c.text(px + s2 / 2, y0 + 0.27, f"sum {int(first[..., k].sum())}", color=INK if k == sums.argmax() else SOFT, bold=k == sums.argmax())
    c.text(5.35, 0.36, "the maps after the first filters; behind all six layers the sums are still the same", color=SOFT)
    assert [int(last[..., k].sum()) for k in range(4)] == [int(first[..., k].sum()) for k in range(4)]
    ax = fig.add_axes([8.95 / 11, 0.72 / 5.95, 1.6 / 11, 1.4 / 5.95])
    ax.bar(range(4), (sums - sums.min()) / 1e6, color=[PW if k == sums.argmax() else "#bcd6f5" for k in range(4)], width=0.66)
    ax.set_xticks(range(4), ["—", "/", "|", "\\"]), ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=BASE)
    ax.spines["left"].set_visible(False)
    c.text(9.75, 2.3, "score of the four directions")
    c.arrow([(8.38, 0.62 + s / 2), (8.8, 0.62 + s / 2)])
    tag(fig)
    return c.save("known_networks")


def stimuli():
    """The pictures at the edges of the arithmetic."""
    pictures = synthetic.stimuli(16, 3)
    names = list(pictures)
    cols = 13
    rows = -(-len(names) // cols)
    c = Canvas(11, 0.62 + 1.1 * rows)
    c.text(0.2, 0.42 + 1.1 * rows, "Pictures at the edges of what a byte and a map can hold (here 16 × 16)", size=BASE + 1, ha="left")
    for i, n in enumerate(names):
        x, y = 0.2 + (i % cols) * 0.822, 0.18 + 1.1 * (rows - 1 - i // cols) + 0.3
        picture(c.fig, x, y - 0.02, 0.66, pictures[n])
        words = n.replace("checks, inverted", "checks,\ninverted").replace("last of the first row", "last of the\nfirst row").replace("first of the last row", "first of the\nlast row").replace("all but the border", "all but\nthe border")
        words = words if "\n" in words else words.replace(" ", "\n", 1) if len(words) > 10 else words
        c.lines(x + 0.33, y - 0.12, words.split("\n"), size=7.4, gap=0.12)
    tag(c.fig, y=0.96)
    return c.save("stimuli")


# ------------------------------------------------------------------ the dataset
DB = ((64, "+12 dB"), (32, "+6 dB"), (23, "+3 dB"), (16, "0 dB"), (11, "−3 dB"), (8, "−6 dB"))


def shape_sheet():
    """Ten shapes, fainter from row to row; beside them how often the best possible observer is right."""
    _, _, how = shapes(10, first=70, background=80, sigma=16, contrast=8, kind=np.arange(10), area=96)
    c = Canvas(11, 5.6)
    c.text(0.2, 5.36, "The dataset “shapes”: ten classes of equal area, fainter from row to row in the same noise", size=BASE + 1, ha="left")
    s, left, top = 0.7, 1.62, 4.22
    for k, n in enumerate(KINDS):
        c.text(left + 0.75 * k + s / 2, top + s + 0.13, n)
    c.lines(9.98, top + s + 0.3, ["best observer", "right"], gap=0.15)
    try:
        rows = {(r["value"], r["observer"]): float(r["accuracy"]) for r in csv.DictReader(open(RESULTS / "synthetic_conditions.csv")) if r["sweep"] == "contrast"}
    except FileNotFoundError:
        rows = {}
    for r, (contrast, db) in enumerate(DB):
        x, _ = with_noise(how, first=70, contrast=contrast)
        y = top - 0.75 * r
        c.text(left - 0.12, y + s / 2 + 0.08, f"contrast {contrast}", ha="right")
        c.text(left - 0.12, y + s / 2 - 0.1, f"noise 16: {db}", ha="right", color=SOFT, size=TICK - 0.5)
        for k in range(10):
            picture(c.fig, left + 0.75 * k, y, s, x[k, ..., 0], vmin=16, vmax=176)
        v = rows.get((str(contrast), "best, 32 pixels"))
        c.text(9.98, y + s / 2, "" if v is None else f"{100 * v:.0f} %", size=BASE + 1, bold=True)
    c.text(0.2, 0.22, "Only the shape tells the class. Place, angle, size, background, contrast and noise are drawn at random, and all of them are known for every picture.", ha="left", color=SOFT)
    tag(c.fig)
    return c.save("shapes")


# ------------------------------------------------------------------ results
def conditions(sweep):
    """{observer: (values, accuracies, lows, highs)} of results/synthetic_conditions.csv"""
    out = {}
    for r in csv.DictReader(open(RESULTS / "synthetic_conditions.csv")):
        if r["sweep"] == sweep:
            for column, k in zip(out.setdefault(r["observer"], ([], [], [], [])), ("value", "accuracy", "low", "high")):
                column.append(float(r[k]))
    return {k: tuple(np.array(c) for c in v) for k, v in out.items()}


STYLE = {"best, 32 pixels": dict(color=INK, lw=2.4, ls="-"), "best, 16 pixels": dict(color=FAINT, lw=2, ls=(0, (4, 2)))}


def curves(ax, sweep, x=lambda v: v, modes=ORDER, best=True, band=True):
    d = conditions(sweep)
    for name in [*(STYLE if best else ()), *modes]:
        if name not in d:
            continue
        v, a, lo, hi = d[name]
        if name in STYLE:
            ax.plot(x(v), 100 * a, **STYLE[name], zorder=3)
        else:
            ax.plot(x(v), 100 * a, color=MODE[name], zorder=4)
            ring(ax, x(v), 100 * a, MODE[name], MARK[name], 6, zorder=5)
        if band and name in STYLE:
            ax.fill_between(x(v), 100 * lo, 100 * hi, color=STYLE[name]["color"], alpha=0.12, lw=0)
    return d


def keys(ax, names, **kw):
    """A legend with the lines and markers of the modes and of the best observers."""
    from matplotlib.lines import Line2D

    text = {"best, 32 pixels": "best possible, 32 pixels", "best, 16 pixels": "best possible, 16 pixels"}
    marks = [Line2D([], [], **STYLE[n]) if n in STYLE else Line2D([], [], color=MODE[n], marker=MARK[n], markeredgecolor=PAPER, markersize=7) for n in names]
    return ax.legend(marks, [text.get(n, n) for n in names], **kw)


def limit():
    """Accuracy against contrast, for the modes and for the best possible observer; the distance between them."""
    r = load("synthetic_shapes")
    c, noise = r["contrast"], r["noise"]
    fig = plt.figure(figsize=(11, 4.7))
    ax = fig.add_axes([0.062, 0.14, 0.50, 0.66])
    curves(ax, "contrast", lambda v: 20 * np.log10(v / noise))
    ax.axhline(75, color=FAINT, lw=1, ls=(0, (2, 3)))
    ax.axhline(10, color=FAINT, lw=1, ls=(0, (2, 3)))
    ax.text(15, 11.5, "guessing", ha="right", color=SOFT, fontsize=TICK)
    ax.set_xlabel("contrast of the shape against the noise, dB"), ax.set_ylabel("right answers, %")
    ax.set_xlim(-12.6, 15.6), ax.set_ylim(0, 103), ax.set_xticks(range(-12, 16, 3), [f"{v:+d}".replace("-", "−") if v else "0" for v in range(-12, 16, 3)])
    keys(ax, [*STYLE, *ORDER], loc="lower right", bbox_to_anchor=(1.0, 0.13))
    title(ax, "Fainter and fainter shapes in the same noise")
    letter(ax, "a")
    bx = fig.add_axes([0.72, 0.14, 0.265, 0.66])
    names = ["best, 32 pixels", "best, 16 pixels", "accurate", "auto", "balanced", "fast", "eco"]
    for i, n in enumerate(names):
        y, t, (lo, hi) = -i, c[n]["threshold"], c[n]["interval"]
        color = MODE.get(n, STYLE.get(n, {}).get("color", SOFT))
        bx.plot([lo, hi], [y, y], color=color, lw=2)
        ring(bx, [t], [y], color, MARK.get(n, "o"), 8)
        if n != names[0]:
            bx.text(max(hi, t) + 0.35, y, f"+{c[n]['behind']:.1f} dB", va="center", fontsize=NOTE)
    t0 = c[names[0]]["threshold"]
    bx.axvline(t0, color=INK, lw=1, ls=(0, (2, 3)), zorder=0)
    bx.set_yticks([-i for i in range(len(names))], ["best possible, 32 pixels", "best possible, 16 pixels", *names[2:]])
    top = max(c[n]["interval"][1] for n in names)
    bx.set_xlim(np.floor(t0) - 0.5, top + 2.6), bx.set_ylim(-len(names) + 0.4, 0.6)
    bx.grid(axis="x", visible=True), bx.grid(axis="y", visible=False)
    bx.set_xlabel("contrast for 75 % right answers, dB")
    title(bx, "What each mode needs, and how much more than the best")
    bx._left_title.set_position((-0.45, 1.0))
    bx.text(-0.48, 1.04, "b", transform=bx.transAxes, fontsize=BASE + 1, fontweight="bold", ha="right", va="bottom")
    fig.text(0.0215, 0.945, "No network can be above the black line: the rest is not in the picture", fontsize=BASE + 1, va="center")
    tag(fig, y=0.965)
    return save_plot(fig, "synthetic_limit")


LOOKS = (("sure and right", "sure at once, and right", "#cfcfcf"), ("sure and wrong", "sure at once, and wrong", ALERT),
         ("asked, corrected", "asked again: corrected", PL), ("asked, right before and after", "asked again: was right already", "#9fdccb"),
         ("asked, made worse", "asked again: a right answer lost", "#f0a3a3"), ("asked, still wrong, but it could be known", "asked again: still wrong, avoidable", DW),
         ("asked, still wrong, nobody can be sure", "asked again: still wrong, and nobody can be sure", "#f7c4a8"))


def truth():
    """Claimed confidence against the true probability, and what the second looks achieve."""
    r = load("synthetic_shapes")["standard"]
    fig = plt.figure(figsize=(11, 4.7))
    ax = fig.add_axes([0.062, 0.14, 0.37, 0.66])
    ax.plot([0, 100], [0, 100], color=INK, lw=1, ls=(0, (2, 3)))
    ax.text(62, 54, "claimed = true", rotation=37, color=SOFT, fontsize=TICK, ha="center", va="center")
    for m in ORDER:
        b = [q for q in r["modes"][m]["bins"] if q["pictures"] >= 30]
        x, y = [100 * q["confidence"] for q in b], [100 * q["truth"] for q in b]
        ax.plot(x, y, color=MODE[m])
        ring(ax, x, y, MODE[m], MARK[m], 7)
    ax.axvline(80, color=FAINT, lw=1, ls=(0, (2, 3)))
    ax.text(79, 4, "below: a second look", ha="right", color=SOFT, fontsize=TICK)
    ax.set_xlim(8, 102), ax.set_ylim(0, 102)
    ax.set_xlabel("confidence that the mode claims, %"), ax.set_ylabel("true probability that its answer is right, %")
    keys(ax, ORDER, loc="upper left")
    title(ax, "Is the confidence honest?")
    letter(ax, "a")
    bx = fig.add_axes([0.735, 0.14, 0.215, 0.66])
    d = r["second looks"]
    for i, (k, text, color) in enumerate(LOOKS):
        bx.barh(-i, 100 * d[k], color=color, height=0.66)
        bx.text(100 * d[k] + 1, -i, f"{100 * d[k]:.1f} %", va="center", fontsize=NOTE)
    bx.set_yticks([-i for i in range(len(LOOKS))], [t for _, t, _ in LOOKS])
    bx.set_xlim(0, 100 * max(d[k] for k, _, _ in LOOKS) * 1.28)
    bx.grid(visible=False), bx.grid(axis="x", visible=True)
    bx.set_xlabel("share of the pictures, %")
    title(bx, "What the adaptive mode does with its second looks")
    bx._left_title.set_position((-1.22, 1.0))
    bx.text(-1.25, 1.04, "b", transform=bx.transAxes, fontsize=BASE + 1, fontweight="bold", ha="right", va="bottom")
    fig.text(0.0215, 0.945, "Held against the truth: for a computed picture the probability of every answer is known", fontsize=BASE + 1, va="center")
    tag(fig, y=0.965)
    return save_plot(fig, "synthetic_truth")


def factors():
    """One factor at a time: loudness, size, place, angle."""
    fig = plt.figure(figsize=(11, 7.6))
    boxes = [[0.062, 0.555, 0.415, 0.31], [0.565, 0.555, 0.415, 0.31], [0.062, 0.085, 0.415, 0.31], [0.565, 0.085, 0.415, 0.31]]
    a, b, c, d = (fig.add_axes(q) for q in boxes)
    curves(a, "level")
    a.set_xlabel("noise, grey levels; the contrast is always 1.5 times as large"), a.set_xticks([4, 8, 12, 16, 20, 24])
    title(a, "The same ratio, everything fainter to the left")
    curves(b, "area", np.log2)
    v = [24, 34, 48, 68, 96, 136, 192, 272]
    b.axvspan(np.log2(43), np.log2(152), color="#f2f2f2", zorder=0)
    b.text(np.log2(81), 3, "sizes seen in training", ha="center", color=SOFT, fontsize=TICK)
    b.set_xticks(np.log2(v), v), b.set_xlabel("area of the shape, pixels; contrast 1.5 times the noise")
    title(b, "Smaller and larger than in training")
    curves(c, "place", best=False)
    c.axvspan(-0.3, 4.5, color="#f2f2f2", zorder=0)
    c.text(2.1, 3, "places seen in training", ha="center", color=SOFT, fontsize=TICK)
    c.set_xlim(-0.3, 12.3), c.set_xticks(range(0, 13, 2)), c.set_xlabel("distance from the middle, pixels; contrast 3 times the noise")
    title(c, "Away from the middle")
    curves(d, "angle", best=False)
    for k in range(4):
        d.axvline(22.5 * k, color="#e4e4e4", lw=6, zorder=0)
    d.text(1.8, 3, "grey: angles seen in training", ha="left", color=SOFT, fontsize=TICK)
    d.set_xticks([0, 22.5, 45, 67.5], ["0°", "22.5°", "45°", "67.5°"]), d.set_xlabel("angle; contrast twice the noise")
    title(d, "At angles between those of the training")
    for ax, s in zip((a, b, c, d), "abcd"):
        ax.set_ylim(0, 103), ax.set_ylabel("right answers, %")
        letter(ax, s)
    keys(a, [*STYLE, *ORDER], loc="lower center", bbox_to_anchor=(1.17, 1.165), ncol=6, columnspacing=1.6, handletextpad=0.5)
    fig.text(0.0215, 0.972, "One factor changes, everything else stays as it is", fontsize=BASE + 1, va="center")
    tag(fig)
    return save_plot(fig, "synthetic_factors")


def disturbances():
    """What the nine disturbances do to one real picture."""
    from experiments.disturbed import DISTURBANCES, disturb

    x = data.load("cifar10", "test").x_test[[44, 1]]
    c = Canvas(11, 7.75)
    c.text(0.2, 7.52, "Nine disturbances in seven steps, from left to right; the first column is the picture as it is", size=BASE + 1, ha="left")
    s = 0.66
    for r, (name, (axis, _, levels)) in enumerate(DISTURBANCES.items()):
        y = 6.52 - 0.785 * r
        c.text(1.98, y + s / 2 + 0.09, name, ha="right", bold=True)
        c.text(1.98, y + s / 2 - 0.09, axis, ha="right", color=SOFT, size=TICK - 0.5)
        for k, v in enumerate(levels):
            px = 2.15 + 1.09 * k
            picture(c.fig, px, y, s, disturb(x[:1], name, v)[0])
            c.text(px + s + 0.06, y + s / 2, f"{v:g}", ha="left", color=SOFT)
    tag(c.fig, "real picture, synthetic disturbance")
    return c.save("disturbances")


def disturbed():
    """{(network, disturbance, mode): (levels, accuracies)}, in the order of the experiment"""
    out = {}
    for r in load("synthetic_disturbed")["rows"]:
        v = out.setdefault((r["network"], r["disturbance"], r["mode"]), ([], []))
        v[0].append(r["level"]), v[1].append(100 * r["accuracy"])
    return out


def robust(task="cifar10"):
    """What the four modes stand: one panel for each disturbance."""
    from experiments.disturbed import DISTURBANCES

    d = disturbed()
    fig = plt.figure(figsize=(11, 8.6))
    for i, (name, (axis, _, levels)) in enumerate(DISTURBANCES.items()):
        r, c = divmod(i, 3)
        ax = fig.add_axes([0.055 + 0.322 * c, 0.685 - 0.302 * r, 0.283, 0.195])
        for m in ORDER:
            y = d[task, name, m][1]
            ax.plot(range(len(levels)), y, color=MODE[m])
            ring(ax, range(len(levels)), y, MODE[m], MARK[m], 5.5)
        ax.axhline(10, color=FAINT, lw=1, ls=(0, (2, 3)))
        ax.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
        ax.set_ylim(0, 100), ax.set_xlabel(axis, labelpad=2)
        if c == 0:
            ax.set_ylabel("right answers, %")
        title(ax, name, pad=5)
    keys(ax, ORDER, loc="center", bbox_to_anchor=(0.565, 0.967), bbox_transform=fig.transFigure, ncol=4)
    fig.text(0.0215, 0.967, f"{TITLES[task]}: what each mode stands. Dotted: guessing", fontsize=BASE + 1, va="center")
    tag(fig, "real pictures, synthetic disturbance")
    return save_plot(fig, "synthetic_robust")


def choice():
    """Where another mode is better than the accurate one: which, and by how many points."""
    from experiments.disturbed import DISTURBANCES

    d, names = disturbed(), list(DISTURBANCES)
    fig = plt.figure(figsize=(11, 7.5))
    for t, task in enumerate(TITLES):
        r, c = divmod(t, 2)
        ax = fig.add_axes([0.125 + 0.462 * c, 0.535 - 0.43 * r, 0.392, 0.335])
        for i, name in enumerate(names):
            a = {m: np.array(d[task, name, m][1]) for m in ORDER}
            for k in range(8):
                best = max(ORDER, key=lambda m: a[m][k])
                gain = a[best][k] - a["accurate"][k]
                other = best != "accurate" and gain >= 1
                ax.add_patch(Rectangle((k + 0.03, -i - 0.94), 0.94, 0.88, fc=MODE[best] if other else "#ececec", lw=0))
                ax.text(k + 0.5, -i - 0.5, f"+{gain:.0f}" if other else f"{a['accurate'][k]:.0f}", ha="center", va="center", fontsize=TICK, color=PAPER if other else SOFT)
        ax.set_xlim(0, 8), ax.set_ylim(-9, 0), ax.grid(visible=False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks([-i - 0.5 for i in range(9)], names if c == 0 else [])
        ax.set_xticks([0.5, 7.5], ["not at all", "ruined"])
        ax.tick_params(length=0)
        title(ax, TITLES[task])
    for k, (m, text) in enumerate((("eco", "eco is better, by so many points"), ("fast", "fast is better"), ("balanced", "balanced is better"), (None, "accurate is the best, right in % of the pictures"))):
        x = (0.125, 0.375, 0.51, 0.665)[k]
        fig.patches.append(Rectangle((x, 0.028), 0.022, 0.026, fc=MODE.get(m, "#ececec"), transform=fig.transFigure, figure=fig))
        fig.text(x + 0.028, 0.041, text, fontsize=NOTE, va="center")
    fig.text(0.0215, 0.965, "The accurate mode is not always the best one: in noise and out of focus, a smaller picture wins", fontsize=BASE + 1, va="center")
    tag(fig, "real pictures, synthetic disturbance", y=0.98)
    return save_plot(fig, "synthetic_choice")


def sturdy():
    """MNIST, trained with clean pictures and with some disturbed ones: the same networks, the same arithmetic."""
    from experiments.disturbed import DISTURBANCES
    from matplotlib.lines import Line2D

    d, names = disturbed(), list(DISTURBANCES)
    fig = plt.figure(figsize=(11, 3.75))
    for i, name in enumerate(names[:4]):
        axis, _, levels = DISTURBANCES[name]
        ax = fig.add_axes([0.055 + 0.2415 * i, 0.27, 0.208, 0.475])
        for m in ("fast", "accurate"):
            for network, ls in (("mnist", (0, (2, 1.5))), ("mnist_sturdy", "-")):
                y = d[network, name, m][1]
                ax.plot(range(len(levels)), y, color=MODE[m], ls=ls, lw=1.8)
                ring(ax, range(len(levels)), y, MODE[m], MARK[m], 5)
        ax.axhline(10, color=FAINT, lw=1, ls=(0, (2, 3)))
        ax.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
        ax.tick_params(axis="x", labelsize=7.6)
        ax.set_ylim(0, 103), ax.set_xlabel(axis, labelpad=2)
        if i == 0:
            ax.set_ylabel("right answers, %")
        else:
            ax.set_yticklabels([])
        title(ax, name, pad=5)
    marks = [Line2D([], [], color=SOFT, ls=(0, (2, 1.5))), Line2D([], [], color=SOFT)] + [Line2D([], [], color=MODE[m], marker=MARK[m], markeredgecolor=PAPER, markersize=7) for m in ("fast", "accurate")]
    fig.legend(marks, ["trained with clean pictures", "every second training picture disturbed", "fast", "accurate"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.0215, 0.93, "MNIST: the weakness sits in the training pictures, not in the network and not in its integers", fontsize=BASE + 1, va="center")
    tag(fig, "real pictures, synthetic disturbance", y=0.965)
    return save_plot(fig, "synthetic_sturdy")


FIGURES = dict(known=known_networks, stimuli=stimuli, shapes=shape_sheet, limit=limit, truth=truth, factors=factors, disturbances=disturbances, robust=robust, choice=choice, sturdy=sturdy)

if __name__ == "__main__":
    ok = [FIGURES[n]() for n in sys.argv[1:] or FIGURES]
    sys.exit(not all(ok))
