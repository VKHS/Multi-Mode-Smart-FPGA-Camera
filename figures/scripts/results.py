"""Plots of the files in results/.

    python figures/scripts/results.py [name ...]
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from style import *

from camnet import data
from camnet.clocks import DESIGN, frame_clocks
from camnet.nets import MODES, TASKS, Profile, profiles, tagged

ORDER = ["eco", "fast", "balanced", "accurate"]
have = lambda name: (RESULTS / f"{name}.json").exists()
DONE = [t for t in tagged("real") if have(f"accuracy_{t}")]


def profile_of(task, name):
    w, r = name[1:].split("_r")
    return Profile(task, int(w) / 100, int(r))


def ms(task, name):
    return frame_clocks(profile_of(task, name))[0] / DESIGN.mhz / 1e3


def samples():
    """What the networks see: pictures of every dataset, and one of them at the sizes of the profiles."""
    tasks = [t for t in tagged("real") if (data.DATA / f"{t}.npz").exists()]
    fig = plt.figure(figsize=(11, 1.62 * len(tasks) + 0.45))
    H = fig.get_figheight()
    fig.text(0.3 / 11, 1 - 0.22 / H, "Four datasets, from simple to medium, and the sizes at which the profiles read them", fontsize=BASE + 1, va="center")
    pick = {"mnist": [0, 1, 2, 4, 7, 18], "fashion": [0, 1, 2, 6, 8, 18], "cifar10": [1, 4, 6, 7, 13, 12], "tinyimagenet": [8, 42, 47, 41, 29, 60]}
    for k, t in enumerate(tasks):
        d = data.load(t, "test")
        y = H - 0.55 - 1.62 * (k + 1) + 0.42
        fig.text(0.3 / 11, (y + 0.75) / H, TITLES[t], fontsize=NOTE, fontweight="bold")
        fig.text(0.3 / 11, (y + 0.52) / H, f"{len(d.classes)} classes", fontsize=TICK, color=SOFT)
        fig.text(0.3 / 11, (y + 0.32) / H, {"mnist": "digits, grey", "fashion": "clothes, grey", "cifar10": "objects, colour", "tinyimagenet": "photographs, colour"}[t], fontsize=TICK, color=SOFT)

        def show(x, img, size, text, color=INK):
            ax = fig.add_axes([x / 11, (y + (1.05 - size) / 2) / H, size / 11, size / H])
            ax.imshow(img if img.shape[2] == 3 else img[..., 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.axis("off")
            fig.text((x + size / 2) / 11, (y - 0.13) / H, text, fontsize=TICK, ha="center", color=color)

        for j, i in enumerate(pick[t]):
            name = d.classes[d.y_test[i]]
            show(1.95 + 0.95 * j, d.x_test[i], 0.86, name if len(name) < 13 else name[:12] + "…")
        x = 8.0
        i = pick[t][1]
        for s in TASKS[t]["sizes"]:
            size = 0.86 * (s / TASKS[t]["sizes"][0]) ** 0.75
            show(x, data.resize(d.x_test[i:i + 1], s)[0], size, f"{s} × {s}", SOFT)
            x += size + 0.28
    fig.savefig(PLOTS / "samples.png", dpi=200)
    plt.close(fig)
    print("samples.png")
    return True


def maps():
    """What the layers compute: the channels with the most structure after four layers, and the answer."""
    from camnet.integers import Network, run

    pick = {"mnist": 18, "fashion": 18, "cifar10": 1, "tinyimagenet": 42}
    tasks = [t for t in DONE if (data.DATA / f"{t}.npz").exists() or (data.DATA / f"{t}_test.npz").exists()]
    W, row = 11, 1.62
    H = row * len(tasks) + 0.4
    fig = plt.figure(figsize=(W, H))
    fig.text(0.3 / W, 1 - 0.2 / H, "The same four datasets on their way through the accurate networks" if len(tasks) == 4 else "On the way through the accurate networks", fontsize=BASE + 1, va="center")
    for k, t in enumerate(tasks):
        net, d, name = Network.load(t), data.load(t, "test"), MODES[t]["accurate"]
        prof, i = net.profiles[name], pick[t]
        x, trace = data.resize(d.x_test[i:i + 1], prof.size), []
        z = run(net, name, x, trace)[0] * net.logit[name]
        prob = np.exp(z - z.max())
        prob /= prob.sum()
        y = H - 0.4 - row * (k + 1) + 0.3
        box = lambda left, bottom, size: fig.add_axes([left / W, bottom / H, size / W, size / H])
        ax = box(0.3, y, 1.05)
        ax.imshow(x[0] if x.shape[3] == 3 else x[0, ..., 0], cmap="gray", interpolation="nearest")
        ax.axis("off")
        fig.text((0.3 + 0.525) / W, (y - 0.14) / H, f"{TITLES[t]}, {prof.size} × {prof.size}", fontsize=TICK, ha="center", color=SOFT)
        chosen = [0, 2, len(trace) // 2 - 3, len(trace) // 2 - 1]
        for j, n in enumerate(chosen):
            m = trace[2 * n + 1][0]
            best = np.argsort(-m.reshape(-1, m.shape[2]).std(0))[:6]
            left = 1.75 + 1.83 * j
            for c, ch in enumerate(best):
                ax = box(left + 0.535 * (c % 3), y + 0.535 * (1 - c // 3), 0.515)
                ax.imshow(m[..., ch], cmap="viridis", interpolation="nearest")
                ax.axis("off")
            fig.text((left + 0.79) / W, (y - 0.14) / H, f"layer {n + 1}: {m.shape[0]} × {m.shape[1]}, {m.shape[2]} channels", fontsize=TICK, ha="center", color=SOFT)
        for j, c in enumerate(np.argsort(-prob)[:3]):
            yy = y + 0.78 - 0.36 * j
            text = d.classes[c]
            fig.text(9.2 / W, (yy + 0.16) / H, text if len(text) < 15 else text[:14] + "…", fontsize=TICK, fontweight="bold" if c == d.y_test[i] else "normal")
            fig.text(10.75 / W, (yy + 0.16) / H, f"{100 * prob[c]:.0f} %", fontsize=TICK, ha="right")
            fig.add_artist(plt.Rectangle((9.2 / W, yy / H), 1.55 / W, 0.07 / H, fc="#e9e9e9", ec="none", transform=fig.transFigure))
            fig.add_artist(plt.Rectangle((9.2 / W, yy / H), 1.55 * prob[c] / W, 0.07 / H, fc=PL if j == 0 else FAINT, ec="none", transform=fig.transFigure))
    fig.savefig(PLOTS / "maps.png", dpi=200)
    plt.close(fig)
    print("maps.png")
    return True


def pareto():
    """Accuracy against time for every profile, with the four modes."""
    n = len(DONE)
    fig, axes = plt.subplots(1, n, figsize=(11, 4.1), squeeze=False)
    for ax, t, ch in zip(axes[0], DONE, "abcd"):
        r = load(f"accuracy_{t}")["profiles"]
        sizes = TASKS[t]["sizes"]
        for s, style in zip(sizes, ("-", (0, (5, 2)), (0, (1.5, 1.5)))):
            pts = sorted((ms(t, p), 100 * v["top1"]) for p, v in r.items() if p.endswith(f"_r{s}"))
            ax.plot(*zip(*pts), ls=style, color="#9a9a9a", lw=1.4, marker="o", ms=4, mfc=PAPER, mec="#9a9a9a", zorder=2, label=f"{s} × {s}")
        for m, p in MODES[t].items():
            x, y = ms(t, p), 100 * r[p]["top1"]
            ax.plot(x, y, MARK[m], color=MODE[m], ms=9, mec=PAPER, mew=1.2, zorder=4)
            right = m == "eco" and len(sizes) == 2
            ax.annotate(f"{m}\n{y:.1f} %", (x, y), xytext=(9 if right else -7, -7 if right else 4), textcoords="offset points", fontsize=TICK, ha="left" if right else "right", va="top" if right else "bottom", zorder=5)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo * 0.8, hi * 1.25)
        a, b = ax.get_ylim()
        ax.set_ylim(a - 0.14 * (b - a), b + 0.14 * (b - a))
        title(ax, f"{ch}   {TITLES[t]}")
        ax.legend(loc="lower right", title="input", title_fontsize=TICK, handlelength=2.4)
    axes[0][0].set_ylabel("correct answers, %")
    fig.supxlabel("milliseconds per picture in the logic, 100 MHz, logarithmic", fontsize=NOTE)
    fig.tight_layout(w_pad=1.5)
    return save_plot(fig, "pareto")


def ps_ladder():
    """The processor alone: from the interpreter to NEON on two cores."""
    r = load("ps_profile")
    e, two = r["engine"], r["two_core_speedup"]
    names = ["cifar10 w100_r32", "cifar10 w25_r32"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, n, ch in zip(axes, names, "ab"):
        macs = e[f"{n} neon"]["macs"]
        py = r["python"]["loops"]["instructions_per_mac"] * macs / r["clock_hz"] * 1e3
        rows = [("Python, loops", (py, 2 * py)), ("Python, NumPy", r["python"][f"numpy {n.split()[1]}"]["ms"]), ("C++, as written", e[f"{n} plain"]["ms"]), ("C++, compiler's NEON", e[f"{n} compiler"]["ms"]),
                ("C++, hand-made NEON", e[f"{n} neon"]["ms"]), ("the same on two cores", [v / two for v in e[f"{n} neon"]["ms"]])]
        logic = ms("cifar10", n.split()[1])
        for i, (name, (lo, hi)) in enumerate(rows):
            y = len(rows) - i
            ax.plot([lo, hi], [y, y], "-o", color=PS, lw=6, ms=6, mew=0, zorder=3)
            unit, k = (" s", 1e3) if lo >= 1e3 else (" ms", 1)
            f = lambda v: f"{v / k:.0f}" if v / k >= 20 else f"{v / k:.1f}"
            ax.text(hi * 1.3, y, (f(lo) if f(lo) == f(hi) else f"{f(lo)} to {f(hi)}") + unit, va="center", fontsize=TICK)
        ax.plot([logic], [0], "o", color=PL, ms=9, mec=PAPER, mew=1.2, zorder=4)
        ax.text(logic * 1.3, 0, f"{logic:.2f} ms", va="center", fontsize=TICK)
        ax.set_xscale("log")
        ax.set_yticks(range(len(rows) + 1), [x[0] for x in rows][::-1] and ["programmable logic"] + [x[0] for x in rows][::-1])
        ax.set_xlim(logic * 0.6, 2 * py * 14)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_ylim(-0.6, len(rows) + 0.6)
        ax.set_xlabel("milliseconds per picture, logarithmic")
        title(ax, f"{ch}   CIFAR-10, width {'1' if 'w100' in n else '0.25'}, 32 × 32: {macs / 1e6:.1f} M products")
    fig.tight_layout(w_pad=2)
    return save_plot(fig, "ps_ladder")


def pl_ladder():
    """What each step of parallelism is worth."""
    r = load("design_space")["ladder"]
    keys = ["cifar10 w100_r32", "cifar10 w25_r32"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, k, ch in zip(axes, keys, "ab"):
        rows = r[k]
        for i, q in enumerate(rows):
            y = len(rows) - i
            c = PL if q["how"] == "rtl" else PAPER
            ax.plot([min(x["ms"] for x in rows) * 0.5, q["ms"]], [y, y], color="#d5d5d5", lw=1, zorder=1)
            ax.plot(q["ms"], y, "o", ms=9, color=c, mec=PL, mew=1.6, zorder=3)
            ax.text(q["ms"] * 1.35, y, f"{q['ms']:.0f} ms" if q["ms"] > 20 else f"{q['ms']:.2f} ms", va="center", fontsize=TICK)
        ax.set_yticks(range(1, len(rows) + 1), [f"{q['step']}\n{q['multipliers']} product{'s' if q['multipliers'] > 1 else ''} per clock, {q['dsp']} DSP" for q in rows][::-1])
        ax.set_xscale("log")
        ax.set_xlim(min(q["ms"] for q in rows) * 0.5, max(q["ms"] for q in rows) * 6)
        ax.set_ylim(0.4, len(rows) + 0.6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_xlabel("milliseconds per picture at 100 MHz, logarithmic")
        title(ax, f"{ch}   CIFAR-10, width {'1' if 'w100' in k else '0.25'}, 32 × 32")
    axes[0].plot([], [], "o", ms=8, color=PL, label="simulated Verilog")
    axes[0].plot([], [], "o", ms=8, color=PAPER, mec=PL, mew=1.6, label="clock model")
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=2)
    return save_plot(fig, "pl_ladder")


def utilisation():
    """Products per clock in every layer, for the four widths: what narrow networks leave unused."""
    r = load("design_space")["layers"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw=dict(width_ratios=[1.12, 1]))
    ax = axes[0]
    widths = ["100", "75", "50", "25"]
    n = 8
    grid = np.array([[q["macs"] / q["clocks"] for q in r[f"cifar10 w{w}_r32"]["rows"][1:]] for w in widths])
    from matplotlib.colors import LinearSegmentedColormap

    ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("g", ["#eafaf6", "#00b894", "#00493b"]), vmin=0, vmax=304, aspect="auto")
    for i in range(4):
        for j in range(n):
            q = r[f"cifar10 w{widths[i]}_r32"]["rows"][1 + j]
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=TICK, color=PAPER if grid[i, j] > 170 else INK)
            if j < 7 and q["depthwise"] >= q["pointwise"]:
                ax.add_patch(Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, fc="none", ec=DW, lw=2))
    ax.set_xticks(range(n), [f"{j + 1}" for j in range(7)] + ["classes"])
    ax.set_yticks(range(4), [f"width {v}" for v in ("1", "0.75", "0.5", "0.25")])
    ax.grid(False)
    ax.set_xlabel("layer of the CIFAR-10 network, 32 × 32.  Orange frame: the depthwise step sets the pace")
    title(ax, "a   Products per clock, of 304 possible")
    ax = axes[1]
    for k, w in enumerate(widths):
        rows = r[f"cifar10 w{w}_r32"]["rows"]
        left = 0
        y = 3 - k
        for j, q in enumerate(rows):
            v = q["clocks"] / 1000
            slow = j > 0 and j < 8 and q["depthwise"] >= q["pointwise"]
            ax.barh(y, v, left=left, height=0.56, color="#bdbdbd" if j in (0, 8) else DW if slow else PW, ec=PAPER, lw=1.2)
            if v > 5:
                ax.text(left + v / 2, y, str(j), ha="center", va="center", fontsize=TICK, color=PAPER)
            left += v
        ax.text(left + 1, y, f"{left:.1f}", va="center", fontsize=TICK)
    ax.set_yticks(range(4), [f"width {v}" for v in ("0.25", "0.5", "0.75", "1")])
    ax.set_xlim(0, 92)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("thousand clocks per picture")
    for c, t in ((PW, "limited by the pointwise step"), (DW, "by the depthwise step"), ("#bdbdbd", "picture, classes")):
        ax.barh(0, 0, color=c, label=t)
    ax.legend(loc="lower right")
    title(ax, "b   Where the clocks go")
    fig.tight_layout(w_pad=1.5)
    return save_plot(fig, "utilisation")


def sweep():
    """Other sizes of the engine: speed against DSP slices."""
    pts = load("design_space")["sweep"]
    fig, ax = plt.subplots(figsize=(11, 4.0))
    colour = {1: "#c3dbf7", 2: "#2f77cf", 4: "#0f4a96"}
    mark = {1: "o", 3: "s"}
    for q in pts:
        if q["dsp"] > 330:
            continue
        ax.plot(q["dsp"], q["speed"], mark[q["dr"]], color=colour[q["px"]], ms=7, mec=PAPER, mew=0.9, zorder=3)
    ax.axvline(220, color=SOFT, lw=1.5, ls=(0, (4, 3)))
    ax.text(222, 0.06, "220 DSP slices: the chip", fontsize=TICK, color=SOFT)
    show = {(8, 16, 2, 1): ("this design: 8 × 16, 2 pixels", (116, 0.9)), (8, 8, 4, 1): ("8 × 8, 4 pixels", (150, 1.37)), (16, 8, 2, 3): ("16 × 8, 2 pixels, 3 kernel rows", (164, 1.56)),
            (8, 16, 1, 1): ("8 × 16, 1 pixel: no packing", (168, 0.12)), (8, 16, 2, 3): ("this design with 3 kernel rows: 224 slices", (262, 1.5))}
    for q in pts:
        k = (q["pi"], q["po"], q["px"], q["dr"])
        if k in show:
            text, at = show[k]
            own = k == (8, 16, 2, 1)
            ax.annotate(text, (q["dsp"], q["speed"]), xytext=at, fontsize=TICK, ha="center", va="center", fontweight="bold" if own else "normal", zorder=6, arrowprops=dict(arrowstyle="-", color=FAINT, lw=0.9, shrinkA=1, shrinkB=8 if own else 4))
            if own:
                ax.plot(q["dsp"], q["speed"], "o", color="none", mec=PL, mew=2.4, ms=12, zorder=5)
    for p, c in colour.items():
        ax.plot([], [], "o", color=c, ms=7, label=f"{p} pixel{'s' if p > 1 else ''} per clock")
    ax.plot([], [], "s", color=SOFT, ms=7, label="three kernel rows per clock")
    ax.legend(loc="upper left")
    ax.set_xlabel("DSP slices")
    ax.set_ylabel("relative speed, mean over all modes")
    ax.set_xlim(0, 335)
    ax.set_ylim(0, None)
    fig.tight_layout()
    return save_plot(fig, "sweep")


def cascade():
    """The adaptive mode: accuracy against mean time."""
    tasks = [t for t in tagged("real") if have(f"cascade_{t}")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(11, 4.2), squeeze=False)
    for ax, t, ch in zip(axes[0], tasks, "abcd"):
        r = load(f"cascade_{t}")
        to = lambda c: c / DESIGN.mhz / 1e3
        for m, p in r["modes"].items():
            s = r["single"][p]
            ax.plot(to(s["clocks"]), 100 * s["accuracy"], MARK[m], color=MODE[m], ms=8, mec=PAPER, mew=1.1, zorder=4)
            off, ha = ((4, 9), "right") if m == "accurate" else ((8, -8), "left")
            ax.annotate(m, (to(s["clocks"]), 100 * s["accuracy"]), xytext=off, textcoords="offset points", fontsize=TICK, ha=ha, va="center")
        f, a = r["modes"]["fast"], r["modes"]["accurate"]
        pts = r["chains"][f"{f} > {a}"]
        ax.plot([to(q["clocks"]) for q in pts], [100 * q["accuracy"] for q in pts], "-", color=PL, lw=2, zorder=3)
        q = next(q for q in pts if q["limit"] == 0.8)
        ax.plot(to(q["clocks"]), 100 * q["accuracy"], "*", color=PL, ms=15, mec=PAPER, mew=1, zorder=5)
        title(ax, f"{ch}   {TITLES[t]}", pad=24)
        ax.plot([0.035], [1.045], "*", color=PL, ms=11, mec="none", transform=ax.transAxes, clip_on=False)
        ax.text(0.09, 1.045, f"{100 * q['accuracy']:.2f} %, {to(q['clocks']):.3f} ms", transform=ax.transAxes, fontsize=NOTE, va="center")
        ax.set_xlim(0, 1.12 * to(max(q["clocks"] for q in pts)))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.08 * (hi - lo))
    axes[0][0].set_ylabel("correct answers, %")
    fig.subplots_adjust(left=0.062, right=0.99, top=0.865, bottom=0.215, wspace=0.26)
    fig.text(0.526, 0.125, "mean milliseconds per picture in the logic", fontsize=NOTE, ha="center", va="center")
    h = [plt.Line2D([], [], color=PL, lw=2), plt.Line2D([], [], color=PL, marker="*", ms=12, lw=0)]
    fig.legend(h, ["fast first, accurate when the confidence is below a limit of 0 to 1", "limit 0.8"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.526, 0.0))
    return save_plot(fig, "cascade")


def calibration():
    """Confidence against accuracy."""
    tasks = [t for t in tagged("real") if have(f"cascade_{t}")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(11, 3.4), squeeze=False, sharey=True)
    for ax, t, ch in zip(axes[0], tasks, "abcd"):
        r = load(f"cascade_{t}")
        ax.plot([0, 1], [0, 1], color=SOFT, lw=1.2, ls=(0, (4, 3)), zorder=1)
        for m in ("fast", "accurate"):
            q = r["calibration"][r["modes"][m]]
            b = [x for x in q["bins"] if x["share"] > 0.003]
            ax.plot([x["confidence"] for x in b], [x["accuracy"] for x in b], "-" + MARK[m], color=MODE[m], ms=6, mec=PAPER, mew=0.8, label=f"{m}: {100 * q['error']:.1f} %")
        ax.legend(loc="lower right", handlelength=1.6, title="mean error", title_fontsize=TICK)
        ax.set_xlim(0, 1.04)
        ax.set_ylim(0, 1.06)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25 %", "50 %", "75 %", "100 %"])
        ax.set_xticks([0, 0.5, 1], ["0", "50 %", "100 %"])
        ax.set_xlabel("confidence")
        title(ax, f"{ch}   {TITLES[t]}")
    axes[0][0].set_ylabel("correct answers")
    fig.tight_layout(w_pad=1.5)
    return save_plot(fig, "calibration")


def learning():
    """Accuracy on the test pictures while the supernets learn, with the epochs in which rounding is switched on."""
    tasks = [t for t in tagged("real") if have(f"training_{t}")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(11, 3.3), squeeze=False)
    for ax, t, ch in zip(axes[0], tasks, "abcd"):
        log = [r for r in load(f"training_{t}")["log"] if "epoch" in r]
        big, small = profiles(t)[0].name, profiles(t)[-1].name
        x = np.arange(1, len(log) + 1)
        first = next(i for i, r in enumerate(log) if r["phase"] == "integers")
        end = len(log) + 0.5 + 0.015 * len(log)
        ax.axvspan(first + 0.5, end, color="#ebebeb", lw=0, zorder=0, label="rounding switched on")
        ax.plot(x, [100 * r["train"] for r in log], color="#9a9a9a", lw=1.4, ls=(0, (5, 2)), label="largest, training pictures")
        for n, color, mark, text in ((big, MODE["accurate"], "o", "largest, test pictures"), (small, MODE["eco"], "v", "smallest, test pictures")):
            pts = [(i + 1, 100 * r[n]) for i, r in enumerate(log) if n in r]
            ax.plot(*zip(*pts), color=color, marker=mark, ms=6, mec=PAPER, mew=1, label=text)
        low = min(100 * r[n] for r in log for n in (big, small) if n in r)
        top = max(100 * r["train"] for r in log)
        top = max(top, max(100 * r[big] for r in log if big in r))
        ax.set_ylim(low - 0.25 * (top - low), top + 0.1 * (top - low))
        ax.set_xlim(0.5, end)
        title(ax, f"{ch}   {TITLES[t]}")
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("correct answers, %")
    fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    h, l = axes[0][0].get_legend_handles_labels()
    order = [l.index(t) for t in ("largest, training pictures", "largest, test pictures", "smallest, test pictures", "rounding switched on")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    return save_plot(fig, "learning")


def switching():
    """The price of a change, from another list of commands to another circuit."""
    d = load("reconfiguration")
    rows = [("another mode", "the next commands", (0, 0), MODE["fast"]), ("a guest mode", "constants, with every picture", (776 / 1e5, 1520 / 1e5), MODE["fast"]),
            ("another task", f"all tables, {d['tables_words'] * 8 / 1e3:.0f} KB", (d["tables_clocks"] / 1e5,) * 2, PL),
            ("another circuit", f"the frames that differ, {d['partial_bytes'] / 1e6:.2f} MB", (d["partial_ms_best"], d["partial_ms_driver"]), ALERT), ("another circuit", f"the whole chip, {d['full_bytes'] / 1e6:.2f} MB", (d["full_ms_best"], d["full_ms_driver"]), ALERT)]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    zero = 2e-3
    for i, (a, b, (lo, hi), color) in enumerate(rows):
        y = len(rows) - i
        if hi == 0:
            ax.plot([zero], [y], "<", color=color, ms=10, mec=PAPER, mew=1.2, zorder=4)
            ax.text(zero * 1.35, y, "0 clocks", va="center", fontsize=NOTE, fontweight="bold")
            continue
        ax.plot([lo, hi], [y, y], "-o", color=color, lw=6, ms=7, mew=0, zorder=3)
        f = lambda v: f"{v:.0f} ms" if v >= 2 else f"{v:.2f} ms" if v >= 0.1 else f"{v * 1e3:.0f} µs"
        ax.text(hi * 1.3, y, f(lo) if f(lo) == f(hi) else f"{f(lo)} to {f(hi)}", va="center", fontsize=NOTE, zorder=4, bbox=dict(fc=PAPER, ec="none", pad=1.5))
    for v, text in ((frame_clocks(profile_of("cifar10", "w100_r32"))[0] / 1e5, "one CIFAR-10 picture,\naccurate mode"), (1e3 / 30, "one frame\nof the webcam")):
        ax.axvline(v, color=FAINT, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(v, len(rows) + 0.72, text, fontsize=TICK, color=SOFT, ha="center", va="bottom", linespacing=1.15)
    ax.set_xscale("log")
    ax.set_xlim(zero * 0.8, 300)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_yticks([len(rows) - i for i in range(len(rows))], [f"{a}: {b}" for a, b, *_ in rows])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("milliseconds, logarithmic")
    fig.tight_layout()
    return save_plot(fig, "switching")


def bits():
    """Coarser weights without training, everywhere and section by section, and the repair by training."""
    d = load("bits_cifar10")
    names = d["profiles"]
    look = {names[0]: ("accurate", MODE["accurate"], "o"), names[1]: ("fast", MODE["fast"], "D")}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1, 1.6])
    for n in names:
        mode, color, mark = look[n]
        pts = [(8, 100 * d["reference"][n])] + [(int(b), 100 * r[n]) for b, r in d["everything"].items()]
        ax.plot(*zip(*pts), color=color, marker=mark, ms=7, mec=PAPER, mew=1.2, label=mode)
    ax.set_xlim(8.4, 2.6)
    ax.set_xticks([8, 7, 6, 5, 4, 3])
    ax.set_xlabel("bits of all weights, rounded without training")
    ax.set_ylabel("correct answers, %")
    ax.legend(loc="lower left")
    title(ax, "a   All sections together")
    ref, color = 100 * d["reference"][names[0]], MODE["accurate"]
    rows = [*d["sections"].items(), ("pointwise 2 to 7 together", d["chosen"])]
    total = sum(r["weights"] for r in d["sections"].values())
    ticks = []
    for i, (k, r) in enumerate(rows):
        y = len(rows) - i - 0.35 * (i == len(rows) - 1)
        ticks.append((y, f"{k}, {100 * r['weights'] / total:.1f} %"))
        v4, v3 = 100 * r["4"][names[0]] - ref, 100 * r["3"][names[0]] - ref
        bx.plot([v3, v4], [y, y], color="#c9c9c9", lw=2, zorder=1)
        bx.plot([v4], [y], "o", color=color, ms=8, mec=PAPER, mew=1.2, zorder=3, label="4 bits, rounded" if i == 0 else None)
        bx.plot([v3], [y], "o", color=PAPER, mec=color, mew=1.8, ms=7, zorder=3, label="3 bits, rounded" if i == 0 else None)
        if "trained" in r:
            bx.plot([100 * r["trained"][names[0]] - ref], [y], "*", color=PL, ms=14, mec=PAPER, mew=1, zorder=4, label="4 bits, trained")
    bx.set_yticks(*zip(*ticks))
    bx.grid(True, axis="x")
    bx.grid(False, axis="y")
    bx.set_xlim(None, 2)
    bx.set_xlabel("change of the accuracy in points, accurate mode")
    bx.legend(loc="center left", bbox_to_anchor=(0.01, 0.55))
    title(bx, "b   Some sections only, with their share of the weights")
    fig.tight_layout(w_pad=2)
    return save_plot(fig, "bits")


def pruning():
    """Three ways to fewer products, and what the engine makes of them."""
    z, acc = load("pruning_cifar10"), load("accuracy_cifar10")["profiles"]
    full = z["profile"]
    pick = lambda names: [(profile_of("cifar10", n).macs / 1e6, ms("cifar10", n), 100 * acc[n]["top1"]) for n in names]
    rows = [r for r in z["rows"] if r["accuracy"] > 0.5]
    curves = [("narrower, 32 × 32 pixels", pick([f"w{w}_r32" for w in (100, 75, 50, 25)]), MODE["accurate"], "o", "-"),
              ("smaller picture, width 1", pick([f"w100_r{r}" for r in (32, 24, 16)]), MODE["fast"], "D", (0, (5, 2))),
              ("zeros in the weights, without training", [(r["macs"] / 1e6, ms("cifar10", full), 100 * r["accuracy"]) for r in rows], "#8d8d8d", "X", (0, (1.5, 1.5)))]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for name, pts, color, mark, style in curves:
        for a, k in ((ax, 0), (bx, 1)):
            a.plot([p[k] for p in pts], [p[2] for p in pts], color=color, marker=mark, ls=style, ms=8, mec=PAPER, mew=1.1, label=name, zorder=3 if mark != "X" else 4)
    for r in rows[1:]:
        above = r["accuracy"] > 0.88
        ax.annotate(f"{100 * r['zeros']:g} %" + (" zeros" if above else ""), (r["macs"] / 1e6, 100 * r["accuracy"]), xytext=(0, 12) if above else (9, -2), textcoords="offset points", fontsize=TICK, color=SOFT, va="center", ha="center" if above else "left")
    ax.set_xlim(0, 22.5)
    bx.set_xlim(0, 0.87)
    ax.set_ylim(71.5, 91)
    ax.set_ylabel("correct answers, %")
    ax.set_xlabel("million products that are left")
    bx.set_xlabel("milliseconds per picture in the engine")
    bx.tick_params(labelleft=True)
    title(ax, "a   The work on paper")
    title(bx, "b   The time in the logic")
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(w_pad=2, rect=(0, 0.09, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    return save_plot(fig, "pruning")


def frame():
    """Where the time of one webcam frame goes, with and without the logic."""
    e = load("ps_profile")
    one, part, two = e["frame"]["32 3"]["ms"], [15 * v for v in e["frame"]["square 240, 32 3"]["ms"]], e["two_core_speedup"]
    period, limit = 1e3 / 30, 72
    rows = []
    for looks, cut, text in ((1, one, "one look"), (15, part, "15 looks")):
        for mode in ("accurate", "fast"):
            n = MODES["cifar10"][mode]
            ps, pl = [looks * v / two for v in e["engine"][f"cifar10 {n} neon"]["ms"]], looks * ms("cifar10", n)
            rows += [(f"{text}, {mode}", "processor alone", cut, ps, PS), ("", "with the logic", cut, [pl, pl], PL)]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for i, (name, how, cut, net, color) in enumerate(rows):
        y = len(rows) - i - 0.28 * (i % 2 == 0) - 0.55 * (i // 4) + 0.55
        a, b = sum(cut) / 2, sum(net) / 2
        ax.barh(y, a, height=0.5, color="#b9b9b9", zorder=2)
        ax.barh(y, min(b, limit - a), left=a, height=0.5, color=color, zorder=2)
        lo, hi = cut[0] + net[0], cut[1] + net[1]
        if hi < limit:
            ax.plot([lo, hi], [y, y], color=INK, lw=1, zorder=3)
            for v in (lo, hi):
                ax.plot([v, v], [y - 0.1, y + 0.1], color=INK, lw=1, zorder=3)
        f = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"
        ax.text(min(hi, limit) + 0.8, y, f"{f(lo)} to {f(hi)} ms" + (" →" if hi > limit else ""), va="center", fontsize=TICK, zorder=4)
        ax.text(-0.6, y, how, va="center", ha="right", fontsize=TICK, color=SOFT)
        if name:
            ax.text(-13, y - 0.36, name, va="center", ha="right", fontsize=NOTE)
    ax.axvline(period, color=ALERT, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(period, len(rows) + 1.0, "next frame of the webcam", fontsize=TICK, color=ALERT, ha="center", va="bottom")
    ax.set_xlim(0, limit + 14)
    ax.set_ylim(0.0, len(rows) + 0.95)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(True, axis="x")
    ax.set_xticks(range(0, 81, 10))
    ax.set_xlabel("milliseconds per frame of 640 × 480 pixels, CIFAR-10 networks")
    for k, (c, t) in enumerate((("#b9b9b9", "cut and scale, one core"), (PS, "network on two cores"), (PL, "network in the logic"))):
        ax.plot([], [], "s", color=c, ms=9, label=t)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
    fig.tight_layout()
    return save_plot(fig, "frame")


def live():
    """What the live camera can stand, with and without the steps that prepare a frame: size of the object, darkness, clutter."""
    if not have("live"):
        return False
    r = load("live")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.35), gridspec_kw=dict(width_ratios=(1, 1, 1.45)))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.185, top=0.8, wspace=0.24)
    fig.text(0.02, 0.955, "What the camera can stand, with (solid) and without (dashed) the steps that prepare a frame", fontsize=BASE + 1, va="center")
    for ax, key, before, after, x, tasks in ((axes[0], "anywhere", "whole frame", "cut out", [100 * v / 480 for v in r["sizes"]], ("mnist", "fashion")),
                                             (axes[1], "dark", "as it is", "levelled", [100 * v for v in r["lights"]], ("cifar10", "tinyimagenet"))):
        for t, c, m in zip(tasks, (PW, DW), "os"):
            for step, style in ((before, (0, (3, 2))), (after, "-")):
                y = [100 * v for v in r[key][t][step]["accurate"]]
                ax.plot(x, y, color=c, ls=style, lw=2)
                ring(ax, x, y, c, m)
            ax.text(*dict(mnist=(52, 103), fashion=(52, 81), cifar10=(13, 91), tinyimagenet=(13, 48))[t], TITLES[t], color={PW: "#1757ac", DW: "#b8460f"}[c], fontsize=NOTE, ha="center")
        ax.set_ylim(0, 108)
        ax.set_ylabel("right, % (accurate mode)")
    letter(axes[0], "a"), title(axes[0], "Small objects beside the middle")
    axes[0].set_xlabel("height of the object, % of the frame")
    letter(axes[1], "b"), title(axes[1], "The light goes out")
    axes[1].set_xscale("log")
    axes[1].set_xlim(110, 4.4)
    axes[1].set_xticks([100, 50, 25, 10, 5], ["100", "50", "25", "10", "5"])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].set_xlabel("brightness, % of daylight")
    ax, rules = axes[2], r["search"]["rules"]
    names = ["most confident square, accurate", "what stands out, accurate", "fast searches, accurate decides"]
    walls = list(rules[names[0]]["walls"])
    for k, (n, c, text) in enumerate(zip(names, ("#c9c9c9", MODE["fast"], MODE["accurate"]), ("most confident of 15 squares", "minus what all squares have in common", "fast searches, accurate decides"))):
        clocks = rules[n]["clocks"]
        ax.bar([i + 0.27 * (k - 1) for i in range(len(walls))], [100 * rules[n]["walls"][w][2] for w in walls], 0.25, color=c, label=f"{text}: {clocks / 1e5:.0f} ms")
    ax.set_xticks(range(len(walls)), [w.replace(" ", "\n") for w in walls])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 108)
    ax.set_ylabel("place and class right, %")
    ax.legend(loc="upper left", ncols=1, handlelength=1, borderaxespad=0.1, labelspacing=0.25)
    letter(ax, "c"), title(ax, "A photo on seven walls")
    return save_plot(fig, "live")


def resources():
    """How much of the chip each design takes."""
    b = load("overlay_build")
    chip = [("look-up tables", "lut", 53200), ("flip-flops", "ff", 106400), ("DSP slices", "dsp", 220), ("block memories", "bram36", 140)]
    names = [(n, t) for n, t in (("serial", "one multiplier"), ("multi", "multi-mode engine"), ("stream", "chain for MNIST"), ("stream_cifar10", "chain for CIFAR-10")) if n in b]
    fig, axes = plt.subplots(1, len(names), figsize=(11, 2.5), sharey=True)
    for ax, (n, text), ch in zip(axes, names, "abcd"):
        for i, (label, key, total) in enumerate(chip):
            y, v = len(chip) - i, b[n][key]
            ax.barh(y, 100, height=0.56, color="#efefef", zorder=1)
            ax.barh(y, 100 * v / total, height=0.56, color=PL, zorder=2)
            inside = v / total > 0.6
            ax.text(100 * v / total + (-2 if inside else 2), y, f"{v:,.0f}", va="center", ha="right" if inside else "left", fontsize=TICK, zorder=3)
        ax.set_yticks([len(chip) - i for i in range(len(chip))], [c[0] for c in chip])
        ax.set_xlim(0, 100)
        ax.grid(False)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([0, 50, 100], ["0", "50", "100 %"])
        title(ax, f"{ch}   {text}")
    fig.tight_layout(w_pad=2)
    return save_plot(fig, "resources")


FIGURES = [samples, maps, pareto, learning, bits, pruning, ps_ladder, pl_ladder, utilisation, sweep, cascade, calibration, switching, frame, live, resources]

if __name__ == "__main__":
    names = sys.argv[1:]
    sys.exit(not all([f() for f in FIGURES if not names or f.__name__ in names]))
