"""The placed designs: where every look-up table, flip-flop, memory and DSP slice sits on the XC7Z020.

    python figures/scripts/diagrams_chip.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from style import *

PART = {"DMA and registers": "#191919", "control": PL, "protocol": PL, "feature memory": "#8d8d8d", "front end": DW, "back end": PW, "accelerator": PW, "classes": "#dd78aa",
        # the layers of the streaming design alternate between two families, so neighbours stay apart
        "layer 1": "#0d3f80", "layer 2": "#b8460f", "layer 3": PW, "layer 4": DW, "layer 5": "#7fb2ee", "layer 6": "#f9b08c", "layer 7": "#4a6d99"}
TITLE = {"serial": "one multiplier", "multi": "multi-mode engine", "stream": "chain for MNIST", "stream_cifar10": "chain for CIFAR-10"}
N = 5                                                   # a tile of two slices is drawn with N x N points


def draw(ax, name):
    z = np.load(RESULTS / f"overlay_cells_{name}.npz")
    cells, chip, parts = z["cells"], z["chip"], [str(p) for p in z["parts"]]
    chip = chip[chip[:, 1] != 9]
    at = {x: i for i, x in enumerate(sorted(set(chip[:, 0].tolist())))}         # only the columns with logic, memory or DSP slices; the wires between them are left out
    w, h = len(at), int(chip[:, 3].max()) + 2
    img = np.ones((h * N, w * N, 3), np.float32)
    back = {0: "#f1f1f1", 3: "#dfe9f6", 4: "#e2e2e2"}
    for x, k, y0, y1 in chip:
        img[y0 * N:(y1 + 1) * N, at[x] * N:(at[x] + 1) * N] = to_rgb(back[int(k)])
    logic = cells[np.isin(cells[:, 2], (0, 1, 2, 5))]
    fill = {}
    for x, y, _, p in logic[np.lexsort((logic[:, 3], logic[:, 1], logic[:, 0]))]:
        n = fill.get((x, y), 0)
        if n < N * N and int(x) in at:
            img[y * N + N - 1 - n // N, at[int(x)] * N + n % N] = to_rgb(PART[parts[p]])
            fill[x, y] = n + 1
    ax.imshow(img, extent=(0, w, h, 0), interpolation="nearest", aspect="auto")
    side = next(i for i, x in enumerate(sorted(at)) if chip[chip[:, 0] == x][:, 2].min() < 50)      # the processor takes the upper left corner
    ax.add_patch(Rectangle((0.1, 0), side - 0.4, 103, fc=TINT["ps"], ec=PS, lw=0.8, zorder=2))
    ax.text((side - 0.2) / 2, 52, "Processor", ha="center", va="center", fontsize=TICK, fontweight="bold", color="#4a30b8", rotation=90, zorder=4)
    for x, y, k, p in cells[np.isin(cells[:, 2], (3, 4, 6))]:
        tall = {3: 2.5, 4: 5, 6: 2.5}[int(k)]
        ax.add_patch(Rectangle((at[int(x)] + 0.08, y + 1 - tall), 0.84, tall - 0.5, fc=PART[parts[p]], ec="none", zorder=3))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return parts


def floorplan():
    b = load("overlay_build")
    names = [n for n in TITLE if n in b]
    H = 6.0
    fig = plt.figure(figsize=(11, H))
    fig.text(0.3 / 11, 1 - 0.24 / H, "The strategies on the same chip: every placed look-up table, flip-flop, memory and DSP slice", fontsize=BASE + 1, va="center")
    for k, n in enumerate(names):
        x = 0.3 + 2.67 * k
        ax = fig.add_axes([x / 11, 1.75 / H, 2.4 / 11, 3.55 / H])
        parts = draw(ax, n)
        d = b[n]
        fig.text(x / 11, 5.46 / H, f"{'abcd'[k]}   {TITLE[n]}", fontsize=NOTE, fontweight="bold", va="center")
        for i, p in enumerate(parts):
            col, row = divmod(i, 5)
            fig.add_artist(Rectangle(((x + 1.25 * col) / 11, (1.46 - 0.19 * row) / H), 0.11 / 11, 0.11 / H, fc=PART[p], ec="none", transform=fig.transFigure))
            fig.text((x + 0.16 + 1.25 * col) / 11, (1.515 - 0.19 * row) / H, p.replace("DMA and registers", "DMA, registers"), fontsize=TICK - 0.5, va="center")
        fig.text(x / 11, 0.42 / H, f"{d['lut']:,} LUT, {d['ff']:,} FF", fontsize=TICK, color=SOFT, va="center")
        fig.text(x / 11, 0.25 / H, f"{d['dsp']} DSP, {d['bram36']:g} BRAM", fontsize=TICK, color=SOFT, va="center")
        fig.text(x / 11, 0.08 / H, f"{d['wires']:,} wires, {d['mhz']:.0f} MHz", fontsize=TICK, color=SOFT, va="center")
    DIAGRAMS.mkdir(exist_ok=True)
    fig.savefig(DIAGRAMS / "floorplan.png", dpi=200)
    plt.close(fig)
    print("floorplan.png")
    return True


if __name__ == "__main__":
    sys.exit(not floorplan())
