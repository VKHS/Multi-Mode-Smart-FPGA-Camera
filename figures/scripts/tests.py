"""Figures of docs/15-tests.md: the steps of the smoke test, an object cut out, the demonstrations.

    python figures/scripts/tests.py [smoke cutout demos]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "pynq"), str(HERE.parents[1] / "demo")]
from PIL import Image
from style import *


def smoke():
    """Every step uses the parts that the steps before it have proved, and one or two new ones."""
    parts = [("files", "ps"), ("Python\npackages", "ps"), ("C++\nengine", "ps"), ("overlay,\nPYNQ", "ps"), ("registers", "pl"), ("clock", "pl"), ("DMA", "pl"), ("data port,\ncaches", "pl"),
             ("feature\nmemory", "pl"), ("tables", "pl"), ("arith-\nmetic", "pl"), ("com-\nmands", "pl"), ("reset", "pl"), ("web\npage", "ps"), ("webcam", "ps")]
    steps = [("1", "files", [0], []), ("2", "Python and its packages", [1], []), ("3", "120 pictures on the processor", [2], [0, 1]), ("4", "load the overlay, who is there?", [3, 4], [0, 1]),
             ("5", "count clocks for half a second", [5], [1, 3, 4]), ("6", "0.5 MB there and back", [6, 7, 8], [1, 3, 4, 5]), ("7", "dots counted, checked by a formula", [9, 10, 11], [1, 3, 4, 5, 6, 7, 8]),
             ("8", "306 KB of weights and constants", [], [0, 1, 3, 4, 5, 6, 7, 9]), ("9", "120 pictures in 12 modes", [], [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
             ("10", "48 pictures, 43 changes of the mode", [], [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]), ("11", "30 pictures, a second look if unsure", [], [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
             ("12", "an answer too long for its buffer", [12], [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]), ("13", "camera program, page, buttons", [13], [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
             ("14", "ten frames", [14], [1, 13])]
    c = Canvas(11, 5.9)
    X, Y, DX, DY = 3.35, 4.72, 0.503, 0.305
    c.text(0.3, 5.66, "One command, fourteen steps: each step adds a few parts of the system to those that are already proved", size=BASE + 1, ha="left")
    for i, (name, kind) in enumerate(parts):
        c.lines(X + DX * (i + 0.5), Y + 0.27 + (0.13 if "\n" in name else 0), name.split("\n"), color={"ps": "#4a30b8", "pl": "#00725c"}[kind], gap=0.145, size=TICK - 0.7)
    for j, (number, text, new, known) in enumerate(steps):
        y = Y - DY * (j + 1)
        c.text(0.42, y + DY / 2, number, bold=True, ha="right")
        c.text(0.52, y + DY / 2, text, ha="left")
        for i, (_, kind) in enumerate(parts):
            c.rect(X + DX * i + 0.03, y + 0.03, DX - 0.06, DY - 0.06, EDGE[kind] if i in new else TINT[kind] if i in known else "#f7f7f7")
    c.rect(X, 0.12, 0.3, 0.18, PS)
    c.rect(X + 0.34, 0.12, 0.3, 0.18, PL)
    c.text(X + 0.72, 0.21, "used for the first time: if this step fails, look here", ha="left")
    c.rect(X + 4.3, 0.12, 0.3, 0.18, TINT["ps"])
    c.rect(X + 4.64, 0.12, 0.3, 0.18, TINT["pl"])
    c.text(X + 5.02, 0.21, "used again, already proved", ha="left")
    return c.save("smoke")


def cutout():
    """From the frame to the picture of the network, for a digit on shadowed paper and a garment."""
    from camnet import data
    from scenes import scene

    fig = plt.figure(figsize=(11, 4.75))
    fig.text(0.3 / 11, 1 - 0.2 / 4.75, "Any size, anywhere in the middle square: the object is cut out before the network sees it", fontsize=BASE + 1, va="center")
    heads = ["the frame, its middle square", "grey, smaller, bright on dark", "the ground", "without it, stretched; the object", "what the network sees"]
    for r, (film, item, digit) in enumerate((("digits", 2, True), ("belt", 5, False))):
        s = scene(film, 20)
        f = s.picture(item * s.per_item + (2 if digit else 6))
        steps = []
        small = data.cut_out(f, digit, steps)
        x, ground, z, (columns, rows) = steps
        y0 = (2.2 - 2.12 * r) / 4.75
        left = 0.3
        for k, (head, w) in enumerate(zip(heads, (2.42, 1.82, 1.82, 1.82, 1.82))):
            ax = fig.add_axes([left / 11, y0, w / 11, 1.82 / 4.75])
            ax.axis("off")
            if r == 0:
                ax.set_title(head, fontsize=NOTE, pad=5)
            if k == 0:
                ax.imshow(f)
                ax.add_patch(Rectangle((80, 1), 479, 477, fill=False, ec=PL, lw=2))
            elif k == 4:
                ax.imshow(data.prepare(small[..., None], 32, 1)[..., 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            else:
                ax.imshow([x, ground, z][k - 1], cmap="gray", vmin=0, vmax=255)
                if k == 3:
                    ax.add_patch(Rectangle((columns[0] - 1, rows[0] - 1), columns[1] - columns[0] + 2, rows[1] - rows[0] + 2, fill=False, ec=PL, lw=2))
            left += w + 0.2
    fig.savefig(DIAGRAMS / "cutout.png", dpi=200)
    plt.close(fig)
    print("cutout.png")
    return True


# frames of the films: (demonstration, objects, frames)
SIMPLE = [("digits", 20, (3, 87, 230)), ("belt", 20, (62, 160, 189)), ("cameras", 8, (2, 17, 33))]
MEDIUM = [("search", 12, (3, 21, 38)), ("dusk", 40, (9, 82, 119)), ("slides", 40, (16, 34, 88))]


def demos():
    """Three frames of every demonstration, played on the processor with the clocks of the logic."""
    import play

    stage = play.Stage("count")
    for name, group in (("demos_simple", SIMPLE), ("demos_medium", MEDIUM)):
        rows = []
        for demo, items, frames in group:
            if demo == "slides" and not any((play.scenes_data() / f"tinyimagenet{s}.npz").exists() for s in ("", "_test")):
                continue
            text, _, pages, _ = play.ALL[demo](stage, items, True)
            print(f"  {demo}: {text}", flush=True)
            rows.append(np.concatenate([np.pad(np.asarray(pages[k]), ((0, 10), (0, 10), (0, 0)), constant_values=255) for k in frames], 1))
        width = min(r.shape[1] for r in rows)
        Image.fromarray(np.concatenate([r[:, :width] for r in rows])[:-10, :-10]).resize((2200, round(2200 * (sum(len(r) for r in rows) - 10) / (width - 10))), Image.LANCZOS).save(PLOTS / f"{name}.jpg", quality=86)
        print(f"{name}.jpg")
    return True


if __name__ == "__main__":
    ok = [f() for n, f in dict(smoke=smoke, cutout=cutout, demos=demos).items() if not sys.argv[1:] or n in sys.argv[1:]]
    sys.exit(not all(ok))
