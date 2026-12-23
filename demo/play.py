"""Demonstrations that are tests: films from simple to medium datasets go through the complete camera program, and every one has to meet its marks.

    python3 demo/play.py                                 # on the PYNQ-Z2
    python3 demo/play.py --simulate                      # on a PC, with the simulated chip; a minute and a half
    python3 demo/play.py --processor digits belt         # only these two, without the logic; ten seconds
    python3 demo/play.py --simulate --films              # and a film of each into build/demo/

    digits     MNIST            digits on paper, large and small, high and low                   needs: 90 % of the frames right
    belt       Fashion-MNIST    clothes on a moving belt, the same film in every mode            the adaptive mode as good as the accurate one, in fewer clocks
    search     CIFAR-10         a photo somewhere on a wall: what is it, and where?              place right in 70 %, place and class in 45 %
    dusk       CIFAR-10         the light goes out and comes back                                in the dark three times as many right answers as without levelling
    slides     Tiny ImageNet    200 classes                                                      the right one among the first five in 55 %
    cameras    three datasets   three cameras, one chip, another mode with every frame           not one clock more than the pictures need alone

In the simulation the processor engine computes every picture, and every eighth transfer (--witness) also goes through the Verilog of the overlay: sums and
clocks have to be the same. --witness 1 sends everything through the Verilog, which takes six minutes.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "demo"), str(ROOT / "pynq"), str(ROOT)]
import camera
import film
from camnet import data
from camnet.clocks import frame_clocks
from camnet.nets import MODES
from camnet.program import Program
from scenes import Dusk, Film, scene
from smartcam import SmartCamera, open_board

OUT = ROOT / "build" / "demo"
scenes_data = lambda: data.DATA


class Counted:
    """In the place of the logic: the processor computes the same sums, and camnet/clocks.py knows the clocks."""
    mhz, kind, errors, clocks = 100, "counted", 0, 0

    def __init__(self, processor, program):
        self.processor, self.program, self.known = processor, program, {}

    def alone(self, task, name):
        """Clocks of one picture between others."""
        if (task, name) not in self.known:
            self.known[task, name] = frame_clocks(self.program.nets[task].profiles[name])[0] + self.program.extra_clocks(task, name) - 1
        return self.known[task, name]

    def run_many(self, jobs):
        jobs = list(jobs)
        self.clocks = 1 + sum(self.alone(task, name) for task, name, _ in jobs)
        return [self.processor.run(*j)[0] for j in jobs]

    def run(self, task, name, picture):
        s = self.run_many([(task, name, picture)])[0]
        return s, int(s.argmax())

    def run_batch(self, task, name, pictures):
        return np.array(self.run_many([(task, name, x) for x in pictures]))


class Witness(Counted):
    """And every n-th transfer also goes through the chip, which has to agree in every sum and in the number of clocks."""

    def __init__(self, processor, chip, every):
        super().__init__(processor, chip.program)
        self.chip, self.every, self.transfers = chip, every, 0
        self.mhz, self.kind = chip.mhz, chip.kind

    def run_many(self, jobs):
        jobs = list(jobs)
        sums = super().run_many(jobs)
        if self.transfers % self.every == 0:
            got = self.chip.run_many(jobs)
            if any((a != b).any() for a, b in zip(got, sums)) or self.chip.clocks != self.clocks:
                raise AssertionError(f"the chip disagrees: {jobs[0][:2]}, {self.chip.clocks} clocks, expected {self.clocks}")
        self.transfers += 1
        self.errors = self.chip.errors
        return sums


class Stage:
    """The camera for the demonstrations: the board, its simulation, the processor alone, or ("count") the processor with the clocks of the logic, for figures.
    Tiny ImageNet needs the tables of the chip for itself."""

    def __init__(self, how, witness=8, say=print):
        self.how, self.witness, self.say, self.board, self.cams = how, witness, say, None, {}

    def camera(self, task):
        tasks = ("tinyimagenet",) if task == "tinyimagenet" else ("mnist", "fashion", "cifar10")
        if tasks not in self.cams:
            self.cams.clear()                                              # one set of tables at a time
            self.board = self.board or (None if self.how in ("processor", "count") else open_board())
            cam = SmartCamera(self.board, tasks=tasks)
            if self.how == "simulate" and self.witness > 1:
                cam.logic = Witness(SmartCamera(None, tasks=tasks).logic, cam.logic, self.witness)
            if self.how == "count":
                cam.logic, cam.simulated = Counted(cam.logic, Program(list(cam.nets.values()), {t: list(m.values()) for t, m in cam.modes.items()})), True
            self.cams[tasks] = cam
        return self.cams[tasks]


def play(stage, s, mode, films=False, step=1):
    """A film through pynq/camera.py, no frame left out. Returns [(state, truth)], [page]."""
    cam = stage.camera(s.task)
    f = Film(s)
    if step > 1:                                                           # every step-th frame
        right = f.read

        def read():
            f.k += step - 1
            return right()

        f.read = read
    loop, rows, states, pages = camera.Loop(cam, f, s.task, mode, grid=s.grid, every=True), [], [], []
    while loop.step():
        states.append(loop.state)
        rows.append((loop.state, s.truth(f.k)))
        if films:
            pages.append(film.page(s.title, loop.picture, loop.small(), states, list(cam.modes[s.task]), f"frame {f.k + 1} of {s.frames}"))
    return rows, pages


def share(rows, good):
    known = [good(s, t) for s, t in rows if t["label"] is not None]
    return float(np.mean(known))


first = lambda s, t: s["top"][0][0] == s["label"]
clocks = lambda rows: float(np.mean([s["logic_ms"] for s, _ in rows]))


def objects(rows):
    """Share of the objects that are right when all frames of an object vote with their confidence."""
    votes = {}
    for s, t in rows:
        if t["label"] is not None:
            v = votes.setdefault(t["item"], ({}, s["label"]))[0]
            v[s["top"][0][0]] = v.get(s["top"][0][0], 0) + s["top"][0][1]
    return float(np.mean([max(v, key=v.get) == label for v, label in votes.values()]))


# ---------------------------------------------------------------------- the demonstrations: each returns a line, its marks [(text, value, limit)], and pages
def digits(stage, items, films):
    rows, pages = play(stage, scene("digits", items or 20), "auto", films)
    asked = share(rows, lambda s, t: s["used"] == "accurate")
    return f"{100 * share(rows, first):.0f} % of the frames and {100 * objects(rows):.0f} % of the digits right; the accurate network was asked for {100 * asked:.0f} % of the frames", [
        ("frames with the right digit", share(rows, first), 0.90), ("digits read", objects(rows), 0.90)], pages, dict(frames=share(rows, first), objects=objects(rows), asked=asked)


def belt(stage, items, films):
    out, pages = {}, []
    for mode in (*MODES["fashion"], "auto"):
        rows, p = play(stage, scene("belt", items or 20), mode, films and mode == "auto")
        known = [r for r in rows if r[1]["label"] is not None]
        out[mode], pages = dict(frames=share(rows, first), objects=objects(rows), ms=clocks(known)), p or pages
    a, b = out["auto"], out["accurate"]
    text = "clothes right: " + ", ".join(f"{m} {100 * v['objects']:.0f} %" + (f" ({v['ms']:.3f} ms)" if v["ms"] else "") for m, v in out.items())
    return text, [("clothes right in the adaptive mode", a["objects"], 0.75), ("compared with the accurate mode", a["objects"] - b["objects"] + 1, 0.95)] + (
        [("time in the logic saved", 1 - a["ms"] / b["ms"], 0.10)] if b["ms"] else []), pages, out


def search(stage, items, films):
    s = scene("search", items or 12)
    near = lambda st, t: np.hypot(st["box"][0] - t["box"][0], st["box"][1] - t["box"][1]) < 80
    rows, pages = play(stage, s, "auto", films, 4)
    place, both = share(rows, near), share(rows, lambda st, t: near(st, t) and first(st, t))
    return f"the place is right in {100 * place:.0f} %, place and class in {100 * both:.0f} % of {len(rows)} frames" + (f", {clocks(rows):.1f} ms per frame in the logic" if clocks(rows) else ""), [
        ("place", place, 0.70), ("place and class", both, 0.45)], pages, dict(place=place, both=both, ms=clocks(rows))


def dusk(stage, items, films):
    s = scene("dusk", items or 40)
    rows, pages = play(stage, s, "auto", films)
    night = lambda r: [x for x in r if x[1]["light"] < 0.15]
    right, camera.brighten = camera.brighten, lambda f: f
    try:
        without, _ = play(stage, s, "auto")
    finally:
        camera.brighten = right
    a, b, c = share(rows, first), share(night(rows), first), share(night(without), first)
    return f"{100 * a:.0f} % right in all, {100 * b:.0f} % below 15 % of daylight; without levelling {100 * c:.0f} % there", [
        ("right in the dark", b, 0.60), ("gained in the dark by levelling", b - c, 0.40)], pages, dict(all=a, dark=b, dark_without=c)


def slides(stage, items, films):
    rows, pages = play(stage, scene("slides", items or 40), "auto", films, 2)
    five = share(rows, lambda s, t: s["label"] in [n for n, _ in s["top"]])
    return f"{100 * share(rows, first):.0f} % right, {100 * five:.0f} % among the first five of 200 classes", [
        ("right", share(rows, first), 0.30), ("among the first five", five, 0.55)], pages, dict(first=share(rows, first), five=five)


def cameras(stage, items, films):
    """Three films at once. Every frame is one transfer with three pictures for three networks, each of them in a mode drawn by lot."""
    class Photos(Dusk):
        """The slide show with the light on."""
        darkest = 1.0

    n = items or 8
    rng, cam = np.random.default_rng(3), stage.camera("mnist")
    three = [scene("digits", n), scene("belt", n), Photos(n)]
    pages, hits, spent, alone, changes, last = [], [[], [], []], 0, 0, 0, (None,) * 3
    for k in range(min(s.frames for s in three)):
        frames, modes = [s.picture(k) for s in three], [str(rng.choice(list(MODES[s.task]))) for s in three]
        answers = cam.mixed([(s.task, m, camera.like_the_dataset(f, s.task)) for s, m, f in zip(three, modes, frames)])
        total = round(answers[0].clocks * 3)
        spent, changes, last = spent + total, changes + sum(a != b for a, b in zip(modes, last)), modes
        if stage.how != "processor":
            alone += sum(Counted(None, cam.logic.program).alone(s.task, MODES[s.task][m]) for s, m in zip(three, modes)) + 1
        for i, (s, a) in enumerate(zip(three, answers)):
            t = s.truth(k)["label"]
            hits[i] += [] if t is None else [a.index == t]
        if films:
            pages.append(three_cameras(frames, three, modes, answers, [s.truth(k)["label"] for s in three], total, k))
    right = [float(np.mean(h)) for h in hits]
    text = "right: " + ", ".join(f"{s.task} {100 * r:.0f} %" for s, r in zip(three, right)) + f"; {changes} changes of the mode"
    marks = [("right, mean of the three cameras", float(np.mean(right)), 0.80)]
    if spent and stage.how != "board":
        text += f" and of the network in {spent:,} clocks, exactly what the pictures need alone" if spent == alone else f"; {spent:,} clocks, expected {alone:,}"
        marks.append(("clocks as expected", float(spent == alone), 1.0))
    return text, marks, pages, dict(right=right, changes=changes, clocks=spent, alone=alone)


def three_cameras(frames, scenes, modes, answers, labels, total, k):
    from PIL import Image, ImageDraw

    f = Image.new("RGB", (976, 408), film.PAPER)
    d = ImageDraw.Draw(f)
    d.text((16, 12), "Three cameras, three networks, one chip", fill=film.INK, font=film.font(17, True))
    for i, (x, s, m, a, t) in enumerate(zip(frames, scenes, modes, answers, labels)):
        X = 16 + 318 * i
        f.paste(Image.fromarray(x).resize((308, 231)), (X, 44))
        film.box(d, (X, 284, X + 92, 308), 6, film.COLOUR[m])
        film.write(d, (X + 46, 296), m, film.INK, film.font(13), "mm")
        d.text((X + 104, 284), f"{a.name}  {100 * a.confidence:.0f} %", fill=film.INK, font=film.font(18, True))
        good = None if t is None else a.index == t
        d.text((X, 318), "between two objects" if good is None else "right" if good else "wrong", fill=film.SOFT if good is None else film.GOOD if good else film.BAD, font=film.font(13))
    d.text((16, 356), f"frame {k + 1}: one transfer, three pictures" + (f", {total:,} clocks = {total / 1e5:.2f} ms at 100 MHz, none of them for changing network or mode" if total else ""), fill=film.INK, font=film.font(14))
    return f


ALL = dict(digits=digits, belt=belt, search=search, dusk=dusk, slides=slides, cameras=cameras)


def main(arguments=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=list(ALL), metavar="demo", help=", ".join(ALL))
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--processor", action="store_true")
    ap.add_argument("--items", type=int, help="objects per film")
    ap.add_argument("--films", action="store_true", help="write a film and a sheet of every demonstration into build/demo/")
    ap.add_argument("--witness", type=int, default=8, help="in the simulation: every n-th transfer goes through the Verilog as well")
    ap.add_argument("--save", action="store_true", help="keep the report as results/demos.json, for the table of docs/15-tests.md")
    a = ap.parse_args(arguments)
    unknown = [n for n in a.names if n not in ALL]
    if unknown:
        ap.error(f"no demonstration {unknown[0]!r}, only {', '.join(ALL)}")
    if a.simulate:
        os.environ["SMARTCAM_SIMULATE"] = os.environ.get("SMARTCAM_SIMULATE") or "1"
    how = "processor" if a.processor else "simulate" if os.environ.get("SMARTCAM_SIMULATE") else "board"
    stage, report, failed = Stage(how, a.witness), {}, 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        t = time.time()
        try:
            text, marks, pages, values = ALL[name](stage, a.items, a.films)
        except RuntimeError as e:
            if "needs the test pictures" not in str(e):
                raise
            print(f"{name:9s} skipped: {e}", flush=True)
            report[name] = dict(result="skipped", text=str(e))
            continue
        good = all(v >= limit for _, v, limit in marks)
        failed += not good
        print(f"{name:9s} {'ok' if good else 'FAILED'}  {text}  ({time.time() - t:.0f} s)", flush=True)
        for what, v, limit in marks:
            if v < limit:
                print(f"{'':10s}mark not met: {what} {v:.3f}, needed {limit:.3f}")
        report[name] = dict(result="ok" if good else "failed", text=text, marks=[dict(what=w, value=v, limit=l) for w, v, l in marks], values=values, seconds=round(time.time() - t, 1))
        if pages:
            report[name]["film"] = str(film.save(pages, OUT / name).relative_to(ROOT))
            film.sheet([pages[int(i)] for i in np.linspace(len(pages) * 0.04, len(pages) * 0.96, 6)], OUT / f"{name}.png")
    logic = [c.logic for c in stage.cams.values()]
    report["how"] = dict(how=how, witness=a.witness if how == "simulate" else None)
    (OUT / "demo.json").write_text(json.dumps(report, indent=1) + "\n")
    if a.save:
        (ROOT / "results" / "demos.json").write_text(json.dumps(report, indent=1) + "\n")
    if how == "simulate" and logic and isinstance(logic[0], Witness):
        print(f"every {a.witness}th transfer also went through the Verilog, with the same sums in the same clocks")
    print("All demonstrations met their marks." if not failed else f"{failed} demonstrations did not meet their marks.", "Report: build/demo/demo.json")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
