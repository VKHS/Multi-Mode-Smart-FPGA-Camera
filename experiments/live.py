"""What the live camera can stand: small objects, objects beside the middle, darkness, cluttered walls. With and without the steps of pynq/camera.py that
prepare a frame, on frames of 640 x 480 pixels drawn from the test pictures (demo/scenes.py). Two to three minutes.

    python experiments/live.py            # -> results/live.json, the tables of docs/15-tests.md

The networks are the ones of the accuracy tables; only what they get to see changes. Everything runs on the processor engine, which gives the sums of the logic.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pynq"), str(ROOT / "demo")]
import camera
import scenes
from camnet import data
from camnet.clocks import frame_clocks
from camnet.nets import tagged
from scenes import H, W, bicubic
from smartcam import SmartCamera, scale, squares

SIZES, LIGHTS = (90, 130, 200, 300, 420), (1, 0.5, 0.25, 0.1, 0.05)
MODES = ("fast", "accurate")


def noisy(f, rng, sigma=5):
    return np.clip(np.asarray(f, np.float32) + rng.normal(0, sigma, (H, W, 3)).astype(np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------- size and place
def grounds(task, n=4):
    """Sheets of paper or pieces of the belt with nothing on them."""
    right, scenes.pool = scenes.pool, lambda t, k, *more: (np.zeros((k, 32, 32, 1), np.uint8), np.zeros(k, int))
    try:
        out = []
        for seed in range(n):
            s = scenes.scene("digits" if task == "mnist" else "belt", 4, seed)
            out.append((s.sheet.crop((900, 20, 900 + W, 20 + H)), s.light) if task == "mnist" else (s.belt.crop((W, 0, 2 * W, H)), None))
        return out
    finally:
        scenes.pool = right


def put(task, ground, x, size, rng):
    """A digit or a garment, `size` pixels high or wide, somewhere in the middle square."""
    f, light = ground
    n, m = (size * 28 // 20 if task == "mnist" else size), max(0, (H - size) // 2 - 6)
    p, (dx, dy) = Image.fromarray(x[2:-2, 2:-2, 0]).resize((n, n), bicubic), rng.integers(-m, m + 1, 2)
    f, at = f.copy(), (int(W // 2 + dx - n // 2), int(H // 2 + dy - n // 2))
    if task == "mnist":
        ink = p.filter(ImageFilter.GaussianBlur(max(1, n / 112))).point(lambda v: min(255, max(0, 2 * v - 100)))
        f.paste(Image.new("RGB", (n, n), (30, 42, 112)), at, ink)
        return noisy(ImageChops.multiply(f, light), rng)
    f.paste(ImageChops.lighter(f.crop((*at, at[0] + n, at[1] + n)), p), at)
    return noisy(Image.merge("RGB", (f, f, f)), rng)


def whole(frame, task):
    """Without cutting out: the middle square, inverted if it is paper, its contrast stretched. This was the camera before December 2026."""
    x = scale(frame, 128, 1)[..., 0].astype(np.float32)
    edge = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    if np.median(edge) > 127:
        x, edge = 255 - x, 255 - edge
    low, high = np.percentile(edge, 90) + 12, np.percentile(x, 99.5)
    return (np.clip((x - low) / max(20.0, high - low), 0, 1) * 255).astype(np.uint8)


def anywhere(cam, n=200):
    out = {}
    for task in ("mnist", "fashion"):
        d, places = data.load(task, "test"), grounds(task)
        for size in SIZES:
            rng, hits = np.random.default_rng(size), {}
            for i in rng.permutation(len(d.x_test))[:n]:
                f = put(task, places[i % len(places)], d.x_test[i], size, rng)
                for step, x in (("whole frame", whole(f, task)), ("cut out", camera.like_the_dataset(f, task))):
                    for mode in MODES:
                        hits.setdefault((step, mode), []).append(cam.select(task, mode)(x).index == d.y_test[i])
            for (step, mode), h in hits.items():
                out.setdefault(task, {}).setdefault(step, {}).setdefault(mode, []).append(float(np.mean(h)))
        print(task, json.dumps(out[task]), flush=True)
    return out


# ---------------------------------------------------------------------- darkness
def dark(n=500):
    out = {}
    for task in ("cifar10", "tinyimagenet"):
        cam, d = SmartCamera(None, tasks=(task,)), data.load(task, "test")
        for light in LIGHTS:
            rng, hits = np.random.default_rng(1), {}
            for i in rng.permutation(len(d.x_test))[:n]:
                f = Image.new("RGB", (W, H), (26, 24, 22))
                f.paste(Image.fromarray(d.x_test[i]).resize((H, H), bicubic), ((W - H) // 2, 0))
                f = noisy(np.asarray(f, np.float32) * light, rng, 4)
                for step, x in (("as it is", f), ("levelled", camera.like_the_dataset(f, task))):
                    for mode in MODES:
                        hits.setdefault((step, mode), []).append(cam.select(task, mode)(x).index == d.y_test[i])
            for (step, mode), h in hits.items():
                out.setdefault(task, {}).setdefault(step, {}).setdefault(mode, []).append(float(np.mean(h)))
        print(task, json.dumps(out[task]), flush=True)
    return out


# ---------------------------------------------------------------------- search
def walls():
    y, x = np.mgrid[0:H, 0:W]
    rng, flat = np.random.default_rng(5), lambda *c: np.stack([np.broadcast_to(v, (H, W)) for v in c], 2)
    planks = 120 + 25 * np.sin(x / 3 + 3 * np.sin(y / 90)) + 30 * (x // 80 % 2)
    leaves = np.asarray(Image.fromarray(rng.integers(0, 256, (H // 16, W // 16, 3), np.uint8)).resize((W, H), bicubic), float)
    out = {"brown plaster": None, "smooth blue": flat(60 + 30 * y / H, 120 + 40 * y / H, 190 + 30 * x / W), "white": flat(*[225 + 15 * x / W] * 3), "dark grey": flat(*[60 + 30 * x / W] * 3),
           "wood": flat(planks + 30, planks - 5, planks - 50), "green leaves": leaves * [0.35, 0.7, 0.25] + 20, "books": rng.integers(30, 230, (1, W // 20, 3)).repeat(20, 1) * np.ones((H, 1, 1))}
    return {k: v if v is None else Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)) for k, v in out.items()}


def most_confident(cam, f, mode):
    """Without a comparison of the squares: the one with the highest probability. This was the camera before December 2026."""
    places = squares(f, 5, 3)
    p = cam.select(mode=mode).many([f[y:y + s, x:x + s] for x, y, s in places])
    k = int(p.max(1).argmax())
    return int(p[k].argmax()), places[k]


def search(cam, items=60, every=8):
    rules = {"most confident square, fast": lambda f: most_confident(cam, f, "fast"), "most confident square, accurate": lambda f: most_confident(cam, f, "accurate"),
             "what stands out, fast": lambda f: (lambda a, b: (a.index, b))(*cam.find(f, modes=("fast",))), "what stands out, accurate": lambda f: (lambda a, b: (a.index, b))(*cam.find(f, modes=("accurate",))),
             "fast searches, accurate decides": lambda f: (lambda a, b: (a.index, b))(*cam.find(f))}
    c = {m: frame_clocks(cam.nets["cifar10"].profiles[cam.modes["cifar10"][m]])[0] for m in MODES}
    pictures = dict(zip(rules, ((15, 0), (0, 15), (15, 0), (0, 15), (15, 9))))
    cam.select("cifar10")

    def judge(rule, wall=None, side=213):
        s = scenes.scene("search", items, 3)
        if side != s.side:
            s.side = side
            s.build()
        s.wall, n = wall or s.wall, np.zeros(3)
        for k in range(every // 2, s.frames, every):
            t = s.truth(k)
            index, (x, y, q) = rule(s.picture(k))
            place, right = np.hypot(x + q / 2 - t["box"][0] - side / 2, y + q / 2 - t["box"][1] - side / 2) < 80, index == t["label"]
            n += place, right, place and right
        return (n / len(range(every // 2, s.frames, every))).tolist()

    out = {name: dict(clocks=sum(k * c[m] for k, m in zip(pictures[name], MODES)), walls={w: judge(rule, wall) for w, wall in walls().items()}) for name, rule in rules.items()}
    for name, r in out.items():
        print(f"{name:34s}", f"{r['clocks']:10,d} clocks", {w: [round(100 * v) for v in t] for w, t in r["walls"].items()}, flush=True)
    sizes = {side: judge(rules["fast searches, accurate decides"], side=side) for side in (120, 160, 213, 270, 340)}
    print("size of the photo", {k: [round(100 * v) for v in t] for k, t in sizes.items()}, flush=True)
    return dict(rules=out, sizes=sizes)


if __name__ == "__main__":
    t, cam = time.time(), SmartCamera(None, tasks=[t for t in tagged("real") if t != "tinyimagenet"])
    result = dict(sizes=SIZES, lights=LIGHTS, anywhere=anywhere(cam), dark=dark(), search=search(cam))
    (ROOT / "results" / "live.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"-> results/live.json, {time.time() - t:.0f} s")
