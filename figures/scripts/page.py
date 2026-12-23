"""The film of the page for the README, the picture that goes with links to the project, and the picture of a lesson for Chapter 17.

    python web/build.py && python figures/scripts/page.py                 # needs Node.js 22 and Chrome, like web/browser.mjs, and OpenCV

The webcam of the lesson is a film too: two photos of TrashNet and an empty table, moved as if by an unsteady hand.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT, WIDTH = ROOT / "build" / "web", 840


def node(what, **more):
    subprocess.run(["node", str(ROOT / "figures" / "scripts" / "page.mjs"), str(ROOT / "build" / "site"), str(OUT), what], check=True, env={**os.environ, **more})


def webcam(path, seconds=7, fps=30):
    """A jar, a ball of foil, the empty table, for `seconds` each, as motion JPEG [480, 640]."""
    import cv2

    sys.path.insert(0, str(ROOT / "experiments"))
    from own import photos

    names, files = photos()
    there = {(names[k], i): f for k, i, f in files}
    jar, foil = (cv2.imdecode(np.frombuffer(there[key].getvalue(), np.uint8), cv2.IMREAD_COLOR) for key in (("glass", 302), ("metal", 141)))
    rng = np.random.default_rng(3)
    table = cv2.GaussianBlur(cv2.resize(jar[5:60, 5:120], (640, 480)), (0, 0), 40)
    with open(path, "wb") as f:
        for k, thing in enumerate((jar, foil, None)):
            for i in range(seconds * fps):
                t = i / fps
                if thing is None:
                    x = table * (0.97 + 0.03 * math.sin(t))
                else:
                    m = cv2.getRotationMatrix2D((256, 192), 14 * math.sin(0.9 * t + 2 * k), 1.55 + 0.25 * math.sin(1.3 * t + k))
                    m[:, 2] += 64 + 25 * math.sin(1.7 * t), 48 + 18 * math.cos(1.1 * t + k)
                    x = cv2.warpAffine(thing, m, (640, 480), borderMode=cv2.BORDER_REPLICATE)
                f.write(cv2.imencode(".jpg", np.clip(x + rng.normal(0, 2.5, x.shape), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())


def main():
    for f in OUT.glob("film_*.png"):
        f.unlink()
    webcam(OUT / "webcam.mjpeg")
    node("lesson", FILM=str(OUT / "webcam.mjpeg"))
    Image.open(OUT / "lesson.png").convert("RGB").save(ROOT / "figures" / "lesson.jpg", quality=88)
    node("preview")
    node("film")
    reel = json.loads((OUT / "film.json").read_text())
    c, times, files = reel["clip"], reel["times"], sorted(OUT.glob("film_*.png"))
    keep = [0]
    for i, t in enumerate(times):                                                          # eight pictures per second are enough
        if t - times[keep[-1]] >= 0.12:
            keep.append(i)
    shots = [Image.open(files[i]).convert("RGB").crop((0, round(c["top"]), c["width"], round(c["top"] + c["height"]))) for i in keep]
    shots = [s.resize((WIDTH, round(s.height * WIDTH / s.width)), Image.LANCZOS) for s in shots]
    times = [1000 * times[i] for i in keep] + [1000 * times[-1] + 1500]
    some = Image.fromarray(np.concatenate([np.asarray(s) for s in shots[:: max(1, len(shots) // 12)]]))
    palette = some.quantize(64, method=Image.Quantize.MEDIANCUT)                          # one for the whole film: nothing flickers that does not flicker
    frames, lengths = [], []
    for s, a, b in zip(shots, times, times[1:]):
        f = s.quantize(palette=palette, dither=Image.Dither.NONE)
        if frames and (np.asarray(f) == np.asarray(frames[-1])).all():
            lengths[-1] += b - a
        else:
            frames.append(f)
            lengths.append(b - a)
    path = ROOT / "figures" / "page.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[max(20, round(t / 10) * 10) for t in lengths], loop=0, optimize=False, disposal=1)
    if shutil.which("gifsicle"):                                                           # a third of the size
        subprocess.run(["gifsicle", "-O3", "--lossy=70", str(path), "-o", str(path)], check=True, stderr=subprocess.DEVNULL)
    shutil.copy(OUT / "preview.png", ROOT / "web" / "preview.png")
    print(f"{path.relative_to(ROOT)}: {len(frames)} pictures, {sum(lengths) / 1000:.1f} s, {path.stat().st_size / 1e6:.1f} MB; web/preview.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
