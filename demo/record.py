"""Records the web page of the camera for the main page of the repository: figures/results/camera.gif.

    python demo/record.py                  # needs Google Chrome or Chromium, pip install playwright, and ffmpeg; two minutes

Nothing is staged: the page is the one of pynq/camera.py, the buttons are pressed in the browser, and every answer comes from the simulated overlay. Only the
films have less noise than a real sensor, because a GIF would become ten times as large.
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "demo"), str(ROOT / "pynq"), str(ROOT)]
os.environ.setdefault("SMARTCAM_SIMULATE", "1")
import camera
from play import Stage
from scenes import Film, scene

RATE, SIZE = 7, (1130, 530)
# film, button to press, frames of the film
PARTS = [("digits", "mnist", list(range(2, 31))), ("belt", "fashion", list(range(3, 45, 2))), ("search", "cifar10", list(range(6, 90, 4))), ("dusk", None, list(range(8, 100, 5)))]


class Revue:
    """The parts one after the other, as one source."""

    def __init__(self):
        self.films, self.label = {}, None
        for name, _, _ in PARTS:
            s = scene(name, 20 if name == "dusk" else 8)
            s.noise = 0.6
            self.films[name] = Film(s)

    def read(self):
        name, k = self.now
        f = self.films[name]
        f.k = k - 1
        frame = f.read()
        self.label = f.label
        return frame


def main():
    from playwright.sync_api import sync_playwright

    folder, stage, revue = ROOT / "build" / "demo" / "page", Stage("simulate", 4), Revue()
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    loop = camera.Loop(stage.camera("mnist"), revue, "mnist", "auto", every=True)
    server = camera.serve(loop, 0, "127.0.0.1")
    n, t = 0, time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium") or None)
        page = browser.new_page(viewport=dict(width=SIZE[0], height=SIZE[1]))
        revue.now = PARTS[0][0], PARTS[0][2][0]
        loop.step()
        page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
        page.wait_for_function("seen > 0")
        for name, button, frames in PARTS:
            if button and loop.setting[0] != button:
                page.click(f"#tasks >> text={button}")
                while loop.setting[0] != button:
                    time.sleep(0.02)
            loop.grid = revue.films[name].scene.grid
            for k in frames:
                revue.now = name, k
                worker = threading.Thread(target=loop.step)
                worker.start()
                worker.join()
                page.wait_for_function(f"seen == {loop.frames}")
                page.wait_for_timeout(120)                                 # the picture stream
                page.screenshot(path=folder / f"{n:04d}.png")
                n += 1
        browser.close()
    loop.newest.ended = True
    server.shutdown()
    out = ROOT / "figures" / "results" / "camera.gif"
    look = f"fps={RATE},scale=840:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(RATE), "-i", str(folder / "%04d.png"), "-vf", look, "-loop", "0", str(out)], check=True)
    print(f"{n} frames, {n / RATE:.0f} s, {out.stat().st_size / 1e6:.1f} MB, recorded in {time.time() - t:.0f} s -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
