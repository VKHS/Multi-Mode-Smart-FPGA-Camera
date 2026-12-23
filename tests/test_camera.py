"""The camera program without a camera: sources that fail, webcams that come back, settings from the page. Runs on the processor engine."""
import json
import shutil
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

import camera


@pytest.fixture(scope="module")
def cam():
    from smartcam import SmartCamera

    return SmartCamera(None, tasks=("mnist", "cifar10"))


class Pictures:
    """n frames; the label is the number of the frame, which is also its brightness."""
    label = None

    def __init__(self, n=10**9, pause=0.0, accident=None):
        self.n, self.k, self.pause, self.accident = n, 0, pause, accident

    def read(self):
        time.sleep(self.pause)
        self.k += 1
        self.label = self.k
        if self.k == self.accident:
            raise OSError("the cable")
        return np.full((48, 64, 3), self.k % 251, np.uint8) if self.k <= self.n else None


def test_every_frame_of_a_film(cam):
    seen = []
    loop = camera.Loop(cam, Pictures(7), "mnist", "eco", every=True)
    assert "ended after 7 frames" in loop.run(show=lambda s: seen.append(s["label"]))
    assert seen == [1, 2, 3, 4, 5, 6, 7]


def test_label_belongs_to_its_frame(cam):
    """The source runs on while a frame is classified."""
    loop = camera.Loop(cam, Pictures(pause=0.0005), "mnist", "eco")
    for _ in range(50):
        assert loop.step() and loop.picture[0, 0, 0] == loop.state["label"] % 251
    loop.newest.ended = True


def test_the_reason_for_the_end(cam):
    assert camera.Loop(cam, Pictures(pause=0.01, accident=4), "mnist", "eco").run() == "the source has failed: OSError: the cable"
    assert "ended" in camera.Loop(cam, Pictures(3, pause=0.02), "mnist", "eco").run()
    assert camera.Loop(cam, Pictures(pause=0.001), "mnist", "eco").run(5) == "5 frames"


def test_settings_change_in_one_piece(cam):
    """While the page presses buttons as fast as it can, every frame is classified with a task and a mode that belong together."""
    cam.modes["cifar10"], old = dict(cam.modes["cifar10"], special="w50_r16"), cam.modes["cifar10"]
    loop, stop = camera.Loop(cam, Pictures(pause=0.0002), "mnist", "eco"), threading.Event()

    def press():
        while not stop.is_set():
            loop.choose("cifar10", "special"), loop.choose("mnist"), loop.choose("nonsense", "nonsense")

    presser = threading.Thread(target=press)
    presser.start()
    try:
        seen = {(loop.step(), loop.state["task"], loop.state["mode"])[1:] for _ in range(150)}
        assert seen <= {("cifar10", "special"), ("mnist", "eco"), ("mnist", "special")} - {("mnist", "special")}
    finally:
        stop.set()
        presser.join()
        loop.newest.ended = True
        cam.modes["cifar10"] = old


def test_names_are_checked(cam):
    for task, mode in (("mnist", "turbo"), ("svhn", "eco")):
        with pytest.raises(ValueError, match="only"):
            camera.Loop(cam, Pictures(), task, mode)
    assert camera.as_grid("5x3") == (5, 3)
    for text in ("5", "0x3", "axb", "5x3x2", "99x99"):
        with pytest.raises(ValueError, match="columns x rows"):
            camera.as_grid(text)


def test_a_webcam_that_comes_back(monkeypatch):
    """Its plug is touched after three frames; the second attempt to open it again succeeds."""
    log = []

    class Capture:
        def __init__(self, source):
            log.append("open")
            self.left = {1: 3, 2: 0}.get(log.count("open"), 5)

        isOpened = lambda self: True
        set = lambda self, *a: None
        release = lambda self: log.append("release")

        def read(self):
            self.left -= 1
            return (True, np.zeros((48, 64, 3), np.uint8)) if self.left >= 0 else (False, None)

    fake = types.ModuleType("cv2")
    fake.VideoCapture = Capture
    fake.CAP_PROP_FRAME_WIDTH = fake.CAP_PROP_FRAME_HEIGHT = fake.CAP_PROP_BUFFERSIZE = 0
    monkeypatch.setitem(sys.modules, "cv2", fake)
    monkeypatch.setattr(camera.time, "sleep", lambda s: None)
    monkeypatch.setattr(camera.Path, "exists", lambda self: True)
    w = camera.Webcam(0)
    assert all(w.read() is not None for _ in range(8)) and log == ["open", "release", "open", "release", "open"]
    film = camera.Webcam("film.mp4")                                      # the end of a film is an end
    assert [film.read() is None for _ in range(6)] == [False] * 5 + [True]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_script_of_the_page(tmp_path):
    """The page's script runs: one frame arrives, and name, bars, boxes and buttons follow it."""
    script = camera.PAGE.split("<script>")[1].split("</script>")[0]
    state = dict(top=[["ship", 0.9], ["cat", 0.1]], frames=1, mode="auto", used="fast", modes=["fast", "auto"], tasks=["cifar10"], task="cifar10", input=24, limit=0.8, profile="w50_r24",
                 logic_ms=0.1, frame_ms=1, rate=5, repeated=0, label=None, box=[10, 20, 30], size=[640, 480])
    stage = """
const made={},element=()=>new Proxy({style:{},dataset:{},children:[],getContext:()=>new Proxy({},{get:()=>()=>0,set:()=>true}),append(...x){this.children.push(...x)},replaceChildren(...x){this.children=x}},{});
globalThis.document={getElementById:i=>made[i]??=element(),createElement:element};globalThis.devicePixelRatio=1;URL.createObjectURL=()=>'blob';let asked=0;globalThis.setTimeout=()=>0;
globalThis.fetch=async u=>{asked++;return{status:200,headers:{get:k=>k=='X-First'?'3':JSON.stringify(STATE)},blob:async()=>({slice:(a,b)=>[a,b]})}};
"""
    check = """
queueMicrotask(async()=>{for(let i=0;i<20;i++)await 0;const want=[made.name.textContent=='ship  90 %',made.top.children.length==2,made.modes.children.length==2,made.box.style.display=='block',asked==1];
if(want.includes(false)){console.log(want,made.name.textContent);process.exit(1)}});
"""
    (tmp_path / "page.js").write_text(stage.replace("STATE", json.dumps(state)) + script + check)
    r = subprocess.run(["node", str(tmp_path / "page.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------------- what the camera makes of a frame
@pytest.fixture(scope="module")
def known():
    """The pictures of the smoke test."""
    import smoke

    with np.load(smoke.HERE / "smoke.npz") as z:
        return {t: z[f"{t}/pictures"] for t in smoke.SIMPLE}


def on_paper(x, size, dx, dy):
    """A digit as dark ink on paper with a shadow, `size` pixels high, beside the middle."""
    from PIL import Image

    n = size * 28 // 20
    ink = np.asarray(Image.fromarray(x[2:-2, 2:-2, 0]).resize((n, n)), float)[..., None] / 255
    f = np.broadcast_to(np.linspace(250, 180, 640)[None, :, None], (480, 640, 3)).copy()
    y0, x0 = 240 + dy - n // 2, 320 + dx - n // 2
    f[y0:y0 + n, x0:x0 + n] = (1 - ink) * f[y0:y0 + n, x0:x0 + n] + ink * np.array([30, 40, 110])
    return f.astype(np.uint8)


@pytest.mark.parametrize("size,dx,dy", [(100, 0, 0), (100, 150, -140), (180, -90, 80), (300, 0, 20)])
def test_digits_of_any_size_anywhere(cam, known, size, dx, dy):
    right = 0
    for k, x in enumerate(known["mnist"]):
        right += cam.select("mnist", "accurate")(camera.like_the_dataset(on_paper(x, size, dx, dy), "mnist")).index == k
    assert right >= 9


def test_an_empty_sheet_is_an_empty_picture():
    paper = np.random.default_rng(0).integers(225, 240, (480, 640, 3), np.uint8)
    assert camera.like_the_dataset(paper, "mnist").mean() < 40


def test_a_dark_frame_is_levelled_and_a_bright_one_is_not(cam, known):
    big = np.stack([x.repeat(15, 0).repeat(15, 1) for x in known["cifar10"]])
    cam.select("cifar10", "accurate")
    for k, f in enumerate(big):
        assert cam(camera.like_the_dataset(f, "cifar10")).index == k
        assert cam(camera.like_the_dataset((f * 0.2).astype(np.uint8), "cifar10")).index == k
    bright, dark = big[0], camera.brighten((big[0] * 0.2).astype(np.uint8))
    assert camera.brighten(bright) is bright and dark.gain > 256 and dark[3:9, 5:].gain == dark.gain


def test_find(cam, known):
    """A photo on a wall of one colour, in every corner and in the middle."""
    from PIL import Image

    cam.select("cifar10")
    right = 0
    for k, x in enumerate(known["cifar10"]):
        f = np.random.default_rng(k).integers(110, 130, (480, 640, 3), np.uint8)
        px, py = ((20, 10), (410, 15), (210, 130), (15, 250), (400, 255))[k % 5]
        f[py:py + 213, px:px + 213] = np.asarray(Image.fromarray(x).resize((213, 213)))
        a, (bx, by, side) = cam.find(f)
        right += a.index == k and np.hypot(bx - px, by - py) < 80
        assert a.mode == "accurate" and 0 <= bx <= 640 - side and 0 <= by <= 480 - side
    assert right >= 8 and cam.mode in cam.modes["cifar10"]


def test_find_with_few_squares(cam, known):
    a, place = cam.select("cifar10").find(known["cifar10"][0].repeat(8, 0).repeat(8, 1), (1, 1), ("accurate",))
    assert a.index == 0 and place == (0, 0, 256)
