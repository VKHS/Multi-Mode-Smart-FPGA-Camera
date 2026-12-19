"""The program of the board on the simulated overlay: registers, errors, modes, the live camera and its web page."""
import json
import shutil
import threading
import time
import urllib.request

import numpy as np
import pytest

from camnet.integers import run

pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


@pytest.fixture(scope="module")
def cam():
    from board import Board
    from smartcam import SmartCamera
    from vectors import random_network

    return SmartCamera(Board(), nets={"mnist": random_network("mnist", seed=1), "fashion": random_network("fashion", seed=2)})


def pictures(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 1), np.uint8)


def test_identification(cam):
    assert cam.logic.kind == "multi-mode engine"
    assert cam.logic.status()["state"] == "ready"


def test_every_mode_and_every_change(cam):
    for k, x in enumerate(pictures(8)):
        task, mode = ("mnist", "fashion")[k % 2], ("eco", "accurate", "fast", "balanced")[k // 2]
        cam.select(task, mode)
        small = cam.prepare(x)
        sums, best = cam.logic.run(task, cam.profile, small)
        want = run(cam.nets[task], cam.profile, small[None])[0]
        assert (sums == want).all() and best == want.argmax()


def test_maps(cam):
    cam.select("mnist", "fast")
    x, trace = cam.prepare(pictures(1, 5)[0]), []
    want = run(cam.nets["mnist"], cam.profile, x[None], trace)[0]
    maps, sums = cam.logic.maps("mnist", cam.profile, x)
    assert (sums == want).all() and all((m == t[0]).all() for m, t in zip(maps, trace[1::2], strict=True))


def test_batch_and_processor(cam):
    from smartcam import SmartCamera

    alone = SmartCamera(None, nets=cam.nets)
    cam.select("fashion", "eco"), alone.select("fashion", "eco")
    x = np.stack([cam.prepare(p) for p in pictures(7, 1)])
    assert (cam.logic.run_batch("fashion", cam.profile, x) == alone.logic.run_batch("fashion", cam.profile, x)).all()


def test_adaptive(cam):
    x = pictures(1, 2)[0]
    sure, unsure = cam.adaptive(x, limit=0.0), cam.adaptive(x, limit=1.1)
    assert (sure.mode, unsure.mode) == ("fast", "accurate")
    assert unsure.clocks > sure.clocks and unsure.ms["logic"] > sure.ms["logic"]


def test_errors_and_reset(cam):
    logic = cam.logic
    with pytest.raises(TimeoutError):                                     # an answer is expected, but nothing was sent
        logic.receive.start(logic.answer, len(logic.answer))
        logic.receive.wait(0.2)
    logic.reset()
    cam.select("mnist", "eco")
    x = cam.prepare(pictures(1, 3)[0])
    small = logic._buffer(2)                                             # an answer that does not fit its buffer
    buffer, pixels = logic.frames["mnist", cam.profile]
    pixels[:] = x.reshape(-1)
    with pytest.raises(RuntimeError):
        logic._transfer(buffer, 1, small)
    logic.reset()                                                         # the tables survive a reset
    assert (logic.run("mnist", cam.profile, x)[0] == run(cam.nets["mnist"], cam.profile, x[None])[0]).all()
    assert cam.logic.board.counters()["errors"] == 0                      # no violation of the bus protocol in all of these tests


class Film:
    """A source of 640 x 480 frames."""
    label = "?"

    def __init__(self):
        self.rng = np.random.default_rng(4)

    def read(self):
        time.sleep(0.01)
        return self.rng.integers(0, 256, (480, 640, 3), np.uint8)


def test_camera_and_page(cam):
    import camera

    loop = camera.Loop(cam, Film(), "mnist", "auto")
    server = camera.serve(loop, 0, "127.0.0.1")
    thread = threading.Thread(target=loop.run)
    thread.start()
    address = f"http://127.0.0.1:{server.server_address[1]}"
    ask = lambda path, **k: urllib.request.urlopen(urllib.request.Request(address + path, **k), timeout=10).read()
    try:
        while not loop.state:
            time.sleep(0.05)
        assert b"Smart camera" in ask("/")
        assert json.loads(ask("/state"))["mode"] == "auto"
        ask("/set?task=fashion&mode=eco", method="POST")
        ask("/set?task=nonsense&mode=nonsense", method="POST")            # changes nothing
        time.sleep(0.5)
        s = json.loads(ask("/state"))
        assert (s["task"], s["mode"], s["profile"]) == ("fashion", "eco", "w25_r16") and s["frames"] > 1
    finally:
        loop.newest.ended = True
        thread.join(20)
        server.shutdown()


def test_squares():
    from camera import squares

    places = squares(np.zeros((480, 640, 3)), 5, 3)
    assert len(places) == 15 and all(x + s <= 640 and y + s <= 480 for x, y, s in places)
    assert {x for x, _, _ in places} >= {0} and max(x + s for x, _, s in places) == 640
