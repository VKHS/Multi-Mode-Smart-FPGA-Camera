"""The camera program without a camera: sources that fail, webcams that come back, settings from the page. Runs on the processor engine."""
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
